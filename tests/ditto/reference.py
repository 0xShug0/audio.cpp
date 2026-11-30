#!/usr/bin/env python3
"""Export independent component references from the unchanged official DITTO modules."""
import argparse
import json
import pickle
import sys
import time
import types
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path


def export_portrait(args,torch,np):
    import cv2
    from safetensors.torch import save_file
    from ditto_reference.atomic_components.source2info import Source2Info
    from ditto_reference.atomic_components.motion_stitch import transform_keypoint
    from ditto_reference.models.modules.warping_network import WarpingNetwork
    from ditto_reference.models.modules.spade_generator import SPADEDecoder
    from ditto_reference.models.modules.stitching_network import StitchingNetwork
    from ditto_reference.atomic_components.putback import PutBack
    config=pickle.load((args.source/'ditto_cfg/v0.4_hubert_cfg_pytorch.pkl').open('rb'))['base_cfg']
    names=['insightface_det_cfg','landmark106_cfg','landmark203_cfg','landmark478_cfg','appearance_extractor_cfg','motion_extractor_cfg']
    kwargs={k:dict(config[k]) for k in names}
    for value in kwargs.values():
        for key,path in list(value.items()):
            if key in ['model_path','task_path'] and path:value[key]=str((args.source/'ditto_pytorch'/path).resolve())
    source=Source2Info(**kwargs)
    rgb=cv2.cvtColor(cv2.imread(str(args.portrait)),cv2.COLOR_BGR2RGB)
    crop,crop_to_source,landmarks=source._crop(rgb)
    boxes,_=source.insightface_det(rgb)
    box=boxes[np.argmax((boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1]))]
    print('source.face_box=',box)
    print('source.crop_transform=',np.linalg.inv(crop_to_source)[:2].reshape(-1))
    print('source.landmarks203=',landmarks.reshape(-1)[np.linspace(0,405,40,dtype=int)])
    image=source._img_crop_to_bchw256(crop)
    x=torch.from_numpy(image).cuda()
    root=args.source/'ditto_pytorch/models'
    warp=WarpingNetwork().load_model(root/'warp_network.pth').cuda().eval()
    decoder=SPADEDecoder().load_model(root/'decoder.pth').cuda().eval()
    stitch=StitchingNetwork().load_model(root/'stitch_network.pth').cuda().eval()
    # Direct FP32 module calls isolate graph math from the SDK's FP16 autocast.
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16,enabled=args.precision=='f16'):
        motion=source.motion_extractor.model(x)
        appearance=source.appearance_extractor.model(x)
        info={k:v.float().cpu().numpy().reshape(1,-1) for k,v in zip(['pitch','yaw','roll','t','exp','scale','kp'],motion)}
        source_points=torch.from_numpy(transform_keypoint(info)).cuda()
        driving_points=source_points.clone()
        driving_points[:,[6,12,14,17,19,20],1]+=.015
        stitched=stitch(source_points,driving_points)
        warped=warp(appearance,source_points,driving_points)
        decoded=decoder(warped)
        rendered=decoder(warp(appearance,source_points,stitched))
    result={'image':torch.from_numpy(image),'source_portrait':torch.from_numpy(image),'appearance':appearance.cpu(),
            'motion':torch.cat([v.reshape(-1) for v in motion]).cpu(),'source_keypoints':source_points.cpu(),
            'driving_keypoints':driving_points.cpu(),'stitched':stitched.cpu(),'warped':warped.cpu(),
            'decoded':decoded.cpu(),'rendered':rendered.cpu()}
    putback=PutBack()
    pixels=rendered.float().cpu().numpy()[0].transpose(1,2,0).clip(0,1)*255
    composed=putback(rgb,pixels,crop_to_source)
    mask=cv2.warpAffine(putback.mask_ori_float,crop_to_source[:2],(rgb.shape[1],rgb.shape[0])).clip(0,1)
    result.update(source_background=torch.from_numpy(rgb.copy()).float(),source_mask=torch.from_numpy(mask),
                  source_transform=torch.from_numpy(crop_to_source[:2].copy()),
                  composited=torch.from_numpy(composed.transpose(2,0,1).copy()).float()/255)
    if args.include_eye:
        from ditto_reference.utils.eye_info import EyeAttrUtilsByMP
        landmarks=source.landmark478(crop)
        eye=EyeAttrUtilsByMP(landmarks)
        result.update(eye_input=torch.from_numpy(crop.transpose(2,0,1).copy()).float(),
                      eye_landmarks=torch.from_numpy(landmarks.copy()),
                      eye_attributes=torch.from_numpy(np.concatenate([eye.LR_open().reshape(-1),eye.LR_ball_move().reshape(-1)])))
    save_file({k:(v.reshape(-1) if v.ndim>4 else v).contiguous() for k,v in result.items()},args.output)
    print(json.dumps({k:list(v.shape) for k,v in result.items()},indent=2))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream',type=Path,required=True)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--audio',type=Path)
    parser.add_argument('--portrait',type=Path)
    parser.add_argument('--mode',choices=['audio-motion','portrait','pipeline','benchmark'],default='audio-motion')
    parser.add_argument('--precision',choices=['f32','f16'],default='f32',help='Portrait component precision; pipeline retains official defaults')
    parser.add_argument('--repeats',type=int,default=3,help='Raw-frame benchmark requests in one official SDK instance')
    parser.add_argument('--include-eye',action='store_true',help='Include optional source-eye conditioning references')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--log',type=Path,required=True)
    args=parser.parse_args();args.log.parent.mkdir(parents=True,exist_ok=True);args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.log.open('w') as log,redirect_stdout(log),redirect_stderr(log):
        import numpy as np
        import torch
        import soundfile as sf
        from safetensors.torch import save_file
        package=types.ModuleType('ditto_reference');package.__path__=[str(args.upstream.resolve()/'core')]
        sys.modules['ditto_reference']=package
        from ditto_reference.models.modules.LMDM import LMDM
        from ditto_reference.atomic_components.condition_handler import ConditionHandler
        from ditto_reference.atomic_components.wav2feat import Wav2Feat
        torch.set_num_threads(8);torch.manual_seed(2026)
        started=time.perf_counter()
        if args.mode in ['pipeline','benchmark']:
            # Execute the unchanged official public entry point and SDK.
            import importlib
            sys.modules['core']=package
            sys.path.insert(0,str(args.upstream.resolve()))
            inference=importlib.import_module('inference')
            if args.mode=='benchmark':
                # Match audio.cpp's raw RGB artifact boundary. Replace only
                # the external MP4 writer, preserving every official worker,
                # model, sampler, source-registration and compositing operation.
                class RawFrames:
                    def __init__(self,*args,**kwargs):self.frames=[]
                    def __call__(self,image,fmt='rgb'):
                        assert fmt=='rgb'
                        self.frames.append(image)
                    def close(self):pass
                importlib.import_module('stream_pipeline_offline').VideoWriterByImageIO=RawFrames
            sdk=inference.StreamSDK(str(args.source/'ditto_cfg/v0.4_hubert_cfg_pytorch.pkl'),
                                    str((args.source/'ditto_pytorch').resolve()))
            if args.mode=='benchmark':
                waveform,rate=sf.read(args.audio,dtype='float32')
                assert rate==16000 and waveform.ndim==1 and args.repeats>0
                num_frames=int(np.ceil(len(waveform)*25/16000))
                print('ditto.audio.samples=',len(waveform))
            for index in range(args.repeats if args.mode=='benchmark' else 1):
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                inference_started=time.perf_counter()
                if args.mode=='benchmark':
                    sdk.setup(str(args.portrait),str(args.output))
                    sdk.setup_Nd(N_d=num_frames)
                    sdk.audio2motion_queue.put(sdk.wav2feat.wav2feat(waveform))
                    sdk.close()
                    assert len(sdk.writer.frames)==num_frames
                    source_shape=sdk.source_info['img_rgb_lst'][0].shape
                    assert all(frame.shape==source_shape and frame.dtype==np.uint8 for frame in sdk.writer.frames)
                else:
                    inference.run(sdk,str(args.audio),str(args.portrait),str(args.output))
                torch.cuda.synchronize()
                print('ditto.request_index=',index)
                print('ditto.official_pipeline.wall_ms=',(time.perf_counter()-inference_started)*1000)
                print('ditto.cuda.allocated_peak_mb=',torch.cuda.max_memory_allocated()/1048576)
                print('ditto.cuda.reserved_peak_mb=',torch.cuda.max_memory_reserved()/1048576)
            print('session.wall_ms=',(time.perf_counter()-started)*1000)
            return
        if args.mode=='portrait':
            export_portrait(args,torch,np)
            print('session.wall_ms=',(time.perf_counter()-started)*1000)
            return
        waveform,rate=sf.read(args.audio,dtype='float32');assert rate==16000 and waveform.ndim==1
        defaults=pickle.load((args.source/'ditto_cfg/v0.4_hubert_cfg_pytorch.pkl').open('rb'))['default_kwargs']
        features=Wav2Feat({'model_path':str(args.source/'ditto_pytorch/aux_models/hubert_streaming_fix_kv.onnx'),'device':'cuda','force_ori_type':True})
        audio_features=features.wav2feat(waveform)
        handler=ConditionHandler();handler.setup(defaults['ch_info'],defaults['emo'],eye_f0_mode=defaults['eye_f0_mode'],ch_info=defaults['ch_info'])
        conditioning=handler(audio_features,0)[:80]
        if len(conditioning)<80:conditioning=np.concatenate([conditioning,np.repeat(conditioning[-1:],80-len(conditioning),axis=0)])
        initial=defaults['ch_info']['x_s_info_lst'][0]
        initial=np.concatenate([initial['scale'].reshape(-1)-1,*[initial[k].reshape(-1) for k in ['pitch','yaw','roll','t','exp']]])
        model=LMDM(device='cuda',audio_feat_dim=1103).load_model(args.source/'ditto_pytorch/models/lmdm_v0.4_hubert.pth').cuda().eval()
        initial=torch.from_numpy(initial)[None].cuda();conditioning=torch.from_numpy(conditioning)[None].cuda()
        noise=torch.randn((1,80,265),device='cuda');time_index=torch.tensor([700],device='cuda')
        with torch.inference_mode():prediction=model.model_predictions(noise,initial,conditioning,time_index)[1]
        chunk=np.zeros(6480,np.float32);size=min(len(waveform),4480);chunk[2000:2000+size]=waveform[:size]
        hubert=features.w2f.hubert(chunk)
        out={'motion_noise':noise.cpu(),'motion_initial':initial.cpu(),'motion_audio':conditioning.cpu(),
             'motion_prediction':prediction.cpu(),'hubert_input':torch.from_numpy(chunk),'hubert_features':torch.from_numpy(hubert)}
        for steps in [4,50]:
            model.setup(steps);state=torch.cuda.get_rng_state();initial_noise=torch.randn((1,80,265),device='cuda');torch.cuda.set_rng_state(state)
            with torch.inference_mode():sample=model.ddim_sample(initial,conditioning,steps)
            out[f'ddim_initial_{steps}']=initial_noise.cpu()
            out[f'ddim_noise_{steps}']=torch.stack(model.noise_list).cpu()
            out[f'ddim_sample_{steps}']=sample.cpu()
        save_file({k:v.contiguous() for k,v in out.items()},args.output)
        print(json.dumps({k:list(v.shape) for k,v in out.items()},indent=2))
        print('session.wall_ms=',(time.perf_counter()-started)*1000)

if __name__=='__main__':main()
