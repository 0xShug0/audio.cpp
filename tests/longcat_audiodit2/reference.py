#!/usr/bin/env python3
"""Run official LongCat-AudioDiT2 synthesis and optionally save component boundaries."""
import argparse
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream',type=Path,required=True)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--cases',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--precision',choices=['f32','f16'],default='f32')
    parser.add_argument('--vae-precision',choices=['f32','f16'],default='f16',help='Upstream CLI defaults to an FP16 VAE.')
    parser.add_argument('--save-boundaries',action='store_true')
    parser.add_argument('--log',action='store_true',required=True)
    args=parser.parse_args()
    logging.basicConfig(level=logging.INFO,format='%(message)s')
    sys.path.insert(0,str(args.upstream.resolve()/'src'))
    import torch
    import transformers
    import soundfile as sf
    from safetensors.torch import save_file
    from transformers import AutoTokenizer
    from longcat_audiodit import LongCatAudioDiT
    import pynvml
    torch.set_num_threads(8)
    pynvml.nvmlInit()
    handle=pynvml.nvmlDeviceGetHandleByIndex(0)
    args.output.mkdir(parents=True,exist_ok=True)
    dtype=torch.float32 if args.precision=='f32' else torch.float16
    model=LongCatAudioDiT.from_pretrained(str(args.source),torch_dtype=dtype,local_files_only=True).to('cuda').eval()
    if args.vae_precision=='f16': model.vae.to_half()
    tokenizer=AutoTokenizer.from_pretrained(str(args.source),local_files_only=True)
    logging.info('reference.torch=%s reference.transformers=%s reference.precision=%s reference.vae_precision=%s',torch.__version__,transformers.__version__,args.precision,args.vae_precision)
    cases=json.loads(args.cases.read_text())
    for case in cases:
        tensors={}
        handles=[]
        if args.save_boundaries:
            def capture(module,inputs,kwargs,output):
                index=sum(key.startswith('velocity.') for key in tensors)
                for key in ('x','text','latent_cond','time'):
                    tensors[f'{key}.{index}']=kwargs[key].detach().float().cpu().contiguous()
                tensors[f'velocity.{index}']=output['last_hidden_state'].detach().float().cpu().contiguous()
            handles.append(model.generator.transformer.register_forward_hook(capture,with_kwargs=True))
        peak=[0]
        stop=threading.Event()
        def monitor():
            while not stop.is_set():
                peak[0]=max(peak[0],max((p.usedGpuMemory for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle) if p.pid==os.getpid()),default=0))
                stop.wait(.01)
        sampler=threading.Thread(target=monitor)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); sampler.start()
        started=time.perf_counter()
        try:
            output=model.synthesize(case['text'],tokenizer=tokenizer,seed=case.get('seed',1024),
                prompt_audio=case.get('reference_audio'),prompt_text=case.get('reference_text'))
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-started
        finally:
            stop.set(); sampler.join()
            for handle_ in handles: handle_.remove()
        audio=output.waveform.float().cpu().numpy()
        sf.write(args.output/(case['id']+'.wav'),audio,output.sample_rate,subtype='FLOAT')
        if args.save_boundaries:
            tensors['latent']=output.latent.detach().float().cpu().contiguous()
            save_file(tensors,args.output/(case['id']+'.safetensors'))
        duration=audio.shape[-1]/output.sample_rate
        retained=max((p.usedGpuMemory for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle) if p.pid==os.getpid()),default=0)
        metrics={'id':case['id'],'measurement_mode':'boundary_capture' if args.save_boundaries else 'normal','session.wall_ms':elapsed*1000,'audio.duration_sec':duration,'RTF':elapsed/duration,
            'peak_vram_bytes':max(peak[0],retained),'retained_vram_bytes':retained,
            'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved()}
        (args.output/(case['id']+'.json')).write_text(json.dumps(metrics,indent=2)+'\n')
        logging.info(json.dumps(metrics))


if __name__=='__main__': main()
