#!/usr/bin/env python3
"""Normalize official DITTO checkpoints and package them with the spec-v1 converter."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import torch
from safetensors.torch import save_file, load_file

ROOT = Path(__file__).resolve().parents[2]


def eye_weights(checkpoint):
    """Normalize the released MediaPipe detector/mesh; no TFLite dependency at runtime."""
    import numpy as np
    import tflite
    import zipfile
    weights, networks = {}, {}
    operators = {value: name for name, value in vars(tflite.BuiltinOperator).items() if isinstance(value, int)}
    with zipfile.ZipFile(checkpoint) as archive:
        for network, filename in [('detector', 'face_detector.tflite'), ('mesh', 'face_landmarks_detector.tflite')]:
            model = tflite.Model.GetRootAsModel(archive.read(filename), 0)
            graph = model.Subgraphs(0)
            arrays = {}
            for index in range(graph.TensorsLength()):
                tensor = graph.Tensors(index)
                buffer = model.Buffers(tensor.Buffer())
                if buffer.DataLength():
                    dtype = {tflite.TensorType.FLOAT32: np.float32, tflite.TensorType.FLOAT16: np.float16,
                             tflite.TensorType.INT32: np.int32}[tensor.Type()]
                    arrays[index] = np.frombuffer(buffer.DataAsNumpy(), dtype=dtype).reshape(tensor.ShapeAsNumpy())
            nodes = []
            for index in range(graph.OperatorsLength()):
                operation = graph.Operators(index)
                op = operators[model.OperatorCodes(operation.OpcodeIndex()).BuiltinCode()]
                inputs = [int(value) for value in operation.InputsAsNumpy()]
                outputs = [int(value) for value in operation.OutputsAsNumpy()]
                if op == 'DEQUANTIZE':
                    arrays[outputs[0]] = arrays[inputs[0]].astype(np.float32)
                    continue
                node = dict(op=op, inputs=inputs, output=outputs[0],
                            shape=[int(value) for value in graph.Tensors(outputs[0]).ShapeAsNumpy()])
                prefix = f'eye.{network}.{outputs[0]}'
                if op in ('CONV_2D', 'DEPTHWISE_CONV_2D', 'MAX_POOL_2D'):
                    options = {'CONV_2D': tflite.Conv2DOptions, 'DEPTHWISE_CONV_2D': tflite.DepthwiseConv2DOptions,
                               'MAX_POOL_2D': tflite.Pool2DOptions}[op]()
                    table = operation.BuiltinOptions()
                    options.Init(table.Bytes, table.Pos)
                    node['stride'] = [options.StrideH(), options.StrideW()]
                    node['activation'] = options.FusedActivationFunction()
                    if node['activation'] not in (tflite.ActivationFunctionType.NONE, tflite.ActivationFunctionType.RELU):
                        raise ValueError('Unsupported eye-network fused activation')
                    if op == 'MAX_POOL_2D':
                        node['kernel'] = [options.FilterHeight(), options.FilterWidth()]
                    else:
                        kernel = arrays[inputs[1]]
                        if op == 'DEPTHWISE_CONV_2D':
                            if options.DepthMultiplier() != 1:
                                raise ValueError('Unsupported eye-network depth multiplier')
                            kernel = kernel.transpose(3, 0, 1, 2)
                        else:
                            kernel = kernel.transpose(0, 3, 1, 2)
                        weights[prefix+'.weight'] = torch.from_numpy(np.array(kernel, dtype=np.float32, copy=True, order="C"))
                        weights[prefix+'.bias'] = torch.from_numpy(np.array(arrays[inputs[2]], dtype=np.float32, copy=True))
                        node['kernel'] = list(kernel.shape[2:])
                        node['dilation'] = [options.DilationHFactor(), options.DilationWFactor()]
                    source_shape = graph.Tensors(inputs[0]).ShapeAsNumpy()
                    padding = []
                    for axis in range(2):
                        total = 0 if options.Padding() == tflite.Padding.VALID else max(0,
                            (node['shape'][axis+1]-1)*node['stride'][axis]
                            + (node['kernel'][axis]-1)*node.get('dilation', [1, 1])[axis]+1-int(source_shape[axis+1]))
                        padding.append([total//2, total-total//2])
                    node['padding'] = padding
                elif op == 'PRELU':
                    weights[prefix+'.slope'] = torch.from_numpy(np.array(arrays[inputs[1]].reshape(-1), dtype=np.float32, copy=True))
                elif op == 'PAD':
                    node['padding'] = arrays[inputs[1]].tolist()
                elif op == 'CONCATENATION':
                    options = tflite.ConcatenationOptions()
                    table = operation.BuiltinOptions(); options.Init(table.Bytes, table.Pos)
                    if options.FusedActivationFunction() != tflite.ActivationFunctionType.NONE:
                        raise ValueError('Unsupported eye-network concatenation activation')
                    node['axis'] = options.Axis()
                elif op not in ('ADD', 'RELU', 'RESHAPE', 'LOGISTIC'):
                    raise ValueError('Unsupported eye-network operation: '+op)
                nodes.append(node)
            input_id = int(graph.Inputs(0))
            networks[network] = dict(input=input_id,
                shape=[int(value) for value in graph.Tensors(input_id).ShapeAsNumpy()],
                outputs=[int(value) for value in graph.OutputsAsNumpy()], nodes=nodes)
    return weights, networks


def hubert_weights(checkpoint):
    """Restore named HuBERT tensors, including ONNX-folded projection weights."""
    import numpy as np
    import onnx
    from onnx import numpy_helper
    graph = onnx.load(checkpoint).graph
    arrays = {value.name: numpy_helper.to_array(value) for value in graph.initializer}
    constants = {node.output[0]: numpy_helper.to_array(node.attribute[0].t)
                 for node in graph.node if node.op_type == 'Constant'}
    producers = {name: node for node in graph.node for name in node.output}
    for node in graph.node:
        if node.op_type == 'Identity' and node.input[0] in arrays:
            arrays[node.output[0]] = arrays[node.input[0]]
    values = {name.removeprefix('model.'): value for name, value in arrays.items()
              if name.startswith('model.')}
    subtraction = next(node for node in graph.node if node.op_type == 'Sub' and node.input[0] == graph.input[0].name)
    division = next(node for node in graph.node if node.op_type == 'Div' and node.input[0] == subtraction.output[0])
    values['input.mean'] = constants[subtraction.input[1]].reshape(1)
    values['input.std'] = constants[division.input[1]].reshape(1)
    consumers = {}
    for node in graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    for node in graph.node:
        if node.op_type == 'Concat' and node.input[0] in constants and constants[node.input[0]].ndim == 4:
            history = constants[node.input[0]]
            producer = producers[node.input[1]]
            while producer.op_type in ('Transpose', 'Reshape'):
                producer = producers[producer.input[0]]
            if producer.op_type != 'Add':
                raise ValueError('Unexpected HuBERT history projection')
            bias = next(name for name in producer.input if name in arrays)
            if bias.endswith('.attention.k_proj.bias'):
                name = bias.removeprefix('model.').removesuffix('k_proj.bias') + 'prefix_key'
            elif bias.endswith('.attention.v_proj.bias'):
                name = bias.removeprefix('model.').removesuffix('v_proj.bias') + 'prefix_value'
            else:
                raise ValueError('Unexpected HuBERT history binding: ' + bias)
            values[name] = history
        if node.op_type == 'MatMul' and node.input[1] in arrays:
            users = consumers[node.output[0]]
            if len(users) != 1 or users[0].op_type != 'Add':
                raise ValueError('Unexpected HuBERT projection consumers')
            bias = next(name for name in users[0].input if name in arrays)
            if not bias.startswith('model.') or not bias.endswith('.bias'):
                raise ValueError('Unexpected HuBERT projection bias: ' + bias)
            values[bias.removeprefix('model.')[:-4] + 'weight'] = arrays[node.input[1]].T
        elif node.op_type == 'Conv' and node.input[1] in arrays:
            bias = node.input[2]
            values[bias.removeprefix('model.')[:-4] + 'weight'] = arrays[node.input[1]]
    return {name: torch.from_numpy(np.array(value, dtype=np.float32, copy=True, order='C'))
            for name, value in values.items()}


def ditto_weights(checkpoint):
    from ditto_reference.models.modules.LMDM import LMDM
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)['model_state_dict']
    audio_dim = state['cond_projection.weight'].shape[1]
    model = LMDM(device='cpu', audio_feat_dim=audio_dim).eval()
    model.model.load_state_dict(state, strict=True)
    weights = {name.replace('seqTransDecoder.stack.', 'seq_decoder.layers.'): value.detach().cpu().contiguous().clone()
               for name, value in model.model.state_dict().items()}
    for name in ('alphas_cumprod', 'sqrt_recip1m_alphas_cumprod', 'sqrt_recipm1_alphas_cumprod'):
        weights['diffusion.'+name] = getattr(model, name).detach().cpu().contiguous().clone()
    config = dict(sequence_length=model.seq_frames, motion_feat_dim=model.motion_feat_dim,
                  latent_dim=state['input_projection.weight'].shape[0],
                  feedforward_dim=state['cond_encoder.0.linear1.weight'].shape[0],
                  head_count=8, layer_count=8, audio_feat_dim=audio_dim,
                  time_steps=model.n_timestep)
    return weights, config


def landmark_weights(checkpoint):
    """Recover the ConvNeXt landmark model's named weights from its ONNX export."""
    import numpy as np
    import onnx
    from onnx import numpy_helper
    graph = onnx.load(checkpoint).graph
    arrays = {value.name: numpy_helper.to_array(value) for value in graph.initializer}
    values = {name: value for name, value in arrays.items()
              if name.startswith(('downsample_layers.', 'stages.', 'norm.', 'norm_s3.', 'fc_pts.'))}
    consumers = {}
    for node in graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    down_norm = 0
    for node in graph.node:
        if node.op_type == 'MatMul':
            users = consumers[node.output[0]]
            if len(users) != 1 or users[0].op_type != 'Add':
                raise ValueError('Unexpected landmark projection consumers')
            bias = next(name for name in users[0].input if name in arrays)
            if not bias.endswith(('.pwconv1.bias', '.pwconv2.bias')):
                raise ValueError('Unexpected landmark projection bias')
            values[bias[:-4] + 'weight'] = arrays[node.input[1]].T
        elif node.op_type == 'Mul' and any(name in arrays and arrays[name].ndim == 3 for name in node.input):
            users = consumers[node.output[0]]
            if len(users) != 1 or users[0].op_type != 'Add':
                raise ValueError('Unexpected landmark downsample normalization')
            bias = next(name for name in users[0].input if name in arrays)
            name = f'downsample_layers.{down_norm}.' + ('1' if down_norm == 0 else '0')
            scale = next(key for key in node.input if key in arrays and arrays[key].ndim == 3)
            values[name + '.weight'] = arrays[scale].reshape(-1)
            values[name + '.bias'] = arrays[bias].reshape(-1)
            down_norm += 1
    if down_norm != 4:
        raise ValueError('Expected four landmark downsample normalizations')
    return {'landmarks.' + name: torch.from_numpy(np.array(value, dtype=np.float32, copy=True, order='C'))
            for name, value in values.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--staging', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--precision', choices=['f32', 'f16', 'q8_0'], default='f16')
    parser.add_argument('--converter', type=Path, default=ROOT/'build/debug/bin/audiocpp_gguf')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--log', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(args.output)
    args.staging.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    import types
    # Upstream uses an implicit namespace named core, which can collide with
    # installed packages. Import its unchanged modules under a private name.
    package = types.ModuleType("ditto_reference")
    package.__path__ = [str(args.upstream.resolve()/'core')]
    sys.modules["ditto_reference"] = package
    with args.log.open('w') as log, redirect_stdout(log), redirect_stderr(log):
        from ditto_reference.models.modules.appearance_feature_extractor import AppearanceFeatureExtractor
        from ditto_reference.models.modules.warping_network import WarpingNetwork
        from ditto_reference.models.modules.spade_generator import SPADEDecoder
        from ditto_reference.models.modules.motion_extractor import MotionExtractor
        from ditto_reference.models.modules.stitching_network import StitchingNetwork
        import numpy as np
        import pickle
        renderer = args.source/'ditto_pytorch/models'
        aux = args.source/'ditto_pytorch/aux_models'
        modules = {'appearance': AppearanceFeatureExtractor().load_model(renderer/'appearance_extractor.pth'),
                   'warp': WarpingNetwork().load_model(renderer/'warp_network.pth'),
                   'decoder': SPADEDecoder().load_model(renderer/'decoder.pth'),
                   'motion': MotionExtractor().load_model(renderer/'motion_extractor.pth'),
                   'stitch': StitchingNetwork().load_model(renderer/'stitch_network.pth')}
        banks = {'renderer': {}, 'face': {}}
        for prefix, model in modules.items():
            for layer in model.modules():
                if hasattr(layer, 'weight_orig'):
                    torch.nn.utils.remove_spectral_norm(layer)
            batchnorm = {name:layer for name,layer in model.named_modules() if isinstance(layer,(torch.nn.BatchNorm2d,torch.nn.BatchNorm3d))}
            for name,tensor in model.state_dict().items():
                if any(name.startswith(b+'.') for b in batchnorm):
                    continue
                if args.precision != 'f32' and tensor.ndim >= 4 and name.endswith('.weight'):
                    tensor = tensor.half()
                if tensor.ndim == 5:
                    tensor = tensor.reshape(tensor.shape[0]*tensor.shape[1],*tensor.shape[2:])
                banks['renderer'][prefix+'.'+name] = tensor.detach().cpu().contiguous()
            for name,layer in batchnorm.items():
                scale = layer.weight.detach()/torch.sqrt(layer.running_var+layer.eps)
                banks['renderer'][prefix+'.'+name+'.scale'] = scale.contiguous()
                banks['renderer'][prefix+'.'+name+'.shift'] = (layer.bias.detach()-layer.running_mean*scale).contiguous()
        banks['renderer'].update(landmark_weights(aux/'landmark203.onnx'))
        banks['eye'], eye_config = eye_weights(aux/'face_landmarker.task')
        (args.staging/'eye-config.json').write_text(json.dumps(eye_config,indent=2)+'\n')
        banks['hubert'] = hubert_weights(aux/'hubert_streaming_fix_kv.onnx')
        banks['lmdm'], config = ditto_weights(renderer/'lmdm_v0.4_hubert.pth')
        defaults = pickle.load((args.source/'ditto_cfg/v0.4_hubert_cfg_pytorch.pkl').open('rb'))['default_kwargs']
        reference = defaults['ch_info']; initial = reference['x_s_info_lst'][0]
        banks['lmdm']['conditioning.initial'] = torch.from_numpy(np.concatenate([
            np.asarray(initial['scale'],dtype=np.float32).reshape(-1)-1,
            *[np.asarray(initial[key],dtype=np.float32).reshape(-1) for key in ('pitch','yaw','roll','t','exp')]]).copy())
        for name,value in [('emotion',defaults['emo']),('shape',reference['sc']),
                           ('eye_open',np.concatenate(reference['eye_open_lst'],axis=0)),
                           ('eye_ball',np.concatenate(reference['eye_ball_lst'],axis=0)),
                           ('clip_bounds',defaults['v_min_max_for_clip']),('eye_delta',defaults['delta_eye_arr'])]:
            if value is not None:
                banks['lmdm']['conditioning.'+name] = torch.from_numpy(np.array(value,dtype=np.float32,copy=True,order='C'))
        config.update(eye_first_frame=bool(defaults['eye_f0_mode']),fix_condition_interval=int(defaults['fix_kp_cond']),
                      fix_condition_range=list(defaults['fix_kp_cond_dim']),overlap=int(defaults['overlap_v2']),
                      sampling_steps=int(defaults['sampling_timesteps']),guidance_scale=2.0,
                      smoothing_window=int(defaults['smo_k_d']),source_smoothing_window=int(defaults['smo_k_s']),
                      crop_scale=float(defaults['crop_scale']),crop_vx_ratio=float(defaults['crop_vx_ratio']),
                      crop_vy_ratio=float(defaults['crop_vy_ratio']),blink_frames=len(defaults['delta_eye_arr']),
                      delta_pitch=float(defaults['overall_ctrl_info'].get('delta_pitch',0)))
        with tempfile.TemporaryDirectory(prefix='face-convert-',dir=args.staging) as temporary:
            for script,checkpoint,filename in [('latentsync_scrfd_weights_prepare.py','det_10g.onnx','face-detector.json'),
                                               ('latentsync_landmark_weights_prepare.py','2d106det.onnx','face-landmark.json')]:
                output = Path(temporary)/checkpoint
                subprocess.run([sys.executable,str(ROOT/'tools/gguf/latentsync'/script),'--checkpoint',str(aux/checkpoint),
                                '--output',str(output)],stdout=log,stderr=subprocess.STDOUT,check=True)
                banks['face'].update(load_file(output/'weights.safetensors'))
                shutil.copyfile(output/'config.json',args.staging/filename)
        (args.staging/'config.json').write_text(json.dumps(config,indent=2)+'\n')
        for name,bank in banks.items():
            if args.precision == 'f16':
                bank = {key: value.half() if value.ndim == 2 and
                        (key.endswith('.weight') or key.endswith('.in_proj_weight')) else value
                        for key, value in bank.items()}
            save_file(bank,args.staging/f'{name}.safetensors')
        command=[str(args.converter.resolve()),'--family','ditto','--root',str(args.staging.resolve()),
                 '--model-spec',str(ROOT/'model_specs/ditto.json'),'--type',
                 'q8_0' if args.precision == 'q8_0' else 'native','--output',str(args.output.resolve()),'--log']
        for name in banks:command+=['--input',f'{name}={args.staging.resolve()}/{name}.safetensors']
        if args.precision == 'q8_0':command+=['--keep-type','lmdm/null_cond*=f32']
        if args.overwrite:command+=['--overwrite']
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    print(args.output)

if __name__ == '__main__':
    main()
