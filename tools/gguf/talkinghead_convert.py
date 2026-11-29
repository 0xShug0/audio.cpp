#!/usr/bin/env python3
"""Normalize Ampixa/TalkingHead checkpoints for the spec-v1 native GGUF converter.

Run with conda qwen3-tts. No inference or downloads are performed. The upstream
source is used only for its unchanged renderer definitions and checkpoint loader.
F16 packages retain normalization, biases, positional buffers and conditioning in
F32; only convolution and linear weight matrices are reduced to F16.
"""
import argparse
from contextlib import redirect_stdout, redirect_stderr
import json
from pathlib import Path
import subprocess
import sys
import time
import types

import numpy as np
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_REVISION = "a61c5e346dc5ac40f1149bebaefcf87ac477e2b2"
CHECKPOINT_REVISION = "4b65dd2b5df7c69264302a086d09dd999f26a185"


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



def load_defaults(source):
    """Read the upstream flattened JSON tree and its numeric NPZ leaves."""
    meta = json.loads((source / "common/defaults.json").read_text())
    with np.load(source / "common/defaults.npz", allow_pickle=False) as arrays:
        def build(key):
            node = meta[key]
            kind = node["type"]
            if kind == "array":
                return arrays[key].copy()
            if kind == "value":
                return node["value"]
            if kind == "dict":
                return {name: build(f"{key}.{name}") for name in node["keys"]}
            if kind == "list":
                return [build(f"{key}.{index}") for index in range(node["len"])]
            raise ValueError(f"Unknown defaults node type: {kind}")
        return build("kw")


def renderer_weights(source, variant, precision):
    """Load upstream modules strictly, materialize spectralnorm and fold BN."""
    from talkinghead_reference.renderers import build_warp, build_decoder, load_state, load_state_into
    from talkinghead_reference.nets.appearance_feature_extractor import AppearanceFeatureExtractor
    from talkinghead_reference.nets.motion_extractor import MotionExtractor
    from talkinghead_reference.nets.stitching_network import StitchingNetwork
    from talkinghead_reference.nets.spade_generator import SPADEDecoder

    if variant == "realtime":
        checkpoint = torch.load(source / "realtime/renderer.pt", map_location="cpu", weights_only=True)
        warp_args, decoder_args = dict(checkpoint["warp_args"]), dict(checkpoint["dec_args"])
        warp, decoder = build_warp(warp_args), build_decoder(decoder_args)
        warp.load_state_dict(checkpoint["warp"], strict=True)
        decoder.load_state_dict(checkpoint["dec"], strict=True)
    else:
        checkpoint = torch.load(source / "full/warp_student.pt", map_location="cpu", weights_only=True)
        warp_args = dict(checkpoint["args"])
        warp, decoder = build_warp(warp_args), SPADEDecoder()
        warp.load_state_dict(checkpoint["model"], strict=True)
        decoder.load_state_dict(load_state(source / "full/decoder.pth"), strict=True)
    # These are upstream build_warp defaults, including motion_down=1 for full.
    warp_args = {"nb": 5, "mask_k": 7, "motion_down": 1} | warp_args
    modules = {"appearance": AppearanceFeatureExtractor(), "motion": MotionExtractor(),
               "stitch": StitchingNetwork(), "warp": warp, "decoder": decoder}
    for name, filename in (("appearance", "appearance_extractor.pth"), ("motion", "motion_extractor.pth")):
        load_state_into(modules[name], source / "common" / filename)
    stitch = torch.load(source / "common/stitch_network.pth", map_location="cpu", weights_only=True)["retarget_shoulder"]
    modules["stitch"].load_state_dict({key.removeprefix("module."): value.float() for key, value in stitch.items()}, strict=True)
    # Infer decoder channel configuration from actual loaded weights for both variants.
    decoder_config = dict(n_middle=decoder.n_middle, mid_ch=decoder.fc.out_channels,
                          up0_ch=decoder.up_0.conv_0.out_channels,
                          out_channels=decoder.up_1.conv_0.out_channels,
                          spade_hidden=decoder.up_0.norm_0.mlp_shared[0].out_channels,
                          spectral=hasattr(decoder.up_0.conv_0, "weight_orig"),
                          spade_low_res=decoder.up_0.norm_0.low_res)
    weights = {}
    for prefix, model in modules.items():
        model.float().eval()
        for layer in model.modules():
            if hasattr(layer, "weight_orig"):
                torch.nn.utils.remove_spectral_norm(layer)
        batchnorm = {name: layer for name, layer in model.named_modules()
                     if isinstance(layer, (torch.nn.BatchNorm2d, torch.nn.BatchNorm3d))}
        reduced = {name + ".weight" for name, layer in model.named_modules()
                   if isinstance(layer, (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d, torch.nn.Linear))}
        for name, tensor in model.state_dict().items():
            if any(name.startswith(bn + ".") for bn in batchnorm):
                continue
            tensor = tensor.detach().cpu()
            if precision == "f16" and name in reduced:
                tensor = tensor.half()
            if tensor.ndim == 5:
                tensor = tensor.reshape(tensor.shape[0] * tensor.shape[1], *tensor.shape[2:])
            weights[prefix + "." + name] = tensor.contiguous().clone()
        for name, layer in batchnorm.items():
            scale = layer.weight.detach() / torch.sqrt(layer.running_var + layer.eps)
            weights[f"{prefix}.{name}.scale"] = scale.contiguous().clone()
            weights[f"{prefix}.{name}.shift"] = (layer.bias.detach() - layer.running_mean * scale).contiguous()
    return weights, warp_args, decoder_config


def student_weights(source, precision):
    """Keep native audio names and normalize the motion decoder stack names."""
    audio = torch.load(source / "common/hubert_student.pt", map_location="cpu", weights_only=True)
    motion = torch.load(source / "common/lmdm_student.pt", map_location="cpu", weights_only=True)
    banks = {}
    for bank, checkpoint in (("audio", audio), ("lmdm", motion)):
        weights = {}
        for name, tensor in checkpoint["model"].items():
            name = name.replace("seqTransDecoder.stack.", "seq_decoder.layers.")
            tensor = tensor.detach().cpu().float()
            # Native MHA packed projections end in in_proj_weight, rather than .weight.
            if precision == "f16" and tensor.ndim >= 2 and (name.endswith(".weight") or name.endswith(".in_proj_weight")):
                tensor = tensor.half()
            weights[name] = tensor.contiguous().clone()
        banks[bank] = weights
    a, m = audio["args"], motion["args"]
    config = dict(sequence_length=80, motion_feat_dim=265, latent_dim=m["d"],
                  feedforward_dim=m["ff"], head_count=8, layer_count=m["layers"],
                  audio_feat_dim=1103,
                  audio_hidden_size=a["d"], audio_layers=a["layers"],
                  audio_heads=8, audio_feedforward_dim=a["ff"], audio_past=20, audio_future=4)
    return banks, config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=ROOT / "reference/TalkingHead")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--variant", choices=("realtime", "full"), default="realtime")
    parser.add_argument("--staging", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--precision", choices=("f32", "f16"), default="f32")
    parser.add_argument("--converter", type=Path, default=ROOT / "build/debug/bin/audiocpp_gguf")
    parser.add_argument("--model-spec", type=Path, default=ROOT / "model_specs/talkinghead.json")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(args.output)
    args.staging.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    # Use unchanged upstream modules without importing the public package initializer.
    package = types.ModuleType("talkinghead_reference")
    package.__path__ = [str(args.upstream.resolve() / "ampixa_talkinghead")]
    sys.modules["talkinghead_reference"] = package
    with args.log.open("w") as log, redirect_stdout(log), redirect_stderr(log):
        started = time.monotonic()
        try:
            revision = subprocess.check_output(["git", "-C", str(args.upstream), "rev-parse", "HEAD"], text=True).strip()
            if revision != UPSTREAM_REVISION:
                raise ValueError(f"Expected TalkingHead source {UPSTREAM_REVISION}, got {revision}")
            print(f"source.revision={revision} checkpoint.reference_revision={CHECKPOINT_REVISION}", flush=True)
            banks, config = student_weights(args.source, args.precision)
            banks["renderer"], config["warp"], config["decoder"] = renderer_weights(args.source, args.variant, args.precision)
            # The source extractor follows upstream's CPU F16 autocast math,
            # independently of the renderer's chosen weight precision.
            banks["portrait_motion"] = {name: banks["renderer"].pop(name)
                                         for name in list(banks["renderer"])
                                         if name.startswith("motion.")}
            banks["eye"], eye_config = eye_weights(args.source / "common/face_landmarker.task")
            defaults = load_defaults(args.source)
            reference = defaults["ch_info"]
            initial = reference["x_s_info_lst"][0]
            banks["lmdm"]["conditioning.initial"] = torch.from_numpy(np.concatenate([
                np.asarray(initial["scale"], dtype=np.float32).reshape(-1) - 1,
                *[np.asarray(initial[key], dtype=np.float32).reshape(-1) for key in ("pitch", "yaw", "roll", "t", "exp")]]).copy())
            for name, value in (("emotion", defaults["emo"]), ("shape", reference["sc"]),
                                ("eye_open", np.concatenate(reference["eye_open_lst"], axis=0)),
                                ("eye_ball", np.concatenate(reference["eye_ball_lst"], axis=0)),
                                ("clip_bounds", defaults["v_min_max_for_clip"]), ("eye_delta", defaults["delta_eye_arr"])):
                banks["lmdm"]["conditioning." + name] = torch.from_numpy(np.array(value, dtype=np.float32, copy=True, order="C"))
            config.update(hourglass_blocks=config["warp"]["nb"],
                          motion_down=config["warp"]["motion_down"],
                          spade_low_res=config["decoder"]["spade_low_res"],
                          max_size=int(defaults["max_size"]), crop_flag_do_rot=bool(defaults["crop_flag_do_rot"]),
                          renderer_variant=args.variant, eye_first_frame=bool(defaults["eye_f0_mode"]),
                          fix_condition_interval=int(defaults["fix_kp_cond"]), fix_condition_range=list(defaults["fix_kp_cond_dim"]),
                          overlap=int(defaults["overlap_v2"]), smoothing_window=int(defaults["smo_k_d"]),
                          source_smoothing_window=int(defaults["smo_k_s"]), crop_scale=float(defaults["crop_scale"]),
                          crop_vx_ratio=float(defaults["crop_vx_ratio"]), crop_vy_ratio=float(defaults["crop_vy_ratio"]),
                          blink_frames=len(defaults["delta_eye_arr"]), delta_pitch=float(defaults["overall_ctrl_info"]["delta_pitch"]),
                          landmark_indices=json.loads((args.upstream / "ampixa_talkinghead/mp203_index.json").read_text())["idx"])
            for filename, value in (("config.json", config), ("eye-config.json", eye_config)):
                (args.staging / filename).write_text(json.dumps(value, indent=2) + "\n")
            for name, bank in banks.items():
                save_file(bank, args.staging / f"{name}.safetensors")
                print(f"bank.name={name} bank.tensor_count={len(bank)}", flush=True)
            command = [str(args.converter.resolve()), "--family", "talkinghead", "--root", str(args.staging.resolve()),
                       "--model-spec", str(args.model_spec.resolve()), "--type", "native", "--output", str(args.output.resolve()), "--log"]
            for name in banks:
                command += ["--input", f"{name}={args.staging.resolve()}/{name}.safetensors"]
            if args.overwrite:
                command.append("--overwrite")
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        finally:
            print(f"session.wall_ms={(time.monotonic() - started) * 1000:.3f}", flush=True)
    print(args.output)


if __name__ == "__main__":
    main()
