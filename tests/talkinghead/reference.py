#!/usr/bin/env python3
"""Run the unchanged upstream PyTorch video pipeline and dump component boundaries.

Run only in conda qwen3-tts. Dumps are float32 tensors in reference.safetensors
with logical NumPy/PyTorch shapes in index.json (no GGML axis reversal).
Selected renderer frames are first, middle and last. All motion windows are
recorded, including the actual NumPy noise consumed by the upstream model.
No models, fixtures or generated assets belong in git.
"""
import argparse
from contextlib import ExitStack, redirect_stdout, redirect_stderr
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import save_file

UPSTREAM_REVISION = "a61c5e346dc5ac40f1149bebaefcf87ac477e2b2"
CHECKPOINT_REVISION = "4b65dd2b5df7c69264302a086d09dd999f26a185"


def run(args):
    revision = subprocess.check_output(["git", "-C", str(args.upstream), "rev-parse", "HEAD"], text=True).strip()
    if revision != UPSTREAM_REVISION:
        raise ValueError(f"Expected upstream {UPSTREAM_REVISION}, got {revision}")
    sys.path.insert(0, str(args.upstream.resolve()))
    # The upstream compositor starts a Python child importing the public package.
    os.environ["PYTHONPATH"] = str(args.upstream.resolve()) + os.pathsep + os.environ.get("PYTHONPATH", "")
    os.environ["AMPIXA_TH_NETWORK_BACKEND"] = "torch"
    from ampixa_talkinghead import avatar, renderers, weights
    from ampixa_talkinghead._compositor import PutBack
    from ampixa_talkinghead.nets.appearance_feature_extractor import AppearanceFeatureExtractor
    from ampixa_talkinghead.nets.motion_extractor import MotionExtractor
    from ampixa_talkinghead.nets.lmdm.model import MotionDecoder
    from ampixa_talkinghead.nets.hubert_student import Student
    from ampixa_talkinghead.nets.stitching_network import StitchingNetwork

    entries, arrays = {}, {}
    metadata = dict(upstream_revision=revision, checkpoint_revision=CHECKPOINT_REVISION,
                    seed=args.seed, renderer=args.renderer, device=renderers.torch_device(),
                    torch_version=torch.__version__, numpy_version=np.__version__,
                    layout="C-order; logical upstream shapes; little-endian f32",
                    final_rgb="uint8 RGB values stored as f32 before video encoding; upstream fp16 compositor transport")

    def dump(name, value):
        if torch.is_tensor(value):
            value = value.detach().float().cpu().numpy()
        # Snapshot now: upstream fusion and smoothing mutate their inputs later.
        array = np.array(value, dtype="<f4", order="C", copy=True)
        if array.ndim == 5 and array.shape[0] == 1:
            array = array[0]
        arrays[name] = array
        entries[name] = dict(file="reference.safetensors", key=name,
                             shape=list(array.shape), dtype="float32", byte_order="little")

    state = dict(window=0, fusion=0, source_motion=0, source_appearance=0, motion_fp32_active=False,
                 render_first=0, composite=0, selected=set(), source_selected=set())
    motion_module_names = {}
    motion_dtype_records = []
    selected_motion_modules = {
        "detector.downsample_layers.0.0", "detector.downsample_layers.0.1",
        "detector.downsample_layers.1.0", "detector.downsample_layers.1.1",
        *{"detector.stages.0.0." + name
          for name in ("dwconv", "norm", "pwconv1", "act", "grn", "pwconv2")},
    }

    def motion_pre_hook(module, inputs):
        if isinstance(module, MotionExtractor):
            motion_module_names.update({child: name or "<root>" for name, child in module.named_modules()})

    def module_hook(module, inputs, output):
        if module in motion_module_names:
            mode = "fp32" if state["motion_fp32_active"] else "native"
            index = state["motion_fp32_index"] if state["motion_fp32_active"] else state["source_motion"]
            name = motion_module_names[module]
            # Inspect original tensors before dump() converts storage to F32.
            record = dict(source_index=index, mode=mode, module=name,
                          input=torch.utils._pytree.tree_map(
                              lambda value: str(value.dtype) if torch.is_tensor(value) else type(value).__name__, inputs),
                          output=torch.utils._pytree.tree_map(
                              lambda value: str(value.dtype) if torch.is_tensor(value) else type(value).__name__, output))
            motion_dtype_records.append(record)
            print("source.motion.module_dtypes=" + json.dumps(record), flush=True)
            if index in state["source_selected"] and name in selected_motion_modules:
                prefix = f"source/{index:04d}/motion_intermediates/{mode}/{name}"
                dump(prefix + "/input", inputs[0])
                dump(prefix + "/output", output)
        if state["motion_fp32_active"]:
            return
        if isinstance(module, StitchingNetwork) and "stitch/output" not in arrays:
            dump("stitch/source", inputs[0])
            dump("stitch/driving", inputs[1])
            dump("stitch/output", output)
        elif isinstance(module, MotionDecoder):
            prefix = f"window/{state['window']:04d}"
            for name, value in zip(("noise", "kp_cond", "aud_cond", "time"), inputs):
                dump(prefix + "/" + name, value)
            dump(prefix + "/prediction", output)
            state["window"] += 1
        elif isinstance(module, Student):
            dump("audio/padded_input", inputs[0])
            dump("audio/native_output", output)
        elif isinstance(module, (MotionExtractor, AppearanceFeatureExtractor)):
            kind = "source_motion" if isinstance(module, MotionExtractor) else "source_appearance"
            index = state[kind]
            state[kind] += 1
            if index not in state["source_selected"]:
                return
            prefix = f"source/{index:04d}"
            dump(prefix + "/prepared_rgb", inputs[0])
            if isinstance(module, MotionExtractor):
                for name, value in zip(("pitch", "yaw", "roll", "t", "exp", "scale", "kp"), output):
                    dump(prefix + "/motion_raw/" + name, value)
                # Keep the native CPU F16 result above, including historical LN
                # overflow, and record an independent controlled F32 boundary.
                state["motion_fp32_active"] = True
                state["motion_fp32_index"] = index
                try:
                    with torch.no_grad(), torch.autocast("cpu", enabled=False):
                        fp32_output = module(inputs[0].float())
                    for name, value in zip(("pitch", "yaw", "roll", "t", "exp", "scale", "kp"), fp32_output):
                        dump(prefix + "/motion_fp32/" + name, value)
                finally:
                    state["motion_fp32_active"] = False
            else:
                dump(prefix + "/appearance", output)

    original_format = avatar.Audio2Motion.cvt_fmt

    def format_hook(self, result):
        dump("motion/final_fused_smoothed", result)
        return original_format(self, result)

    original_fusion = avatar.Audio2Motion.__call__

    def fusion_hook(self, *inputs, **kwargs):
        result = original_fusion(self, *inputs, **kwargs)
        dump(f"window/{state['fusion']:04d}/fused_smoothed", result)
        dump(f"window/{state['fusion']:04d}/next_kp_cond", self.kp_cond)
        state["fusion"] += 1
        return result

    class ReferenceAvatar(avatar.Avatar):
        def _load_frames(self, source):
            frames, is_image = super()._load_frames(source)
            selected = {0, len(frames) // 2, len(frames) - 1}
            state["source_selected"] = selected
            for index in sorted(selected):
                dump(f"source/{index:04d}/original_rgb", frames[index])
            return frames, is_image

        def _audio_features(self, wav, n):
            state["selected"] = {0, n // 2, n - 1}
            metadata.update(frame_count=n, selected_frames=sorted(state["selected"]), sample_rate=16000)
            dump("audio/input", wav)
            result = super()._audio_features(wav, n)
            dump("audio/features", result)
            return result

        def _motion_seq(self, aud_feat, emo):
            result = super()._motion_seq(aud_feat, emo)
            for key in result[0]:
                dump("motion/final/" + key, np.stack([item[key] for item in result]))
            return result

    class ReferenceRenderer(renderers.TorchRenderer):
        def __init__(self, kind, device):
            super().__init__(kind, device)
            self.warp.register_forward_hook(self.warp_hook)
            self.dec.register_forward_hook(self.decoder_hook)

        def warp_hook(self, module, inputs, output):
            for offset in range(output.shape[0]):
                index = state["render_first"] + offset
                if index in state["selected"]:
                    prefix = f"frame/{index:04d}"
                    for name, value in zip(("appearance", "kp_source", "kp_driving"), inputs):
                        dump(prefix + "/" + name, value[offset:offset + 1])
                    dump(prefix + "/warped", output[offset:offset + 1])

        def decoder_hook(self, module, inputs, output):
            for offset in range(output.shape[0]):
                index = state["render_first"] + offset
                if index in state["selected"]:
                    dump(f"frame/{index:04d}/decoded", output[offset:offset + 1])

        def __call__(self, f_s, kp_s, kp_d):
            result = super().__call__(f_s, kp_s, kp_d)
            for offset, value in enumerate(result):
                index = state["render_first"] + offset
                if index in state["selected"]:
                    dump(f"frame/{index:04d}/rendered", value)
            state["render_first"] += len(result)
            return result

    original_compositor = avatar.Compositor
    putback = PutBack()

    class ReferenceCompositor(original_compositor):
        def __init__(self, path, sources, depth=4):
            self.reference_sources = sources
            super().__init__(path, sources, depth)

        def composite(self, source_index, chw, source=None):
            index = state["composite"]
            if index in state["selected"]:
                rgb, transform = source if source is not None else self.reference_sources[source_index]
                pixels = putback.to_hwc(chw.astype(np.float16))
                dump(f"frame/{index:04d}/final_rgb", putback(rgb, pixels, transform))
            state["composite"] += 1
            return super().composite(source_index, chw, source)

    def local_path(relative):
        path = args.source / relative
        if not path.exists():
            raise FileNotFoundError(path)
        return path.resolve()

    def create_renderer(kind):
        device = renderers.torch_device()
        return ReferenceRenderer(kind, device), f"torch-{device}"

    torch.manual_seed(args.seed)
    with ExitStack() as stack:
        stack.enter_context(patch.object(weights, "path", local_path))
        stack.enter_context(patch.object(renderers, "create", create_renderer))
        stack.enter_context(patch.object(avatar.Audio2Motion, "__call__", fusion_hook))
        stack.enter_context(patch.object(avatar, "Compositor", ReferenceCompositor))
        stack.enter_context(patch.object(avatar.Audio2Motion, "cvt_fmt", format_hook))
        handle = torch.nn.modules.module.register_module_forward_hook(module_hook)
        stack.callback(handle.remove)
        pre_handle = torch.nn.modules.module.register_module_forward_pre_hook(motion_pre_hook)
        stack.callback(pre_handle.remove)
        try:
            model = ReferenceAvatar(args.portrait, renderer=args.renderer, network_backend="torch")
            for index in sorted(state["source_selected"]):
                for key, value in model.info["x_s_info_lst"][index].items():
                    dump(f"source/{index:04d}/motion/" + key, value)
                for name, key in (("crop_to_original", "M_c2o_lst"), ("eye_open", "eye_open_lst"), ("eye_ball", "eye_ball_lst")):
                    dump(f"source/{index:04d}/" + name, model.info[key][index])
            # Keep the upstream reconstruction exactly: Avatar.load_defaults reads
            # defaults.json's flattened tree and defaults.npz; no local replica.
            model.speak(args.audio, args.output_dir / "reference.mp4", seed=args.seed)
            metadata["window_count"] = state["window"]
        finally:
            if putback.pool:
                putback.pool.shutdown()
            save_file({name: torch.from_numpy(array.copy()).contiguous()
                       for name, array in arrays.items()}, args.output_dir / "reference.safetensors")
            metadata["source_motion_module_dtypes"] = motion_dtype_records
            (args.output_dir / "index.json").write_text(json.dumps(dict(metadata=metadata, tensors=entries), indent=2) + "\n")
            print("reference.tensor_keys=" + json.dumps(sorted(entries)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Tensor keys (NNNN is a zero-padded window/source/frame index):
  audio/input, audio/padded_input, audio/native_output, audio/features
  stitch/source, stitch/driving, stitch/output (first actual stitching forward)
  window/NNNN/noise, kp_cond, aud_cond, time, prediction,
    fused_smoothed, next_kp_cond (each under window/NNNN/)
  motion/final_fused_smoothed
  motion/final/{pitch,yaw,roll,t,exp,scale}
  source/NNNN/{original_rgb,prepared_rgb,appearance,crop_to_original,eye_open,eye_ball}
  source/NNNN/{motion_raw,motion_fp32,motion}/{pitch,yaw,roll,t,exp,scale,kp}
  source/NNNN/motion_intermediates/{native,fp32}/MODULE/{input,output}
    MODULE: detector.downsample_layers.{0,1}.{0,1}, or
    detector.stages.0.0.{dwconv,norm,pwconv1,act,grn,pwconv2}
  frame/NNNN/{appearance,kp_source,kp_driving,warped,decoded,rendered,final_rgb}
Selected frame indices and exact tensor keys/shapes are saved in index.json.
The complete exact key list is printed to --log after saving reference.safetensors.
Every executed MotionExtractor named module logs native/fp32 input/output dtypes;
the same records are stored in index.json metadata.source_motion_module_dtypes.
""")
    for name in ("upstream", "source", "portrait", "audio", "output-dir", "log"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--renderer", choices=("realtime", "full"), default="realtime")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    with args.log.open("w") as log, redirect_stdout(log), redirect_stderr(log):
        logging.basicConfig(level=logging.INFO, stream=log, force=True)
        started = time.monotonic()
        # Include the upstream compositor child's stdout/stderr in the same log.
        stdout_fd, stderr_fd = os.dup(1), os.dup(2)
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        try:
            run(args)
        finally:
            print(f"session.wall_ms={(time.monotonic() - started) * 1000:.3f}", flush=True)
            os.dup2(stdout_fd, 1)
            os.dup2(stderr_fd, 2)
            os.close(stdout_fd)
            os.close(stderr_fd)


if __name__ == "__main__":
    main()
