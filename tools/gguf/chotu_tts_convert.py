#!/usr/bin/env python3
"""Extract the pinned Chotu FP32 ONNX tensors into an experimental GGUF archive.

Uses audio.cpp's native converter; this is not yet a loadable TTS package.
All initializers are retained losslessly. Predictor/vocoder matrix names/layouts
are normalized for native modules; the embedded manifest records every mapping.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnx
from onnx import numpy_helper
from safetensors.numpy import save_file

REVISION = "1af3810a58e16ab40b0585a3601f8b1fe97d27fd"
SHA256 = "6b58e02fed437fca06aa0d98881608af10d6367e9b412aac77c6e65ff6009f4f"
MATRICES = {
    "onnx::MatMul_3409": "pred.encoder.qkv.weight",
    "onnx::MatMul_3448": "pred.encoder.out_proj.weight",
    "onnx::MatMul_3449": "pred.encoder.ffn.w_gate_up.weight",
    "onnx::MatMul_3458": "pred.encoder.ffn.w_down.weight",
    "onnx::MatMul_3620": "pred.dur_head.0.weight",
    "onnx::MatMul_3621": "pred.dur_head.2.weight",
    "onnx::MatMul_3632": "pred.dec_in.weight",
    "onnx::MatMul_3635": "pred.decoder.qkv.weight",
    "onnx::MatMul_3674": "pred.decoder.out_proj.weight",
    "onnx::MatMul_3675": "pred.decoder.ffn.w_gate_up.weight",
    "onnx::MatMul_3684": "pred.decoder.ffn.w_down.weight",
    "onnx::MatMul_3846": "pred.out_head.weight",
    "onnx::MatMul_3916": "voc.stem.0.weight",
    "onnx::MatMul_3929": "voc.blocks.0.pw1.weight",
    "onnx::MatMul_3931": "voc.blocks.0.pw2.weight",
    "onnx::MatMul_3941": "voc.blocks.1.pw1.weight",
    "onnx::MatMul_3943": "voc.blocks.1.pw2.weight",
    "onnx::MatMul_3953": "voc.blocks.2.pw1.weight",
    "onnx::MatMul_3955": "voc.blocks.2.pw2.weight",
    "onnx::MatMul_3965": "voc.blocks.3.pw1.weight",
    "onnx::MatMul_3967": "voc.blocks.3.pw2.weight",
    "onnx::MatMul_3968": "voc.tilt_head.weight",
    "onnx::MatMul_3969": "voc.head0.weight",
    "onnx::MatMul_3995": "voc.creak_head.weight",
    "onnx::MatMul_3996": "voc.head2.weight",
}
RENAMES = {
    "onnx::Add_3408": "pred.encoder.loop0.embedding",
    "onnx::Expand_3434": "pred.encoder.loop0.sink_k",
    "onnx::Expand_3438": "pred.encoder.loop0.sink_v",
    "onnx::Add_3473": "pred.encoder.loop1.embedding",
    "onnx::Expand_3487": "pred.encoder.loop1.sink_k",
    "onnx::Expand_3491": "pred.encoder.loop1.sink_v",
    "onnx::Add_3522": "pred.encoder.loop2.embedding",
    "onnx::Expand_3536": "pred.encoder.loop2.sink_k",
    "onnx::Expand_3540": "pred.encoder.loop2.sink_v",
    "onnx::Add_3571": "pred.encoder.loop3.embedding",
    "onnx::Expand_3585": "pred.encoder.loop3.sink_k",
    "onnx::Expand_3589": "pred.encoder.loop3.sink_v",
    "/Constant_23_output_0": "pred.encoder.rope_frequencies",
    "onnx::Add_3634": "pred.decoder.loop0.embedding",
    "onnx::Expand_3660": "pred.decoder.loop0.sink_k",
    "onnx::Expand_3664": "pred.decoder.loop0.sink_v",
    "onnx::Add_3699": "pred.decoder.loop1.embedding",
    "onnx::Expand_3713": "pred.decoder.loop1.sink_k",
    "onnx::Expand_3717": "pred.decoder.loop1.sink_v",
    "onnx::Add_3748": "pred.decoder.loop2.embedding",
    "onnx::Expand_3762": "pred.decoder.loop2.sink_k",
    "onnx::Expand_3766": "pred.decoder.loop2.sink_v",
    "onnx::Add_3797": "pred.decoder.loop3.embedding",
    "onnx::Expand_3811": "pred.decoder.loop3.sink_k",
    "onnx::Expand_3815": "pred.decoder.loop3.sink_v",
    "/Constant_307_output_0": "pred.decoder.rope_frequencies",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--converter", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    source = args.onnx.read_bytes()
    if hashlib.sha256(source).hexdigest() != SHA256:
        raise ValueError("unsupported checkpoint: expected the pinned Chotu v0.3 FP32 ONNX SHA256")
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(args.output)
    model = onnx.load_model_from_string(source)
    onnx.checker.check_model(model)
    tensors, entries = {}, []
    for initializer in model.graph.initializer:
        original = np.asarray(numpy_helper.to_array(initializer))
        name = MATRICES.get(initializer.name, RENAMES.get(initializer.name, initializer.name))
        transform = "transpose" if initializer.name in MATRICES else "identity"
        value = original.T.copy() if transform == "transpose" else original.copy()
        if name in tensors or value.dtype not in (np.float32, np.int32, np.int64):
            raise ValueError(f"duplicate name or unsupported type: {name}")
        if not np.isfinite(value).all():
            raise ValueError(f"nonfinite initializer: {name}")
        tensors[name] = value
        entries.append({"source": initializer.name, "name": name, "transform": transform,
                        "source_shape": list(original.shape), "shape": list(value.shape),
                        "dtype": str(value.dtype), "sha256": hashlib.sha256(value.tobytes()).hexdigest()})
    manifest = {"format": "chotu-onnx-archive-v4", "runtime_package": False,
                "checkpoint_revision": REVISION, "checkpoint_sha256": SHA256,
                "tensors": entries}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Keep an existing output intact on extraction/conversion failure.
    with tempfile.TemporaryDirectory(prefix="chotu-", dir=args.output.parent) as temp:
        root = Path(temp)
        save_file(tensors, root / "model.safetensors")
        (root / "chotu_conversion.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        subprocess.run([str(args.converter.resolve()), "--input", str(root / "model.safetensors"),
                        "--root", str(root), "--family", "chotu_tts", "--allow-missing-model-spec",
                        "--sidecar", f"{root / 'chotu_conversion.json'}=chotu_conversion.json",
                        "--type", "orig", "--output", str(root / "chotu.gguf")], check=True)
        (root / "chotu.gguf").replace(args.output)
    print(f"Wrote {len(tensors)} lossless tensors to {args.output}")


if __name__ == "__main__":
    main()
