#!/usr/bin/env python3
"""Extract the pinned Chotu FP32 ONNX tensors into an experimental GGUF archive.

Uses audio.cpp's native converter. Pass --assets to embed runtime resources/spec.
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
ASSET_SHA256 = {
    "config.json": "65fc3a3e709f001ba06ee060f9511b924b7d94447f25ed726683cb654fb78093",
    "vocab.json": "5a648d3e7d4e2a961671c5e01b1a183341fd73859d160ad5b4d6efb9e4624835",
    "voices/af_bella.bin": "d9345e7ccf291d86bfcebed7d1dd451123e6acb72c7a6129fe6462517624009a",
    "voices/af_heart.bin": "6452ae6529f835d0331f427150f55c84f8e3f643959ae864bafb1134aeac33fb",
    "voices/af_nicole.bin": "f9ffe877a441a8d59dc2f4064085c426384f659281c2a2db7bfc6d9170b8e4f9",
    "voices/am_adam.bin": "f0c61ed8b50da5e1c90000ddf8b7919c3beca3c572cdfa0245617a7fa28d4183",
    "voices/am_fenrir.bin": "f6716398b1b00b1e66c16b42eee0f04ba1eb721db8cd8c4f8e338266b654708d",
    "voices/am_michael.bin": "c1a4ede452168785d34c320407cdc4ab71b7f958b8626a01e094dc90b07965b6",
    "voices/bf_emma.bin": "c3b192c8b6682f9e0919d0f239f2d56e35eb3f5ad9070df96dd3e5e7da5b7780",
    "voices/bm_lewis.bin": "4c0286be891b2c6841965e2fe2911f2d66820ae391225236085147cab1e4ea14",
}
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
    parser.add_argument("--assets", type=Path, help="pinned upstream directory containing config, vocab and voices; creates a runnable GGUF")
    args = parser.parse_args()
    source = args.onnx.read_bytes()
    if hashlib.sha256(source).hexdigest() != SHA256:
        raise ValueError("unsupported checkpoint: expected the pinned Chotu v0.3 FP32 ONNX SHA256")
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(args.output)
    runtime = None
    if args.assets is not None:
        blobs = {name:(args.assets / name).read_bytes() for name in ASSET_SHA256}
        for name,value in blobs.items():
            if hashlib.sha256(value).hexdigest() != ASSET_SHA256[name]:
                raise ValueError(f"unsupported or corrupt pinned asset: {name}")
        runtime = {"config":json.loads(blobs["config.json"]), "vocab":json.loads(blobs["vocab.json"]),
            "voices":{Path(name).stem:np.frombuffer(value,dtype="<f4").tolist() for name,value in blobs.items() if name.endswith(".bin")}}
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
    manifest = {"format": "chotu-onnx-archive-v4", "runtime_package": runtime is not None,
                "checkpoint_revision": REVISION, "checkpoint_sha256": SHA256,
                "tensors": entries}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Keep an existing output intact on extraction/conversion failure.
    with tempfile.TemporaryDirectory(prefix="chotu-", dir=args.output.parent) as temp:
        root = Path(temp)
        save_file(tensors, root / "model.safetensors")
        (root / "chotu_conversion.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        extra = ["--allow-missing-model-spec"]
        if runtime is not None:
            (root / "chotu_runtime.json").write_text(json.dumps(runtime,ensure_ascii=False) + "\n",encoding="utf-8")
            extra = ["--model-spec",str(Path(__file__).resolve().parents[2] / "model_specs/chotu_tts.json"),
                "--sidecar",f"{root / 'chotu_runtime.json'}=chotu_runtime.json"]
            manifest["asset_sha256"] = ASSET_SHA256
            (root / "chotu_conversion.json").write_text(json.dumps(manifest,indent=2) + "\n",encoding="utf-8")
        subprocess.run([str(args.converter.resolve()), "--input", str(root / "model.safetensors"),
                        "--root", str(root), "--family", "chotu_tts", *extra,
                        "--sidecar", f"{root / 'chotu_conversion.json'}=chotu_conversion.json",
                        "--type", "orig", "--output", str(root / "chotu.gguf")], check=True)
        (root / "chotu.gguf").replace(args.output)
    print(f"Wrote {len(tensors)} lossless tensors to {args.output}")


if __name__ == "__main__":
    main()
