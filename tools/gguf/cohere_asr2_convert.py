#!/usr/bin/env python3
"""Package Cohere Transcribe 2.0 or Nano as a self-contained BF16 or Q8 GGUF.

Normalize published NeMo tensor names to the Transformers architecture names
and remove singleton pointwise-convolution axes before packaging. Tensor values
and checkpoint precision are preserved until the requested GGUF conversion.
"""
import argparse
import base64
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from safetensors import safe_open
from safetensors.torch import save_file


RENAMES = (
    (r"^aux_ctc\.heads\.\d+\.net\.1\.", "alignment_head.ctc."),
    (r"^aux_ctc\.boundary_head\.enc_proj\.", "alignment_head.encoder_projection."),
    (r"^aux_ctc\.boundary_head\.mel_proj\.", "alignment_head.mel_projection."),
    (r"^aux_ctc\.boundary_head\.out\.", "alignment_head.classifier."),
    (r"^aux_ctc\.boundary_head\.sub$", "alignment_head.subframes"),
    (r"^aux_ctc\.boundary_head\.blocks\.(\d+)\.pw\.", r"alignment_head.blocks.\1.pointwise."),
    (r"^aux_ctc\.boundary_head\.blocks\.", "alignment_head.blocks."),
    (r"^encoder\.pre_encode\.conv\.", "encoder.subsampler.layers."),
    (r"^encoder\.pre_encode\.out\.", "encoder.subsampler.linear."),
    (r"^encoder\.final_norm\.", "encoder.out_norm."),
    (r"\.self_attn\.linear_q\.", ".self_attn.q_proj."),
    (r"\.self_attn\.linear_k\.", ".self_attn.k_proj."),
    (r"\.self_attn\.linear_v\.", ".self_attn.v_proj."),
    (r"\.self_attn\.linear_out\.", ".self_attn.o_proj."),
    (r"\.conv\.batch_norm\.", ".conv.norm."),
    (r"^transf_decoder\._decoder\.embedding\.token_embedding\.", "decoder.embed_tokens."),
    (r"^transf_decoder\._decoder\.encoder_bridge\.", "multi_modal_projector.linear."),
    (r"^transf_decoder\._decoder\.final_norm\.", "decoder.norm."),
    (r"^transf_decoder\._decoder\.layers\.", "decoder.layers."),
    (r"^(decoder\.layers\.\d+)\.self_norm\.", r"\1.input_layernorm."),
    (r"^(decoder\.layers\.\d+)\.self_attention\.", r"\1.self_attn."),
    (r"^(decoder\.layers\.\d+)\.cross_norm\.", r"\1.post_attention_layernorm."),
    (r"^(decoder\.layers\.\d+)\.cross_attention\.", r"\1.encoder_attn."),
    (r"^(decoder\.layers\.\d+)\.ffn_norm\.", r"\1.final_layernorm."),
    (r"^(decoder\.layers\.\d+)\.ffn\.", r"\1.mlp."),
)


def main():
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--type", choices=("bf16", "q8_0"), default="q8_0")
    parser.add_argument("--converter", type=Path, default=repo / "build/debug/bin/audiocpp_gguf")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    source = args.source.resolve()
    config = json.loads((source / "config.json").read_text())
    if config.get("model_type") != "cohere_asr_v2":
        parser.error("source must be an official Cohere Transcribe 2.0 or Nano checkpoint")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".cohere-asr2-", dir=source.parent) as temp:
        staging = Path(temp)
        tensors = {}
        with safe_open(source / "model.safetensors", framework="pt", device="cpu") as checkpoint:
            for original in checkpoint.keys():
                name = original
                for pattern, replacement in RENAMES:
                    name = re.sub(pattern, replacement, name)
                if name in tensors:
                    raise ValueError(f"duplicate normalized tensor name: {name}")
                tensor = checkpoint.get_tensor(original)
                if re.fullmatch(r"encoder\.layers\.\d+\.conv\.pointwise_conv[12]\.weight", name):
                    if tensor.ndim != 3 or tensor.shape[-1] != 1:
                        raise ValueError(f"invalid pointwise convolution shape: {original} {tensor.shape}")
                    tensor = tensor.squeeze(-1)
                if name == "alignment_head.ctc.weight":
                    tensor = tensor.squeeze(-1)
                if name.startswith("alignment_head."):
                    tensor = tensor.float()
                tensors[name] = tensor
        save_file(tensors, staging / "model.safetensors")
        del tensors
        for filename in ("config.json", "tokenizer.json", "processor_config.json"):
            shutil.copyfile(source / filename, staging / filename)
        shutil.copyfile(source / "alignment_tokenizer/tokenizer.json", staging / "alignment_tokenizer.json")
        normalizer = json.loads((source / "tokenizer.json").read_text())["normalizer"]["normalizers"][0]
        (staging / "normalizer.bin").write_bytes(base64.b64decode(normalizer["precompiled_charsmap"]))
        cmd = [str(args.converter.resolve()), "--input", str(staging / "model.safetensors"), "--root", str(staging),
               "--family", "cohere_asr2", "--model-spec", str(repo / "model_specs/cohere_asr2.json"),
               "--sidecar", f"{staging / 'normalizer.bin'}=normalizer.bin",
               "--type", args.type, "--keep-type", "alignment_head.*=f32", "--output", str(args.output.resolve()), "--log"]
        if args.overwrite:
            cmd.append("--overwrite")
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
