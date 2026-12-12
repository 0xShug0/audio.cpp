#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


def import_yue(reference_root: Path) -> None:
    sys.path.insert(0, str(reference_root / "src"))


def write_f32(path: Path, tensor: torch.Tensor) -> None:
    array = tensor.detach().cpu().contiguous().float().numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    array.tofile(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Dump realistic YuE2 VAE Python reference tensors.")
    parser.add_argument("--reference-root", type=Path, default=Path("reference/YuE"))
    parser.add_argument("--model", type=Path, default=Path("/home/leo/Desktop/YuE2/YuE2-Vae"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--latent-frames", type=int, default=32)
    parser.add_argument("--audio-frames", type=int, default=61440)
    parser.add_argument("--seed", type=int, default=20260909)
    parser.add_argument("--vae-rs-kit", type=Path, help="Upstream VAE-RS/kit directory for x3 decoder references.")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    if args.vae_rs_kit:
        import numpy as np
        sys.path.insert(0, str(args.vae_rs_kit.resolve()))
        import yue2_vae_rs

        torch.set_num_threads(8)
        torch.set_grad_enabled(False)
        model = yue2_vae_rs.load_decoder(args.model, args.device)
        fixture = np.load(args.vae_rs_kit / "reference/yue2_vae_rs_reference.npz")
        latents = torch.from_numpy(fixture["latents"])
        output = args.out_dir.resolve()
        output.mkdir(parents=True, exist_ok=True)
        cases = []
        for name, value in [("a", latents[:, :, :64]),
                            ("b", latents[:, :, :64].roll(1, 1)),
                            ("grow", latents[:, :, :96]),
                            ("batch", latents[:, :, :64].reshape(1, 64, 2, 32).permute(2, 1, 0, 3).reshape(2, 64, 32))]:
            actual = model.decode(value.to(args.device))
            write_f32(output / f"{name}-input.f32", value)
            write_f32(output / f"{name}-reference.f32", actual)
            cases.append({"name": name, "frames": value.shape[-1], "batch": value.shape[0],
                          "input": str(output / f"{name}-input.f32"),
                          "reference": str(output / f"{name}-reference.f32")})
            print(name, list(actual.shape), flush=True)
        sequence = [cases[i].copy() for i in [0, 0, 1, 0, 2, 3, 0]]
        sequence.append(dict(cases[0], name="after-release", release=True))
        (output / "lifecycle.json").write_text(json.dumps(sequence, indent=2))
        long_audio = model.decode_tiled(latents.to(args.device), core_frames=750, halo_frames=60)
        write_f32(output / "long-input.f32", latents.permute(0, 2, 1))
        write_f32(output / "long-reference.f32", long_audio)
        excerpts = np.stack([long_audio[0, :, int(o):int(o) + 4096].numpy() for o in fixture["offsets"]])
        error = float(np.max(np.abs(excerpts - fixture["v1_excerpts"])))
        print("stored_v1_excerpts_max_abs", error, flush=True)
        if error > 1.0e-4:
            raise RuntimeError("Upstream x3 v1 reference mismatch")
        (output / "pipeline.json").write_text(json.dumps([{
            "name": "three-tile-pipeline", "mode": "pipeline", "frames": latents.shape[-1],
            "input": str(output / "long-input.f32"), "reference": str(output / "long-reference.f32"),
            "output": str(output / "long-cpp.f32")}], indent=2))
        return

    import_yue(args.reference_root.resolve())
    from yue2.modeling_vae import YuE2VAE

    torch.manual_seed(args.seed)
    torch.set_grad_enabled(False)
    model = YuE2VAE.from_pretrained(args.model, device="cpu", decoder_only=False).eval()

    latents = torch.randn(1, model.config.latent_dim, args.latent_frames, dtype=torch.float32) * 0.35
    decoded = model.decoder(latents)
    audio = torch.randn(1, model.config.audio_channels, args.audio_frames, dtype=torch.float32) * 0.08
    encoded = model.encoder(audio)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_f32(args.out_dir / "decode_input.f32", latents)
    write_f32(args.out_dir / "decode_ref.f32", decoded)
    write_f32(args.out_dir / "encode_input.f32", audio)
    write_f32(args.out_dir / "encode_ref.f32", encoded)
    metadata = {
        "seed": args.seed,
        "latent_frames": args.latent_frames,
        "audio_frames": args.audio_frames,
        "decode_shape": list(decoded.shape),
        "encode_shape": list(encoded.shape),
        "sample_rate": model.config.sample_rate,
        "downsampling_ratio": model.config.downsampling_ratio,
    }
    (args.out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
