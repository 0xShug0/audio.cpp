#!/usr/bin/env python3
"""Golden files for the ZONOS3-Small parity tests (tests/zonos3_small/parity.cpp).

Runs the stateless torch reference of the ZONOS3-Small runtime (``zonos3.wave_encoder``, ``zonos3.refcomp.refcomp_rows``
and ``zonos3.reference.forward``, a transcription of the training forward) in float32 on the CPU over a converted
artifact directory, and writes:

  wave_tts.npy, wave_asr.npy        f32 [samples]       the two clips, mono at 44.1 kHz (wave-encoder input)
  latents_tts.npy, latents_asr.npy  f32 [F, 1024]       their wave-encoder latents
  refcomp_latents_x<x>.npy          f32 [ceil(F/x), D]  refcomp rows of latents_tts.npy, for x = x_tts and x_user
  tts_tokens.npy                    int32 [N, 11]       a cloning prompt (latents_tts at x_tts) plus teacher-forced
                                                        audio rows (the open shear of the codes)
  tts_override_rows.npy             int32 [G]           rows of tts_tokens replaced by reference rows
  tts_override.npy                  f32 [G, D]          those reference rows
  tts_audio_logits.npy              f32 [S, 10, 4098]   soft-capped audio logits of rows prompt_len-1 .. N-1
  asr_tokens.npy, asr_override_rows.npy, asr_override.npy  a transcription prompt (latents_asr at x_user)
  asr_text_logits.npy               f32 [S, 41088]      soft-capped text logits of rows prompt_len-1 .. N-1
  meta.json                         prompt lengths, texts, frames per row, artifact and checkpoint step

Requirements: Python 3.10+, torch, numpy, safetensors, soundfile, and a checkout of the ZONOS3-Small runtime
(https://github.com/Zyphra/ZONOS3-Small, validated at commit 99ff37c7be173d4f408ccf70aa843b8043643475) on PYTHONPATH
(only its pure-torch modules are imported). The artifact is a directory converted by ``python -m zonos3.convert``
(lm_dense, lm_experts_bf16 or lm_experts_q8, refcomp, wave_encoder, tokenizer.json, config.json; validated with step
307900), such as the ``zonos3/`` folder of the Hugging Face repository. The codes are an int [F, 10] .npy file written
by the ZONOS3-Mini CLI.

Example (the parity tests' inputs: the 14 s sample voice and a 14 s LibriSpeech clip):
  M=models/ZONOS3-Mini-GGUF/backbone-ptq.gguf
  build/zonos3/bin/audiocpp_cli --task clon --family zonos3 --model $M --request-option speaker_mode=reference \\
      --request-option encode_reference_only=true --voice-ref assets/resources/sample.wav --out-dir /tmp/zonos3-small-codes
  PYTHONPATH=../ZONOS3-Small python tests/zonos3_small/make_goldens.py --artifact ZONOS3-Small/zonos3 \\
      --tts-audio assets/resources/sample.wav \\
      --asr-audio assets/asr_validation/librispeech/librispeech_test_clean_6930-75918-0001.wav \\
      --codes /tmp/zonos3-small-codes/zonos3_reference_codes.npy --out /tmp/zonos3-small-goldens
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
import soundfile
import torch
from safetensors import safe_open


def open_weights(artifact: Path):
    files = [artifact / "lm_dense.safetensors", artifact / "refcomp.safetensors"]
    experts = artifact / "lm_experts_bf16.safetensors"
    files.append(experts if experts.is_file() else artifact / "lm_experts_q8.safetensors")
    handles = [safe_open(str(f), "pt") for f in files]
    index = {name: h for h in handles for name in h.keys()}

    def get(name: str) -> torch.Tensor:
        if name not in index:
            raise KeyError(name)
        return index[name].get_tensor(name)

    return get, files[-1].name


def dense_varlen_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu_frames: torch.Tensor) -> torch.Tensor:
    """``zonos3.refcomp.dense_varlen_attention`` without its CUDA attention-backend selection (whose module imports the
    CuTe kernels): bidirectional SDPA inside every segment."""
    out = torch.empty_like(q)
    cu = cu_frames.tolist()
    for lo, hi in zip(cu[:-1], cu[1:]):
        if hi > lo:
            qs, ks, vs = (t[lo:hi].transpose(0, 1).unsqueeze(0) for t in (q, k, v))
            out[lo:hi] = torch.nn.functional.scaled_dot_product_attention(qs, ks, vs)[0].transpose(0, 1)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--tts-audio", type=Path, required=True, help="voice reference clip (TTS prompt)")
    parser.add_argument("--asr-audio", type=Path, required=True, help="speech clip (transcription prompt)")
    parser.add_argument("--codes", type=Path, required=True,
                        help="codec codes .npy [F, 10] (teacher-forced audio rows)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--text", default="The quick brown fox jumps over the lazy dog, then naps in the sun.")
    parser.add_argument("--reference-text", default=None, help="transcript of the TTS reference clip (optional)")
    parser.add_argument("--transcript", default="The English forwarded to the French baskets of flowers.",
                        help="teacher-forced ASR transcript")
    parser.add_argument("--forced-frames", type=int, default=48, help="teacher-forced audio frames after the prompt")
    parser.add_argument("--threads", type=int, default=64)
    parser.add_argument("--layers", type=int, default=None,
                        help="run only the first N layers (for a GGUF converted with --max-layers N)")
    args = parser.parse_args()

    from zonos3 import prompt
    from zonos3 import refcomp as refcomp_module
    from zonos3.audio import resample
    from zonos3.config import SAMPLE_RATE, ModelConfig
    from zonos3.reference import forward
    from zonos3.refcomp import refcomp_rows
    from zonos3.tokenizer import SuperBPE
    from zonos3.wave_encoder import load_wave_encoder

    refcomp_module.dense_varlen_attention = dense_varlen_attention
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    meta = json.loads((args.artifact / "config.json").read_text())
    cfg = ModelConfig.from_params(meta["model"])
    if not cfg.wave_encoder:
        raise SystemExit(f"{args.artifact}: the checkpoint has no wave encoder")
    if args.layers is not None:
        cfg = dataclasses.replace(cfg, n_layers=args.layers)
    tok = SuperBPE.load(args.artifact / "tokenizer.json")
    get, experts_file = open_weights(args.artifact)
    args.out.mkdir(parents=True, exist_ok=True)
    x_tts, x_user = cfg.refcomp_x_tts, cfg.x_user

    # Engine.encode_context: mono, resampled to 44.1 kHz, then the wave encoder (float32 on the CPU).
    encoder = load_wave_encoder(args.artifact / cfg.wave_encoder, "cpu")
    latents = {}
    for case, path in (("tts", args.tts_audio), ("asr", args.asr_audio)):
        data, rate = soundfile.read(str(path), dtype="float32", always_2d=True)
        wave = resample(torch.from_numpy(data.mean(1)), rate, SAMPLE_RATE).float()
        latents[case] = encoder.encode(wave)
        np.save(args.out / f"wave_{case}.npy", wave.numpy())
        np.save(args.out / f"latents_{case}.npy", latents[case].numpy())
        print(f"wave encoder {case}: {wave.shape[0]} samples -> {tuple(latents[case].shape)}", flush=True)

    codes = torch.from_numpy(np.load(args.codes).astype(np.int64))
    if codes.ndim != 2 or codes.shape[1] != 10:
        raise SystemExit("codes must be [F, 10]")
    for x in sorted({x_tts, x_user}):
        rows = refcomp_rows(get, [(latents["tts"], x)], cfg, "cpu", dtype=torch.float32)
        np.save(args.out / f"refcomp_latents_x{x}.npy", rows.numpy().astype(np.float32))
        print(f"refcomp latents x{x}: {tuple(rows.shape)}", flush=True)

    def run(case: str, ops, forced_rows: torch.Tensor, head: str) -> int:
        built = prompt.build_rows(ops)
        prompt_len = int(built.tokens.shape[0])
        tokens = torch.cat([built.tokens, forced_rows.to(torch.long)]) if len(forced_rows) else built.tokens
        rows = prompt.Rows(tokens, built.ctx)
        ref = refcomp_rows(get, [(s.codes, s.x) for s in built.ctx], cfg, "cpu", dtype=torch.float32)
        override_rows = torch.cat([torch.arange(s.row, s.row + s.rows) for s in built.ctx])
        audio, text = forward(get, cfg, rows, "cpu", dtype=torch.float32, ref_rows=ref)
        np.save(args.out / f"{case}_tokens.npy", tokens.numpy().astype(np.int32))
        np.save(args.out / f"{case}_override_rows.npy", override_rows.numpy().astype(np.int32))
        np.save(args.out / f"{case}_override.npy", ref.numpy().astype(np.float32))
        logits = audio if head == "audio" else text
        np.save(args.out / f"{case}_{head}_logits.npy", logits[prompt_len - 1:].numpy().astype(np.float32))
        print(f"{case}: prompt {prompt_len} rows, {len(forced_rows)} forced rows", flush=True)
        return prompt_len

    # Cloning prompt (wave-encoder reference rows at x_tts), then the open shear of real codes as teacher-forced
    # "generated" rows.
    voice = prompt.Reference(latents["tts"], args.reference_text)
    tts_ops = prompt.tts(tok, args.text, voices=[voice], x_tts=x_tts).ops
    forced = prompt.shear(codes[: args.forced_frames], closed=False)
    forced = torch.cat([forced, torch.full((len(forced), 1), cfg.text_pad, dtype=torch.long)], dim=1)
    tts_len = run("tts", tts_ops, forced, "audio")

    # Transcription prompt (user audio at x_user), then the transcript ids and END as teacher-forced text rows.
    asr_ops = prompt.asr(tok, latents["asr"], x_user=x_user).ops
    ids = tok.chat_text_ids(args.transcript) + [prompt.END]
    text_rows = torch.full((len(ids), 11), cfg.audio_pad_id, dtype=torch.long)
    text_rows[:, 10] = torch.tensor(ids)
    asr_len = run("asr", asr_ops, text_rows, "text")

    (args.out / "meta.json").write_text(json.dumps({
        "artifact": str(args.artifact.resolve()), "step": meta.get("step"), "name": meta.get("name"),
        "experts": experts_file, "text": args.text, "reference_text": args.reference_text,
        "transcript": args.transcript, "tts_prompt_len": tts_len, "asr_prompt_len": asr_len,
        "forced_frames": args.forced_frames, "layers": cfg.n_layers, "x_tts": x_tts, "x_user": x_user,
        "tts_audio": args.tts_audio.name, "asr_audio": args.asr_audio.name,
    }, indent=1))


if __name__ == "__main__":
    main()
