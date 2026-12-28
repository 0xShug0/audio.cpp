#!/usr/bin/env python3
"""Python reference for MusicGen Small greedy parity.

Runs the Hugging Face MusicgenForConditionalGeneration on CPU with greedy
decoding and dumps the first step's scores plus the decoded waveform. The C++
parity probe (tests/musicgen/parity_probe.cpp) must be run with the same prompt,
duration and guidance scale; compare with tests/musicgen/compare.py.

    python tests/musicgen/reference.py --source <snapshot dir> \
        --prompt "drum and bass" --duration-sec 2 --out-prefix ref
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoProcessor, MusicgenForConditionalGeneration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="local facebook/musicgen-small snapshot directory")
    parser.add_argument("--prompt", default="drum and bass")
    parser.add_argument("--duration-sec", type=float, default=2.0)
    parser.add_argument("--guidance-scale", type=float, default=3.0)
    parser.add_argument("--out-prefix", default="musicgen_ref")
    parser.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()

    frame_rate = 50  # EnCodec 32 kHz hop 640
    frames = max(1, round(args.duration_sec * frame_rate))

    processor = AutoProcessor.from_pretrained(str(args.source))
    model = MusicgenForConditionalGeneration.from_pretrained(str(args.source))
    model.eval().to(args.backend)

    inputs = processor(text=[args.prompt], padding=True, return_tensors="pt")
    inputs = {k: v.to(args.backend) for k, v in inputs.items()}
    with torch.no_grad():
        output = model.generate(
            **inputs,
            do_sample=False,
            # Sequence steps = frames + max_delay (the delay pattern tail).
            max_new_tokens=frames + 3,
            guidance_scale=args.guidance_scale,
            output_scores=True,
            return_dict_in_generate=True,
        )
    # First step scores: combined CFG logits [n_q, card] for the first generated codes.
    first = output.scores[0].float().cpu().numpy()
    np.asarray(first, dtype=np.float32).tofile(f"{args.out_prefix}_first_logits.f32")
    # transformers exposes the decoded waveform as `sequences` in current versions
    # and as `audio_values` in older ones.
    waveform = getattr(output, "audio_values", None)
    if waveform is None:
        waveform = output.sequences
    audio = waveform[0, 0].float().cpu().numpy()
    np.asarray(audio, dtype=np.float32).tofile(f"{args.out_prefix}_audio.f32")
    meta = {
        "prompt": args.prompt, "duration_sec": args.duration_sec,
        "guidance_scale": args.guidance_scale, "frames": frames,
        "first_logits_shape": list(first.shape), "audio_samples": int(audio.size),
        "sample_rate": 32000,
    }
    Path(f"{args.out_prefix}_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
