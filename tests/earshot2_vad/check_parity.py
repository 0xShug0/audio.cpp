#!/usr/bin/env python3
"""Compare the audio.cpp Earshot VAD port against upstream earshot 2.

Builds nothing; pass the binaries:

    cargo build --release --manifest-path tests/earshot2_vad/reference_rs/Cargo.toml
    python tests/earshot2_vad/check_parity.py \
        --probe build/<preset>/bin/earshot2_vad_probe \
        --reference tests/earshot2_vad/reference_rs/target/release/earshot2_reference \
        [--cli build/<preset>/bin/audiocpp_cli] [--isa avx2] [--threads 4] [--bench 20] wav [wav ...]

Checks, per 16 kHz mono wav:
  * per-frame scores equal upstream's scalar predictor with its float
    preprocessor exactly (Q15 integers, no tolerance)
  * segments equal upstream segments.rs, except that a segment never starts
    before the previous one ended (upstream lets the preroll reach back into it)
  * the batched offline scorer equals the frame-by-frame streaming detector
  * with --cli: `--task vad` offline and streaming segments equal the probe
Exit status is non-zero on any mismatch.

The "simd diff" column is informational: the number of frames where upstream's
own run-time selected SIMD detector (which uses FMA) differs from its scalar
path, and the largest difference in Q15 units.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

FRAME = 256
MIN_DURATION_FRAMES = 6  # SegmenterOptions::default()
REPO = Path(__file__).resolve().parents[2]
MODEL = REPO / "assets" / "framework" / "models" / "earshot2_vad"


def run_json(cmd: list[str]) -> dict:
    return json.loads(subprocess.check_output(cmd, text=True))


def without_overlap(segments: list[list[int]]) -> list[list[int]]:
    """Upstream segments under audio.cpp's rule that a segment starts no earlier than the last one ended."""
    out: list[list[int]] = []
    last_end = 0
    for start, end in segments:
        start = max(start, last_end)
        if end - start >= MIN_DURATION_FRAMES * FRAME:
            out.append([start, end])
            last_end = end
    return out


def cli_segments(cli: Path, wav: Path, mode: str, isa: str) -> list[list[int]]:
    plan = json.dumps({"detector": {"impl": "native", "backend": "cpu", "params": {"isa": isa}}})
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "segments.json"
        subprocess.run(
            [str(cli), "--task", "vad", "--model", str(MODEL), "--backend", "cpu", "--mode", mode,
             "--session-option", f"earshot2_vad.exec_plan={plan}",
             "--audio", str(wav), "--segments-out", str(out)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not out.exists():
            return []  # the CLI writes --segments-out only when it found speech
        return [[s["start_sample"], s["end_sample"]] for s in json.loads(out.read_text())]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--isa", default="auto", help="kernel set for the probe and the CLI: auto, baseline, avx2 or avx512")
    parser.add_argument("--bench", type=int, default=0, help="repeat count for speed comparison")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("wavs", nargs="+", type=Path)
    args = parser.parse_args()

    failures = 0
    print("| wav | seconds | frames | score mismatches | simd diff | segments | match |"
          + (" upstream ms | offline ms | streaming ms |" if args.bench else ""))
    print("|---|---:|---:|---:|---:|---:|---|" + ("---:|---:|---:|" if args.bench else ""))
    for wav in args.wavs:
        bench = ["--bench", str(args.bench)] if args.bench else []
        ref = run_json([str(args.reference), str(wav), *bench])
        ours = run_json([str(args.probe), str(MODEL), str(wav), "--isa", args.isa,
                         "--threads", str(args.threads), *bench])
        problems = []
        if len(ref["scores_q15"]) != len(ours["scores_q15"]):
            problems.append("frame count")
        mismatches = sum(a != b for a, b in zip(ref["scores_q15"], ours["scores_q15"]))
        if mismatches:
            problems.append("scores")
        if ours["stream_mismatches"]:
            problems.append("stream != offline")
        if ours["segments"] != without_overlap(ref["segments"]):
            problems.append("segments")
        if args.cli is not None:
            # The CLI extends a segment that is still open at the end to the last sample.
            full = [list(s) for s in ours["segments"]]
            if full and full[-1][1] == len(ours["scores_q15"]) * FRAME:
                full[-1][1] = ours["num_samples"]
            for mode in ("offline", "streaming"):
                if cli_segments(args.cli, wav, mode, args.isa) != full:
                    problems.append(f"cli {mode}")
        failures += bool(problems)
        simd = [abs(a - b) for a, b in zip(ref["scores_q15"], ref["default_q15"]) if a != b]
        seconds = ours["num_samples"] / 16000
        row = (f"| {wav.name} | {seconds:.1f} | {len(ours['scores_q15'])} | {mismatches} | "
               f"{len(simd)} (max {max(simd, default=0)}) | {len(ours['segments'])} | "
               f"{'yes' if not problems else ', '.join(problems)} |")
        if args.bench:
            row += f" {ref['bench_ms']:.2f} | {ours['offline_ms']:.2f} | {ours['streaming_ms']:.2f} |"
        print(row)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())