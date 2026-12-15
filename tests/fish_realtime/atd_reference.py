"""Check native ATD output against the published Fish Realtime1-Mini fixtures."""

import argparse
import json
import math
from pathlib import Path
import subprocess


def run_chunks(args, wav, options):
    samples = args.source / "examples"
    command = [str(args.cli.resolve()), "--model", str(args.model.resolve()), "--family", "fish_atd",
               "--task", "turn", "--backend", args.backend, "--audio", str(samples / wav)]
    for option in options:
        command.extend(["--request-option", option])
    if args.streaming:
        command.extend(["--mode", "streaming"])
    output = subprocess.check_output(command, text=True, encoding="utf-8")
    marker = "custom_schema_output="
    rows = [line[len(marker):] for line in output.splitlines() if line.startswith(marker)]
    if len(rows) != 1:
        raise ValueError("expected a single ATD result")
    result = json.loads(rows[0])
    if result["schema"] != "fish_atd.v1":
        raise ValueError("unexpected ATD schema")
    return result["data"]["chunks"]


def replay(args, fixture, wav, options):
    actual = run_chunks(args, wav, options)
    samples = args.source / "examples"
    expected = [json.loads(line) for line in (samples / fixture).read_text(encoding="utf-8").splitlines()]
    if not expected or len(actual) != len(expected):
        raise ValueError(f"{fixture}: expected {len(expected)} chunks, got {len(actual)}")
    differences = []
    errors = []
    for i, (chunk, reference) in enumerate(zip(actual, expected)):
        for key in ("chunk", "state", "raw", "aggregated", "decoded", "reset_reason"):
            if chunk.get(key) != reference.get(key):
                errors.append((i, key, chunk.get(key), reference.get(key)))
        if not math.isclose(chunk["t_end_s"], reference["t_end_s"], abs_tol=1e-6):
            errors.append((i, "t_end_s", chunk["t_end_s"], reference["t_end_s"]))
        if chunk["probs"].keys() != reference["probs"].keys():
            raise ValueError(f"unexpected labels at chunk {i}")
        for key, probability in chunk["probs"].items():
            if not 0 <= probability <= 1:
                raise ValueError(f"invalid probability at chunk {i}")
            differences.append(abs(probability - reference["probs"][key]))
    print(f"{fixture}: {len(actual)} chunks, {len(errors)} field mismatches, "
          f"mean probability error {sum(differences) / len(differences):.6f}, max {max(differences):.6f}")
    for mismatch in errors[:10]:
        print(mismatch)
    return not errors and max(differences) <= args.probability_tolerance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True, help="Fish ATD snapshot containing examples/")
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--probability-tolerance", type=float, default=0.05,
                        help="Absolute difference, default from Fish quickstart.py")
    args = parser.parse_args()
    # Half a chunk, one sample below, one sample above, and a trailing half.
    chunks = run_chunks(args, "sample_speech.wav", [
        "reply_spans=[[1.28,1.44],[1.60,1.7599375],[1.92,2.0800625],[2.4,2.56]]"])
    playing = [i for i, chunk in enumerate(chunks) if chunk["state"] == "<|asst_playing|>"]
    if playing != [4, 6, 7]:
        raise ValueError(f"unexpected playback at the 160 ms boundary: {playing}")
    results = [replay(args, f"reference_chunks_preroll{n}.jsonl", "sample_speech.wav",
                      [f"preroll_chunks={n}"]) for n in (0, 4)]
    results.append(replay(args, "reference_chunks_multiturn_reset.jsonl", "sample_multiturn.wav",
                          ["preroll_chunks=4", "soft_reset_chunks=40", "hard_reset_chunks=50",
                           "reply_spans=[[6.4,9.6],[16,17.6]]"]))
    if not all(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
