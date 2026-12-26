"""CPU cloning smoke test for the step-307900 ZONOS3-Small GGUFs (Python 3.9+, standard library)."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import wave


def requests(voice: Path, output: Path) -> list[dict]:
    # Preserve the row count and mask while changing just the compressor input.
    with wave.open(str(voice), "rb") as src:
        frames, rate = src.getnframes(), src.getframerate()
    if not rate <= frames <= 20 * rate:
        raise ValueError("--voice must be a 1-20 second PCM speech WAV")
    silence = output / "silence.wav"
    with wave.open(str(silence), "wb") as dst:
        dst.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        dst.writeframes(bytes(2 * frames))

    first = dict(id="seed42", text="We can go now.", voice_ref=str(voice), seed=42,
                 max_tokens=12, options={"instruction": "Speak clearly."})
    repeat = dict(first, id="seed43", seed=43)
    text = dict(repeat, id="text", text="We can go home.")
    style = dict(text, id="instruction", options={"instruction": "Speak softly."})
    other = dict(style, id="reference", voice_ref=str(silence))
    return [first, repeat, text, style, other]


def run(args: argparse.Namespace, sequence: Path, enabled: bool) -> Path:
    output = args.out_dir / ("on" if enabled else "off")
    output.mkdir()
    command = [
        str(args.cli), "--task", "clon", "--family", "zonos3_small", "--model", str(args.model),
        "--backend", "cpu", "--threads", str(args.threads), "--request-sequence", str(sequence),
        "--out-dir", str(output), "--out-format", "float32", "--log", "--batch-manifest-out", str(output / "manifest.json"),
    ]
    if not args.resident:
        command += ["--moe-disk-experts", "true"]
    for value in args.session_option:
        command += ["--session-option", value]
    if args.embedded:
        command += ["--model-spec-override", "embedded"]
    if enabled:
        command += ["--session-option", "zonos3_small.reuse_prefill=true"]
    log = output / "run.log"
    print(f"Running {output.name}, log in {log}", flush=True)
    with log.open("wb") as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
    hits = re.findall(r"\bzonos3_small\.prefill_reused ([01])\b", log.read_text(errors="replace"))
    expected = ["0", "1", "0", "0", "0"] if enabled else []
    if hits != expected:
        raise AssertionError(f"{log} reports {hits}, expected {expected}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, required=True, help="Path to audiocpp_cli")
    parser.add_argument("--model", type=Path, required=True, help="Path to the Q4_0 or Q8_0 backbone GGUF")
    parser.add_argument("--voice", type=Path, required=True, help="1-20 second PCM speech WAV")
    parser.add_argument("--out-dir", type=Path, required=True, help="Empty directory for inputs, logs and outputs")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--resident", action="store_true", help="Keep all experts resident (staged by default)")
    parser.add_argument("--session-option", action="append", default=[], help="Shared setting for both runs")
    parser.add_argument("--embedded", action="store_true", help="Use the older model contract inside the GGUF")
    args = parser.parse_args()
    args.cli = args.cli.resolve(strict=True)
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if any(args.out_dir.iterdir()):
        parser.error("--out-dir must be empty")
    cases = requests(args.voice.resolve(strict=True), args.out_dir)
    sequence = args.out_dir / "requests.json"
    sequence.write_text(json.dumps(cases, indent=2), encoding="utf-8")

    off = run(args, sequence, False)
    on = run(args, sequence, True)
    for case in cases:
        name = case["id"] + ".wav"
        reference = (off / name).read_bytes()
        if len(reference) <= 44 or reference[:4] != b"RIFF" or reference[8:12] != b"WAVE":
            raise AssertionError(f"Missing or empty WAV audio in {off / name}")
        if reference != (on / name).read_bytes():
            raise AssertionError(f"Enabling prefill reuse changed {name}")
    if (off / "seed42.wav").read_bytes() == (off / "seed43.wav").read_bytes():
        raise AssertionError("Different seeds produced identical WAV files")
    print("PASS: only seed43 reused the prefill and all five WAV files match byte for byte")


if __name__ == "__main__":
    main()
