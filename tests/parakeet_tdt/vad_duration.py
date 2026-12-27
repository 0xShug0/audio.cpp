"""Compare default and explicit VAD limits on a continuous speech recording."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli")
    parser.add_argument("model", help="Parakeet TDT 0.6B v3 Q8_0 GGUF")
    parser.add_argument("audio", help="speech longer than two seconds")
    parser.add_argument("--backend", default="cpu")
    args = parser.parse_args()
    requests = []
    for limit in (None, 2, 30):
        options = {"audio_chunk_mode": "vad"}
        if limit is not None:
            options["audio_chunk_duration_sec"] = str(limit)
        requests.append({"audio": str(Path(args.audio).resolve()), "options": options})
    with tempfile.TemporaryDirectory() as tmp:
        sequence = Path(tmp) / "requests.json"
        sequence.write_text(json.dumps(requests))

        def transcribe(*extra):
            result = subprocess.run([
                args.cli, "--task", "asr", "--family", "parakeet_tdt", "--model", args.model,
                "--backend", args.backend, "--request-sequence", str(sequence), *extra,
            ], stdout=subprocess.PIPE, text=True, check=True)
            return [line.split("=", 1)[1] for line in result.stdout.splitlines() if line.startswith("text_output=")]

        lines = transcribe()
        if len(lines) != 3 or not all(lines):
            raise RuntimeError("expected three nonempty transcripts")
        default, short, long = lines
        if default != long:
            raise RuntimeError("default VAD duration differs from 30 seconds")
        if transcribe("--session-option", "parakeet_tdt.audio_chunk_duration_sec=1") != lines:
            raise RuntimeError("the streaming center duration changed VAD output")
    if short == long:
        raise RuntimeError("use speech that produces different transcripts at 2 and 30 seconds")


if __name__ == "__main__":
    main()
