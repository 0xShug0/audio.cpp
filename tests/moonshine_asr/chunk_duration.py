"""Check Moonshine's default chunk duration and per-request overrides."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli")
    parser.add_argument("model", help="Moonshine Streaming Tiny Q8_0 GGUF")
    parser.add_argument("audio", help="continuous speech lasting 45 to 60 seconds")
    parser.add_argument("--backend", default="cpu")
    args = parser.parse_args()

    audio = str(Path(args.audio).resolve())
    requests = [
        {"id": "long", "audio": audio, "options": {"audio_chunk_duration_sec": "60"}},
        {"id": "default", "audio": audio},
        {"id": "short", "audio": audio, "options": {"audio_chunk_duration_sec": "30"}},
    ]
    with tempfile.TemporaryDirectory() as tmp:
        sequence = Path(tmp) / "requests.json"
        sequence.write_text(json.dumps(requests))
        subprocess.run([
            args.cli, "--task", "asr", "--family", "moonshine_asr", "--model", args.model,
            "--backend", args.backend, "--request-sequence", str(sequence),
            "--text-out", str(Path(tmp) / "text.txt"),
        ], check=True)
        long, default, short = [
            (Path(tmp) / f"text_{request['id']}.txt").read_text(encoding="utf-8").strip()
            for request in requests
        ]
    if not all((long, default, short)) or short == long:
        raise RuntimeError("use speech that gives distinct, nonempty transcripts at 30 and 60 seconds")
    if default != short:
        raise RuntimeError("default transcript differs from the explicit 30-second limit")


if __name__ == "__main__":
    main()
