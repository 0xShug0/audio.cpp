"""Check the position embedding add with each supported Magpie weight type."""

import argparse
import subprocess
import tempfile
import wave
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli")
    parser.add_argument("model")
    parser.add_argument("--backend", default="cpu")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        for dtype in ("f16", "bf16", "q8_0", "native", "f32"):
            out = Path(tmp) / f"{dtype}.wav"
            subprocess.run([
                args.cli, "--task", "tts", "--family", "magpie_tts", "--model", args.model,
                "--backend", args.backend, "--threads", "4", "--language", "en",
                "--voice-id", "Sofia", "--seed", "42", "--max-tokens", "8",
                "--text", "Hello world.", "--out", str(out),
                "--session-option", f"magpie_tts.weight_type={dtype}",
            ], check=True)
            with wave.open(str(out), "rb") as audio:
                if not any(audio.readframes(audio.getnframes())):
                    raise RuntimeError(f"{dtype} produced no speech")


if __name__ == "__main__":
    main()
