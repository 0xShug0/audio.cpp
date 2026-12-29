"""Compare a reused PocketTTS session with individual CPU requests."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli")
    parser.add_argument("model", help="PocketTTS English GGUF")
    parser.add_argument("voice_ref", help="reference WAV for the second voice")
    parser.add_argument("--long-voice-ref", help="reference WAV longer than 30 seconds for truncation checks")
    args = parser.parse_args()
    text = "This is a short test."
    first = {"text": text, "voice_id": "alba", "seed": 7}
    clone = {"text": text, "voice_ref": str(Path(args.voice_ref).resolve())}
    reseeded = {"text": text, "seed": 99}
    capped = {"text": text, "options": {"max_frames": "3"}}

    def run(directory, requests):
        directory.mkdir()
        sequence = directory / "requests.json"
        sequence.write_text(json.dumps([dict(r, id=f"clip{i}") for i, r in enumerate(requests)]))
        subprocess.run([
            args.cli, "--task", "tts", "--family", "pocket_tts", "--model", args.model,
            "--backend", "cpu", "--threads", "4", "--request-sequence", str(sequence),
            "--out-dir", str(directory),
        ], check=True, timeout=180)
        return [(directory / f"clip{i}.wav").read_bytes() for i in range(len(requests))]

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        clips = run(root / "batch", [first, clone, reseeded, capped, {"text": text}])
        for i, request in enumerate((dict(clone, seed=7), dict(first, seed=99)), 1):
            expected, = run(root / f"solo{i}", [request])
            if clips[i] != expected or clips[i] == clips[0]:
                raise RuntimeError(f"request {i} ignored its voice or seed")
        if len(clips[3]) >= len(clips[0]):
            raise RuntimeError("request ignored max_frames")
        if clips[4] != clips[0]:
            raise RuntimeError("request overrides changed the prepared defaults")

        by_chars, by_tokens, again = run(root / "budgets", [
            dict(first, options={"text_chunk_size": "10"}),
            {"text": text, "options": {"text_chunk_tokens": "50"}},
            {"text": text},
        ])
        if by_chars == by_tokens or by_tokens != clips[0] or again != by_chars:
            raise RuntimeError("token budget did not override the prepared character budget for one clip")

        if args.long_voice_ref:
            long_clone = dict(clone, seed=7, voice_ref=str(Path(args.long_voice_ref).resolve()))
            truncated, inherited, full, again = run(root / "truncation", [
                dict(long_clone, options={"truncate_clone_audio": "true"}),
                long_clone,
                dict(long_clone, options={"truncate_clone_audio": "false"}),
                long_clone,
            ])
            if truncated == full:
                raise RuntimeError("use a reference with distinct audio beyond 30 seconds")
            if inherited != truncated or again != truncated:
                raise RuntimeError("selecting a voice lost the prepared truncation setting")


if __name__ == "__main__":
    main()
