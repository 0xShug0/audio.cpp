"""Exercise full reference prefill and token-limit recovery on a real model."""

import argparse
import base64
import io
import json
import sys
import urllib.error
import urllib.request
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from server_test_utils import Server  # noqa: E402


def speech(server, body, streaming):
    request = urllib.request.Request(
        server.url + "/v1/audio/speech",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            if not streaming:
                with wave.open(io.BytesIO(response.read()), "rb") as wav:
                    assert wav.getframerate() == 24000
                    assert wav.getnchannels() == 1 and wav.getsampwidth() == 2
                    return wav.readframes(wav.getnframes()), None

            pcm = bytearray()
            done = False
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                data = line[6:].strip()
                if data == b"[DONE]":
                    break
                event = json.loads(data)
                if event["type"] == "speech.audio.delta":
                    pcm.extend(base64.b64decode(event["audio"]))
                elif event["type"] == "speech.audio.done":
                    done = True
                elif event["type"] == "error":
                    return bytes(pcm), event["error"]["message"]
            assert done, "stream ended without speech.audio.done"
            return bytes(pcm), None
    except urllib.error.HTTPError as error:
        return b"", json.loads(error.read())["error"]["message"]


def check_mode(args, mode):
    streaming = mode == "streaming"
    model = {
        "id": "higgs",
        "family": "higgs_audio_tts",
        "task": "tts",
        "path": str(args.model.resolve()),
        "mode": mode,
        "session_options": {"higgs_audio_tts.reference_prefill_mode": "full"},
    }
    body = {
        "model": "higgs",
        "input": args.text,
        "voice_ref": str(args.reference.resolve()),
        "reference_text": args.reference_text,
        "response_format": "pcm" if streaming else "wav",
    }
    if streaming:
        body["stream_format"] = "sse"

    out = args.out.resolve() / mode
    with Server(
        args.server.resolve(), [model], args.backend, args.device, out, extra_args=("--log",)
    ) as server:

        def request(text=args.text, **options):
            return speech(
                server,
                {
                    **body,
                    "input": text,
                    "options": {"seed": str(args.seed), "max_tokens": 512, **options},
                },
                streaming,
            )

        first, error = request()
        assert first and error is None, error
        assert request() == (first, None), "seeded repeat changed the PCM"

        for options in ({}, {"retry_on_token_limit": True}):
            pcm, error = request(max_tokens=1, **options)
            assert not pcm and error and "reached max_tokens (1) before EOC" in error, error

        if not streaming:
            pcm, error = request(
                text=" ".join([args.text] * 3),
                max_tokens=32,
                retry_on_token_limit=True,
                allow_incomplete_generation=True,
            )
            assert pcm and error is None, error

        assert request() == (first, None), "PCM changed after the token-limit error"

    log = (out / "server.log").read_text(encoding="utf-8", errors="replace")
    starts = [
        line.rsplit(" ", 1)[-1]
        for line in log.splitlines()
        if "higgs_audio_tts.generator.prefill_start_step " in line
    ]
    assert starts == ["0"] * (5 if streaming else 7), starts
    retries = log.count("higgs_audio_tts.generator.retry_on_token_limit ")
    assert retries == (0 if streaming else 1), retries
    seeds = [
        int(line.rsplit(" ", 1)[-1])
        for line in log.splitlines()
        if "higgs_audio_tts.request.seed " in line
    ]
    expected_seeds = [args.seed] * len(starts)
    if not streaming:
        expected_seeds[4] = (args.seed + 1) % (1 << 64)
    assert seeds == expected_seeds, seeds
    assert "higgs_audio_tts.reference_cache.hit 1" in log, "encoded reference cache missed"
    print(f"PASS: {mode} full prefill, encoded reference reuse and token-limit handling")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reference-text", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", default="cuda")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--text", default="I completely understand. I'll stop by the garden before noon tomorrow."
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    for mode in ("offline", "streaming"):
        check_mode(args, mode)


if __name__ == "__main__":
    main()
