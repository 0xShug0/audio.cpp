"""Exercise full reference prefill and token-limit recovery on a real model."""

import argparse
import base64
import io
import json
import sys
import urllib.error
import urllib.request
import wave
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from server_test_utils import Server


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
            error = None
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                data = line[6:].strip()
                if data == b"[DONE]":
                    break
                event = json.loads(data)
                assert not done and error is None, "received an event after stream completion"
                if event["type"] == "speech.audio.delta":
                    pcm.extend(base64.b64decode(event["audio"]))
                elif event["type"] == "speech.audio.done":
                    done = True
                elif event["type"] == "error":
                    error = event["error"]["message"]
            assert done or error is not None, "stream ended without speech.audio.done or an error"
            return bytes(pcm), error
    except urllib.error.HTTPError as error:
        return b"", json.loads(error.read())["error"]["message"]


@contextmanager
def speech_session(args, mode, prefill_mode, out):
    streaming = mode == "streaming"
    model = {
        "id": "higgs",
        "family": "higgs_audio_tts",
        "task": "tts",
        "path": str(args.model.resolve()),
        "mode": mode,
        "session_options": {"higgs_audio_tts.reference_prefill_mode": prefill_mode},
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

        yield request


def trace_ints(log, key):
    return [int(line.rsplit(" ", 1)[-1]) for line in log.splitlines() if f" {key} " in line]


def assert_token_limit(request, **options):
    pcm, error = request(max_tokens=1, **options)
    assert not pcm and error and "reached max_tokens (1) before EOC" in error, error


def check_full_prefill(args, mode):
    streaming = mode == "streaming"
    out = args.out.resolve() / "full" / mode
    log_path = out / "server.log"
    with speech_session(args, mode, "full", out) as request:
        pcm, error = request(retry_on_token_limit="invalid")
        assert not pcm and error and "retry_on_token_limit" in error, error
        invalid_request_log = log_path.read_text(encoding="utf-8", errors="replace")
        assert "higgs_audio_tts.reference_cache.hit " not in invalid_request_log, (
            "invalid retry option reached reference encoding"
        )

        first, error = request()
        assert first and error is None, error
        assert request() == (first, None), "seeded repeat changed the PCM"

        assert_token_limit(request)
        if streaming:
            pcm, error = request(
                max_tokens=32, stream_frames_per_event=1, retry_on_token_limit=True
            )
            assert pcm and error and "reached max_tokens (32) before EOC" in error, error
        else:
            assert_token_limit(request, retry_on_token_limit=True)
            pcm, error = request(
                text=" ".join([args.text] * 3),
                max_tokens=32,
                retry_on_token_limit=True,
                allow_incomplete_generation=True,
            )
            assert pcm and error is None, error

        assert request() == (first, None), "PCM changed after the token-limit error"

    log = log_path.read_text(encoding="utf-8", errors="replace")
    starts = trace_ints(log, "higgs_audio_tts.generator.prefill_start_step")
    assert starts == [0] * (5 if streaming else 7), starts
    retries = trace_ints(log, "higgs_audio_tts.generator.retry_on_token_limit")
    assert retries == ([] if streaming else [1]), retries
    seeds = trace_ints(log, "higgs_audio_tts.request.seed")
    expected_seeds = [args.seed] * len(starts)
    if not streaming:
        expected_seeds[4] = (args.seed + 1) % (1 << 64)
    assert seeds == expected_seeds, seeds
    reference_hits = trace_ints(log, "higgs_audio_tts.reference_cache.hit")
    assert len(reference_hits) > 2, reference_hits
    assert reference_hits[0] == 0 and all(hit == 1 for hit in reference_hits[1:]), reference_hits
    print(f"PASS: {mode} full prefill, encoded reference reuse and token-limit handling")


def check_cached_retry(args):
    out = args.out.resolve() / "auto" / "offline"
    text = "The garden closes at five."
    # With the documented checkpoint and reference, seed 42 reaches this limit
    # and seed 43 finishes. Both requests fit in the initial KV bucket.
    seed = 42
    max_tokens = 61
    with speech_session(args, "offline", "auto", out) as request:
        expected, error = request(text=text, max_tokens=max_tokens, seed=str(seed + 1))
        assert expected and error is None, error
        recovered, error = request(
            text=text, max_tokens=max_tokens, seed=str(seed), retry_on_token_limit=True
        )
        assert error is None, error
        assert recovered == expected, "recovered PCM differs from direct full prefill with seed + 1"

    log = (out / "server.log").read_text(encoding="utf-8", errors="replace")
    starts = trace_ints(log, "higgs_audio_tts.generator.prefill_start_step")
    assert len(starts) == 3 and starts[0] == 0 and starts[1] > 0 and starts[2] == 0, starts
    rebuilds = trace_ints(log, "higgs_audio_tts.generator.kv_cache_rebuild")
    assert rebuilds == [1, 0, 0], rebuilds
    retries = trace_ints(log, "higgs_audio_tts.generator.retry_on_token_limit")
    assert retries == [1], retries
    seeds = trace_ints(log, "higgs_audio_tts.request.seed")
    assert seeds == [seed + 1, seed, seed + 1], seeds
    print("PASS: offline cached-suffix prefill followed by a full-prefill retry")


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
        check_full_prefill(args, mode)
    check_cached_retry(args)


if __name__ == "__main__":
    main()
