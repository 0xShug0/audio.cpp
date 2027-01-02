"""Exercise native batching on a real model and compare its speed with single requests."""

import argparse
import base64
import io
import json
import sys
import time
import urllib.request
import wave
from pathlib import Path

# A system proxy must not see requests to the local server.
urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from server_test_utils import Server

TEXTS = [
    "I completely understand.",
    "The garden closes at five.",
    "She left the keys on the kitchen table next to the letters.",
    "We could hear the train long before it came around the hill.",
    "The report lists every change that was made during the winter.",
    "Nobody expected the bridge to be finished before the first snow.",
    "He read the instructions twice and still put the shelf together backwards.",
    "If the weather holds, we will walk along the river and have lunch at the old mill.",
    "The library moved to a brighter building last spring, and the reading room now looks over the park.",
    "My grandfather kept a notebook with the date of every storm, every harvest and every visitor.",
    "Please water the plants.",
    "The ferry was late again, so the children counted boats and drew them in the sand.",
]


def read_pcm(audio):
    with wave.open(io.BytesIO(base64.b64decode(audio)), "rb") as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (24000, 1, 2)
        return wav.readframes(wav.getnframes())


def seconds(pcm):
    return len(pcm) / 48000


class Client:
    def __init__(self, server, args):
        self.server, self.args = server, args

    def request(self, text, seed=None, reference=True, **options):
        seed = self.args.seed if seed is None else seed
        body = {"text": text, "options": {"seed": str(seed), "max_tokens": "1024", **options}}
        if reference:
            body["voice_ref"] = str(self.args.reference.resolve())
            body["options"]["reference_text"] = self.args.reference_text
        return body

    def single(self, request):
        status, result = self.server.api("/v1/tasks/run", {"model": "higgs", "request": request})
        assert status == 200, result
        return read_pcm(result["audio"])

    def batch(self, requests):
        """PCM by request index, the order of arrival and the error, if any."""
        call = urllib.request.Request(
            self.server.url + "/v1/tasks/batch",
            json.dumps({"model": "higgs", "requests": requests}).encode(),
            {"Content-Type": "application/json"},
        )
        pcm, order, error = [None] * len(requests), [], None
        with urllib.request.urlopen(call, timeout=900) as response:
            for line in response:
                if not line.startswith(b"data: {"):
                    continue
                event = json.loads(line[6:])
                if event["type"] == "task.batch.result":
                    assert pcm[event["index"]] is None, "a request was answered twice"
                    pcm[event["index"]] = read_pcm(event["result"]["audio"])
                    order.append(event["index"])
                elif event["type"] == "error":
                    error = event["error"]["message"]
        return pcm, order, error


def check(client, log_path):
    requests = [client.request(text) for text in TEXTS]
    client.single(requests[0])

    singles = [client.single(request) for request in requests]
    first, order, error = client.batch(requests)
    assert error is None and all(first), error
    for text, single, batched in zip(TEXTS, singles, first):
        ratio = seconds(batched) / seconds(single)
        assert 0.5 < ratio < 2, f"{seconds(single):.1f} s alone, {seconds(batched):.1f} s in a batch: {text}"
    assert order != sorted(order), "short requests should finish before long ones"
    print("PASS: results match their requests and arrive as they finish")

    assert client.batch(requests)[0] == first, "the same batch gave different audio"
    print("PASS: a seeded batch is reproducible")

    _, _, error = client.batch([requests[1], client.request(TEXTS[0], max_tokens="1"), requests[2]])
    assert error and "reached max_tokens (1) before EOC for batch item 1" in error, error
    assert client.batch(requests)[0] == first, "a failed batch changed the next one"
    assert client.single(requests[0]) == singles[0], "batches changed a single request"
    print("PASS: a failed batch leaves the session usable")

    partial, _, error = client.batch([
        requests[0],
        client.request(TEXTS[8], max_tokens="32", retry_on_token_limit="true", allow_incomplete_generation="true"),
    ])
    assert error is None and all(partial) and seconds(partial[1]) == (32 - 7) * 0.04, error
    retries = log_path.read_text(encoding="utf-8", errors="replace").count("generator.retry_on_token_limit ")
    assert retries == 1, retries
    print("PASS: token-limit retry and incomplete generation")

    long_text = " ".join(TEXTS[:6])
    # Without a reference the model can pick a voice that runs on; this checks chunking, not the take.
    best_effort = {"retry_on_token_limit": "true", "allow_incomplete_generation": "true"}
    long_requests = [
        client.request(long_text, text_chunk_size="120"),
        client.request(long_text, text_chunk_size="120", reference=False, **best_effort),
        requests[0],
    ]
    chunked, _, error = client.batch(long_requests)
    assert error is None and all(chunked), error
    expected = sum(map(seconds, singles[:6]))
    for pcm in chunked[:2]:
        assert 0.5 < seconds(pcm) / expected < 2, f"{seconds(pcm):.1f} s for about {expected:.1f} s of text"
    print("PASS: long requests are chunked, with and without a reference")

    grown, _, error = client.batch([client.request(" ".join(TEXTS[:9])), requests[0]])
    assert error is None and all(grown), error
    assert "batch.kv_cache_grown_steps " in log_path.read_text(encoding="utf-8", errors="replace")
    print("PASS: the batch cache grows with the output")


def measure(client, lanes, count, runs):
    requests = [client.request(TEXTS[i % len(TEXTS)], client.args.seed + i // len(TEXTS)) for i in range(count)]
    client.single(requests[0])
    if lanes > 1:
        client.batch(requests[:lanes])
    for _ in range(runs):
        started = time.perf_counter()
        if lanes > 1:
            pcm, _, error = client.batch(requests)
            assert error is None, error
        else:
            pcm = [client.single(request) for request in requests]
        wall = time.perf_counter() - started
        audio = sum(map(seconds, pcm))
        name = f"batch_lanes={lanes}" if lanes > 1 else "single requests"
        print(f"{name}: {audio:.1f} s of audio in {wall:.2f} s, {audio / wall:.2f}x real time", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reference-text", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", default="cuda")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--measure", type=int, nargs="*", default=[], metavar="LANES",
                        help="measure these lane counts instead of running the checks; 1 means single requests")
    parser.add_argument("--count", type=int, default=48)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    for lanes in args.measure or [4]:
        out = args.out.resolve() / f"lanes-{lanes}"
        model = {
            "id": "higgs",
            "family": "higgs_audio_tts",
            "task": "tts",
            "path": str(args.model.resolve()),
            "mode": "offline",
            "session_options": {"higgs_audio_tts.batch_lanes": str(lanes)},
        }
        extra = () if args.measure else ("--log",)
        with Server(args.server.resolve(), [model], args.backend, args.device, out, extra_args=extra) as server:
            client = Client(server, args)
            if args.measure:
                measure(client, lanes, args.count, args.runs)
            else:
                check(client, out / "server.log")


if __name__ == "__main__":
    main()
