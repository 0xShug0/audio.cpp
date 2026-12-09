"""Exercise Haru SSE with a chunked PCM upload."""
import argparse
import base64
from contextlib import contextmanager
import http.client
import json
from pathlib import Path
import socket
import subprocess
import time
from urllib.parse import urlencode


def next_event(response):
    while True:
        line = response.readline()
        if not line:
            raise RuntimeError("SSE ended before the terminal event")
        if line.startswith(b"data: "):
            data = line[6:].strip()
            if data == b"[DONE]":
                return {"type": "done"}
            event = json.loads(data)
            if event.get("type") == "error" or "error" in event:
                raise RuntimeError(f"speech SSE error: {event}")
            return event


@contextmanager
def connect(port, timeout, sample_rate=24000):
    query = urlencode({
        "model": "haru-live-test", "sample_rate": str(sample_rate), "channels": "1", "sample_format": "s16le",
        "return_text": "true", "temperature": "0", "seed": "19",
        "input": "You are Haru, a friendly conversational partner.",
    })
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as sock:
        sock.sendall((f"POST /v1/audio/speech/live?{query} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                      "Connection: close\r\nContent-Type: application/octet-stream\r\n"
                      "Accept: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n").encode("ascii"))
        with http.client.HTTPResponse(sock, method="POST") as response:
            response.begin()
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}: {response.read(4096)!r}")
            yield sock, response


def upload(sock, count):
    data = b"\x00\x00" * count
    sock.sendall(f"{len(data):X}\r\n".encode() + data + b"\r\n")


def audio_frame(response, text):
    while True:
        event = next_event(response)
        if event["type"] == "speech.text.delta":
            text.append(event["delta"])
        elif event["type"] == "speech.audio.delta":
            pcm = base64.b64decode(event["audio"], validate=True)
            if len(pcm) != 6400:
                raise RuntimeError(f"audio frame has {len(pcm)} bytes")
            return
        elif event["type"] in {"speech.audio.done", "done"}:
            raise RuntimeError("stream terminated before a full frame")


def finish(response, text):
    full_text = None
    timing = None
    while True:
        event = next_event(response)
        if event["type"] == "speech.text.done":
            full_text = event["text"]
        elif event["type"] == "speech.audio.done":
            timing = event["timing"]
        elif event["type"] == "speech.audio.delta":
            raise RuntimeError("unexpected additional audio frame")
        elif event["type"] == "done":
            if timing is None or full_text != "".join(text):
                raise RuntimeError("final events disagree with the emitted deltas")
            return timing


def wait_ready(process, port):
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"server exited unexpectedly: {process.returncode}")
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
        try:
            conn.request("GET", "/v1/models")
            response = conn.getresponse()
            if response.status == 200 and b"haru-live-test" in response.read():
                return
        except OSError:
            pass
        finally:
            conn.close()
        time.sleep(0.3)
    raise RuntimeError("server did not become ready")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("server", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--model-spec", default="embedded")
    parser.add_argument("--response-timeout", type=float, default=300)
    args = parser.parse_args()
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    command = [str(args.server.resolve()), "--host", "127.0.0.1", "--port", str(port), "--backend", args.backend,
               "--threads", "8", "--model", str(args.model), "--family", "haru", "--model-id", "haru-live-test",
               "--task", "s2s", "--mode", "streaming", "--model-spec-override", args.model_spec,
               "--request-option", "max_frames=2", "--load-progress", "1"]
    with args.log.open("xb") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            wait_ready(process, port)
            print(f"server ready, pid {process.pid}, port {port}", flush=True)
            with connect(port, args.response_timeout) as (sock, response):
                text = []
                sock.sendall(b"0\r\n\r\n")
                audio_frame(response, text)
                cold_timing = finish(response, text)
            print("cold frame-zero request completed", flush=True)
            with connect(port, args.response_timeout) as (sock, response):
                text = []
                audio_frame(response, text)
                print("frame zero arrived before upload", flush=True)
                upload(sock, 3199)
                upload(sock, 1)
                audio_frame(response, text)
                upload(sock, 3200)  # Surplus PCM must generate no additional audio.
                sock.sendall(b"0\r\n\r\n")
                cap_timing = finish(response, text)
            with connect(port, args.response_timeout) as (sock, response):
                text = []
                audio_frame(response, text)
                upload(sock, 100)
                sock.sendall(b"0\r\n\r\n")
                eof_timing = finish(response, text)
            for timing in (cap_timing, eof_timing):
                if not timing.get("first_audio_before_input_end") or "input_end_ms" not in timing:
                    raise RuntimeError("live response must complete with upload EOF timing")
            with connect(port, args.response_timeout, sample_rate=16000) as (sock, response):
                text = []
                audio_frame(response, text)
                # EOF flushes the last resampled sample of one 3,200-sample frame.
                upload(sock, 2133)
                sock.sendall(b"0\r\n\r\n")
                audio_frame(response, text)
                finish(response, text)
            with connect(port, args.response_timeout) as (_, response):
                audio_frame(response, [])
                # Disconnect with no upload EOF after frame zero.
            with connect(port, args.response_timeout) as (sock, response):
                text = []
                sock.sendall(b"0\r\n\r\n")
                audio_frame(response, text)
                reused = finish(response, text)
            print(json.dumps({"frame0_before_upload": True, "fragmented_input_samples": [3199, 1],
                              "cap_with_surplus_input": True, "resampler_tail_at_eof": True,
                              "reused_after_disconnect": True,
                              "cold_timing": cold_timing, "cap_timing": cap_timing,
                              "eof_timing": eof_timing, "reused_timing": reused}, indent=2))
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)


if __name__ == "__main__":
    main()
