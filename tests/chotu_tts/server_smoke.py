"""Exercise Chotu through a running CPU server with offline/streaming entries."""
import argparse
import base64
import io
import json
from pathlib import Path
import urllib.error
import urllib.request
import wave


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18435")
    parser.add_argument("--offline", default="chotu")
    parser.add_argument("--streaming", default="chotu-stream")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / "report.json"
    report_path.unlink(missing_ok=True)

    def request(body):
        req = urllib.request.Request(args.url + "/v1/audio/speech",
            data=json.dumps(body).encode(), headers={"Content-Type":"application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as error:
            return error.code, error.read()

    body = {"model":args.offline, "input":"Hello! This is Chotu speaking from the native server.", "voice":"af_heart"}
    status, wav = request(body)
    if status != 200: raise RuntimeError(f"offline failed: {status} {wav!r}")
    with wave.open(io.BytesIO(wav), "rb") as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (24000, 1, 2):
            raise RuntimeError("unexpected WAV format")
        pcm = audio.readframes(audio.getnframes())
    if not pcm: raise RuntimeError("empty WAV")
    (args.output / "offline.wav").write_bytes(wav)

    status, sse = request({**body, "model":args.streaming, "stream":True,
        "response_format":"pcm", "stream_format":"sse"})
    if status != 200: raise RuntimeError(f"stream failed: {status} {sse!r}")
    (args.output / "stream.sse").write_bytes(sse)
    events = [json.loads(line[6:]) for line in sse.decode().splitlines()
              if line.startswith("data: ") and line != "data: [DONE]"]
    chunks = [base64.b64decode(e["audio"], validate=True) for e in events if e.get("type") == "speech.audio.delta"]
    if len(chunks) < 2 or b"".join(chunks) != pcm or not any(e.get("type") == "speech.audio.done" for e in events):
        raise RuntimeError("stream PCM or completion differs from offline")

    for fields in ({"voice":"missing"}, {"speed":2}, {"options":{"text_chunk_size":0}}):
        status, error = request({**body, **fields})
        if status != 400: raise RuntimeError(f"expected request error: {status} {error!r}")
    status, recovered = request(body)
    if status != 200 or recovered != wav: raise RuntimeError("server did not recover after invalid requests")
    status, british = request({**body, "voice":"bf_emma"})
    if status != 200 or british == wav: raise RuntimeError("British voice failed or was ignored")
    (args.output / "british.wav").write_bytes(british)
    phones = {**body, "options":{"phonemes":["h\u0259l\u02c8o\u028a"]}}
    status, phone_wav = request(phones)
    if status != 200: raise RuntimeError(f"phonemes failed: {status} {phone_wav!r}")
    status, precedence = request({**phones,"input":"This different text must be ignored."})
    if status != 200 or precedence != phone_wav: raise RuntimeError("phonemes did not override HTTP input")
    status, phone_sse = request({**phones,"model":args.streaming,"stream":True,
        "response_format":"pcm","stream_format":"sse"})
    if status != 200: raise RuntimeError("phoneme streaming failed")
    phone_events = [json.loads(line[6:]) for line in phone_sse.decode().splitlines()
                    if line.startswith("data: ") and line != "data: [DONE]"]
    with wave.open(io.BytesIO(phone_wav),"rb") as audio:
        phone_pcm = audio.readframes(audio.getnframes())
    if b"".join(base64.b64decode(e["audio"]) for e in phone_events if e.get("type") == "speech.audio.delta") != phone_pcm:
        raise RuntimeError("HTTP phoneme stream PCM mismatch")
    for options in ({"phonemes":[]},{"phonemes":[""]},{"input_type":"phonemes"}):
        status, error = request({**body,"options":options})
        if status != 400: raise RuntimeError(f"expected phoneme request error: {status} {error!r}")
    report = {"passed":True, "stream_events":len(chunks), "pcm_bytes":len(pcm),
              "invalid_requests_rejected":6, "recovery_byte_identical":True, "phoneme_contract":True}
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
