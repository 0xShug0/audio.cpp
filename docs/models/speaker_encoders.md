# Offline speaker embeddings

Use one single-speaker clip per request. Both community families implement the
`speaker` model spec task (runtime token `spk`, C++ `VoiceTaskKind::SpeakerRecognition`).
They share the audio entry point and return one L2-normalized vector. Python
and ONNX are only used to prepare weights and run reference checks.

| Family | Checkpoint | Frontend and pooling | Dimensions |
|---|---|---|---:|
| `redimnet` | [ReDimNet2+ LMFT](https://huggingface.co/suprim/redimnet2-plus-onnx) | Exported spectral kernels for 72 mel bands, six spatial and temporal stages, attentive statistics | 192 |
| `wespeaker` | [WeSpeaker VoxCeleb ResNet34-LM](https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM) | 80-bin Hamming Kaldi fbank with temporal mean subtraction, ResNet and sample statistics | 256 |

Input is interleaved audio converted to mono 16 kHz. The adapter accepts
125 ms through 30 s, bounding the cost of attention and avoiding one-frame
sample variance. Segment longer audio upstream. Very short clips can contain
too little speech for identity decisions.

Read `TaskResult::output_artifacts[0]` as a `SpeakerEmbedding` with ID
`speaker_embedding`. Its payload holds native float32 values, with
`source_family`, `embedding_dim` and `normalization=l2` in metadata.
See [the probe](../../tests/speaker_encoders/probe.cpp) for the full C++ call.
Compare vectors from the same checkpoint by dot product. Re-embed enrollment
audio and recalibrate thresholds when changing encoders. Speaker enrollment,
segmentation, clustering and naming are caller responsibilities.

## Compare voices over HTTP

Add the encoder to your server's `models` list. A minimal `server.json` for
`audiocpp_server --config server.json --log` looks like this.

```json
{
  "host": "127.0.0.1",
  "port": 8080,
  "backend": "cpu",
  "threads": 4,
  "models": [
    {
      "id": "speaker-encoder",
      "family": "wespeaker",
      "path": "/absolute/path/to/wespeaker-resnet34-lm-f32.gguf",
      "task": "spk",
      "mode": "offline"
    }
  ]
}
```

From the client, send one WAV per [task request](../../app/server/api.md#post-v1tasksrun).
Set `SERVER` to the server's reachable URL if it runs on another machine.
The example binds to localhost.

```sh
SERVER=http://127.0.0.1:8080
embed() {
  base64 < "$1" | tr -d '\r\n' |
    jq -Rs '{model: "speaker-encoder", request: {audio_base64: .}}' |
    curl -fsS -H 'Content-Type: application/json' --data-binary @- "$SERVER/v1/tasks/run" |
    jq -er '.artifacts[] | select(.kind == "speaker_embedding") | .payload'
}

embed reference.wav > reference.b64
embed clone.wav > clone.b64
```

Cache the reference embedding and repeat only the second call for each clone.
Base64-decode each payload as a float32 vector. Both vectors are L2-normalized,
so their dot product gives the cosine similarity. Compute it on the client
using the same checkpoint for both clips. For clips longer than 30 seconds,
trim or segment them before uploading.

## Batch voice cloning

The [example pipeline](../../assets/pipeline/verified_voice_cloning.json) clones one clip per text file with MOSS-TTS Nano and scores each WAV with WeSpeaker on CPU. Build with both `moss_tts_nano` and `speaker_encoders` enabled. Use absolute paths for workflow inputs and a fresh output directory for each run. The publish step uses FFmpeg.

For large directories, add `"batch_size": 4` alongside `"steps"` in the pipeline JSON. Each group of up to four prompts is cloned, scored and filtered before the next group starts. The reference is embedded once. Accepted WAVs retain their full duration and the final report includes every candidate.

```sh
audiocpp_cli --pipeline assets/pipeline/verified_voice_cloning.json --log \
  --backend cuda --out-dir build/verified \
  --workflow-input text_dir=/path/to/prompts \
  --workflow-input voice_ref=/path/to/reference.wav \
  --workflow-input clone_model=/path/to/moss-tts-nano-100m-q8_0.gguf \
  --workflow-input speaker_model=/path/to/w.gguf \
  --workflow-input threshold=0.55
```

The `speaker_verification` step embeds the reference once and reuses the same encoder session for every candidate. Set `threshold` to a cosine similarity in [−1, 1]. The example value is illustrative. Calibrate it on matching and mismatched speakers for your checkpoint. To use ReDimNet, change the verification family to `redimnet` and supply its GGUF.

- `verify_scores.json` records the score and decision for every candidate. The workflow manifest exposes `verify.report_path` and `verify.count`.
- The example publishes accepted WAVs under `accepted/` at 48 kHz stereo. Adjust the publish step for other output formats.
- A later step with `"foreach": "${verify.items}"` receives only clips scoring at least the threshold. Each item retains its original fields and exposes `${item.audio_path}` and `${item.similarity}`. All candidate WAVs remain in `candidates/`.
- To score existing WAVs, replace the first two steps with `{"id":"clone","type":"batch_inputs","audio_dir":"/absolute/path/to/wavs"}`.

The verification step scores the first 30 seconds of each reference and candidate WAV, or the entire clip if shorter. Later speech does not affect the score. Accepted clips keep their full duration. Use single-speaker clips with speech near the beginning. Clips shorter than 125 ms fail verification.

## Build and convert

From the repository root, on macOS arm64 with Python 3.12:

```sh
cmake -S . -B build/spk -DCMAKE_BUILD_TYPE=Release \
  -DAUDIOCPP_MODEL_SET=custom -DAUDIOCPP_MODELS=speaker_encoders \
  -DENGINE_BUILD_MODEL_TESTS=ON -DENGINE_ENABLE_OPENMP=OFF \
  -DENGINE_ENABLE_METAL=OFF -DENGINE_ENABLE_VULKAN=OFF \
  -DBUILD_SHARED_LIBS=OFF -DENGINE_BUILD_EXAMPLES=OFF -DENGINE_BUILD_TESTS=OFF
cmake --build build/spk --target audiocpp_gguf speaker_encoders_probe -j6
python3 -m pip install numpy safetensors onnx onnxruntime soundfile
curl -fL https://huggingface.co/suprim/redimnet2-plus-onnx/resolve/9a2023b6956223baf85591b2db7ee62ae63c3603/speaker/redimnet2_plus_fp32.onnx -o r.onnx
python3 tools/gguf/speaker_encoders_convert.py redimnet r.onnx r.gguf --converter build/spk/bin/audiocpp_gguf
```

**WeSpeaker export requires PyTorch 2.8.0** (`torch==2.8.0`). The converter
checks the SHA-256 of the entire ONNX file. Even a change to the exporter
version in the metadata changes the checksum. Use a separate export
environment if needed. The tested Linux environment also used Python 3.12,
pyannote.audio 4.0.7 and ONNX 1.23.2. Export only the ResNet because the
native frontend handles feature extraction.

```sh
curl -fL https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM/resolve/837717ddb9ff5507820346191109dc79c958d614/pytorch_model.bin -o pytorch_model.bin
python3 tools/gguf/wespeaker_export.py pytorch_model.bin w.onnx
python3 tools/gguf/speaker_encoders_convert.py wespeaker w.onnx w.gguf --converter build/spk/bin/audiocpp_gguf
```

## Verify and benchmark

Use [LibriSpeech test-clean](https://www.openslr.org/12/). No recordings or
weights are included in this repository.

```sh
curl -fL https://www.openslr.org/resources/12/test-clean.tar.gz -o test-clean.tar.gz
tar xzf test-clean.tar.gz
probe=build/spk/bin/speaker_encoders_probe
for m in r w; do
  python3 tests/speaker_encoders/parity.py "$probe" "$m.gguf" "$m.onnx" assets/resources/sample_16k.wav
done
python3 tests/speaker_encoders/benchmark.py "$probe" LibriSpeech/test-clean r.gguf w.gguf
```

The parity check compares normalized outputs to ONNX Runtime at 16,000,
64,000, 33,791 and 16,000 samples in one session. It also checks that inputs
one sample outside each duration limit raise `InvalidRequestError` (HTTP 400).
WeSpeaker uses an independent NumPy fbank reference.

The benchmark takes the first four lexicographically sorted utterances
of at least four seconds per reader. It compares their first one and four
seconds, including leading silence. Each condition uses 40 readers, 160 clips,
240 same-reader and 12,480 different-reader pairs. EER interpolates the
intersection of false acceptance and false rejection rates. Nearest is
leave-one-out top-1 retrieval. Trials share readers and may share chapters.
This measures clean English audiobook speech, not conversational diarization.

Each condition starts a fresh CPU process with four threads and one warmup.
Latency includes preparation, frontend, GGML graph execution, normalization
and artifact creation. File I/O and model loading are excluded. Peak RSS
uses the entire child process including warmup (macOS or Linux).

## Measured results

Release FP32 on Apple M2 Max, four CPU threads. Each duration uses the same 160 LibriSpeech test-clean utterances from 40 readers. Lower EER is better.

| Model | Clip | EER | Nearest | Median | p95 | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| ReDimNet2+ | 1 s | 3.333% | 98.75% | 279.19ms | 311.26ms | 126.2 MiB |
| WeSpeaker | 1 s | 7.500% | 91.25% | 57.59ms | 71.17ms | 73.5 MiB |
| ReDimNet2+ | 4 s | 0.000% | 100.00% | 1160.00ms | 1206.20ms | 186.5 MiB |
| WeSpeaker | 4 s | 0.104% | 100.00% | 236.74ms | 250.48ms | 112.6 MiB |

At 1 s ReDimNet2+ more than halved EER. WeSpeaker used about one fifth of the time and a smaller GGUF (25.3 vs 48.1 MiB). At 4 s both retrieved the correct nearest speaker on every clip. The small test set cannot establish a general advantage at that duration.
