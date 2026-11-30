# NeMo Conformer-CTC Small (experimental)

The `nemo_conformer_ctc` family runs NVIDIA's
[stt_en_conformer_ctc_small](https://huggingface.co/nvidia/stt_en_conformer_ctc_small)
(English, about 13M parameters) for **offline** transcription with greedy CTC decoding.

## Model

| Field | Value |
|---|---|
| Family | `nemo_conformer_ctc` |
| Tasks | `asr` |
| Modes | `offline` |
| Languages | `en` |
| Weights | F32 GGUF, about 50 MiB, converted locally |
| Input | Speech audio, converted to 16 kHz mono |
| Output | Transcript text |

The family has no session options.

## Request options (use with `--request-option`)

| Option | Type / values | Default | Description |
|---|---|---|---|
| `audio_chunk_mode` | `auto`, `quiet_energy`, `silence`, `fixed`, `none` | `auto` | How longer recordings are split. `auto` is the same as `quiet_energy`, which cuts at the quietest point in the last 5 seconds of each chunk. `silence` cuts in silence gaps. `none` keeps the recording whole. |
| `audio_chunk_duration_sec` | float, 1 to 180 | 30 | Maximum chunk duration. A piece shorter than 0.5 seconds is joined to a neighbor, so a chunk can exceed this by up to that much. |

Recordings no longer than the chunk duration are never split. Each chunk is transcribed
independently and the texts are joined with a space.

## Conversion

The converter reads an ONNX export of the NVIDIA checkpoint from
[csukuangfj/sherpa-onnx-nemo-ctc-en-conformer-small](https://huggingface.co/csukuangfj/sherpa-onnx-nemo-ctc-en-conformer-small/tree/808a1d9d688b060b008b4fb50817e0b1cb51e572),
revision `808a1d9d688b060b008b4fb50817e0b1cb51e572`:

| File | SHA-256 |
|---|---|
| `model.onnx` | `441328b21c76594232602e7bb10aad195809502093b39b16ebeba06ef86e0b17` |
| `tokens.txt` | `1adce7866285e6a4aac6208b120d5b8e4302b7cae5f2ae541c343097773fd988` |

It needs Python with `numpy`, `onnx` and `safetensors`, and embeds the model spec in the GGUF.

```bash
cmake --build build --target audiocpp_gguf audiocpp_cli
python3 tools/gguf/nemo_conformer_ctc_convert.py \
  --onnx /path/to/model.onnx \
  --tokens /path/to/tokens.txt \
  --audiocpp-gguf build/bin/audiocpp_gguf \
  --output /path/to/nemo_conformer_ctc_small-f32.gguf
```

## Run

```bash
audiocpp_cli --task asr --family nemo_conformer_ctc --mode offline \
  --backend cpu --threads 3 \
  --model /path/to/nemo_conformer_ctc_small-f32.gguf \
  --audio assets/resources/sample_16k.wav
```

## Limitations

- Offline only. No streaming, language model, timestamps, hotwords or quantized weights.
- With `audio_chunk_mode=none`, time and memory grow faster than the audio length, and
  recordings longer than about 200 seconds are rejected.
- Only the CPU backend on AArch64 Linux has been tested.

## Validation

Raspberry Pi 400 (Cortex-A72), CPU backend, 3 threads, new process per run.

Accuracy, on 300 randomly chosen LibriSpeech dev-clean utterances (6050 words, after lowercasing
and removing punctuation):

| Implementation | Word errors |
|---|---|
| This family, `audio_chunk_mode=none` | 210 (3.47%) |
| This family, default options | 209 (3.45%) |
| ONNX Runtime 1.32.0 on the same `model.onnx`, with NeMo-style features computed in NumPy | 210 (3.47%) |

Without splitting, the family and the reference produced identical text on 300 of 300
utterances. With default options 299 matched; the other is longer than 30 seconds and was split.

Long recordings: 12 LibriSpeech dev-clean chapters (utterances joined in order, 60 to 150 seconds
each, 1409 seconds and 3877 words in total). Time is the sum over the 12 runs.

| Chunking | Word errors | Time | Peak RSS |
|---|---|---|---|
| default (`quiet_energy`, 30 s) | 152 (3.92%) | 295066 ms | 277 MB |
| `quiet_energy`, 20 s | 158 (4.08%) | 243791 ms | 214 MB |
| `silence`, 30 s | 150 (3.87%) | 298640 ms | 279 MB |
| `fixed`, 30 s | 178 (4.59%) | 300700 ms | 281 MB |
| `none` | 175 (4.51%) | 743903 ms | 1177 MB |

A 600 second recording (one chapter repeated) took 123808 ms with a 303 MB peak, default options.

| Audio | Time | Peak RSS |
|---|---|---|
| 4.8 s (8 kHz) | 848 ms | 101 MB |
| 6.6 s | 1138 ms | 112 MB |
| 14.1 s | 2494 ms | 158 MB |
| 16.7 s | 3109 ms | 174 MB |

The short-clip rows are medians of 5.

## Licensing

The weights are published by NVIDIA under CC-BY-4.0, which requires attribution. The ONNX export
repository's card says Apache-2.0; follow the terms of the NVIDIA model card. No weights are
included in this repository. See the [model license table](../model_licenses.md).
