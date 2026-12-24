# TinyASR

Offline speech recognition with punctuation and capital letters for `en`, `ru` and `uk`, in one 63M-parameter
model from [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) (`en-ru-uk`). This port was
written from the published weight files, their configuration, icefall's Zipformer2 (Apache-2.0) and the texts that the
published recognizer writes; it contains no code of the TinyASR library, which is GPL.

| Field | Value |
|---|---|
| Family | `tinyasr` |
| Task | `asr` |
| Mode | `offline` |
| Languages | `en`, `ru`, `uk`; must be given, the model does not detect it |
| Input | Any sample rate and channel count; recognized on 16 kHz mono |
| Output | Text, utterance segments (`--segments-out`), word times (`--words-out` with `return_timestamps=true`) |
| Status | Experimental |

The pipeline: Silero VAD (weights included in the GGUF) finds speech, a Zipformer2 encoder with a language embedding
reads each span as a whole, a TDT transducer writes the text, and an end-of-utterance head decides at every pause of
0.48 s or more whether the utterance ends there. If not, the span grows to the next pause and is encoded again. With `ru`
and `uk` it can also use the English part of the vocabulary.

## License of the weights

The weights are **GPL-3.0-or-later**, also after conversion to GGUF. They are not part of audio.cpp, and there is no
download package here: convert them yourself. The Silero VAD weights are MIT. The converter writes both licenses, the
revision and the SHA-256 of the source files into the GGUF.

## Convert

The model repository holds both input files. The port was written for revision
`7a22af6ecb5b28aab96afb92be6b528b079a4d7d`; the converter warns about files with other contents.

| File, unpacked | SHA-256 |
|---|---|
| `en-ru-uk.tzf` | `78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69` |
| `silero_vad.onnx` | `f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31` |

The segmentation was matched to this Silero VAD file: with the VAD weights bundled in audio.cpp the cuts differ on most
recordings.

```bash
pip install numpy gguf onnx huggingface_hub
hf download TelegramMessenger/TinyASR --revision 7a22af6ecb5b28aab96afb92be6b528b079a4d7d --local-dir tinyasr \
  models/en-ru-uk.tzf.gz models/silero_vad.onnx.gz
gunzip tinyasr/models/*.gz
python tools/gguf/tinyasr_convert.py --tzf tinyasr/models/en-ru-uk.tzf --vad tinyasr/models/silero_vad.onnx \
  --type q4_0 --output models/TinyASR-GGUF/tinyasr-en-ru-uk-q4_0.gguf
```

| Type | Size | Contents |
|---|---:|---|
| `q4_0` | 42.7 MB | The published 4-bit values, repacked without another quantization; tensors that do not fit ggml's blocks are Q8_0 or F16 |
| `q8_0` | 71.8 MB | The same values quantized again to 8 bits; gives no better texts than `q4_0`; slightly faster with `--backend-impl optimized_v1` on the Xeon below, slower on the Ryzen |
| `f16` | 129.8 MB | The same values as F16 |
| `f32` | 254.4 MB | The same values as F32 |

A GGUF carries the model spec of the version that wrote it, and with it the list of session options. Files made before
`tinyasr.cpu_repack` and `tinyasr.pipeline` still load and use both by default, but reject the two options as unknown:
download or convert the file again to set them.

The conversion is reproducible. With the embedded model spec of this version the files have these SHA-256 hashes; a
change to `model_specs/tinyasr.json` changes them:

| Type | SHA-256 |
|---|---|
| `q4_0` | `4f1438a9885e12068fcd92444637dcef3d3c4669048fec3bcb432b5be9b95741` |
| `q8_0` | `c325b9634c5b86d10c6968011dd073a24e24426c717ff62c678db3d94ee7c8b8` |
| `f16` | `81af386d161b35c61d5ba7d1c2ac8c34102b70551701d447084492c1d5d6a2b6` |
| `f32` | `e242797e074309c41b9020ff8118e063fdd7d39ad7bd2af86c6558c7efaab1ac` |

`--checkpoint checkpoints/float32/en-ru-uk/model.safetensors` takes the published float32 checkpoint instead of the
4-bit values. See the [accuracy](#accuracy) table before using it.

## Run

```bash
audiocpp_cli --task asr --family tinyasr --model models/TinyASR-GGUF/tinyasr-en-ru-uk-q4_0.gguf \
  --backend cpu --threads 4 --audio speech.wav --language ru
```

For the server, add the model to the configuration and send the language with each request:

```json
{ "id": "tinyasr", "family": "tinyasr", "path": "models/TinyASR-GGUF/tinyasr-en-ru-uk-q4_0.gguf", "task": "asr", "mode": "offline" }
```

```bash
curl http://127.0.0.1:8080/v1/audio/transcriptions -F model=tinyasr -F language=uk -F file=@speech.wav
```

| Request option | Default | Meaning |
|---|---|---|
| `language` | required | `en`, `ru` or `uk`; region suffixes such as `uk-UA` are accepted |
| `num_beams` | `4` | Beam width of the transducer search, 1 to 16; `1` is greedy decoding |
| `return_timestamps` | `false` | Word times from the token frames, in steps of 40 ms |

| Session option | Default | Meaning |
|---|---|---|
| `tinyasr.encoder_kernels` | `auto` | Fused CPU kernels of the encoder: `exact` gives the same bits as the ggml graph with the same `cpu_repack` on x86-64, `avx2` computes the activations approximately and is faster (see [accuracy](#accuracy)), `off` keeps the ggml graph. `auto` is `exact` on an x86-64 CPU, `avx2` there with `--backend-impl optimized_v1`, and `off` on ARM, macOS, other backends and in MSVC builds. A version that cannot run is an error |
| `tinyasr.cpu_repack` | `true` | On the CPU, keeps the quantized matrices of the encoder in the layouts of faster kernels: ggml's `CPU_REPACK` buffer (`Q4_0` on x86 with AVX2, `Q4_0` and `Q8_0` on ARM), its AMX buffer (both types) where the build and the CPU have it, and for `Q8_0` with `--backend-impl optimized_v1` and AVX-512 VNNI the packing of that implementation. They round differently, see [accuracy](#accuracy); `false` gives the texts of the ordinary matrices |
| `tinyasr.pipeline` | `auto` | `auto` decodes a span on one of the threads while the others encode the next one, on a CPU session with at least 4 threads, with `num_beams` of 3 or more and when the recording has more than one span; `off` does one after the other. The results are the same |

## Accuracy

FLEURS test sets, WER in percent after Whisper text normalization with `ё` written as `е`. "Original" is the
text of the published TinyASR recognizer for the same recordings, made with its beam size of 4.

| Model file, beams | `en` (647 clips) | `ru` (775 clips) | `uk` (750 clips) |
|---|---:|---:|---:|
| Original, 4 | 7.54 | 5.89 | 6.64 |
| `q4_0`, 4 (default) | 7.46 | 5.97 | 6.69 |
| `q4_0`, 4, `cpu_repack=false` | 7.42 | 5.95 | 6.65 |
| `q8_0`, 4 | 7.48 | 6.03 | 6.67 |
| `f16`, 4 | 7.46 | 5.95 | 6.64 |
| `f32`, 4 | 7.45 | 5.95 | 6.65 |
| `f32` from `--checkpoint`, 4 | 7.97 | 5.98 | 6.85 |
| `q4_0`, 1 | 7.79 | 6.21 | 7.01 |
| `q4_0`, 1, `cpu_repack=false` | 7.83 | 6.15 | 7.04 |

The segmentation rules and the kind of beam search were chosen on a part of these clips: 260 `en`, 321 `ru` and
323 `uk` ones. On the other clips, which were not used to tune the port, `q4_0` with 4 beams compares like this:

| Held-out clips, 4 beams | `en` (387) | `ru` (454) | `uk` (427) |
|---|---:|---:|---:|
| Original | 7.36 | 5.68 | 6.65 |
| `q4_0` | 7.26 | 5.77 | 6.78 |
| Difference, 95 % interval | [-0.45; +0.19] | [-0.13; +0.31] | [-0.06; +0.35] |

On all clips the 95 % paired bootstrap intervals of the difference include zero in all three languages too:
[-0.31; +0.11], [-0.07; +0.25] and [-0.12; +0.21]. 74 to 82 % of the texts are identical to the character.
The files with the published 4-bit values are closer to the original than the float32 checkpoint, so there is little
reason to use `--checkpoint`.

Against a PyTorch implementation with the same weights, the `f32` file gives a relative error below 1.2e-6 in the
encoder output and the same greedy text for 766 of the 775 Russian clips. The other 9 are longer than 20 s, where this
port applies the length limit and the PyTorch code does not. With `q4_0` and the ordinary matrices 94 % of the greedy
texts are the same: ggml quantizes the activations too, which changes a word here and there without changing the WER.

These tables were made with the default CPU backend on a CPU with AVX2, where `tinyasr.encoder_kernels=auto` gives the
texts of the ggml graph. On ARM and macOS `exact` may differ from the graph in the last bits: a ggml with Apple's
Accelerate sums the means in single precision.

Two things change the rounding, and with quantized files ggml quantizes the activations after it, so a last bit grows
into other words in 4 to 11 % of the texts: the repacked matrices, which are on by default, and the `avx2` kernels, which
are on with `--backend-impl optimized_v1` (the fast mode). With `tinyasr.cpu_repack=false` and
`tinyasr.encoder_kernels=exact` the texts are those of the plain ggml graph. With the `f32` file the `avx2` kernels alone
change none of the 2172 greedy texts.

| `q4_0`, 4 beams: ordinary / repacked matrices | `en` | `ru` | `uk` |
|---|---:|---:|---:|
| Default backend, graph or `exact` | 7.42 / 7.46 | 5.95 / 5.97 | 6.65 / 6.69 |
| Default backend, `avx2` | 7.41 / 7.44 | 5.99 / 5.98 | 6.61 / 6.65 |
| `optimized_v1`, graph | 7.47 / 7.43 | 5.98 / 5.95 | 6.65 / 6.73 |
| `optimized_v1`, `avx2` (fast mode) | 7.41 / 7.47 | 5.94 / 5.99 | 6.64 / 6.67 |
| Default backend on a Xeon with AMX | 7.45 / 7.45 | 5.95 / 5.91 | 6.71 / 6.67 |
| `optimized_v1` on a Xeon with AMX (fast mode) | 7.47 / 7.48 | 5.97 / 5.97 | 6.64 / 6.67 |

In the default and in the fast mode, on both CPUs, the 95 % paired bootstrap intervals of the difference between ordinary
and repacked matrices include zero for each language; so do those with one beam on the first CPU. The sum over all three
languages was not planned: it was added after seeing that more of these differences go up than down. One of its five
intervals leaves out zero, by a hair:

| `q4_0`, all 2172 clips: repacked minus ordinary matrices | WER, points | 95 % interval |
|---|---:|---:|
| Fast mode, 4 beams | +0.05 | [+0.005; +0.095] |
| Default backend, 4 beams | +0.03 | [-0.02; +0.09] |
| Fast mode, 1 beam | +0.01 | [-0.04; +0.06] |
| Default backend, 1 beam | -0.01 | [-0.05; +0.04] |
| Fast mode on the Xeon with AMX, 4 beams | +0.02 | [-0.04; +0.07] |

The fast mode with repacked matrices and 4 beams differs from the original by +0.02 [-0.09; +0.13] on the same clips.
Between the graph and the `avx2` kernels the intervals include zero too, but with ordinary matrices and one beam the
English one only touches it: 7.83 to 7.91, [+0.00; +0.17].

## Speed and memory

15 Russian clips (170 s) and one file of 5 minutes, 4 beams where not noted, server requests one after another, medians of
5 alternating rounds (3 on 1 thread and on the default backend). "Before" is the version of this port without
`tinyasr.cpu_repack` and `tinyasr.pipeline`. RTF for the clips / the long file, before → now.

The fast mode, `--backend-impl optimized_v1`:

| Model file | Threads | AMD Ryzen 9 5950X (AVX2) | Intel Xeon Gold 5412U (AVX-512, AMX) |
|---|---:|---:|---:|
| `q4_0` | 1 | 0.043 / 0.037 → 0.037 / 0.031 | 0.053 / 0.045 → 0.033 / 0.029 |
| `q4_0` | 4 | 0.019 / 0.016 → 0.017 / 0.013 | 0.024 / 0.021 → 0.019 / 0.014 |
| `q4_0` | 8 | 0.018 / 0.015 → 0.016 / 0.011 | 0.020 / 0.017 → 0.017 / 0.011 |
| `q8_0` | 1 | 0.040 / 0.034 → 0.040 / 0.035 | 0.034 / 0.029 → 0.033 / 0.028 |
| `q8_0` | 4 | 0.018 / 0.016 → 0.019 / 0.015 | 0.020 / 0.017 → 0.019 / 0.013 |
| `q8_0` | 8 | 0.017 / 0.015 → 0.017 / 0.011 | 0.017 / 0.014 → 0.016 / 0.011 |

The default backend:

| Model file | Threads | AMD Ryzen 9 5950X (AVX2) | Intel Xeon Gold 5412U (AVX-512, AMX) |
|---|---:|---:|---:|
| `q4_0` | 1 | 0.052 / 0.045 → 0.046 / 0.039 | 0.071 / 0.061 → 0.051 / 0.044 |
| `q4_0` | 4 | 0.022 / 0.018 → 0.020 / 0.016 | 0.029 / 0.025 → 0.024 / 0.018 |
| `q4_0` | 8 | 0.019 / 0.016 → 0.017 / 0.012 | 0.022 / 0.018 → 0.019 / 0.013 |
| `q8_0` | 1 | 0.050 / 0.042 → 0.049 / 0.042 | 0.070 / 0.059 → 0.050 / 0.044 |
| `q8_0` | 4 | 0.021 / 0.018 → 0.021 / 0.017 | 0.029 / 0.025 → 0.024 / 0.018 |
| `q8_0` | 8 | 0.019 / 0.016 → 0.019 / 0.013 | 0.021 / 0.018 → 0.019 / 0.013 |

The fast mode with one beam:

| Model file | Threads | AMD Ryzen 9 5950X (AVX2) | Intel Xeon Gold 5412U (AVX-512, AMX) |
|---|---:|---:|---:|
| `q4_0` | 1 | 0.040 / 0.034 → 0.033 / 0.029 | 0.049 / 0.042 → 0.029 / 0.025 |
| `q4_0` | 4 | 0.016 / 0.014 → 0.014 / 0.012 | 0.019 / 0.017 → 0.015 / 0.013 |
| `q4_0` | 8 | 0.015 / 0.012 → 0.013 / 0.011 | 0.014 / 0.012 → 0.012 / 0.010 |
| `q8_0` | 1 | 0.037 / 0.032 → 0.037 / 0.032 | 0.030 / 0.025 → 0.028 / 0.024 |
| `q8_0` | 4 | 0.015 / 0.013 → 0.015 / 0.013 | 0.015 / 0.013 → 0.014 / 0.012 |
| `q8_0` | 8 | 0.014 / 0.011 → 0.014 / 0.012 | 0.012 / 0.010 → 0.011 / 0.010 |

`q8_0` on the Ryzen gains only from the pipeline: its matrices are not repacked there. The peak RSS in these runs is 194
to 235 MB with `q4_0` and 220 to 264 MB with `q8_0`.

The pipeline lends a thread of the encoder to the decoder, so `tinyasr.pipeline=auto` uses it only from 4 threads and 3
beams on. This is the change of the time with the pipeline forced on, against forced off, as the range over both CPUs,
both backends and both model files:

| Recording, beams | 2 threads | 3 | 4 | 5 | 6 | 8 |
|---|---:|---:|---:|---:|---:|---:|
| 5 minutes, 4 beams | +8 to +46 % | -11 to +9 % | **-20 to -3 %** | **-24 to -10 %** | **-25 to -11 %** | **-25 to -18 %** |
| 5 minutes, 1 beam | +35 to +62 % | +12 to +27 % | 0 to +13 % | -3 to +8 % | -6 to 0 % | -8 to -2 % |
| Clips, 4 beams | +1 to +11 % | -2 to +5 % | **-2 to +1 %** | **-3 to +2 %** | **-5 to +1 %** | **-3 to +1 %** |
| Clips, 1 beam | +9 to +14 % | +4 to +10 % | +3 to +8 % | 0 to +6 % | 0 to +8 % | -2 to +4 % |

`auto` uses it in the bold cells. On 4 threads the range for the 5 minutes is -14 to +1 % with 3 beams and -8 to +7 %
with 2. A clip has few spans, so there is little to overlap.

An AVX-512 version of the activations was not measurably faster in the whole model, so there is none. The next two tables
were measured before the kernels, the repacked matrices and the pipeline and show how the model files compare.

CPU only: AMD Ryzen 9 5950X (AVX2), native Release build, server requests one after another, medians of three
alternating rounds. The clips are 30 FLEURS recordings (344 s in total), the long file lasts 12 minutes. The machine
is a virtual one on a shared host: the slowest round took up to 23 % longer than the fastest, so small differences
between rows mean nothing.

| Model file | Threads | RTF, 4 beams: clips / long file | RTF, 1 beam: clips / long file | Peak RSS |
|---|---:|---:|---:|---:|
| `q4_0` | 1 | 0.061 / 0.052 | 0.057 / 0.050 | 526 MB |
| `q4_0` | 4 | 0.029 / 0.026 | 0.025 / 0.022 | 638 MB |
| `q4_0` | 8 | 0.025 / 0.022 | 0.022 / 0.018 | 563 MB |
| `q8_0` | 1 | 0.054 / 0.052 | 0.055 / 0.047 | 604 MB |
| `q8_0` | 4 | 0.025 / 0.022 | 0.022 / 0.019 | 547 MB |
| `q8_0` | 8 | 0.023 / 0.020 | 0.020 / 0.017 | 648 MB |
| `f16` | 1 | 0.050 / 0.043 | 0.047 / 0.040 | 623 MB |
| `f16` | 4 | 0.024 / 0.021 | 0.020 / 0.018 | 709 MB |
| `f16` | 8 | 0.023 / 0.020 | 0.019 / 0.017 | 609 MB |
| `f32` | 1 | 0.058 / 0.050 | 0.052 / 0.045 | 711 MB |
| `f32` | 4 | 0.028 / 0.024 | 0.023 / 0.020 | 731 MB |
| `f32` | 8 | 0.027 / 0.025 | 0.022 / 0.019 | 710 MB |

On an Intel Xeon Gold 5412U (AVX-512 and AMX, a virtual machine with 16 threads) with 4 beams, 40 Russian clips (425 s):
median RTF for the default CPU backend / `--backend-impl optimized_v1`. Rounds differed by up to 21 %.

| Model file | 1 thread | 4 threads | 8 threads | 16 threads |
|---|---:|---:|---:|---:|
| `q4_0` | 0.070 / 0.061 | 0.030 / 0.027 | 0.025 / 0.022 | 0.022 / 0.020 |
| `q8_0` | 0.066 / 0.043 | 0.030 / 0.024 | 0.024 / 0.020 | 0.023 / 0.018 |
| `f16` | 0.066 / - | 0.031 / 0.029 | 0.025 / 0.024 | 0.023 / 0.021 |
| `f32` | 0.065 / - | 0.037 / 0.035 | 0.031 / 0.030 | 0.029 / 0.027 |

`optimized_v1` changes a word in 5 % of the texts with the quantized files and in 1 % or fewer with `f16` and `f32`; the
WER stays the same. The VAD and the decoder run on one thread and limit the gain from more threads. One beam instead of
four saves a quarter of the time with `q8_0` and `optimized_v1` on 8 threads.

The peak RSS depends on the length of the file: the model encodes at most 20 s at once, but the server and the VAD hold
copies of the whole waveform. With the kernels and `q4_0` a 12-minute file peaks at 234 MB and a 25-minute file at 494 MB.

In one server session the encoder keeps one graph, which it rebuilds for a new input length, and nothing else grows. After
files of 12, 25 and 10 minutes RSS was 175 MB; over the next 1500 requests of mixed lengths it reached 187 MB and stayed
there for the last 500.

A repeated request returns the same text, segments and word times, in any order of requests and with any number of
threads. With `q4_0`, a change of one 16-bit step in the samples can already change a word in some recordings: ggml
quantizes the activations too.

Not measured, neither speed nor accuracy: ARM, where the repacked matrices are on by default too, macOS, and the GPU
backends CUDA, Vulkan and Metal. On a GPU the encoder would run on the selected backend, and the VAD and the decoder
always run on one CPU thread.

## Known limits

- No streaming.
- A span is at most 20 s. Longer speech without an accepted end is cut at its longest pause, or at the quietest place if
  there is none, and decoding goes on with the predictor state, so a sentence continues across the cut. The 20 s, and
  the 3 s of silence that always end an utterance, come from using the published library through its API; its
  documentation does not give them. The original's texts show the 20 s cut too, but not where exactly it falls. The 3 s
  were not checked separately.
- Where a span starts after an earlier utterance ended is also an assumption: 0.2 s before the next speech. Several
  rules gave equally close texts.
- Recordings shorter than 0.25 s are padded with silence.
- Samples that are not finite or exceed 1000 (the normal range is [-1, 1]) are rejected as an invalid request.
