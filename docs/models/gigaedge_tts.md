# GigaEdge TTS

`gigaedge_tts` runs the speech synthesis part of [ai-sage/GigaEdge-Models](https://huggingface.co/ai-sage/GigaEdge-Models)
(`tts/model`, MIT): a compact Russian VITS-family voice with BERT prosody features and two built-in voices, together
with its own Russian text preparation. The reference implementation is the `vits` backend of the
[GigaEdge SDK](https://github.com/salute-developers/giga-edge-sdk) (ONNX Runtime); this port runs the same graphs on
ggml and reproduces its audio.

## What is inside

| Stage | Graph of the part | Here |
|---|---|---|
| Text preparation | C++ code of the SDK: numbers, dates, units, money, abbreviations, Latin words, stress, 'ё', homographs, pauses | the SDK's own code (MIT), see `src/community_models/gigaedge_tts/THIRD_PARTY_NOTICES.md` |
| Stress of unknown words | `text/ru/stress.onnx` (RUAccent, RoFormer, int8) | ggml, float weights dequantized at conversion |
| Homographs | `text/ru/homographs.onnx` (Silero Stress) and `homographs2.onnx` (RUAccent, int8) | ggml |
| BERT features | `bert.onnx` (first layer of ruBert-base) | ggml |
| Pause model | `pause_predictor.onnx` (convolutions + BiLSTM) | ggml + LSTM on the host |
| Text encoder and prosody labels | `text_qf0.onnx` | ggml |
| Prior and durations | `full_text.onnx` (one transformer layer, two GRUs, stochastic duration predictor) | ggml; GRUs and the spline on the host |
| Length regulator | `length_regulator.onnx` | host |
| Flow and decoder | `flow.onnx`, `decoder.onnx` (streaming windows with states) | ggml, window by window as the SDK runs them |

The two voices: `voice_1` (female) and `voice_2` (male). There is no voice cloning.

## Download

Converted GGUFs (F32 and F16, without the CC BY-SA dictionaries) are published at
[amx-community/GigaEdge-TTS-GGUF](https://huggingface.co/amx-community/GigaEdge-TTS-GGUF). The model manager installs
them into `models/GigaEdge-TTS-GGUF/`:

```bash
python3 tools/model_manager_v2.py install gigaedge_tts_f32 --models-root models   # or gigaedge_tts_f16
```

## Convert

To convert yourself:

```bash
hf download ai-sage/GigaEdge-Models --revision d73a095e41605a0c943b3058d37b63e62c77fb5f --include "tts/*" \
  --local-dir GigaEdge-Models
python tools/gguf/gigaedge_tts_convert.py GigaEdge-Models/tts/model gigaedge-tts-f32.gguf \
  --staging-dir /tmp/gigaedge-staging --converter build/bin/audiocpp_gguf --spec model_specs/gigaedge_tts.json
```

Dependencies of the converter: `numpy`, `onnx`, `safetensors`. No model code is run. `--type f16` stores the matrices
in F16 (306 → 208 MB; 2–3 % relative L2 in the audio against F32, same durations); F32 is the default.
`--no-text-models` leaves the stress and homograph models out (the text stage then uses the rules and the dictionaries
only).

### The CC BY-SA dictionaries

The part has two dictionaries under CC BY-SA 4.0: `text/ru/yo.dict` (words with 'ё') and `text/ru/morph.dict` (the
morphology used to agree numbers with nouns). **The published GGUFs do not carry them**: a GGUF that did would be an
adapted database under a share-alike license, and the GGUF is meant to stay under the permissive licenses of the rest
of the part. The runtime reads them from the original download instead: `tts/model/text/ru/` of
[ai-sage/GigaEdge-Models](https://huggingface.co/ai-sage/GigaEdge-Models/tree/main/tts/model/text/ru) (the same
`hf download` as for the conversion above). Their license is CC BY-SA 4.0, built from OpenCorpora (CC BY-SA 3.0),
Wiktionary through Kaikki, the Russian Hunspell dictionary and FrequencyWords; the authors and the changes are listed in
`tts/model/NOTICE`, the license texts in `tts/model/licenses/`. Point the session at that directory:

```bash
--session-option gigaedge_tts.text_data_path=GigaEdge-Models/tts/model/text/ru
```

Without them the text stage works in a soft mode: 'ё' comes only from the stress dictionary and `yo_extra.tsv`, and
numbers agree with nouns by the built-in tables. On 462 sentences of mixed Russian text 4 came out differently
(«спёк» → «спек», «галёрка» → «галерка», «шестидесятая» → «шестьдесят», «ста девяноста трёх» → «сто девяносто три»).
The converter never embeds them, and the runtime does not look for them inside a GGUF.

## Run

```bash
audiocpp_cli --task tts --family gigaedge_tts --model gigaedge-tts-f32.gguf --backend cpu --threads 4 \
  --text "Встреча назначена на 25 ноября в 14:30." --request-option voice_id=voice_2 \
  --session-option gigaedge_tts.text_data_path=GigaEdge-Models/tts/model/text/ru --out out.wav
```

`--mode streaming` returns the audio window by window (about 0.2 s of audio each) as it is synthesized, with the
pauses between sentences.

| Option | Where | Default | Meaning |
|---|---|---|---|
| `voice_id` | request | `voice_1` | `voice_1` (female) or `voice_2` (male) |
| `speed` | request | 1.0 | 0.25 to 4; as the SDK, letters scale by `length_scale / speed`, other symbols by `1 / speed`, and slow speech gets shorter sentences |
| `gain_db` | request | 0 | on top of the gain of the voice |
| `noise_scale`, `noise_scale_w` | request | 0.2, 0.4 (the voice) | 0 gives the same audio on every run |
| `seed` | request | 1234 | noise seed |
| `sentence_pause_ms` | request | 500 | silence after a sentence |
| `homographs` | session | `model` | `rules`: the rules and the prevailing readings only |
| `text_data_path` | session | none | the directory with `yo.dict` and `morph.dict` (see above) |
| `conv1d_direct` | session | `auto` | `off`, `scalar`, `avx2`, `avx512`: the convolution kernels (see "What is fast now") |

The output is 24 kHz mono.

### Stress marks and the text the model reads

A `+` right before a vowel in the input sets the stress of that word and wins over the dictionaries and the models
(as in RUAccent and Silero): `Я открыл гитх+аб.` and `Я открыл г+итхаб.` read with the stress where the `+` is.
`ё` written in the text is kept. The text is composed to NFC first, so `й` and `ё` written as a letter and a combining
mark, as in macOS file names, read as one letter. A Latin word is read by `english.dict` (letter and stress rules
learned from CMUdict): write it in Cyrillic with a `+` to change its reading.

With `--log`, the session prints what the text stage made of every sentence: `gigaedge_tts.normalized` (numbers and
abbreviations read out), `gigaedge_tts.stressed` (`+` before the stressed vowels), `gigaedge_tts.marked` (the input of
the acoustic model: upper-case stressed vowels, `^` pauses), and `gigaedge_tts.homograph` for every word the homograph
models were asked of, with their answers, probabilities and the reading taken.

The default tempo is that of the voice: `length_scale` 1.0 in its `voice.json` and `speed` 1.0, as in the SDK; the
durations equal the SDK's (see Validation). Use `speed` (e.g. 1.1) for faster speech.

## Validation

Reference: the SDK at commit `2b6ffad3`, its ONNX Runtime built from source, driven through `VitsTtsInterpreter`, and
an ONNX Runtime 1.20 replica of its acoustic model that writes every intermediate tensor (it reproduces the SDK audio
within 1.4e-3). Both noise scales at 0.

- **Acoustic chain, stage by stage** (`tests/gigaedge_tts/acoustic_parity_probe.cpp`, each stage on the reference input
  of that stage), 12 phrases × 2 voices, 32 sentences: BERT max |Δ| 2.4e-6, text encoder 7.9e-6, prior 2.0e-4,
  durations 2228 of 2228 equal, flow 7.1e-5, audio 2.3e-5 (relative L2 1.4e-5).
- **Text stage** (`tests/gigaedge_tts/frontend_probe.cpp`), 200 lines of mixed Russian text with numbers, dates and
  Latin words, 462 sentences: without the stress and homograph models (against the SDK without them) normalized text,
  stressed text, the acoustic input and the prosody labels are equal in 462 of 462. With the models 445 of 462: the
  rest are homograph and stress decisions near the 0.9 threshold, where the int8 models give different probabilities in
  different ONNX Runtime builds (one case: the SDK's build gives 0.453 and 0.453 for two readings in a batch and
  0.493 and 0.901 one by one, onnxruntime 1.20 from PyPI 0.442 and 0.876, this port 0.44 and 0.87).
- **End to end** through `audiocpp_cli`, 12 phrases × 2 voices: same length in all 24, correlation ≥ 0.999998,
  max |Δ| ≤ 3.6e-3 against the SDK's audio.

## Speed on the CPU

71.5 s of audio (the 12 validation phrases, `voice_1`, default noise; the second pass in one process), F32 GGUF,
wall time and real-time factor (RTF = time / 71.5 s). The SDK is the vendor's C++ SDK on ONNX Runtime, same phrases,
same machine.

| Threads | This port | SDK | Faster than the SDK | Before `conv1d_direct` |
|---|---|---|---|---|
| Xeon Gold 5412U, 1 | 5.75 s (RTF 0.080) | 9.16 s (0.128) | ×1.6 | 34.6 s (0.48) |
| Xeon Gold 5412U, 2 | 3.47 s (0.048) | 7.29 s (0.102) | ×2.1 | 20.7 s (0.29) |
| Xeon Gold 5412U, 4 | 2.18 s (0.031) | 6.45 s (0.090) | ×3.0 | 19.6 s (0.27) |
| Xeon Gold 5412U, 16 | 1.42 s (0.020) | 24.3–29.0 s (0.34–0.41) | ×17–20 | 14.9 s (0.21) |
| Xeon Gold 5412U, 1 core and 1 GB | 5.90 s (0.083), peak RSS 497 MB | 9.19 s (0.129), 486 MB | ×1.6 | |
| Ryzen 9 5950X (AVX2), 1 | 7.70 s (0.108) | 10.5 s (0.147) | ×1.4 | 26.7 s (0.37) |
| Ryzen 9 5950X (AVX2), 2 | 4.40 s (0.062) | 7.61 s (0.106) | ×1.7 | 16.7 s (0.23) |
| Ryzen 9 5950X (AVX2), 4 | 2.79 s (0.039) | 6.96 s (0.097) | ×2.5 | 11.3 s (0.16) |
| Ryzen 9 5950X (AVX2), 12 | 2.12 s (0.030) | 16.0 s (0.224) | ×7.5 | 15.5 s (0.22) |
| Ryzen 9 5950X (AVX2), 1 core and 1 GB | 7.71 s (0.108), peak RSS 501 MB | 10.7 s (0.149), 543 MB | ×1.4 | |

No GPU on either machine. The Xeon runs the AVX-512 kernel (the AVX2 kernel there: 9.64 s on 1 thread, 3.24 s on 4);
the Ryzen is a virtual machine whose cores are shared with other guests. The audio is the same as before the change: durations 2228 of 2228
equal on each voice against the ONNX Runtime replay of the SDK, audio relative L2 ≤ 3.9e-5; end to end against the
SDK's own WAVs, 12 phrases × 2 voices, same length, correlation ≥ 0.999998, log-mel L1 ≤ 5e-4.

### What is fast now

The flow, the decoder and the text-side convolutions (FFN of the text encoders, duration and pause predictors) run
through `conv1d_direct` (`src/framework/modules/conv1d_direct.cpp`), a ggml custom op: tiles of
8 output channels × 48 output samples are accumulated in registers (AVX-512: 24 zmm accumulators; AVX2: 4 × 3 ymm per
pass); the input of a tile is gathered once with the streaming state, the zero padding and the leaky ReLU before the
convolution already applied; bias, the leaky ReLU after it and the residual add are applied when the tile is stored.
The upsampling ConvTranspose1d runs in polyphase form without zero-stuffing. Weights are packed at load. The WaveNet
gate of the flow (add, tanh, sigmoid, mul) is one node with ggml's vectorized `expf`. The result does not depend on the
number of threads.

The session option `gigaedge_tts.conv1d_direct` controls it. The default `auto` uses it on a CPU session when the CPU
has AVX2+FMA or AVX-512F (checked at run time); on other backends (the op is a ggml-cpu custom op) and other CPUs the
model keeps its `ggml_conv_1d` graphs. `off` keeps those graphs on any CPU; `avx2`, `avx512` or `scalar` force one
kernel and are rejected on a non-CPU session or a CPU without that kernel. `conv1d_direct_test` compares the op with the
ggml graph it replaces on 19 shapes, 1 and 4 threads (relative L2 ≤ 4e-7 with each kernel).

### Why narrow 1-D convolutions were slow: the im2col trap

`ggml_conv_1d` is `im2col` + `mul_mat`: it copies the input into a matrix of `[T_out, IC × K]` and multiplies it with
the weights `[OC, IC × K]`. For a HiFi-GAN style decoder with narrow channels (8–128) and kernels 3–11 with dilation
1/3/5, the cost is not in the arithmetic:

- the copies: `im2col` writes `K` times the input, and the asymmetric pad of a streaming state (`ggml_pad_ext`,
  concat with the state) copies it once more before that;
- the GEMM fallback: in ggml-cpu an F32 `mul_mat` goes to the fast GEMM (tinyBLAS, the llamafile `sgemm`) only when
  `K = IC × kernel` is a multiple of 16 (AVX-512; 8 with AVX2) and the number of output samples is a multiple of 4.
  Otherwise ggml computes every output element with its own `ggml_vec_dot_f32` call: a short dot product of
  24–176 elements, mostly loop overhead. Here `K` = 24…176 and the window and text lengths vary, so most of the
  convolutions took that path.

Profile of the old graphs (perf, 1 thread, one long phrase, Xeon Gold 5412U): `im2col` 25 % of the samples,
`ggml_vec_dot_f32` 22.5 %, tinyBLAS 15.5 %, `pad` 10 %, `add` 6 %, `conv_transpose_1d` about 4 %. The arithmetic is
small: about 620 M multiply-adds per 32-frame decoder window and 320 M in the flow. After the change the convolution
kernel takes about 47 % of the samples at about 160 GFLOPS per core, close to the FMA peak, and the whole run is
×6 faster on 1–2 threads and ×9–10 on 4–16.

How to recognize it in another model: in `perf top` / `perf report` of a CPU run, `ggml_compute_forward_im2col_f32`,
`ggml_compute_forward_pad_f32` and `ggml_vec_dot_f32` (called from `ggml_compute_forward_mul_mat`, not from tinyBLAS)
near the top, with the FLOPs of the model far below what the cores can do. A quick check without a profiler: for every
`ggml_conv_1d`, is `IC × kernel` a multiple of 16 and the output length a multiple of 4? If not, it runs on
`ggml_vec_dot_f32`.

The same shapes occur in the other vocoders of the framework. `hift_vocoder` uses `conv1d_direct` when its family asks
for it (CosyVoice3: `cosyvoice3.conv1d_direct`, see [cosyvoice3.md](cosyvoice3.md)); `hifigan_vocoder`,
`bigvgan_vocoder` and `vocos_vocoder` still use `ggml_conv_1d`; moving them is left to separate changes, each with its
own audio checks.

## Known limits

- Russian only, as the model.
- The decoder runs the SDK's streaming windows (32 frames, 13 overlapping); it is still the largest part of the time
  (about half on 1 thread), then the flow and the text encoder.
- Without AVX2 (or off x86-64) and on non-CPU backends the model runs the slower `ggml_conv_1d` graphs. Only the CPU
  backend has been run end to end.
