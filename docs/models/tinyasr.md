# TinyASR

Offline speech recognition with punctuation and capital letters for 23 languages, in 12 separate models ("packs") of 1 to
4 languages and 63M parameters each, from
[TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR). This port was written from the published weight files, their configuration, icefall's Zipformer2 (Apache-2.0) and the texts that the
published recognizer writes; it contains no code of the TinyASR library, which is GPL.

| Field | Value |
|---|---|
| Family | `tinyasr` |
| Task | `asr` |
| Mode | `offline` |
| Languages | `ar`, `az`, `cs`, `de`, `en`, `es`, `fa`, `fr`, `hi`, `id`, `it`, `km`, `mr`, `ms`, `pl`, `pt`, `ru`, `sk`, `tr`, `uk`, `ur`, `uz`, `zh`, see [packs](#packs); must be given, the model does not detect it |
| Input | Any sample rate and channel count; recognized on 16 kHz mono |
| Output | Text, utterance segments (`--segments-out`), word times (`--words-out` with `return_timestamps=true`) |
| Status | Experimental |

The pipeline: Silero VAD (weights included in the GGUF) finds speech, a Zipformer2 encoder with a language embedding
reads each span as a whole, and a transducer writes the text. In the packs `en-ru-uk` and `en-es-it-pt` an
end-of-utterance head decides at every pause of 0.48 s or more whether the utterance ends there. If not, the span grows
to the next pause and is encoded again. The other packs have no such head, and only a pause of 3 s ends an utterance. In
the packs with `en` the other languages can also use the English part of the vocabulary.

## Packs

| Pack | Languages (`language`) | `q4_0` | Decoder |
|---|---|---:|---|
| `ar` | `ar`; also `ar-EG`, `ar-Levantine`, `ar-Gulf`, `ar-IQ`, `ar-MA`, `ar-DZ`, `ar-TN`, `ar-LY`, `ar-SD`, `ar-YE`, `ar-MR` | 52.7 MB | LSTM, durations, language vector |
| `en-es-it-pt` | `en`, `es`, `it`, `pt` | 41.3 MB | end-of-utterance head |
| `en-fa` | `en`, `fa` | 38.9 MB | |
| `en-km` | `en`, `km` | 38.9 MB | |
| `en-ru-uk` | `en`, `ru`, `uk` | 42.7 MB | LSTM, durations, end-of-utterance head |
| `fr-de` | `fr`, `de` | 41.4 MB | LSTM, durations |
| `hi-mr-ur` | `hi`, `mr` (English words may come in Latin letters), `hi-Deva`, `mr-Deva` (Devanagari only), `ur` | 47.7 MB | LSTM, durations, language vector |
| `id-ms` | `id`, `ms` | 41.4 MB | LSTM, durations, language vector |
| `pl-cs-sk` | `pl`, `cs`, `sk` | 44.3 MB | LSTM, durations, language vector |
| `tr-az` | `tr`, `az` | 41.4 MB | LSTM, durations, language vector |
| `uz` | `uz` (`uz-Latn`), `uz-Latin-Russian`, `uz-Cyrl`, `en` | 43.7 MB | LSTM, durations |
| `zh` | `zh` (`zh-Hans`), `zh-Hant` | 55.0 MB | LSTM, durations, language vector |

A pack without durations is a plain transducer: a token stays at its frame, a blank moves on by one.

**Not supported:** the 26 other packs of the repository. They have another encoder, Zapformer, which this port does not
implement: `am`, `be`, `bg-sr-hr-bs-sl-mk`, `bn`, `el`, `fa`, `gu-bn-pa-si-or-as`, `he`, `hu-fi-et`, `ja`, `ka-hy`,
`kk-ky`, `ko`, `ku`, `lt-lv`, `mn`, `my`, `nl-sv-no-da-is-af`, `ro-sq`, `ta-te-kn-ml`, `tg`, `th-lo`, `tk`, `tt-ba`, `vi`,
`yue`. The language detector (`tinylid`) and the punctuation model (`tinypar`) of the repository are not used either.

## License of the weights

The weights are **GPL-3.0-or-later**, also after conversion to GGUF. They are not part of audio.cpp, and can be downloaded as
[community GGUF packages](https://huggingface.co/amx-community/TinyASR-GGUF) or converted locally. The Silero VAD weights are MIT. The converter writes both licenses, the
revision and the SHA-256 of the source files into the GGUF.

## Convert

The model repository holds the input files of every pack: `models/<pack>.tzf.gz` and the common Silero VAD. The port was written for revision
`7a22af6ecb5b28aab96afb92be6b528b079a4d7d`; the converter knows the SHA-256 sums of the 12 packs and warns about files with
other contents.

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

The types, with the sizes of `en-ru-uk`:

| Type | Size | Contents |
|---|---:|---|
| `q4_0` | 42.7 MB | The published 4-bit values, repacked without another quantization; tensors that do not fit ggml's blocks are Q8_0 or F16 |
| `q8_0` | 71.8 MB | The same values quantized again to 8 bits; gives no better texts than `q4_0`; slightly faster with `--backend-impl optimized_v1` on a Xeon with AMX, slower on a Ryzen |
| `f16` | 129.8 MB | The same values as F16 |
| `f32` | 254.4 MB | The same values as F32 |

A GGUF carries the model spec of the version that wrote it, and with it the list of session options. Files made before
`tinyasr.cpu_repack` and `tinyasr.pipeline_overlap` still load and use both by default, but reject the two options as
unknown: download or convert the file again to set them.

The conversion is reproducible. With the embedded model spec of this version the `en-ru-uk` files have these SHA-256 hashes; a
change to `model_specs/tinyasr.json` changes them:

| Type | SHA-256 |
|---|---|
| `q4_0` | `fa6d7c140a25c94cab5e18c03753485dd247c9e77c0331978b0a4a6e646ae3ae` |
| `q8_0` | `dcbb65d15177ccb2b33250833973af3ffb9d6509e86f28d3691975d9318d8172` |
| `f16` | `6285dc7ba742a81c9859321609b5b4b2ded8ee2ef776cd0f35b6558c70b500bf` |
| `f32` | `122bd6e8940f8a0df34d405a68364c563ae834f6b102a127a9d632618bc707d8` |

`--checkpoint checkpoints/float32/en-ru-uk/model.safetensors` takes the published float32 checkpoint instead of the
4-bit values. See [accuracy](#accuracy) before using it.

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
| `language` | required | A language of the [pack](#packs); region suffixes such as `uk-UA` are accepted |
| `num_beams` | `4` | Beam width of the transducer search, 1 to 16; `1` is greedy decoding |
| `return_timestamps` | `false` | Word times from the token frames, in steps of 40 ms |

| Session option | Default | Meaning |
|---|---|---|
| `tinyasr.encoder_kernels` | `auto` | Fused CPU kernels of the encoder: `exact` gives the same bits as the ggml graph with the same `cpu_repack` on x86-64, `avx2` computes the activations approximately and is faster (see [accuracy](#accuracy)), `off` keeps the ggml graph. `auto` is `exact` on an x86-64 CPU, `avx2` there with `--backend-impl optimized_v1`, and `off` on ARM, macOS, other backends and in MSVC builds. A version that cannot run is an error |
| `tinyasr.cpu_repack` | `true` | On the CPU, keeps the quantized matrices of the encoder in the layouts of faster kernels: ggml's `CPU_REPACK` buffer (`Q4_0` on x86 with AVX2, `Q4_0` and `Q8_0` on ARM), its AMX buffer (both types) where the build and the CPU have it, and for `Q8_0` with `--backend-impl optimized_v1` and AVX-512 VNNI the packing of that implementation. They round differently, see [accuracy](#accuracy); `false` gives the texts of the ordinary matrices |
| `tinyasr.pipeline_overlap` | `auto` | `auto` decodes a span on one of the threads while the others encode the next one, on a CPU session with at least 4 threads, with `num_beams` of 3 or more and when the recording has more than one span; `off` does one after the other. The results are the same |

## Accuracy

On the FLEURS test sets the port is level with the published TinyASR recognizer: in none of the 23 languages does the 95 %
interval of the difference leave out zero, and 56 to 86 % of the texts are the same to the character. WER in percent (CER for
`km` and `zh`) with `q4_0` and 4 beams:

| Test set | WER |
|---|---|
| Full | `en` 7.5, `ru` 6.0, `uk` 6.7, `ar` 5.9, `hi` 12.1, `mr` 20.6, `ur` 14.0, `km` 8.5 |
| 120 random clips, rough values | `az` 9.5, `cs` 8.0, `de` 7.1, `es` 4.6, `fa` 9.4, `fr` 9.4, `id` 6.6, `it` 4.1, `ms` 9.2, `pl` 7.7, `pt` 7.7, `sk` 5.5, `tr` 8.0, `uz` 11.2, `zh` 6.9 |

- **File type:** in `en-ru-uk`, `q4_0` is as accurate as `q8_0`, `f16` and `f32`, and the files with the published 4-bit
  values are closer to the original than the float32 checkpoint, so there is little reason to use `--checkpoint`.
- **Beams:** one beam instead of four raises the WER of `en-ru-uk` by 0.2 to 0.4 points.
- **Against Whisper large-v3:** on 60 clips each, TinyASR makes fewer errors in `ar`, `hi`, `mr` and `ur`. For the large
  European languages the TinyASR authors' own benchmark says the opposite.
- **Rounding:** the repacked matrices and `--backend-impl optimized_v1` round differently. This changes a word here and there
  in 4 to 11 % of the texts and does not change the WER. `tinyasr.cpu_repack=false` with `tinyasr.encoder_kernels=exact`
  gives the texts of the plain ggml graph.
- A repeated request returns the same text, segments and word times, in any order of requests and with any number of threads.

## Speed and memory

RTF of 15 short clips / one file of 5 minutes, `q4_0`, 4 beams:

| CPU | `--backend-impl` | 1 thread | 4 threads | 8 threads |
|---|---|---:|---:|---:|
| AMD Ryzen 9 5950X | default | 0.046 / 0.039 | 0.020 / 0.016 | 0.017 / 0.012 |
| | `optimized_v1` | 0.037 / 0.031 | 0.017 / 0.013 | 0.016 / 0.011 |
| Intel Xeon Gold 5412U (AMX) | default | 0.051 / 0.044 | 0.024 / 0.018 | 0.019 / 0.013 |
| | `optimized_v1` | 0.033 / 0.029 | 0.019 / 0.014 | 0.017 / 0.011 |

- **CPU:** `--backend-impl optimized_v1` with 4 to 8 threads is the fastest choice on x86-64. The VAD and the decoder run on
  one thread and limit the gain from more.
- **CUDA and Metal:** only the encoder runs there. With an RTX 5060 Ti the RTF of the 5 minutes is 0.015, against 0.0185 on 8
  threads of its CPU, and one short file in a new process is slower than on the CPU. On an Apple M1, 4 CPU threads (0.0145)
  are faster than Metal (0.0159); that build used `-DENGINE_ENABLE_OPENMP=OFF -DGGML_OPENMP=OFF -DGGML_METAL=ON`.
- **Memory:** the peak RSS was 194 to 235 MB in the CPU runs of the table. It grows with the length of the recording, to
  494 MB for 25 minutes.
- **Not measured:** Vulkan, ARM CPUs other than the M1, and the packs other than `en-ru-uk`, `hi-mr-ur` and `en-km` on a GPU.

All tables, their conditions and the comparison of the options are in the
[test notes](../../tests/tinyasr/README.md#accuracy).

## Known limits

- No streaming.
- A span is at most 20 s. Longer speech without an accepted end is cut at its longest pause, or at the quietest place if
  there is none, and decoding goes on with the predictor state, so a sentence continues across the cut. The 20 s, and
  the 3 s of silence that always end an utterance, come from using the published library through its API; its
  documentation does not give them. The original's texts show the 20 s cut too, but not where exactly it falls. The 3 s
  were checked with recordings joined by silences of different lengths.
- Where a span starts after an earlier utterance ended is also an assumption: 0.2 s before the next speech. Several
  rules gave equally close texts.
- Recordings shorter than 0.25 s are padded with silence.
- Samples that are not finite or exceed 1000 (the normal range is [-1, 1]) are rejected as an invalid request.
