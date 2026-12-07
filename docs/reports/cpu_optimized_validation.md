# Optimized CPU implementation validation

Measured **2026-12-06**, source **`79fdcee7dfdb0a2b0833cafeda905142b2c42a56`**. These results replace the previous long-input results. Kale Nano and Tiny are excluded.

## Results at a glance

- **21/21 task/checkpoint paths completed, 84/84 CPU requests succeeded:** one warmup and one measured request per implementation and path. All 64 generated WAVs contain finite, nonconstant audio.
- **Voice Isolator offline is slower with `optimized_v1`: 15.994 → 17.839 seconds, 11.5% slower.** Warmups show the same direction: 15.936 → 17.838 seconds. This path does not have a demonstrated performance benefit on this workload.
- Voice Isolator streaming improves from 14.330 to 13.111 seconds, an 8.5% request-time reduction.
- All five ASR paths produce exactly matching full Default/optimized transcripts and match their source transcripts after normalization.
- All English/Russian TTS and CosyVoice3 VC measured outputs match their requested/source words with Qwen3-ASR. Irodori RF differs only by `取りました` versus `とりました`, the same spoken word.
- **Irodori MF has a phrase error on both implementations**, independently confirmed by CrisperWhisper. Exact content parity is not established. CosyVoice3 VC retains the words but has low waveform cosine; speaker-identity or perceptual equivalence is not established.

## Test configuration

AMD Ryzen 9 7900X, eight threads, automatic native ISA selection (`avx512` for `optimized_v1`), BLAS disabled, Debug `build/debug`, conda `qwen3-tts`. The executable includes CUDA/Vulkan backends, but all timed model requests explicitly select CPU. No code or weights were changed during the run; no new weights were downloaded or converted.

Each model was run individually. Default ran immediately before optimized, with one warmup followed by one measured repeat in each persistent session. Measurements and quality-inference runs were sequential. Warmup and model loading are excluded from request timings.

Timing is the model’s canonical `session.wall_ms`, summed across internal chunks where needed. It is not whole-process or HTTP wall time. RTF is request time divided by generated duration for TTS, and input duration for ASR/enhancement/VC. Peak RSS is `/usr/bin/time` process maximum across loading, warmup and measurement; it is not retained memory.

Time reduction is `100 × (1 − optimized/default)`. Negative means slower. These are single measured pairs; small timing differences are not established repeatable gains.

| Executable | SHA-256 |
|---|---|
| `audiocpp_cli` | `f8fec37d88bf088a43bc541460bf2118ccf5ee9486d828f85dacaccf10dc68af` |
| `audiocpp_server` | `bec07455c60eb7e9e98433fb1b30fe3b052c7cc37af901198fbbfef4cf72d0b3` |

## Performance

Paired values are **Default / Optimized**. Audio duration is output duration for TTS and input duration for other tasks.

| Model | GGUF format | Audio seconds | Request seconds | RTF | Time reduction | Peak RSS MiB |
|---|---|---:|---:|---:|---:|---:|
| KittenTTS Mini 0.8 | F32 | 20.792 | 2.405 / 2.002 | 0.11569 / 0.09626 | 16.8% | 1779.8 / 1830.7 |
| Kitten TTS2 Mini | F32 | 14.450 | 2.699 / 2.226 | 0.18680 / 0.15403 | 17.5% | 1569.6 / 1614.2 |
| KittenTTS2 (20261021) | Q8_0 | 20.620 / 19.460 | 29.596 / 27.156 | 1.43531 / 1.39547 | 8.2% | 7243.4 / 7052.4 |
| Kokoro 82M | Q8_0 | 16.700 / 16.725 | 3.446 / 2.796 | 0.20632 / 0.16717 | 18.9% | 1918.0 / 1956.5 |
| PocketTTS English | Q8_0 | 13.360 | 1.914 / 1.328 | 0.14325 / 0.09938 | 30.6% | 773.9 / 783.9 |
| Irodori v4 Small RF | Q8_0 | 19.360 | 30.644 / 19.967 | 1.58283 / 1.03136 | 34.8% | 5365.2 / 5557.0 |
| Irodori v4.1 Small MF | Q8_0 | 19.360 | 13.405 / 8.374 | 0.69243 / 0.43254 | 37.5% | 5359.4 / 5556.0 |
| Supertonic 3 | F32/I64 | 17.721 | 2.376 / 2.153 | 0.13407 / 0.12149 | 9.4% | 759.5 / 762.7 |
| Piper Lessac Medium | F32 | 14.385 | 1.293 / 0.553 | 0.08986 / 0.03847 | 57.2% | 838.5 / 873.5 |
| Gradium Phonon 31M | Q8_0/BF16/F32 | 14.960 / 15.040 | 1.573 / 1.003 | 0.10518 / 0.06671 | 36.2% | 656.1 / 657.6 |
| GigaEdge TTS | F32 | 19.868 | 0.326 / 0.309 | 0.01641 / 0.01557 | 5.1% | 717.1 / 722.5 |
| CrisperWhisper 2.0 Large | Q8_0 | 20.792 | 5.438 / 4.043 | 0.26155 / 0.19443 | 25.7% | 2419.9 / 2423.4 |
| Moonshine Streaming Tiny | Q8_0 | 20.792 | 0.133 / 0.120 | 0.00640 / 0.00576 | 9.9% | 475.3 / 476.2 |
| GigaAM v3 E2E RNNT | F16 | 19.868 | 0.317 / 0.300 | 0.01594 / 0.01512 | 5.1% | 787.3 / 787.8 |
| GigaAM v4 RNNT | F16 | 19.868 | 0.253 / 0.241 | 0.01273 / 0.01213 | 4.7% | 802.4 / 804.0 |
| GigaAM Multilingual-v2 RNNT | Q8_0 | 20.792 | 0.714 / 0.518 | 0.03436 / 0.02493 | 27.4% | 1182.4 / 1187.8 |
| Sidon | F32 | 12.000 | 5.829 / 4.061 | 0.48574 / 0.33844 | 30.3% | 2721.1 / 2946.7 |
| Inworld Voice Isolator (offline) | F32 | 12.000 | 15.994 / 17.839 | 1.33287 / 1.48662 | -11.5% | 1220.9 / 1226.1 |
| Inworld Voice Isolator (streaming) | F32 | 12.000 | 14.330 / 13.111 | 1.19421 / 1.09257 | 8.5% | 840.9 / 845.3 |
| CosyVoice3 (voice conversion) | Q8_0 | 20.792 | 20.268 / 15.749 | 0.97481 / 0.75747 | 22.3% | 1890.5 / 1858.3 |
| CosyVoice3 (voice cloning) | Q8_0 | 18.020 / 18.300 | 29.424 / 24.595 | 1.63287 / 1.34397 | 16.4% | 3205.4 / 3192.6 |

## Inputs and model options

| Workload | Input |
|---|---|
| English TTS and CosyVoice3 cloning | One shared 48-word paragraph. |
| Irodori RF/MF | One shared 92-character Japanese passage. RF retains 40 steps; MF retains four evaluations. |
| GigaEdge TTS | One shared 46-word Russian passage. |
| English ASR and CosyVoice3 VC | The complete 20.792-second Default Kitten Mini 0.8 recording of the English paragraph. |
| GigaAM v3/v4 | The complete 19.868-second Default GigaEdge recording of the Russian passage. |
| Sidon and both Voice Isolator paths | A 12-second prefix of the English recording mixed with fixed white noise, amplitude 0.015, seed 42, without mix normalization. |

The source recordings come from the measured Default runs already counted above. The 20.792-second English clip is retained whole rather than cutting a word to meet an approximate 20-second target.

English:

> The morning train arrived beside the river as the sun appeared above the hills. We collected our bags and walked through the quiet town. Near the old bridge, a gardener showed us a broken irrigation valve. We marked its position on the map before returning to the station.

Japanese:

> 朝の列車が川沿いの駅に着くと、山の向こうから日が昇りました。私たちは荷物を持って静かな町を歩き、小さな喫茶店で朝食を取りました。午後は古い橋を渡り、庭園の花を眺めてから駅に戻りました。

Russian:

> Утренний поезд прибыл на станцию у реки, когда солнце показалось над холмами. Мы взяли сумки и пошли по тихому городу. Рядом со старым мостом садовник показал нам сломанный водопроводный кран. Мы отметили его положение на карте и вернулись на станцию, чтобы купить билеты на следующий поезд.

Generation/VC uses seed 42. Voices and model options match the previous report: checkpoint default for Mini 0.8; `en.eleanor` for TTS2 Mini; `Bruno` for larger KittenTTS2; `af_heart`/`en-us` for Kokoro; `alba` for PocketTTS; `M1` for Supertonic; the packaged speaker for Piper; the existing prepared voice for Phonon; and `voice_1` for GigaEdge. Irodori uses Japanese `no_ref=true`. GigaAM Multilingual uses the `en` hint; v3/v4 use Russian recordings. Moonshine uses offline file input; “Streaming Tiny” is its checkpoint name.

Voice Isolator explicitly uses `voice_isolator.weight_type=f32`. Its offline path uses the CLI. Its streaming checkpoint uses a persistent server per implementation, `mode=streaming`, and two sequential `POST /v1/tasks/run` calls. This exercises the streaming checkpoint and returns assembled audio; incremental transport latency/TTFA was not measured.

CosyVoice3 VC uses `assets/resources/a.wav` as target reference. Cloning uses `assets/resources/b.wav`, `template_name=zero_shot`, and its complete matching transcript:

> Some call me nature, others call me Mother Nature. I've been here for over four point five billion years, twenty-two thousand five hundred times longer than you.

## Content checks

All 26 measured TTS/VC WAVs were transcribed with local Qwen3-ASR 1.7B Q8_0 on CUDA, eight threads, explicit language hints and otherwise default offline settings. Six independent CrisperWhisper 2.0 Large Q8_0 transcriptions cover Irodori MF and both CosyVoice3 paths. These **32 quality transcriptions** are separate from the 84 CPU benchmark requests.

Scoring uses Unicode NFKC, case folding and punctuation removal. English/Russian use word errors; Japanese uses character errors with whitespace removed. Error counts below compare against the requested/source text.

| Model/path | Errors Default / Optimized | Reference units | Normalized pair errors |
|---|---:|---:|---:|
| KittenTTS Mini 0.8 | 0 / 0 | 48 words | 0 |
| Kitten TTS2 Mini | 0 / 0 | 48 words | 0 |
| KittenTTS2 (20261021) | 0 / 0 | 48 words | 0 |
| Kokoro 82M | 0 / 0 | 48 words | 0 |
| PocketTTS English | 0 / 0 | 48 words | 0 |
| Irodori v4 Small RF | 0 / 1 | 86 characters | 1 |
| Irodori v4.1 Small MF | 8 / 4 | 86 characters | 6 |
| Supertonic 3 | 0 / 0 | 48 words | 0 |
| Piper Lessac Medium | 0 / 0 | 48 words | 0 |
| Gradium Phonon 31M | 0 / 0 | 48 words | 0 |
| GigaEdge TTS | 0 / 0 | 46 words | 0 |
| CosyVoice3 (voice conversion) | 0 / 0 | 48 words | 0 |
| CosyVoice3 (voice cloning) | 0 / 0 | 48 words | 0 |

Irodori RF’s one character difference is spelling, `取りました` versus `とりました`; both have the same pronunciation.

For Irodori MF, the requested phrase is **`私たちは荷物を持って静かな町を歩き`**. Qwen3-ASR recognizes:

- Default: `私たちは兄たちはもっておお静かな町を歩き`
- Optimized: `私たちは2月は持って静かな町を歩き`

Independent CrisperWhisper similarly recognizes Default as `私たちは兄たちはもっと` and optimized as `私たちは二月はもって`. Both implementations have a phrase problem; optimized has fewer primary-ASR character errors, but the outputs are not content-identical.

Independent CrisperWhisper recovers all 48 requested/source spoken words in both CosyVoice3 paths. For Default cloning it additionally emits a `[sniff]` non-speech annotation; optimized cloning has no such annotation.

| ASR model | Full Default/optimized transcript | Errors Default / Optimized | Reference words |
|---|---|---:|---:|
| CrisperWhisper 2.0 Large | Exactly matching | 0 / 0 | 48 |
| Moonshine Streaming Tiny | Exactly matching | 0 / 0 | 48 |
| GigaAM v3 E2E RNNT | Exactly matching | 0 / 0 | 46 |
| GigaAM v4 RNNT | Exactly matching | 0 / 0 | 46 |
| GigaAM Multilingual-v2 RNNT | Exactly matching | 0 / 0 | 48 |

## Waveform comparisons

Cosine is computed only for matching sample rate, channel count and sample count, without alignment, trimming or resampling. It does not establish perceptual or speaker-identity equivalence. All warmup and measured audio outputs were also checked for finite, nonconstant samples.

| Model/path | Measured output comparison |
|---|---|
| KittenTTS Mini 0.8 | Matching shape; cosine 0.967756936290521 |
| Kitten TTS2 Mini | Matching shape; cosine 0.999443724730664 |
| KittenTTS2 (20261021) | Different output duration: 20.620 / 19.460 seconds; no sample-aligned cosine |
| Kokoro 82M | Different output duration: 16.700 / 16.725 seconds; no sample-aligned cosine |
| PocketTTS English | Matching shape; cosine 0.651118569281953 |
| Irodori v4 Small RF | Matching shape; cosine 0.923071871528821 |
| Irodori v4.1 Small MF | Matching shape; cosine 0.856697946752381 |
| Supertonic 3 | Matching shape; cosine 0.999999996404892 |
| Piper Lessac Medium | Matching shape; cosine 0.999999999534965 |
| Gradium Phonon 31M | Different output duration: 14.960 / 15.040 seconds; no sample-aligned cosine |
| GigaEdge TTS | Matching shape; cosine 0.999999409321756 |
| Sidon | Matching shape; cosine 0.999999998865328 |
| Inworld Voice Isolator (offline) | Matching shape; cosine 0.999999999998063 |
| Inworld Voice Isolator (streaming) | Matching shape; cosine 0.999999999465055 |
| CosyVoice3 (voice conversion) | Matching shape; cosine 0.147494336921576 |
| CosyVoice3 (voice cloning) | Different output duration: 18.020 / 18.300 seconds; no sample-aligned cosine |

The enhancement paths closely match Default numerically. CosyVoice3 VC has cosine approximately 0.1475 despite retaining all source words with both recognizers. That clears the observed text-retention check, not voice-identity or waveform parity.

## Checkpoints and evidence

All model inference uses existing local GGUFs. Phonon’s prepared voice is a conditioning sidecar. Supertonic’s filename contains `q8_0`, but its inspected stored tensors are F32/I64. Mini 0.8 and Piper use their original filenames containing F32 weights; filenames were not rewritten for this run.

| Model/path | GGUF filename passed to the executable |
|---|---|
| KittenTTS Mini 0.8 | `kitten-tts-mini-0.8-orig.gguf` |
| Kitten TTS2 Mini | `kitten-tts-2-mini-f32.gguf` |
| KittenTTS2 (20261021) | `kitten-tts2-20261021-q8_0.gguf` |
| Kokoro 82M | `kokoro-82m-q8_0.gguf` |
| PocketTTS English | `pocket-tts-english-q8_0.gguf` |
| Irodori v4 Small RF | `irodori-tts-v4-small-q8_0.gguf` |
| Irodori v4.1 Small MF | `irodori-tts-v4.1-small-mf-q8_0.gguf` |
| Supertonic 3 | `supertonic-3-q8_0.gguf` |
| Piper Lessac Medium | `piper-en-us-lessac-medium-orig.gguf` |
| Gradium Phonon 31M | `phonon-31m-en-q8_0.gguf` |
| GigaEdge TTS | `gigaedge-tts-f32.gguf` |
| CrisperWhisper 2.0 Large | `crisperwhisper-2-large-q8_0.gguf` |
| Moonshine Streaming Tiny | `moonshine-streaming-tiny-q8_0.gguf` |
| GigaAM v3 E2E RNNT | `gigaam-v3-e2e-rnnt-f16.gguf` |
| GigaAM v4 RNNT | `gigaam-v4-rnnt-f16.gguf` |
| GigaAM Multilingual-v2 RNNT | `gigaam-multilingual-v2-rnnt-q8_0.gguf` |
| Sidon | `sidon-v0.1-f32.gguf` |
| Inworld Voice Isolator (offline) | `voice-isolator-offline-f32.gguf` |
| Inworld Voice Isolator (streaming) | `voice-isolator-realtime-f32.gguf` |
| CosyVoice3 (voice conversion) | `cosyvoice3-q8_0.gguf` |
| CosyVoice3 (voice cloning) | `cosyvoice3-q8_0.gguf` |

Run artifacts: [cpu-short-ab-20261206](../../build/logs/cpu-short-ab-20261206/).

- [Consolidated results](../../build/logs/cpu-short-ab-20261206/results.json): per-request times, RTF, peak RSS, WAV properties, transcript errors and binary hashes.
- [Workload definitions](../../build/logs/cpu-short-ab-20261206/workloads.json): exact families, model paths and request JSON paths.
- [Shared input texts](../../build/logs/cpu-short-ab-20261206/texts.json).
- CLI command lines are recorded in each `<model>-<implementation>.rss` file. Logs retain `session.wall_ms` and implementation-selection messages.
- Streaming server configs, HTTP request/response JSONs and decoded WAVs are retained under the same run directory. Both test servers were stopped.
- The replaced report is preserved locally as `previous-report.md`; none of its performance numbers are used in this report.

This run changes no production code, model settings, weights or tracked tests. It is one short representative workload per listed path, not a long-form or varied-shape lifecycle sweep.
