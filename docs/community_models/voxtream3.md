# VoXtream3

[VoXtream3](https://huggingface.co/herimor/voxtream3) clones a voice from a short recording without a reference transcript.

| Field | Value |
| --- | --- |
| Family | `voxtream3` (experimental community model) |
| Tasks | `clon`, `tts` |
| Modes | `offline`, `streaming` |
| Languages | 12 with text input, 80 with supplied IPA |
| Voice input | Required reference WAV, 1–30 seconds |
| Output | Mono 24 kHz audio |

## Weights

Download one self-contained GGUF from [VoXtream3-GGUF](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/main/VoXtream3-GGUF).
The [model spec](../../model_specs/voxtream3.json) defaults to Q8_0. F16 and native weights are also available.

## Quick Start

```bash
audiocpp_cli --family voxtream3 --task clon --backend cuda \
  --model models/VoXtream3-GGUF/voxtream3-q8_0.gguf \
  --voice-ref reference.wav --language en \
  --text "The morning train arrived beside the river." \
  --seed 104729 --out speech.wav --log
```

Use `--backend cpu` or `--backend vulkan` for other backends. Add `--mode streaming` to receive audio during generation.

## Languages and Phonemes

Select the language with `--language`. The default is English. Language detection is unavailable.

| Text input | Language codes |
| --- | --- |
| English, Latin American Spanish, Italian, Turkish | `en`, `es`, `it`, `tr` |
| German, Dutch, Hungarian, Hindi | `de`, `nl`, `hu`, `hi` |
| Czech, French, Mandarin, Japanese | `cs`, `fr`, `cmn` (or `zh`), `ja` |

For the other 68 languages, supply IPA in `phonemes`. You can also use it to override pronunciation in any supported language.
Keep the original text in `--text`. Separate phonemes with pipes and words with spaces. List entries form one utterance.

To say “Bonjour”, replace the language and text arguments in the example above with the following flags.

```bash
--language fr --text 'Bonjour.' --request-option 'phonemes=["b|ɔ̃|ʒ|ˈu|ʁ."]'
```

## Request Options (use with `--request-option`)

| Option | Default | Meaning |
|---|---|---|
| `language` | `en` | Select the [text language](#languages-and-phonemes) with `--language`. |
| `seed` | Random | Set the semantic sampler seed with `--seed`. |
| `temperature` | `0.9` | Sampling temperature. Set to `0` for greedy decoding. |
| `top_k` | `50` | Audio-token candidate limit. |
| `top_p` | `0.9` | State-sampling probability mass, in `(0, 1]`. |
| `guidance_scale` | `2` | Semantic classifier-free guidance. |
| `acoustic_guidance_scale` | `2` | Acoustic code guidance. |
| `mog_guidance_scale` | `2` | Continuous acoustic-head guidance. |
| `speaking_rate` | `0` | Target syllables per second. Zero disables rate guidance. Calibration covers 2–6. |
| `duration_sec` | `300` | Maximum generated duration, in `(0, 300]` seconds. |
| `normalize_reference` | `true` | Normalize reference loudness before extracting conditioning. |
| `phonemes` | omitted | List of IPA chunks that replaces built-in text processing. Required outside the twelve built-in languages. |

## Session Options (use with `--session-option`)

| Option | Default | Meaning |
|---|---|---|
| `voxtream3.weight_type` | `native` | Keep package precision or select `f32`, `f16` or `q8_0`. |
| `voxtream3.voice_cache_slots` | `4` | Number of reference voices to cache. Set to `0` to disable reuse. |

## Streaming

The CLI and HTTP speech endpoint accept complete text and can stream audio in 80 ms packets.
The [C++ streaming interface](../../include/engine/framework/runtime/session.h) also accepts text as it arrives.

1. Call `start_stream(request)` with the reference voice and leave `request.text_input` unset.
2. Send complete words or phrases with `process_text_chunk()`. Drain `next_stream_event()` until it returns no event.
3. Mark the last chunk with `final=true` or send `process_text_chunk({}, {}, true)`. Drain the remaining events and call `finish_stream()` for the complete audio.

Set `Transcript.language` per chunk to switch languages. You can change `speaking_rate` midstream or supply `phonemes` as a JSON array string for the current chunk.
Call `reset()` to discard an unfinished utterance.

## Limitations

- Generation stops at `duration_sec` (up to 300 seconds). Longer passages may be truncated. The input limit is 6,000 phoneme rows.
- Built-in pronunciation is best effort. Mandarin tones, number readings, Japanese counters and word boundaries, can differ from upstream.
- Slow text delivery can delay audible speech. Send an opening phrase when available.

## Conversion

Download `model.safetensors`, `config.json` and `phoneme_vocab.json` from
[herimor/voxtream3](https://huggingface.co/herimor/voxtream3). Also obtain the
original Mimi `tokenizer-e351c8d8-checkpoint125.safetensors` from
[kyutai/moshiko-pytorch-bf16](https://huggingface.co/kyutai/moshiko-pytorch-bf16)
and the [ReDimNet2 B3 checkpoint](https://github.com/PalabraAI/redimnet2/releases/download/v1.0.0/b3-vb2+vox2+cnc2_v0-lm.pt).
Build `audiocpp_gguf` and install PyTorch, safetensors, pypinyin and jieba for conversion.
Use the [MeCab IPADIC source directory](https://github.com/taku910/mecab/tree/master/mecab-ipadic) containing the CSV files and `matrix.def`.

```bash
python tools/gguf/voxtream3_convert.py \
  --model-dir /path/to/original-voxtream3 \
  --mimi /path/to/tokenizer-e351c8d8-checkpoint125.safetensors \
  --speaker /path/to/b3-vb2+vox2+cnc2_v0-lm.pt \
  --espeak-data /path/to/espeak-ng-data \
  --ipadic /path/to/mecab-ipadic \
  --type native --output /path/to/voxtream3-native.gguf
```

Use `--type native` to preserve checkpoint precision. Other conversion options are `f32`, `f16` and `q8_0`.

## License

The original weights use CC BY-NC 4.0. See [model licenses](../model_licenses.md) for bundled components.
