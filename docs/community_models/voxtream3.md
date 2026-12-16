# VoXtream3

[VoXtream3](https://huggingface.co/herimor/voxtream3) is a phoneme-aligned,
zero-shot streaming speech model. The native implementation includes its temporal
and depth transformers, continuous MoG acoustic head, ReDimNet2 speaker encoder
and Mimi codec. Output is mono 24 kHz audio. No Python runtime is needed after
conversion.

## GGUF packages

This community model is experimental. [VoXtream3-GGUF](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/main/VoXtream3-GGUF)
includes Q8_0 (default), F16 and native weights. Each package is self-contained.

## Convert the original checkpoints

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

The converter embeds the model, codec, speaker encoder, vocabulary, configuration,
model spec, eSpeak data, pinyin, Jieba and IPADIC dictionaries
into one GGUF. It does not consume the upstream GGUF
files. `native` preserves checkpoint tensor storage; `f32`, `f16` and `q8_0` are
also conversion choices. Quantized conversion does not imply quality validation
of every quantization choice.

## Generate speech

Use a clean reference voice recording. A transcript is not required.

```bash
audiocpp_cli --family voxtream3 --task clon --backend cuda \
  --model /path/to/voxtream3-native.gguf \
  --voice-ref /path/to/reference.wav --language en \
  --text "The morning train arrived beside the river." \
  --seed 104729 --threads 8 --out speech.wav --log
```

Add `--mode streaming` to emit audio during generation. `tts` also accepts
reference conditioning. CPU and Vulkan use `--backend cpu` and `--backend vulkan`.
The standard server speech endpoint supports complete-text offline WAV output
and audio streaming. Text-input streaming is a separate C++ interface described
below.

Long text is generated in one continuous session with rolling transformer and
codec state. `duration_sec` limits generation to at most 300 seconds; reaching
that limit can truncate the requested text. The text budget is 6,000 phoneme
rows. Reference audio must be 1–30 seconds.

## Options

Use request options with `--request-option NAME=VALUE`:

| Option | Default | Meaning |
|---|---|---|
| `temperature` | `0.9` | Non-negative sampling temperature; zero selects the maximum. |
| `top_k` | `50` | Audio-token candidate limit. |
| `top_p` | `0.9` | State-sampling probability mass, in `(0, 1]`. |
| `guidance_scale` | `2` | Semantic classifier-free guidance. |
| `acoustic_guidance_scale` | `2` | Acoustic code guidance. |
| `mog_guidance_scale` | `2` | Continuous acoustic-head guidance. |
| `speaking_rate` | `0` | Target syllables per second; zero disables rate guidance. Calibration covers 2–6. |
| `duration_sec` | `300` | Maximum generated duration, in `(0, 300]` seconds. |
| `normalize_reference` | `true` | Normalize reference loudness before extracting conditioning. |
| `phonemes` | omitted | List of IPA chunks that replaces built-in text processing. Required outside the twelve built-in languages. |

`--seed` sets the unsigned 32-bit sampling seed. `--language` selects the language.
Session options are `voxtream3.weight_type` (default `native`) and
`voxtream3.voice_cache_slots` (default `4`; zero disables conditioning reuse).

## Incremental text and live controls

A streaming C++ session additionally implements
`engine::runtime::ITextStreamingVoiceTaskSession`. Discover it with `dynamic_cast`
from the created task session. Call `start_text_stream()` with reference audio,
then `append_text()` with complete words or word-boundary chunks.

Drain `next_text_stream_event()` after each append. While the phoneme encoder
can still revise the current position, the generator takes one step per
new batch of phonemes and then asks for more text. A step can produce no
packet because the codec has a one-frame delay. If words arrive slowly,
this can delay audible speech. Send an opening phrase when available.

A null event means more text is needed or final input has drained. Always
append with `final=true` at the end, drain until null, then call
`finish_text_stream()` for the complete audio. On CUDA, incremental input
uses PyTorch-style sampling over ranked candidates. A seed does not guarantee
identical results across backends or different text arrival patterns.

`reset_text_stream()` discards the current utterance while retaining the voice
conditioning cache.

Each text chunk carries its language in `Transcript.language`, allowing language
switches within an utterance. The append-options map accepts `speaking_rate`
and `phonemes`. Supply `phonemes` as a JSON array string for each chunk that
needs it. Later chunks do not inherit it. Other controls are fixed when the
stream starts. Audio packets contain 1,920 samples (80 ms). The CLI and HTTP
speech endpoint currently accept the whole text; they do not expose word-input
transport. See [the incremental streaming test](../../tests/voxtream3/test_voxtream3.cpp) for a complete native
caller.

## Language frontend scope

Use normal text with English (`en`, default), Spanish (`es`, Latin American),
Italian (`it`), Turkish (`tr`), German (`de`), Dutch (`nl`), Hungarian (`hu`),
Hindi (`hi`), Czech (`cs`) and French (`fr`, France). Select the language
explicitly with `--language`. Native text support is best effort. English uses
the shared English normalizer. For the nine other eSpeak languages, shared TN handles
digits and thousands grouping before eSpeak reads the numbers in context.
Czech also uses the shared cardinal reader for standalone integers. VoXtream3
keeps one word boundary per written number.

Mandarin (`--language cmn` or `zh`) uses shared Chinese normalization, pinyin,
Jieba segmentation and tone sandhi. Japanese (`--language ja`) uses shared
Japanese normalization, IPADIC and kana conversion. Both load their dictionaries
on first use. Mandarin tones, erhua and numeric expressions can
differ from upstream. Japanese uses IPADIC and may differ from Open JTalk
on counters, word boundaries and vowel devoicing.

For any of the 80 checkpoint languages, you can supply IPA matching the checkpoint vocabulary in `phonemes`. Keep
the original text in `--text`. Each nonempty list entry contains one or more
words. Separate phonemes with pipes and words with spaces. The model joins
entries at word boundaries and synthesizes them as one utterance.

For example, to say “Bonjour” in French, use these arguments in the example above.

```bash
--language fr --text 'Bonjour.' --request-option 'phonemes=["b|ɔ̃|ʒ|ˈu|ʁ."]'
```

In C++, use `request.option_arrays["phonemes"]` for the list. The other 68
languages require phonemes. The runtime does not detect the language
of the text.
