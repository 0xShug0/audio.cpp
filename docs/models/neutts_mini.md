# NeuTTS Mini 1

[NeuTTS Mini 1](https://huggingface.co/neuphonic/neutts-mini-1) synthesizes speech in nine languages using a built-in voice or a recording and its transcript.

| Field | Value |
|---|---|
| Family | `neutts_mini` |
| Tasks | `tts`, `clon` |
| Modes | `offline`, `streaming` |
| Languages | `en`, `de`, `es`, `fr`, `it`, `ja`, `ko`, `pt`, `zh` |
| Output | Mono 24 kHz audio |

## Weights

The [Q8_0 package](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/main/NeuTTS-Mini-1-GGUF) includes 22 voices, the voice encoder and pronunciation dictionaries in one GGUF.

```bash
python3 tools/model_manager_v2.py install neutts_mini_q8_0 --models-root models
```

## Quick Start

```bash
audiocpp_cli --task tts --family neutts_mini \
  --model models/NeuTTS-Mini-1-GGUF/neutts-mini-1-q8_0.gguf \
  --backend cpu --voice-id amelia --text "Welcome to the show." \
  --out speech.wav --log
```

For voice cloning, replace `reference.wav` and the transcript with your own matching pair.

```bash
audiocpp_cli --task clon --family neutts_mini \
  --model models/NeuTTS-Mini-1-GGUF/neutts-mini-1-q8_0.gguf \
  --backend cpu --language en --voice-ref reference.wav \
  --reference-text "The morning train arrived beside the river." \
  --text "Welcome to the show." --out clone.wav --log
```

Add `--mode streaming` to either command to receive audio during synthesis.

## Request Options (use with `--request-option`)

| Option | Default | Meaning |
|---|---|---|
| `voice_id` | Language default | Select a [built-in voice](../../model_specs/neutts_mini.json) with `--voice-id`. English defaults to `amelia`. |
| `language` | Voice language or `en` | Set the target language with `--language`. Cloning defaults to English. |
| `reference_text` | Required for cloning | Transcript of the recording passed to `--voice-ref`. Use `--reference-text`. |
| `seed` | Random | Sampling seed. |
| `text_chunk_size` | `240` | Maximum Unicode code points per chunk, from 32 to 400. |
| `text_chunk_mode` | `default` | Choose `default`, `tag_aware`, `japanese` or `endline`. |

## Session Options (use with `--session-option`)

| Option | Default | Meaning |
|---|---|---|
| `neutts_mini.voice_cache_slots` | `4` | Number of voice references to cache across requests. Set to `0` to disable reuse. |

## Limitations

For Chinese and Japanese, provide ordinary written text for both synthesis
and the cloning transcript. Word timestamps use numbered pinyin or kana.
Japanese uses IPADIC, so readings and word boundaries can differ from
upstream Open JTalk.

If you converted the model without pronunciation dictionaries, download the current package or reconvert before using Chinese or Japanese.

## Conversion

To convert a local [NeuTTS Mini 1 snapshot](https://huggingface.co/neuphonic/neutts-mini-1),
keep the original three GGUFs, voices and license files together. The converter
preserves the original tensor precision. Install the Python conversion dependencies
and supply the [MeCab IPADIC source directory](https://github.com/taku910/mecab/tree/master/mecab-ipadic)
containing the CSV files and matrix.def. The converted package is self-contained.

```bash
python3 -m pip install gguf jieba==0.42.1 pypinyin==0.55.0 pypinyin-dict==0.9.0
python3 tools/gguf/neutts_mini_convert.py --source /path/to/neutts-mini-1 \
  --ipadic /path/to/mecab-ipadic \
  --output models/NeuTTS-Mini-1-GGUF/neutts-mini-1-q8_0.gguf --log
```

## License

The weights use the [NeuTTS Open License 1.1](https://huggingface.co/neuphonic/neutts-mini-1/blob/main/LICENSE). See [model licenses](../model_licenses.md) for commercial use conditions and component licenses.
