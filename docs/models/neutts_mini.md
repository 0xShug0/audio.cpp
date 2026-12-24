# NeuTTS Mini 1

NeuTTS Mini 1 supports multilingual speech synthesis and voice cloning at
24 kHz. The Q8_0 GGUF includes the backbone, decoder, voice encoder, text
tokenizer, 22 built-in voices and pronunciation dictionaries. Reconvert packages
created without the dictionaries before using Chinese or Japanese.

## Prepare the model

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

## Speech synthesis

```bash
audiocpp_cli --task tts --family neutts_mini \
  --model models/NeuTTS-Mini-1-GGUF/neutts-mini-1-q8_0.gguf \
  --backend cpu --voice-id amelia --text "Welcome to the show." \
  --out speech.wav --log
```

Use `--mode streaming` for incremental output. The [model spec](../../model_specs/neutts_mini.json)
lists the available speakers, languages and chunking controls.

For Chinese and Japanese, provide ordinary written text for both synthesis
and the cloning transcript. Word timestamps use numbered pinyin or kana.
Japanese uses IPADIC, so readings and word boundaries can differ from
upstream Open JTalk.
