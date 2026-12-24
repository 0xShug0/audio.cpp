# NeuTTS Mini 1

NeuTTS Mini 1 supports multilingual speech synthesis and voice cloning at
24 kHz. The Q8_0 GGUF includes the backbone, decoder, voice encoder, text
tokenizer and 22 built-in voices.

## Prepare the model

To convert a local [NeuTTS Mini 1 snapshot](https://huggingface.co/neuphonic/neutts-mini-1),
keep the original three GGUFs, voices and license files together. The converter
preserves the original tensor precision.

```bash
python3 tools/gguf/neutts_mini_convert.py --source /path/to/neutts-mini-1 \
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
