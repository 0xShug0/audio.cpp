# mesm-tts

[mesm-tts](https://huggingface.co/mesmertech/mesm-tts) synthesizes English speech using compact models distilled from Kokoro-82M and Phonon-31M. Each voice or variant has its own GGUF.

| Field | Value |
|---|---|
| Family | `mesm_tts` (experimental community model) |
| Task | `tts` |
| Mode | `offline` |
| Language | English |
| Voices | Three Heart variants and nine Phonon voices |
| Output | Mono 24 kHz audio |

## Weights

[Convert a supported export](#conversion) locally. The model manager does not offer prebuilt packages. The examples use the Trevor voice. Inference runs without Python or ONNX Runtime.

## Quick Start

For text input, install eSpeak NG if your build does not bundle it. On Debian or Ubuntu, run `sudo apt install espeak-ng libespeak-ng1`. For a custom installation, set `AUDIOCPP_ESPEAK_LIBRARY` and `AUDIOCPP_ESPEAK_DATA`.

```bash
audiocpp_cli --task tts --family mesm_tts \
  --model models/mesm-tts/mesm-phonon-trevor-f32.gguf \
  --backend cpu --text "The quick brown fox jumps over the lazy dog." \
  --out trevor.wav --log
```

Text is split into sentences and then into chunks of up to 500 phoneme code points. To bypass phonemization and chunking, supply a list of Misaki phoneme strings.

```bash
audiocpp_cli --task tts --family mesm_tts \
  --model models/mesm-tts/mesm-phonon-trevor-f32.gguf --backend cpu \
  --request-option 'phonemes=["hɛl oʊ wɜɹld"]' --out out.wav --log
```

## Voices

Choose a voice by loading its GGUF. The package applies the voice gain automatically. Phonon packages also include the silence and fade settings for joining sentences.

| Phonon voice | Gender and accent | Character | Gain |
|---|---|---|---:|
| bryony | female, UK | Warm — full, mid-range, brisk | +0.1 dB |
| edwin | male, UK | Crisp — efficient, firm articulation | −1.8 dB |
| everly | female, US | Soft — rounded, gentle phrase lifts | +1.7 dB |
| hadley | female, US | Calm — settled, even, crisp consonants | +2.2 dB |
| hugh | male, UK | Gentle — soft, airy, lively pitch | −1.8 dB |
| maeve | female, UK | Bright — sparky, to the point | +1.4 dB |
| miles | male, US | Resonant — decisive, wide dynamics | +2.8 dB |
| trevor | male, US | Lively — buoyant over a mid-low core | +1.2 dB |
| wren | female, US | Phonon's built-in default voice | +1.4 dB |

For Heart, choose `v2f` for the original `af_heart` distillation, `v2f_lite` for a smaller model or `v2g` for the alternative architecture.

## Request Options (use with `--request-option`)

| Option | Default | Meaning |
|---|---|---|
| `phonemes` | Omitted | List of Misaki strings, up to 510 vocabulary symbols each. |
| `language` | `en` | English only. Accepts `en`, `en-us` and `en-GB`. |
| `speed` | `1` | Positive, finite speech rate multiplier. |
| `seed` | Random | Set `--seed` for reproducible vocoder noise. |

## Limitations

The eSpeak NG frontend can pronounce numbers and abbreviations differently from Kokoro's full Misaki frontend. Supply phonemes for precise control.

## Conversion

Build `audiocpp_gguf` and `audiocpp_cli` with the full model set or include `mesm_tts` in a custom build. The converter checks each ONNX export against the [pinned revision](https://huggingface.co/mesmertech/mesm-tts/tree/40a3b2aa25ac9f1eea64b7ecb1da39891590820e).

```bash
python3 -m pip install onnx numpy safetensors huggingface_hub
hf download mesmertech/mesm-tts onnx/voices/trevor.onnx tokenizer.json \
  --revision 40a3b2aa25ac9f1eea64b7ecb1da39891590820e --local-dir models/mesm-source
python3 tools/gguf/mesm_tts/mesm_tts_convert.py \
  --source models/mesm-source/onnx/voices/trevor.onnx \
  --tokenizer models/mesm-source/tokenizer.json \
  --converter build/debug/bin/audiocpp_gguf \
  --output models/mesm-tts/mesm-phonon-trevor-f32.gguf
```

For another voice, change the download path, source path and output filename together. Phonon uses `onnx/voices/<voice>.onnx`. Heart uses `onnx/heart/<variant>_noint8.onnx`.

The default `--type orig` keeps F32 weights. Use `--type f16` or `--type q8_0` for smaller files. Both expand at load time, and rounding can change waveform and duration.

## License

The weights use Apache-2.0. Retain the [upstream notices](../model_licenses.md) when redistributing converted packages.
