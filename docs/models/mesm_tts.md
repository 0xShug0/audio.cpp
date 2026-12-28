# mesm-tts

`mesm_tts` provides native GGML inference for mesm-tts
(https://huggingface.co/mesmertech/mesm-tts), a family of tiny English
text-to-speech voices distilled from Kokoro-82M (the "Heart" line) and
gradium/phonon-31m-en (the Phonon voices). Output is mono 24 kHz. The
frontend is the framework's shared espeak-ng phonemizer folded into the
models' misaki alphabet; no Python or ONNX Runtime is needed at inference.
The implementation runs against the pinned exports and is parity-verified
stage-by-stage against onnxruntime.

## Model

| Family | Task | Lang | Variants | Package |
|---|---|---|---|---|
| `mesm_tts` | TTS | en | Heart v2f, v2f_lite, v2g; 9 Phonon voices | local GGUF FP32/F16/Q8 |

One GGUF per variant/voice (12-33 MB); a build serves every variant — the
converter records the architecture and head depth in the package. There is no model-manager package yet: convert the pinned
export yourself (below).

## Build and convert

Build `audiocpp_gguf` and `audiocpp_cli` with `mesm_tts` in the model set
(`AUDIOCPP_MODEL_SET=full`, or `-DAUDIOCPP_MODELS=mesm_tts`). The converter
needs Python with `onnx` and `numpy`, plus the repository's `tokenizer.json`
from the mesm-tts checkout:

```bash
pip install onnx numpy

# One GGUF per pinned source; the converter validates each file by sha256
# and rejects anything else. Sources (rev 40a3b2a of mesmertech/mesm-tts):
#   onnx/heart/v2f_noint8.onnx | v2f_lite_noint8.onnx | v2g_noint8.onnx
#   onnx/voices/<voice>.onnx  (bryony edwin everly hadley hugh maeve miles trevor wren)
python3 tools/gguf/mesm_tts/mesm_tts_convert.py \
    --source onnx/voices/trevor.onnx --tokenizer tokenizer.json \
    --converter build/bin/audiocpp_gguf \
    --output models/mesm-tts/mesm-phonon-trevor-f32.gguf
```

The converter embeds the voice gain and, for Phonon, the sentence join settings
from upstream `voices.json`. Existing packages remain compatible.

## Quick Start

Install espeak-ng when it is not part of the build (or point the session at
it with `AUDIOCPP_ESPEAK_LIBRARY`/`AUDIOCPP_ESPEAK_DATA`):

```bash
sudo apt install espeak-ng libespeak-ng1

audiocpp_cli --task tts --family mesm_tts \
    --model models/mesm-tts/mesm-phonon-trevor-f32.gguf \
    --backend cpu --text "The quick brown fox jumps over the lazy dog." \
    --out trevor.wav
```

Long text is split into sentences (then into <=500-codepoint phoneme chunks
that fit the 512-position window) and synthesized in order. Raw text goes
through espeak-ng; supplying upstream misaki phonemes instead bypasses G2P:

```bash
audiocpp_cli --task tts --family mesm_tts \
    --model models/mesm-tts/mesm-tts-v2f-f32.gguf --backend cpu \
    --request-option 'phonemes=["hɛl oʊ wɜɹld"]' --out out.wav
```

The model
draws its own excitation noise, so two runs differ slightly in the noisy
parts; `--seed` makes a run reproducible.

## Voices

The Phonon voices are separate GGUFs with distinct characters (gain values
are applied automatically from the embedded metadata):

| voice | gender/accent | character | head | gain |
|---|---|---|---|---:|
| bryony | female, uk | Warm — full, mid-range, brisk | 160x4 | +0.1 dB |
| edwin | male, uk | Crisp — efficient, firm articulation | 256x6 | −1.8 dB |
| everly | female, us | Soft — rounded, gentle phrase lifts | 160x4 | +1.7 dB |
| hadley | female, us | Calm — settled, even, crisp consonants | 160x4 | +2.2 dB |
| hugh | male, uk | Gentle — soft, airy, lively pitch | 160x4 | −1.8 dB |
| maeve | female, uk | Bright — sparky, to the point | 160x4 | +1.4 dB |
| miles | male, us | Resonant — decisive, wide dynamics | 160x4 | +2.8 dB |
| trevor | male, us | Lively — buoyant over a mid-low core | 160x4 | +1.2 dB |
| wren | female, us | Phonon's built-in default voice | 160x4 | +1.4 dB |

The Heart variants are not separate voices of one checkpoint: v2f is the
af_heart distillation, v2f_lite the same architecture at narrower widths, and
v2g a structurally distinct re-export.

## Request Options (use with `--request-option`)

| option | type | default | meaning |
|---|---|---|---|
| `phonemes` | string_list | — | prephonemized misaki English strings, one per sentence, up to 510 vocabulary symbols each; bypasses G2P and chunking |
| `language` | string | `en` | English only (`en`, `en-us`, `en-GB`) |
| `speed` | float | `1` | speech rate multiplier; finite and positive |
| `seed` | int | random | vocoder noise seed |

## Notes and limitations

- The frontend is plain espeak-ng folded into the misaki alphabet, not full
  misaki 0.9.4 G2P: numbers and abbreviations can differ from Kokoro ("Dr."
  is pronounced "doctor", "1990" may be read as "nineteen hundred"), worth
  roughly 1 pp WER.
- Phonon adjusts silence and fades between sentences using each voice’s join settings.

## Quantized packages

The converter accepts `--type orig|f16|q8_0` (default `orig`). Smaller packages
are dequantized at load time. Rounding can change the waveform and duration.

| package | Heart v2f | Phonon (typical) | notes |
|---|---:|---:|---|
| `orig` (fp32) | 17.4 MB | 23.8 MB | reference |
| `f16` | 8.7 MB | 12.0 MB | the sine-bank frequency tensors stay fp32 (they exceed f16's range); the converter rejects anything else out of range up front |
| `q8_0` | 10.3 MB | 16.3 MB | rank-2 linear weights only; the packed convolutions and vocoder matrices stay fp32 |

There is no Q4 package: under the framework's quantization policy Q4_K would
qualify almost nothing here and produce a file *larger* than q8_0.
