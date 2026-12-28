# TinyASR

[Telegram TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) transcribes speech with punctuation and capitalization. Choose a pack containing the spoken language and specify that language on every request.

| Field | Value |
|---|---|
| Family | `tinyasr` (experimental community model) |
| Task | `asr` |
| Mode | `offline` |
| Languages | 23 across 12 [packs](#packs) |
| Input | Audio resampled to 16 kHz mono |
| Output | Text, optional utterance segments and word timestamps |

## Weights

Install a [community GGUF](https://huggingface.co/amx-community/TinyASR-GGUF) with the model manager or select a language pack in the WebUI. Each package includes Silero VAD.

```bash
python3 tools/model_manager_v2.py install tinyasr_en_ru_uk_q4_0 --models-root models
```

Start with Q4_0. All 12 packs use 4-bit source weights. The larger Q8_0, F16 and F32 conversions of `en-ru-uk` cannot recover precision lost in the source.

## Quick Start

```bash
audiocpp_cli --task asr --family tinyasr --model models/TinyASR-GGUF/tinyasr-en-ru-uk-q4_0.gguf \
  --backend cpu --threads 4 --audio speech.wav --language ru --log
```

For the server, add the model to the configuration and send the language with each request:

```json
{ "id": "tinyasr", "family": "tinyasr", "path": "models/TinyASR-GGUF/tinyasr-en-ru-uk-q4_0.gguf", "task": "asr", "mode": "offline" }
```

```bash
curl http://127.0.0.1:8080/v1/audio/transcriptions -F model=tinyasr -F language=uk -F file=@speech.wav
```

## Packs

| Pack | Languages (`language`) | `q4_0` |
|---|---|---:|
| `ar` | `ar`; also `ar-EG`, `ar-Levantine`, `ar-Gulf`, `ar-IQ`, `ar-MA`, `ar-DZ`, `ar-TN`, `ar-LY`, `ar-SD`, `ar-YE`, `ar-MR` | 52.7 MB |
| `en-es-it-pt` | `en`, `es`, `it`, `pt` | 41.3 MB |
| `en-fa` | `en`, `fa` | 38.9 MB |
| `en-km` | `en`, `km` | 38.9 MB |
| `en-ru-uk` | `en`, `ru`, `uk` | 42.7 MB |
| `fr-de` | `fr`, `de` | 41.4 MB |
| `hi-mr-ur` | `hi`, `mr` (English words may come in Latin letters), `hi-Deva`, `mr-Deva` (Devanagari only), `ur` | 47.7 MB |
| `id-ms` | `id`, `ms` | 41.4 MB |
| `pl-cs-sk` | `pl`, `cs`, `sk` | 44.3 MB |
| `tr-az` | `tr`, `az` | 41.4 MB |
| `uz` | `uz` (`uz-Latn`), `uz-Latin-Russian`, `uz-Cyrl`, `en` | 43.7 MB |
| `zh` | `zh` (`zh-Hans`), `zh-Hant` | 55.0 MB |

## Request Options (use with `--request-option`)

| Option | Default | Meaning |
|---|---|---|
| `language` | Required | Pass a language from the selected pack with `--language`. Region suffixes such as `uk-UA` are accepted. |
| `num_beams` | `4` | Beam width from 1 to 16. Set to `1` for greedy decoding. |
| `return_timestamps` | `false` | Enable word timestamps at 40 ms resolution. Use `--words-out` to save them and `--segments-out` for utterance segments. |

## Session Options (use with `--session-option`)

| Option | Default | Meaning |
|---|---|---|
| `tinyasr.encoder_kernels` | `auto` | On supported x86-64 CPUs, select `exact` by default or `avx2` with `optimized_v1`. Elsewhere, use `off`. Explicitly selecting an unavailable kernel raises an error. |
| `tinyasr.cpu_repack` | `true` | Repack quantized encoder weights for faster CPU execution. Rounding can change individual words. |
| `tinyasr.pipeline_overlap` | `auto` | Overlap decoding with the next span on CPU with at least four threads and three beams. Set to `off` to process spans sequentially. |

On supported x86 CPUs, try `--backend-impl optimized_v1` with four to eight threads. On GPU only the encoder is offloaded. See [accuracy and performance results](../../tests/tinyasr/README.md#accuracy).

If an older GGUF rejects `cpu_repack` or `pipeline_overlap`, download or convert it again to refresh its embedded spec.

## Limitations

- No automatic language detection, streaming or Zapformer packs.
- The recognizer processes at most 20 seconds per span. It splits longer speech at a pause or a quiet point and carries decoder state across the cut. Boundaries may differ from upstream.
- Three seconds of silence ends an utterance. The `en-ru-uk` and `en-es-it-pt` packs can also end one after a pause of at least 0.48 seconds.
- Recordings shorter than 0.25 seconds are padded. Non-finite samples and absolute sample values above 1000 are rejected.

## Conversion

Use the VAD file from the same upstream revision to reproduce the expected speech boundaries.

```bash
pip install numpy gguf onnx huggingface_hub
hf download TelegramMessenger/TinyASR --revision 7a22af6ecb5b28aab96afb92be6b528b079a4d7d --local-dir tinyasr \
  models/en-ru-uk.tzf.gz models/silero_vad.onnx.gz
gunzip tinyasr/models/*.gz
python tools/gguf/tinyasr_convert.py --tzf tinyasr/models/en-ru-uk.tzf --vad tinyasr/models/silero_vad.onnx \
  --type q4_0 --output models/TinyASR-GGUF/tinyasr-en-ru-uk-q4_0.gguf
```

To convert the published float32 checkpoint instead, pass `--checkpoint checkpoints/float32/en-ru-uk/model.safetensors`. See the [accuracy comparison](../../tests/tinyasr/README.md#accuracy).

## License

The separately distributed TinyASR weights retain GPL-3.0-or-later after conversion. The bundled Silero VAD weights use MIT. The audio.cpp implementation is independent of the GPL TinyASR library.
