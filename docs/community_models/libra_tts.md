# Libra-TTS

[Libra-TTS](https://huggingface.co/Ekam/Libra-TTS) is an Apache-2.0 preset-voice model for 24 kHz mono speech. The experimental `libra_tts` family supports offline and streaming synthesis with eight voices across 16 languages.

## Build

```bash
cmake -S . -B build/libra -DCMAKE_BUILD_TYPE=Release \
  -DAUDIOCPP_MODEL_SET=custom -DAUDIOCPP_MODELS=libra_tts \
  -DAUDIOCPP_BUILD_NATIVE_MODEL_MANAGER=ON
cmake --build build/libra --target audiocpp_cli audiocpp_gguf audiocpp_server audiocpp_model_manager
```

## Use the WebUI

Studio and the model managers offer Q8_0 (default), F16, and BF16. [Published GGUF files](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/main/Libra-TTS-GGUF)

Start Studio with model management enabled, then choose Libra-TTS and install a precision from the Models page. Run this command from the repository root.

```bash
build/libra/bin/audiocpp_server --ui --ui-management --backend cpu --port 8080
```

To install Q8_0 from the command line and open Studio with that model configured at startup, run the following commands.

```bash
build/libra/bin/audiocpp_model_manager install libra_tts_q8_0 --models-root models
build/libra/bin/audiocpp_server --ui --backend cpu --family libra_tts --task tts \
  --model models/Libra-TTS-GGUF/libra-tts-q8_0.gguf --port 8080
```

Open Studio at `http://127.0.0.1:8080` and choose a built-in voice.

## Configure a Safetensors checkpoint

To use the upstream Safetensors checkpoint in Studio, download `config.json`, `tokenizer.json`, `model.safetensors`, and `codec.safetensors` into the same directory. Keep the optional `frontend/` assets there for English pronunciation hints and Chinese rare-token splitting. [Upstream checkpoint used for validation](https://huggingface.co/Ekam/Libra-TTS/tree/a29b9e64155bffd08966f180502ca412cb358c92)

Save the following as `server.json` and set `path` to that directory. The separate model ID lets Studio list the configured checkpoint alongside the downloadable Libra-TTS GGUF variants when UI management is enabled.

```json
{
  "backend": "cpu",
  "port": 8080,
  "models": [
    {
      "id": "libra-tts-safetensors",
      "family": "libra_tts",
      "path": "/absolute/path/to/Libra-TTS",
      "task": "tts",
      "mode": "offline"
    }
  ]
}
```

```bash
build/libra/bin/audiocpp_server --config server.json --ui
```

## Convert to GGUF

The converter requires Python 3.9 or newer and `audiocpp_gguf`. Use the downloaded checkpoint directory or point `--checkpoint` at a local upstream checkout at revision `a29b9e64155bffd08966f180502ca412cb358c92`. It must contain `config.json`, `tokenizer.json`, `model.safetensors`, and `codec.safetensors`. The optional `frontend/zh_rare_tokens.json` enables Chinese rare-token splitting. For a Git LFS checkout, fetch the file contents before converting.

```bash
for precision in q8_0 f16 bf16; do
  python3 tools/gguf/libra_tts_convert.py --checkpoint models/Libra-TTS \
    --converter build/libra/bin/audiocpp_gguf \
    --type "$precision" --output "models/Libra-TTS-GGUF/libra-tts-$precision.gguf"
done
```

The standalone packages embed the model spec, config and tokenizer. They also embed the Chinese token list when present. Q8_0 quantizes the talker and predictor projection matrices. All three packages retain the upstream codec tensors in their original precision. Pass the resulting GGUF path to the CLI or use it in a server model configuration.

## Quick Start

```bash
build/libra/bin/audiocpp_cli --family libra_tts --task tts --backend cpu \
  --model models/Libra-TTS-GGUF/libra-tts-q8_0.gguf \
  --text "Some days, the smallest moments are the ones we remember." \
  --voice-id nina --language en --request-option style=calm \
  --request-option pace=slow --seed 0 --out libra.wav --metrics
```

Voices are `nina` (default), `sofia`, `aliya`, `omar`, `jon`, `bob`, `maya`, and `sam`. Language defaults to `auto`, which detects the script per text chunk and uses English for Latin-script text. Pass an explicit language code for other Latin-script languages.

The `style` request option accepts `warm`, `cheerful`, `excited`, `sad`, `frightened`, `calm`, `serious`, `wry`, `tender`, `whispering`, `dramatic`, `documentary`, or a trained phrase from the model configuration. `pace=slow` and `pace=fast` require a style. The speech API accepts a style through `instructions` or `options.style`.

## Stream speech

Use `--mode streaming` to generate audio in chunks. The CLI writes their concatenation to the output WAV. To enable the **Streaming mode** control in Studio, launch the server with `--mode streaming` or set the model's `"mode": "streaming"` in the server configuration.

```bash
build/libra/bin/audiocpp_cli --family libra_tts --task tts --mode streaming --backend cpu \
  --model models/Libra-TTS-GGUF/libra-tts-q8_0.gguf \
  --text "The library opens at nine. Please bring your notebook." --out libra.wav
```

For server clients, configure the model with `"mode": "streaming"`. Send complete text to `POST /v1/audio/speech` with `"response_format": "pcm"` and either `"stream_format": "sse"` for base64 PCM events or `"stream_format": "audio"` for raw little-endian 16-bit PCM. Both deliver 24 kHz mono audio. A streaming model also accepts regular WAV requests that return the completed audio.

The default `stream_chunk_policy=grow` emits one frame first, then grows each event up to `stream_frames_per_event` (12 by default). Set `stream_chunk_policy=fixed` for uniform events before each utterance's final partial event. One codec frame is 80 ms, and the limit accepts 1–48 frames. Long text uses the same 300 ms pause between utterances in both modes.

GGUFs converted before streaming support embed an offline-only spec. If the runtime selects that embedded spec, reconvert the GGUF or select the current spec with `--model-spec-override model_specs/libra_tts.json`. For a configured server model, use the corresponding `model_spec_override` field.

## Request Options (use with `--request-option`)

| Option | Default | Meaning |
|---|---|---|
| `stream_chunk_policy` | `grow` | Use `grow` for progressively larger events or `fixed` for uniform events. |
| `stream_frames_per_event` | `12` | Codec frames per fixed event or maximum frames per growing event. One frame is 80 ms of audio. |
| `language` | `auto` | Language code or name. Auto detects the script per text chunk. |
| `voice_id` | `nina` | Built-in speaker. |
| `style` | unset | Speaking style name or one of the trained phrases from config.json. |
| `instruction` | unset | Alias for style on CLI and speech API requests. |
| `instruct` | unset | Alias for style on CLI and speech API requests. |
| `pace` | unset | Use `slow` or `fast` with a style. |
| `seed` | `0` | Counter-based codec sampling seed. |
| `max_tokens` | unset | Maximum codec frames per text chunk, at 12.5 frames per second. |
| `temperature` | `0.5` | First-code sampler temperature, strictly positive. |
| `top_k` | `50` | First-code top-k limit. Zero disables the filter. |
| `subtalker_temperature` | `0.5` | Residual-code sampler temperature, strictly positive. |
| `subtalker_top_k` | `50` | Residual-code top-k limit. Zero disables the filter. |
| `repetition_penalty` | `1.05` | First-code repetition penalty, strictly positive. |
| `text_chunk_size` | unset | Maximum Unicode codepoints per utterance. |
| `text_chunk_mode` | `tag_aware` | Framework text chunking policy. |

## Session Options (use with `--session-option`)

| Option | Default | Meaning |
|---|---|---|
| `libra_tts.weight_type` | `native` | Talker and predictor weight storage. |
| `libra_tts.attention` | `auto` | Attention implementation (`auto`, `flash` or `eager`). |

## Implementation and validation

The talker and residual predictor use the original low-rank factors with the shared causal decoder and direct KV cache updates. The codec maps Libra's packed weights into the shared Qwen3 speech decoder and carries causal state between blocks. The text pipeline uses audio.cpp chunking and preserves inline event tags. With the optional `frontend/en_lexicon.tsv` and `frontend/en_acronyms.txt` assets, Libra applies English pronunciation hints before tokenization. The converter embeds these assets when present. Existing GGUFs and checkpoints without the assets fall back to plain English text. Run-on trimming is pending.

To enable Japanese dictionary readings, set `AUDIOCPP_LIBRA_TTS_MECAB_DICDIR` to a UTF-8 IPADIC directory containing `dicrc` and make the MeCab shared library available. Use `AUDIOCPP_MECAB_LIBRARY` to override the library path. Libra converts recognized kanji words to hiragana and passes other text through. Open JTalk's contextual number and counter readings are outside this implementation. If MeCab cannot be loaded, set `AUDIOCPP_LIBRA_TTS_IPADIC_PATH` to a prepared IPAdic dictionary to use the shared native reader instead. The fallback warns that readings may differ; malformed dictionaries, incompatible MeCab libraries and parsing errors fail explicitly. If only the prepared dictionary is configured, the native reader is used directly. When neither dictionary variable is set, Japanese text is passed through as written.

Prepare the native dictionary with the existing exporter (keep its accompanying IPAdic license):

```bash
python tools/gguf/chatterbox/chatterbox_ja_dict_prepare.py --fetch /path/to/ipadic-source --output /path/to/ipadic.dict
export AUDIOCPP_LIBRA_TTS_IPADIC_PATH=/path/to/ipadic.dict
```

Validation used the [Hugging Face checkpoint revision a29b9e6](https://huggingface.co/Ekam/Libra-TTS/tree/a29b9e64155bffd08966f180502ca412cb358c92) and the [reference inference revision 2642632](https://github.com/ekambrar100/Libra-TTS/tree/2642632179db91866041ba1a90d0988705217a09). The CPU test used eight threads on an AMD Ryzen 9 5950X. For “Some days, the smallest moments are the ones we remember.” with the default speaking style and seed 0, the Safetensors run generated 52 frames (4.16 seconds). An independent F32 NumPy calculation of the reference loop generated 53 frames and matched the first six codec frames. Sequences can diverge after small logit changes alter sampling. CPU-only validation does not establish GPU performance.

All three GGUFs produced 24 kHz mono audio on that input. The BF16 WAV matched the Safetensors WAV byte for byte. FP16 generated 4.40 seconds, and Q8_0 generated 4.16 seconds in 4.06 seconds of synthesis at 1,936 MiB peak RSS. The Q8_0 file contains 300 quantized matrices. The three formats all retain the codec's 158 F32 and 61 F16 tensors.

A single BF16 session ran a three-request Spanish batch with `voice_id=sofia`, `style=warm`, `pace=slow`, `text_chunk_size=45` and seed 123. Repeating the first multi-chunk request after a different request produced byte-identical 13-second WAVs. The in-process server handler also returned HTTP 200 and a WAV for `POST /v1/audio/speech` with a preset voice and style.

The Q8_0 streaming regression test exercises growing chunks, full fixed-size blocks, a partial tail, inter-utterance silence, and reuse after an interrupted event sink. On an AMD Ryzen 9 9950X3D under WSL with eight CPU threads, the growing stream emitted nine events and delivered its first audio in 230 ms. Concatenated events matched the final result exactly. Relative RMS error against offline audio was `1.72e-7`, and fixed 48-frame chunks matched offline audio exactly.

On the same CPU, a single Q8_0 session generated 390.58 seconds of 24 kHz mono audio from the 6,026-character text in the `voxtral_tts_longform` case. The run used the default framework chunker with `voice_id=nina`, `language=en`, and seed 42. Synthesis took 227.13 seconds (RTF 0.582) with 2,951 MiB peak RSS. Repeating the same seed-0 short request before and after the long request produced byte-identical WAVs. [Shared long-form test cases](../../tools/audiocpp_cli/audiocpp_cli_longform_tts_clone_cases.json)

The live server returned speech WAV, speech SSE, raw PCM, and task SSE with the pinned Safetensors checkpoint on the CPU backend.

The published `libra_tts_q8_0` package passed the same streaming regression on CPU after installation with the native model manager. With either the published or a locally converted Q8_0 GGUF at the default path above, run the regression from the repository root.

```bash
cmake -S . -B build/libra -DENGINE_BUILD_MODEL_TESTS=ON
cmake --build build/libra --target libra_tts_streaming_session_test
ctest --test-dir build/libra -R libra_tts_streaming_session_test --output-on-failure
```

Set `-DAUDIOCPP_LIBRA_TTS_TEST_MODEL=<path>` at configure time to use a different checkpoint with streaming support. The test is skipped when the checkpoint path does not exist.
