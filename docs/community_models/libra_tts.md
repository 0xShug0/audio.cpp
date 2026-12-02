# Libra-TTS

[Libra-TTS](https://huggingface.co/Ekam/Libra-TTS) is an Apache-2.0 preset-voice model for 24 kHz mono speech. The experimental `libra_tts` family supports offline and streaming synthesis with eight voices across 16 languages.

## Build and package

In the WebUI, open **Models**, find Libra-TTS, and download **BF16 Safetensors**. The download includes the upstream codec and tokenizer. Build the GGUF variants locally using the commands below.

The upstream checkpoint directory must contain `config.json`, `tokenizer.json`, `model.safetensors`, and `codec.safetensors`. The optional `frontend/zh_rare_tokens.json` enables Chinese rare-token splitting. For a Git LFS checkout, fetch the file contents before converting.

```bash
cmake -S . -B build/libra -DCMAKE_BUILD_TYPE=Release \
  -DAUDIOCPP_MODEL_SET=custom -DAUDIOCPP_MODELS=libra_tts
cmake --build build/libra --target audiocpp_cli audiocpp_gguf audiocpp_server

mkdir -p models/Libra-TTS-GGUF
for precision in q8_0 f16 bf16; do
  build/libra/bin/audiocpp_gguf --family libra_tts --root ../Libra-TTS \
    --input model=../Libra-TTS/model.safetensors \
    --input codec=../Libra-TTS/codec.safetensors \
    --type "$precision" --output "models/Libra-TTS-GGUF/libra-tts-$precision.gguf"
done
```

The standalone packages embed the model spec, config and tokenizer. They also embed the Chinese token list when present. Q8_0 quantizes the talker and predictor projection matrices. All three packages retain the upstream codec tensors in their original precision. The WebUI catalog uses the paths above for locally built packages.

## Synthesize

```bash
build/libra/bin/audiocpp_cli --family libra_tts --task tts --backend cpu \
  --model models/Libra-TTS-GGUF/libra-tts-q8_0.gguf \
  --text "Some days, the smallest moments are the ones we remember." \
  --voice-id nina --language en --request-option style=calm \
  --request-option pace=slow --seed 0 --out libra.wav --metrics
```

You can also point `--model` directly at the upstream checkpoint directory.

Voices are `nina` (default), `sofia`, `aliya`, `omar`, `jon`, `bob`, `maya`, and `sam`. Language defaults to `auto`, which detects the script per text chunk and uses English for Latin-script text. Pass an explicit language code for other Latin-script languages.

The `style` request option accepts `warm`, `cheerful`, `excited`, `sad`, `frightened`, `calm`, `serious`, `wry`, `tender`, `whispering`, `dramatic`, `documentary`, or a trained phrase from the model configuration. `pace=slow` and `pace=fast` require a style. The speech API accepts a style through `instructions` or `options.style`.

## Stream speech

Use `--mode streaming` to generate audio in chunks. The CLI writes their concatenation to the output WAV. In the WebUI, enable **Streaming mode** for a Libra-TTS model.

```bash
build/libra/bin/audiocpp_cli --family libra_tts --task tts --mode streaming --backend cpu \
  --model models/Libra-TTS-GGUF/libra-tts-q8_0.gguf \
  --text "The library opens at nine. Please bring your notebook." --out libra.wav
```

For server clients, configure the model with `"mode": "streaming"`. Send complete text to `POST /v1/audio/speech` with `"response_format": "pcm"` and either `"stream_format": "sse"` for base64 PCM events or `"stream_format": "audio"` for raw little-endian 16-bit PCM. Both deliver 24 kHz mono audio. A streaming model also accepts regular WAV requests that return the completed audio.

The default `stream_chunk_policy=grow` emits one frame first, then grows each event up to `stream_frames_per_event` (12 by default). Set `stream_chunk_policy=fixed` for uniform events before each utterance's final partial event. One codec frame is 80 ms, and the limit accepts 1–48 frames. Long text uses the same 300 ms pause between utterances in both modes.

Older GGUFs embed an offline-only spec. Rebuild them using the packaging command above or use the current spec with `--model-spec-override model_specs/libra_tts.json`. For a configured server model, use the corresponding `model_spec_override` field.

## Implementation and validation

The talker and residual predictor use the original low-rank factors with the shared causal decoder and direct KV cache updates. The codec maps Libra's packed weights into the shared Qwen3 speech decoder and carries causal state between blocks. The text pipeline uses audio.cpp chunking and preserves inline event tags. The upstream English pronunciation hints, Japanese readings, and run-on trimming are pending.

Validation used the [Hugging Face checkpoint revision a29b9e6](https://huggingface.co/Ekam/Libra-TTS/tree/a29b9e64155bffd08966f180502ca412cb358c92) and the [reference inference revision 2642632](https://github.com/ekambrar100/Libra-TTS/tree/2642632179db91866041ba1a90d0988705217a09). The CPU test used eight threads on an AMD Ryzen 9 5950X. For “Some days, the smallest moments are the ones we remember.” with the default speaking style and seed 0, the Safetensors run generated 52 frames (4.16 seconds). An independent F32 NumPy calculation of the reference loop generated 53 frames and matched the first six codec frames. Sequences can diverge after small logit changes alter sampling. CPU-only validation does not establish GPU performance.

All three GGUFs produced 24 kHz mono audio on that input. The BF16 WAV matched the Safetensors WAV byte for byte. FP16 generated 4.40 seconds, and Q8_0 generated 4.16 seconds in 4.06 seconds of synthesis at 1,936 MiB peak RSS. The Q8_0 file contains 300 quantized matrices. The three formats all retain the codec's 158 F32 and 61 F16 tensors.

A single BF16 session ran a three-request Spanish batch with `voice_id=sofia`, `style=warm`, `pace=slow`, `text_chunk_size=45` and seed 123. Repeating the first multi-chunk request after a different request produced byte-identical 13-second WAVs. The in-process server handler also returned HTTP 200 and a WAV for `POST /v1/audio/speech` with a preset voice and style.

The Q8_0 streaming regression test exercises a two-utterance request, growing and fixed chunks, a partial tail, inter-utterance silence, and reuse after an interrupted event sink. On the CPU above, the growing stream emitted nine events and delivered its first audio in 295–337 ms across two runs. Concatenated events matched the final result exactly. Relative RMS error against offline audio was about `2.1e-7` with growing chunks, and fixed 48-frame chunks matched offline audio exactly. In-process server checks also covered speech SSE, raw PCM, and the WebUI’s task SSE route. Build the test with `-DENGINE_BUILD_MODEL_TESTS=ON` and run `ctest -R libra_tts_streaming_session_test --output-on-failure` in the build directory.
