# Haru

Haru generates audio and incremental text while receiving speech. Each
conversation position combines a text token, the model's audio and the
user's audio. The acoustic codec runs at 24 kHz with 3,200 samples per
frame, about 133 ms.

## Model

Build audio.cpp with `-DAUDIOCPP_MODEL_SET=custom -DAUDIOCPP_MODELS=haru`.
Install a standalone Haru GGUF through the model manager or download it
from Hugging Face. To build a package yourself, use
`tools/gguf/haru/haru_convert.py` with the pinned upstream checkpoint below.

| Checkpoint | Converter profile | Package |
|---|---|---|
| [Haru-4B](https://huggingface.co/higurashi-ai/Haru-4B) | `q8_0` | [Q8_0 GGUF](https://huggingface.co/Jmica/Haru-GGUF-audiocpp/resolve/579922bb7e8135b6343edf9c66fc33747d59e7da/Haru-4B-Q8_0.gguf) |
| [Haru-122B-A10B-Preview IQ](https://huggingface.co/higurashi-ai/Haru-122B-A10B-Preview-GGUF) | `qat-iq` | [IQ2_S/IQ4_XS GGUF](https://huggingface.co/Jmica/Haru-GGUF-audiocpp/resolve/579922bb7e8135b6343edf9c66fc33747d59e7da/Haru-122B-A10B-Preview-IQ2_S-IQ4_XS.gguf) |

The 122B IQ package retains the authors' expert quantization. The runtime
loads one resident set of weights per prepared model instance. Budget
additional device memory for the codec, graphs and per-conversation caches.
On a GPU, use `--moe-cpu-expert-layers N` to execute the first `N` routed
expert layers on the CPU. The default is `0`. The router, shared expert,
attention, and audio pipeline stay on the primary backend. For a server model,
set `moe_cpu_expert_layers` under `session_options`. Each CPU layer trades
device memory for host RAM and CPU time. The 4B model has no routed experts.

Start with `q8_0` for 4B. The converter's `q4_k` profile is experimental.
By default, Haru keeps the backbone weights in their GGUF storage types.
Use `--session-option haru.weight_type=f32` for the 4B FP32 reference mode.
The 4B model also accepts `f16` as an explicit override.

## Conversion

For 4B, use checkpoint revision
`8d6e83bcd3701a76fc27a764965665da1df7da78`. Pass the
[Haru license](https://github.com/higurashi-ai/Haru/blob/69442f20726c72d72c43e8ed09328dfe2aec1772/LICENSE)
as `--haru-license`, the
[VibeVoice license from the official IQ release](https://huggingface.co/higurashi-ai/Haru-122B-A10B-Preview-GGUF/blob/97aac210069b78574ab89e7be5c2f31525f4274b/LICENSE-MIT)
as `--codec-license`, and the
[upstream notices](https://github.com/higurashi-ai/Haru/blob/69442f20726c72d72c43e8ed09328dfe2aec1772/THIRD_PARTY_NOTICES.md)
as `--notices`. The official 122B IQ snapshot includes its license files.

```text
uv run --no-project --python 3.12 python tools/gguf/haru/haru_convert.py --source HARU_4B_SNAPSHOT --source-revision 8d6e83bcd3701a76fc27a764965665da1df7da78 --profile q8_0 --haru-license HARU_LICENSE --codec-license CODEC_LICENSE --notices HARU_NOTICES --converter AUDIOCPP_GGUF --output Haru-4B-Q8_0.gguf
uv run --no-project --python 3.12 --with gguf==0.19.0 python tools/gguf/haru/haru_convert.py --source HARU_122B_IQ_SNAPSHOT --source-revision 97aac210069b78574ab89e7be5c2f31525f4274b --profile qat-iq --converter AUDIOCPP_GGUF --output Haru-122B-A10B-Preview-IQ.gguf
```

## Quick Start

```text
audiocpp_cli --task s2s --family haru --model Haru-4B-Q8_0.gguf --mode offline --audio input.wav --voice-ref reference.wav --request-option "system_prompt=You are Haru, a friendly conversational partner." --request-option speak_first=true --out answer.wav --text-out answer.txt
```

Omit `--voice-ref` to run without a reference voice. Haru trims leading
and trailing quiet from a supplied reference and retains up to its last
180 seconds. Plain `system_prompt` text becomes a ChatML system turn.
`speak_first` asks the model to open the conversation.

## Request Options (use with `--request-option`)

| Option | Default | Meaning |
|---|---|---|
| `system_prompt` | unset | Character description used as a ChatML system turn. |
| `speak_first` | `false` | Suppress silent tokens on the first frame. |
| `temperature` | `0.7` | Text sampling temperature. Zero selects greedy decoding. |
| `top_k` | `25` | Limit text sampling to this many tokens. Zero uses all tokens. |
| `top_p` | `1` | Text sampling nucleus probability in (0, 1]. |
| `guidance_scale` | `1.5` | MeanFlow audio guidance scale. |
| `eop_bias` | `0` | Add to the start-of-speech logit. |
| `max_frames` | `27000` | Maximum output frames, including the first frame from the prompt. |
| `seed` | random | Seed for token and audio sampling. Omit to choose a fresh seed. |

## Session Options (use with `--session-option`)

| Option | Default | Meaning |
|---|---|---|
| `haru.weight_type` | `native` | Keep packaged weights with `native`. The 4B model also accepts `f16` and `f32`. |

## Streaming

For live input, choose `--mode streaming --audio - --input-format s16le
--input-rate 24000 --input-channels 1`, or send PCM to the legacy server's
`POST /v1/audio/speech/live` endpoint with `return_text=true`. Live
generation emits a prompt-generated frame before reading audio. Each full
input frame then produces the following output frame. Offline mode produces
audio aligned to the input duration rounded up to a whole model frame.
Use `--request-option max_frames=N` in the CLI, or set `max_frames` in
the server model's `default_request_options`. The opening frame counts
toward the cap. The live response completes when the client ends the
upload, even if Haru reaches the cap first.
The `speak_first` and `eop_bias` settings are CLI request options.
Seeded runs are repeatable with the same runtime and backend. Other builds
and runtimes can sample different audio.
For a warmup request, end the upload and read the terminal event before
opening the live capture.

## Limitations and License

Haru is a conversational base model. Treat factual claims and instruction
following as unverified. The model weights are Apache-2.0. The VibeVoice
acoustic codec uses the MIT license. The GGUF contains both license texts
and includes third-party notices when supplied.
