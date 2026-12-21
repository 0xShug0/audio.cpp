# Fish Audio Realtime1-Mini

**Built with Fish Audio**

[Fish Realtime](https://github.com/fishaudio/fish-realtime) has two independent
checkpoints. Build both with `-DAUDIOCPP_MODEL_SET=custom -DAUDIOCPP_MODELS=fish_realtime`.
Both take 16 kHz mono audio. Spoken replies require a separate text-to-speech model.

## Install GGUFs

[ATD](https://huggingface.co/Jmica/Fish-Realtime1-Mini-ATD-GGUF-audiocpp)
and [Thinker](https://huggingface.co/Jmica/Fish-Realtime1-Mini-Thinker-GGUF-audiocpp)
default to Q8_0. Install either model independently.

```bash
uv run --no-project python tools/model_manager_v2.py install fish_atd --models-root models
uv run --no-project python tools/model_manager_v2.py install fish_realtime --models-root models
```

For a smaller Thinker, add `--precision q4_k` or `--precision q3_k` to the
second command. These variants change only the routed expert weights.

## Turn detection

[ATD](https://huggingface.co/fishaudio/realtime1-mini-atd) tracks the caller's
speech and the assistant's playback state. It returns one decision per 320 ms
of input. The first decision needs 5,360 samples, including 240 samples of
overlap. Subsequent decisions use 5,120 new samples each.

```bash
audiocpp_cli --family fish_atd --task turn --backend cpu \
  --model atd.gguf --audio sample_speech.wav
```

`custom_schema_output.data.chunks` contains the eight class probabilities, raw
label, aggregated label, and final `decoded` label. An eager end allows an agent
to prepare a reply. A resumed event cancels it. A committed end allows playback.
A backchannel can occur while the assistant is speaking.

Set `--request-option playing=true` for continuous assistant playback, or pass
intervals in seconds with `--request-option 'reply_spans=[[2.0,5.5]]'`. An
interval must overlap at least half a chunk for that chunk to count as playing.
Use `--mode streaming` for incremental decisions. Partial text contains one
JSON record per line. The final result includes all complete chunks.

### Request Options (use with `--request-option`)

| Option | Default | Meaning |
|---|---|---|
| `playing` | `false` | Assistant playback state for the input audio. |
| `reply_spans` | unset | JSON list of assistant playback intervals in seconds, e.g. `[[2.0,5.5]]`. |
| `soft_reset_chunks` | `906` | Allow a context reset at a quiet turn boundary after this many chunks. |
| `hard_reset_chunks` | `2000` | Reset the model context after this many chunks, including preroll. |
| `preroll_chunks` | `4` | Leading 320 ms silence chunks used to prime the decoder. |

The turn state survives a forced reset during speech.

## Thinker

[Thinker](https://huggingface.co/fishaudio/realtime1-mini-thinker) generates
text from speech. Use the `asr` task with an optional instruction and up to
120 seconds of audio.

```bash
audiocpp_cli --family fish_realtime --task asr --backend cuda \
  --model thinker.gguf --audio question.wav \
  --request-option 'instruct=Answer in one sentence.' \
  --request-option temperature=0
```

The response contains the reply or tool-call text. The application handles
tool execution. The token budget includes reasoning. Set
`--request-option enable_thinking=false` to start directly with the reply.
Streaming mode accepts audio in chunks and generates the reply at finalization.
To place the first eight layers of routed experts in host memory, add
`--session-option moe_cpu_expert_layers=8`. ATD has a dense backbone.

### Request Options (use with `--request-option`)

| Option | Default | Meaning |
|---|---|---|
| `system_prompt` | unset | Optional system message. |
| `instruct` | unset | Instruction before the user's audio. |
| `enable_thinking` | `true` | Allow reasoning before the reply. |
| `max_tokens` | `512` | Generation budget including reasoning. |
| `temperature` | `0.6` | Sampling temperature. Zero selects greedy decoding. |
| `top_p` | `0.9` | Cumulative probability cutoff. |
| `top_k` | `30` | Candidate count. Zero disables the cutoff. |
| `seed` | unset | Sampling seed. |

## Server

Configure `fish_atd` with task `turn` or `fish_realtime` with task `asr`.
Choose `offline` mode for [`/v1/tasks/run`](../../app/server/api.md#post-v1tasksrun).
For example, if the server model ID is `atd`, the following request uses a
WAV file on the server.

```bash
curl http://127.0.0.1:8080/v1/tasks/run \
  -H 'Content-Type: application/json' \
  -d '{"model":"atd","request":{"audio":"input.wav","options":{"preroll_chunks":"4"}}}'
```

## Conversion

Use a local snapshot of each checkpoint, including the configuration, license,
tokenizer files, safetensors index and shards. The ATD snapshot also supplies
its upstream notice.

| Checkpoint | Tested source revision |
| --- | --- |
| ATD | `86d58f08907d3c9f304eff936109f586516fb2d2` |
| Thinker | `ef956067ef3ec89fc59d9391719b5472854d8a59` |

```bash
uv run --no-project python tools/gguf/fish_realtime_convert.py \
  --source /path/to/realtime1-mini-atd --converter build/bin/audiocpp_gguf --output atd.gguf
uv run --no-project python tools/gguf/fish_realtime_convert.py \
  --source /path/to/realtime1-mini-thinker --converter build/bin/audiocpp_gguf --output thinker.gguf
```

The converter defaults to Q8_0 for the language backbone and keeps the audio
encoder at source precision except for FP16 convolutions. Token embeddings use
FP16. Thinker conversion splits packed gate and up projections into expert
banks and omits the optional speculative decoding head. Allow space in the
output directory for a temporary unquantized Thinker checkpoint alongside the GGUF.

## Checking ATD against Fish's examples

The reference check compares the decisions, playback states, resets and
probabilities with Fish's three saved predictions. Run it from the source
directory. Add `--streaming` to check the same recordings in chunks.

```bash
uv run --no-project python tests/fish_realtime/atd_reference.py \
  --source /path/to/realtime1-mini-atd --cli build/bin/audiocpp_cli \
  --model atd.gguf --backend cpu
```

## License

The weights use the [Fish Audio Community License v1.1](https://huggingface.co/fishaudio/realtime1-mini-thinker/blob/main/LICENSE).
Keep the license and attribution notice with distributed packages.
