# AudioCPP Command Usage

Use `audiocpp_cli` for direct model inference.

```bash
audiocpp_cli --task <task> --family <family> --model <model-dir> --backend <backend> [inputs] [outputs]
```

> **Always specify `--family` for model commands, including model-specific help.** Treat it as required; omission is supported only for backward compatibility. Automatic loader discovery without it can substantially slow startup and `--model ... --help`.

## Common Options

| Option | Values | Default | Meaning |
|---|---|---:|---|
| `--task` | `gen`, `tts`, `clon`, `vc`, `svc`, `s2s`, `asr`, `align`, `vad`, `diar`, `sep`, `vdes`, `midi`, `wake`, `cls`, `spk`, `turn` | required | User task. |
| `--family` | model family name | required | Selects the model implementation. Must match a registered loader (`audiocpp_cli --list-loaders`). |
| `--model` | local model directory | required | Path to local model assets. |
| `--backend` | `cpu`, `cuda`, `vulkan`, `metal`, `best` | `cpu` | Inference backend. |
| `--mode` | `offline`, `streaming` | `offline` | Run mode. Most models are offline. |
| `--device` | integer | `0` | Backend device index. |
| `--device-name` | string | not set | Select a backend device by ggml device name (e.g. `CUDA0`, `Vulkan1`) or unique case-insensitive description substring (e.g. `"RTX 5090"`, `"Intel"`). Mutually exclusive with `--device`; combine with `--backend` to disambiguate when the same GPU appears on multiple backends. |
| `--list-devices` | flag | off | List available backend devices and exit; combine with `--backend`/`--device` or `--device-name` to select one. Add `--json` for [machine-readable output](#listing-devices) with PCI ids and memory. |
| `--threads` | integer | `4` | Backend/OpenMP worker threads. |
| `--moe-cpu-share` | number, `0`–`1` | `0` | Global CPU share of disk-backed MoE expert-cache misses. |
| `--log` | flag | off | Print progress and timing logs to stdout. |
| `--log-file` | path | not set | Stream progress and timing logs to a file. |
| `--metrics` | flag | off | Print compact offline wall time, audio duration, RTF, realtime speed, sample rate, and channel metrics. |
| `--resample-kernel-cache-mb` | integer MiB | `32` | Memory for cached resampling kernels, evicting the least recently used first; `0` disables the cache. A kernel larger than the limit, such as the 84.5 MiB one for 44056 Hz to 16 kHz, is rebuilt on every call. |

## Common Inputs And Outputs

| Option | Used by | Meaning |
|---|---|---|
| `--text` | generation, TTS, ASR context, alignment transcript | Input text. |
| `--audio` | generation/editing, ASR, classification, wake word, VAD, diarization, separation, conversion, alignment | Input WAV, or `-` to stream raw PCM from stdin (requires `--mode streaming`). |
| `--input-format` | streaming ASR with `--audio -` | Raw PCM sample format, `s16le` or `f32le`. Default `s16le`. |
| `--input-rate` | streaming ASR with `--audio -` | Raw PCM sample rate in Hz. Default `16000`. |
| `--input-channels` | streaming ASR with `--audio -` | Raw PCM channel count. Default `1`. |
| `--voice-ref` | voice clone / voice design / some VC paths | Reference voice WAV. |
| `--language` | language-aware models | Language code. |
| `--out` | single-primary-output models | Output file path, such as WAV for audio tasks or MIDI/JSON for MuScriptor. |
| `--out-dir` | multi-output or batch models | Output directory. |
| `--out-format` | audio outputs written by `--out` / `--out-dir` | WAV sample format: `pcm16` (default), `pcm24`, or `float32`. `float32` keeps samples above full scale instead of clipping them. |
| `--segments-out` | VAD | Speech segments JSON. |
| `--vad-chunks-out` | offline VAD | VAD-based audio chunk windows JSON. |
| `--turns-out` | diarization | Speaker turns JSON. |
| `--words-out` | ASR/alignment | Word timestamps JSON. Sets `return_timestamps`. For `kokoro_tts` the entries are phoneme groups, not written words — read [its page](models/kokoro_tts.md#phoneme-group-timings) before joining them to text. |
| `--audio-chunk-seconds` | ASR | Split long audio before model inference, where supported. |
| `--audio-chunk-mode` | ASR/alignment | `auto`, `fixed`, `vad`, or `none`, where supported. |

## Common Generation Options

Omit these unless you need explicit control. Seed defaults are model-specific:
some models choose a random seed when omitted, while others use a fixed default
(for example, AudioSR uses 42 and MiDashengLM uses 0). Explicit `seed=-1`
selects a fresh random seed for each request in the CLI, server and C API.
It is resolved once before preparation and reused throughout that request,
including streaming and internal chunks. With `--log`, `request.seed` records
the resolved integer for replay. Generated seeds fit `0..2147483647`; explicit
nonnegative seeds retain each model's existing range. Models without seed
support retain their existing validation. `0` is an ordinary fixed seed.

For OpenAI speech and native task JSON, use top-level `"seed": -1` or
`"options": {"seed": "-1"}`. Other endpoints retain their existing option
transport; this does not add new top-level fields to their API schemas.
For C++, call `engine::runtime::resolve_random_seed(request.options)` before
preparation and use the same request for execution; direct virtual session
calls do not pass through the CLI/server adapters.

| Option | Values | Meaning |
|---|---|---|
| `--seed` | integer | Fixed seed, or `-1` for a fresh random seed per request. |
| `--max-tokens` | integer | Maximum generated tokens for AR/LLM-style models. |
| `--max-steps` | integer | Maximum diffusion or generation steps for models that expose it. |
| `--temperature` | float | Sampling temperature. |
| `--top-k` | integer | Top-k sampling limit. |
| `--top-p` | float in `(0, 1]` | Nucleus sampling limit. |
| `--repetition-penalty` | float | Penalize repeated tokens. |
| `--do-sample` | `true`, `false` | Enable sampling instead of greedy decode. |
| `--guidance-scale` | float | Classifier-free guidance scale. |
| `--num-inference-steps` | integer | Diffusion/flow denoising steps. |
| `--text-chunk-size` | integer chars | Split long text where supported, including TTS text. |
| `--text-chunk-mode` | `default`, `tag_aware`, `japanese`, `endline` | Select text chunking mode where supported. |

## Batch Inputs

| Option | Meaning |
|---|---|
| `--request-sequence <json>` | Run multiple JSON requests through one offline model session. |
| `--batch-text-file <txt>` | One request per non-empty text line. |
| `--batch-text-dir <dir>` | One request per `.txt`, `.md`, or `.json` file; each file is normalized into a single paragraph. |
| `--batch-audio-dir <dir>` | One request per `.wav` file. |
| `--batch-audio-role audio\|voice_ref\|source_audio\|target_voice\|prosody_ref\|style_ref` | How to use each batch WAV. |
| `--batch-merge-audio none\|concat` | Keep outputs separate or concatenate generated audio. |
| `--batch-manifest-out <json>` | Write a batch output manifest. |

`--batch-text-dir` reads `.txt` and `.md` files as plain text. For `.json`, use either a JSON string root or an object with a string `input` or `text` field.

Use `--request-sequence` when you want to send multiple requests in one long-lived offline session:

```bash
audiocpp_cli --task tts --family pocket_tts \
  --model models/PocketTTS-GGUF/english/pocket-tts-english-q8_0.gguf \
  --backend cuda \
  --request-sequence requests.json \
  --out-dir outputs \
  --metrics
```

The JSON may be either an array or an object with a `requests` array. Each item is parsed like one CLI request. Use `id` as the request name; with `--out-dir`, primary audio is written as `<out-dir>/<id>.wav`. There is no per-request `out` field.

```json
{
  "requests": [
    {
      "id": "speaker1_output",
      "text": "First text",
      "voice_ref": "voices/speaker1.wav",
      "reference_text": "Reference transcript 1",
      "seed": 1234
    },
    {
      "id": "speaker2_output",
      "text": "Second text",
      "voice_ref": "voices/speaker2.wav",
      "reference_text": "Reference transcript 2",
      "seed": 1234
    }
  ]
}
```

For each request id, `--metrics` prints `metrics[<id>].wall_ms`, `audio_duration_ms`, `rtf`, `x_realtime`, `sample_rate`, and `channels`.

A request can also pass input artifacts in an `artifacts` array, in the shape the server's [`/v1/tasks/run`](../app/server/README.md#post-v1tasksrun) takes: `id`, `kind`, `payload` (Base64) or `path` (a file holding the bytes, relative to the JSON file), and optional `meta`. Workflow requests take the same field, with paths relative to the workflow file.

## Listing Devices

`--list-devices` prints every backend device with the `--backend`/`--device` pair that selects it. Add `--json` to print one JSON document on stdout instead, with PCI ids and memory. `audiocpp_server --list-devices --json` prints the same document. ggml and driver start-up messages go to stderr. Builds from before `--json` was added ignore it and print the text listing, so a caller can check that stdout starts with `{`.

```bash
audiocpp_cli --list-devices --json | python3 -m json.tool
```

Abridged output from a CUDA and Vulkan build; the real document is one line:

```json
{
  "schema_version": 1,
  "devices": [
    {
      "backend": "cuda",
      "registry": "CUDA",
      "index": 0,
      "name": "CUDA0",
      "description": "NVIDIA GeForce RTX 5090",
      "type": "gpu",
      "pci_bus_id": "0000:01:00.0",
      "memory": {
        "free_bytes": 29778771968,
        "total_bytes": 33743044608
      },
      "caps": {
        "async": true,
        "host_buffer": true,
        "buffer_from_host_ptr": false,
        "events": true
      }
    },
    {
      "backend": "cpu",
      "registry": "CPU",
      "index": 0,
      "name": "CPU",
      "description": "AMD Ryzen 9 9950X3D 16-Core Processor",
      "type": "cpu",
      "pci_bus_id": null,
      "memory": {
        "free_bytes": 17498980352,
        "total_bytes": 32635379712
      },
      "caps": {
        "async": false,
        "host_buffer": false,
        "buffer_from_host_ptr": true,
        "events": false
      }
    }
  ]
}
```

| Field | Meaning |
|---|---|
| `schema_version` | `1`. Later versions may add fields; a change that breaks readers bumps it. |
| `backend` | The `--backend` value that selects the device: `cpu`, `cuda`, `hip`, `vulkan` or `metal`. `null` when no `--backend` value selects it, as for BLAS. |
| `registry` | ggml registry name, the prefix in the text listing: `CUDA` (`MUSA` on MUSA builds), `ROCm`, `Vulkan`, `MTL`, `BLAS` or `CPU`. |
| `index` | The `--device` value, and the server's `device`. It counts within the registry, after `CUDA_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES` or `GGML_VK_VISIBLE_DEVICES` filtering. `--backend cpu` ignores `--device`. |
| `name` | ggml device name, such as `CUDA0` or `Vulkan1`. |
| `description` | Device name from the driver, such as `NVIDIA GeForce RTX 5090`. |
| `type` | `cpu`, `gpu`, `igpu`, `accel` or `meta`. |
| `pci_bus_id` | Lower-case `domain:bus:device.function`, such as `0000:01:00.0`. `nvidia-smi` prints the same id with an 8-digit domain (`00000000:01:00.0`). A GPU that both CUDA and Vulkan list has the same id in both. `null` for Metal, CPU and BLAS, and on Vulkan drivers without `VK_EXT_pci_bus_info`. |
| `memory` | `free_bytes` and `total_bytes` as exact integers. `null` when the device reports no total, as BLAS does, or a free figure above its total. |
| `caps` | ggml device capabilities: `async`, `host_buffer`, `buffer_from_host_ptr` and `events`. |

A value the backend does not report is `null`. ggml itself falls back to an estimate in two places, both in the table below: for the CPU, where the listing reports the host's available memory instead, and for Vulkan without `VK_EXT_memory_budget`, where free equals total.

`free_bytes` is a snapshot taken while the listing runs. Except on Metal, it covers the whole device, including memory other processes hold. Backends measure it differently:

| Backend | `total_bytes` | `free_bytes` |
|---|---|---|
| CUDA, HIP | `cudaMemGetInfo` / `hipMemGetInfo`, which leaves out memory the driver reserves: on NVIDIA, `nvidia-smi`'s `memory.total` minus `memory.reserved` | Free memory from the same call. The listing reads it after creating its own context on the device, so the figure already excludes one context. On Linux, integrated GPUs, and every device while `GGML_CUDA_ENABLE_UNIFIED_MEMORY` is set (to any value, `0` included), report `MemAvailable` from `/proc/meminfo` instead, against the device's own total. |
| Vulkan | Device-local heaps (on NVIDIA, `nvidia-smi`'s `memory.total`); every heap on an integrated GPU | Heap budget minus heap usage, from `VK_EXT_memory_budget`. Without that extension, ggml reports the heap size, so free equals total whatever is in use. |
| Metal | `recommendedMaxWorkingSetSize` | That minus `currentAllocatedSize`, which counts only this process's allocations. |
| CPU | Physical RAM | Memory the host can still allocate: `MemAvailable` on Linux, available physical memory on Windows, and free + inactive + purgeable pages on macOS. The server's `--min-free-memory-mb` guard checks the same figure. |

`--json` reads each CUDA or HIP device's PCI id and memory through ggml's device properties, which query memory and so create the device's primary context; the plain listing creates none. On an RTX 5090 with CUDA 13.4, the context held 498 MiB of VRAM until the command exited and added about 0.1 s. On Vulkan, `--json` added no measurable time or VRAM.

If a CUDA or HIP device cannot give the process a context, for example a GPU in exclusive-process mode that another process holds, or one too full for a new context, ggml stops the process: `--json` exits with a non-zero status, prints nothing on stdout and reports the CUDA error on stderr. The plain `--list-devices` still works in that state.

## Model Docs

| Need | Doc |
|---|---|
| Speech, voice clone, long-form TTS | [tts.md](tts.md) |
| Music and sound generation | [music_generation.md](music_generation.md) |
| Video lip synchronization | [LatentSync](models/latentsync.md) |
| Streaming portrait video | [SoulX-FlashHead](models/soulx_flashhead.md) |
| OmniVoice TTS, voice cloning, voice design, and streaming | [models/omnivoice.md](models/omnivoice.md) |
| ASR models | [asr.md](asr.md) |
| Classification, wake-word and turn detection, VAD, diarization, speaker embeddings, and forced alignment | [speech_analysis.md](speech_analysis.md) |
| Audio tools, voice conversion, codec, and source separation | [audio_tools.md](audio_tools.md) |

### Backend implementation

`--backend-impl <name>` selects an optional implementation of the chosen backend,
for example `--backend hip --backend-impl gfx1151_v1`. Omission or `default` keeps the
existing implementation. This is backend configuration, not a model session
option. Availability depends on the build and device; see [HIP](build/HIP.md).

### Shared MoE session controls

Drama 3, Ming3 Audio (Thinker), Nemotron Transcribe (decoder), Zonos2, Zonos3 and Zonos3-Small accept these
canonical session options. Each CLI flag is equivalent to
`--session-option <key>=<value>`; boolean flags take `true` or `false`.
An explicit zero share is disabled. Active placement policies require staged expert storage on a supported MoE path.

| Session key | CLI flag | Meaning |
|---|---|---|
| `moe_disk_experts` | `--moe-disk-experts` | Stage native expert banks through bounded caches instead of keeping full banks resident. |
| `moe_pin_experts` | `--moe-pin-experts` | Retain complete staged expert banks in pinned host RAM; requires backend support. |
| `moe_expert_cache_size` | `--moe-expert-cache-size` | Slots per staged layer; at least top-k (twice top-k for Zonos2, Zonos3 and Zonos3-Small) and at most the expert count. |
| `moe_host_expert_cache_size` | (session option only) | RAM slots per staged layer. A positive value also enables direct SSD reads on Linux. Zero (default) disables both. Use at least the backend slot count and at most the layer's expert count. |
| `moe_overlap_prefill` | (session option only) | CUDA only. With pinned staged experts, a step that needs more experts than the cache holds uploads the next group into one half of the cache while the other half computes. Default true. False restores whole-cache groups with upload and compute in turns, which can be faster for some workloads. |
| `moe_disk_expert_pread` | (session option only) | Apple only. Read misses for all projections in one batch with `pread`. Off by default. Requires staged, unpinned experts and no host cache. |
| `moe_disk_expert_read_threads` | `--moe-disk-expert-read-threads` | Host staging readers, 1–64; parallel reads require OpenMP or Apple dispatch. |
| `moe_cpu_expert_layers` | `--moe-cpu-expert-layers` | First N routed MoE layers execute on CPU. |
| `moe_cpu_expert_mmap` | (session option only) | Resident CPU layers read their native expert banks straight from the GGUF's read-only mapping instead of copying them into memory: no anonymous RAM for the banks and no copy at load, the pages come from (and are shared with) the page cache. Default false. A bank the file does not hold as native storage of the bound shape is copied as before. |
| `moe_cpu_share` | `--moe-cpu-share` | Compatibility spelling for `placement_cpu_share` with the specified share, 0–1. |
| `moe_policy` | `--moe-policy` | Independent placement and eviction selection, separated by a comma. |

| Model | Disk | Pin | Cache slots | Read threads | CPU layers | CPU share |
|---|---|---|---|---|---|---|
| [Drama 3](models/fish_drama3.md) | false | false | 32 | 1 | 4 | 0 |
| [Ming3 Audio](models/ming3_audio.md) | false | true (false on Metal) | 8 | 1 | 0 | 0 |
| [Nemotron Transcribe](models/nemotron_transcribe.md) | false | false | 8 | 4 | 0 | 0 |
| [Zonos2](models/zonos2.md) | false | false | 8 | 1 | 0 | 0 |
| [Zonos3](models/zonos3.md) | false | false | 16 | 1 | 0 | 0 |
| [Zonos3-Small](models/zonos3_small.md) | false | false | 16 | 1 | 0 | 0 |

The CPU-layer count selects MoE ordinals `0..N-1`, not backbone indices;
dense-only layers do not count. CPU-selected layers take precedence over
`moe_cpu_share`. They retain full CPU banks in resident mode and bounded CPU
caches in staged mode; selecting CPU does not implicitly pin full banks.

**Positional reads on Apple platforms**

For a model larger than available RAM, try
`--moe-disk-experts true --moe-pin-experts false --moe-disk-expert-read-threads 8 --session-option moe_disk_expert_pread=true`.
Keep `moe_host_expert_cache_size` at zero. This path uses buffered positional reads with Apple dispatch.
The workers can read multiple projections of a single missing expert at once. Contiguous standard CPU
tensors receive the bytes directly. Other buffers, including Metal, use the normal ggml upload path.
Routing and cache capacity stay the same. Compare `disk_experts.read_ms` and `metrics.wall_ms` with
`--log --metrics` on the same backend, model and input. Speed depends on storage and memory pressure.

**Bounded RAM cache and direct SSD reads**

For a bounded RAM cache, set `moe_disk_experts=true`, `moe_expert_cache_size=16`
and `moe_host_expert_cache_size=64` on a model with at least 64 experts per layer.
The engine reads missing experts from the GGUF into native-format host slots
and evicts the least recently used entries. Hybrid CPU execution and backend
uploads share those slots. Leave the RAM cache disabled when the file fits in
memory. Do not combine it with `moe_pin_experts=true`.

On Linux, enabling the RAM cache automatically enables direct SSD reads
(`O_DIRECT` with `pread`). This avoids caching the same expert weights in both
the RAM slots and the OS page cache. The filesystem must support direct I/O.
macOS and Windows use buffered reads.

Positive `moe_cpu_share` requires `moe_disk_experts=true`.
Ming3 Audio and Nemotron accept pinning as inactive in resident mode. Drama 3
rejects `pin=true` without staging for both `moe_pin_experts` and
`fish_drama3.pin_experts`, preserving alias equivalence.

Legacy aliases are `<family>.disk_experts`, `<family>.pin_experts`,
`<family>.expert_cache_size`, and `<family>.disk_expert_read_threads`, where
family is `fish_drama3`, `ming3_audio`, `nemotron_transcribe`, `zonos2` or `zonos3`.
`fish_drama3.cpu_expert_layers` is also a legacy alias. For Ming3 Audio
and Nemotron, use the shared `moe_cpu_expert_layers` key.
Supplying a canonical key and its prefixed alias is an error, even if their
values agree. Use only one spelling per control.

For recipes, scope every MoE option to its model role, for example
`--session-option <role>.moe_disk_experts=true`. Unscoped `moe_*` options and
their convenience CLI flags are rejected for recipes. In mixed workflows, use
each MoE step's `session_options`: workflow-wide session options are inherited
by all model steps, including models that reject MoE controls. Setting an
inherited control to `false` does not remove it.

For example, add `--moe-disk-experts true --moe-cpu-expert-layers 2` to a CLI
command. In server configuration, put the same controls inside the selected
model's `session_options`, not at the top level or in request options:

```json
"session_options": {
  "moe_disk_experts": true,
  "moe_cpu_expert_layers": 2,
  "moe_expert_cache_size": 8
}
```

### Independent MoE policies

Select one placement policy, one eviction policy, or both. An omitted stage retains its default behavior. Placement and eviction parameters are scoped independently:

```bash
--moe-disk-experts true \
--moe-policy placement_cpu_share,cache_frequency_aware \
--session-option moe_policy_params.placement.share=0.5 \
--session-option moe_policy_params.eviction.decay_steps=128
```

Use the same keys in a server model's `session_options`:

```json
"session_options": {
  "moe_disk_experts": true,
  "moe_policy": "placement_cpu_share,cache_frequency_aware",
  "moe_policy_params.placement.share": "0.5",
  "moe_policy_params.eviction.decay_steps": "128"
}
```

| Stage | Policy | Parameters |
|---|---|---|
| Placement | `default` | Existing GPU staging; no CPU miss sharing. |
| Placement | `placement_cpu_share` | `share`: fraction in `[0,1]`, default `0`. GPU hits and vacant-slot fills stay on GPU. |
| Placement | `placement_cost_aware` | Positive initial estimates `cpu_ms_per_row` (default `0.02`), `gpu_ms_per_row` (`0.002`) and `upload_bytes_per_ms` (`10000000`); successful phase measurements update shape-specific estimates. |
| Eviction | `default` | Least-recently-used eligible slots. |
| Eviction | `cache_frequency_aware` | `decay_steps`: positive logical-access interval, default `128`; lower-frequency eligible experts are evicted first. |

Active placement policies and non-default eviction policies require staged storage. Whole-layer CPU placement overrides fractional placement. Cache policies choose only among slots whose queued consumers have completed; the engine controls batch capacity and synchronization. Duplicate stage selections and unknown parameters are errors. Do not combine `moe_cpu_share` with an explicit placement selection; use its scoped `share` parameter instead. Policy selection does not change precision or weight format. These policies are experimental and can change generation output; validate task quality before deployment.

### Experimental hybrid MoE execution

`--moe-cpu-share 0.5` lets eligible GPU sessions compute half of subsequent
expert-cache misses on CPU. It is a common model session option, equivalent to
`--session-option moe_cpu_share=0.5`. Recipes select a role explicitly with
`--session-option <role>.moe_cpu_share=0.5`; workflows can set it in a step's
`session_options`. In server configuration, set
`"moe_cpu_share": 0.5` inside the selected model's `session_options` object.
It is not a top-level server setting or a backend option.

Enable `moe_disk_experts=true` first. The session-owned MoE engine handles routing, expert staging and CPU/GPU execution; models retain their architecture-specific shared branches and state. Resident expert banks keep direct graph execution. The cache fills first, hits execute on GPU before new uploads, and CPU-share selection ranks experts by assignment count. Fractional carry is tracked separately for each layer's prepared execution program and resets on cache invalidation.
Native host weights are borrowed without expanding the complete bank to F32;
CPU threads follow `--threads` or the server's `threads` setting.

Zero, the default, preserves ordinary execution. Computing experts on CPU can
cost more than uploading them, so measure the target workload. Native quantized
CPU/GPU arithmetic differs and can change generated tokens and speech quality.
This is not a parity-preserving option: short Drama3 requests can omit speech.
Validate task outputs before enabling it in a pipeline.
Automatic region execution currently requires F32 activations and a region
contained in one scheduler split; incompatible registered regions fail explicitly.
