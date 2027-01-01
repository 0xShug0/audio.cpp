<!-- Generated from server_contract.json by tools/docs/generate_server_api.py. Do not edit directly. -->

# Server API Reference

For installation, server configuration, CLI mappings and voice setup, start with the [server guide](README.md).
This OpenAPI document describes the ordinary HTTP server. Parallel-runtime extensions are outside this contract. Optional frontend modules can add or transform routes and encodings; consult their documentation. This is the contract document version, not the binary version: GET /health returns the running build version and revision.

Examples use http://127.0.0.1:8080. Model IDs identify registered server entries; task, mode and input requirements remain model-dependent. Discover declared request options with GET /v1/models?include_params=true. An option listing is not a guarantee that every combination is supported.

The core server has no built-in HTTP authentication. Configuration, model loading and most file paths refer to the server machine.

Requests may wait for a model lock. busy_timeout_ms can shorten the configured ceiling; zero requests no client-side bound but does not remove the server ceiling. Capacity/invalid-request errors return 400, busy/memory errors 503, missing routes 404, disabled management 403, and uncategorized exceptions 500. Some malformed fields and unknown model IDs currently reach that 500 path; clients must not assume every caller error is 400. HTTP errors use an error object with message and type. After SSE headers have been sent, failures use a data frame with type=error instead of changing HTTP status. Success normally ends with data: [DONE]; generic task SSE has no done marker on error.

The server-wide max_request_body_bytes defaults to 2 GiB for buffered requests. Live PCM has separate live_ingest limits. SSE uses text/event-stream and X-Accel-Buffering: no; buffering proxies must be disabled. OPTIONS preflight is available when UI or configured CORS handling enables it, with allowed methods GET and POST. Normal browser CORS restrictions still apply.

The JSON contract is maintained alongside the handlers. Regenerate this reference with `python tools/docs/generate_server_api.py`; `--check` checks for stale outputs. Normal C++ builds do not require Python. GET /openapi.json returns the source contract embedded in the binary.

## Contents

- [GET /openapi.json](#get-openapijson)
- [GET /health](#get-health)
- [GET /v1/models](#get-v1models)
- [POST /v1/audio/speech](#post-v1audiospeech)
- [POST /v1/audio/speech/live](#post-v1audiospeechlive)
- [POST /v1/audio/transcriptions](#post-v1audiotranscriptions)
- [POST /v1/audio/transcriptions/details](#post-v1audiotranscriptionsdetails)
- [POST /v1/batches/transcriptions](#post-v1batchestranscriptions)
- [POST /v1/audio/alignments](#post-v1audioalignments)
- [POST /v1/audio/transcriptions/live](#post-v1audiotranscriptionslive)
- [POST /v1/audio/transcriptions/live/details](#post-v1audiotranscriptionslivedetails)
- [GET /v1/audio/voices](#get-v1audiovoices)
- [POST /v1/tasks/run](#post-v1tasksrun)
- [POST /v1/tasks/stream](#post-v1tasksstream)
- [POST /v1/tasks/batch](#post-v1tasksbatch)
- [POST /v1/tasks/unload_models](#post-v1tasksunload_models)
- [POST /v1/tasks/unload_all_models](#post-v1tasksunload_all_models)
- [GET /v1/recipes](#get-v1recipes)
- [POST /v1/recipes/run](#post-v1recipesrun)
- [POST /v1/models/load](#post-v1modelsload)
- [POST /v1/models/unload](#post-v1modelsunload)
- [POST /v1/ui/path-status](#post-v1uipath-status)
- [POST /v1/ui/upload](#post-v1uiupload)
- [GET /v1/ui/voice-preview](#get-v1uivoice-preview)
- [GET /v1/ui/models-root](#get-v1uimodels-root)
- [POST /v1/ui/models-root](#post-v1uimodels-root)
- [POST /v1/ui/browse-directories](#post-v1uibrowse-directories)
- [POST /v1/ui/models/install](#post-v1uimodelsinstall)
- [POST /v1/ui/models/install/stop](#post-v1uimodelsinstallstop)
- [POST /v1/ui/models/clean-partial](#post-v1uimodelsclean-partial)
- [POST /v1/ui/models/delete](#post-v1uimodelsdelete)
- [GET /v1/ui/models/install-status](#get-v1uimodelsinstall-status)
- [GET /v1/ui/models/package-sizes](#get-v1uimodelspackage-sizes)
- [GET /](#get-)
- [GET /index.html](#get-indexhtml)
- [GET /sw.js](#get-swjs)
- [GET /service-worker.js](#get-service-workerjs)
- [GET /favicon.ico](#get-faviconico)

- [Shared schemas](#shared-schemas)

## `GET /openapi.json`

Returns the OpenAPI JSON embedded in this server binary. Available without
--ui or native model management, and does not load model weights.
The source JSON is embedded directly; no runtime file or parser is required.

### Responses

| Status | Content type | Schema | Description |
|---|---|---|---|
| 200 | `application/json` | object | The complete OpenAPI 3.1 JSON document, encoded as UTF-8. |
| default | `application/json` | [Error](#schema-error) | Error. Status depends on the handler and when the failure occurs; see the introduction. |

## `GET /health`

Returns server readiness and the number of registered model entries.

```json
{"status":"ok","backend":"cpu","models":1,"ui":true,"ui_management":false,"version":"dev","git":"1bbd8517","git_date":"2026-10-25"}
```

`version`, `git`, and `git_date` are the build values `audiocpp_server --version`
prints: the `AUDIOCPP_VERSION` CMake value (`dev` by default), the short commit,
and the commit date.

### Responses

| Status | Content type | Schema | Description |
|---|---|---|---|
| 200 | `application/json` | [Health](#schema-health) | Successful response. |
| default | `application/json` | [Error](#schema-error) | Error. Status depends on the handler and when the failure occurs; see the introduction. |

## `GET /v1/models`

Returns OpenAI-style model entries for the configured audio.cpp model ids.
Each entry's `configured` is `true` for an id the server config defines and
`false` for a model loaded later through `POST /v1/models/load`.
Each entry includes `device`, the effective backend device index after applying
an optional per-model override to the server default.

Four independent query flags add fields to each entry.

- `include_session_options=true` echoes the model's configured `session_options`.
- `include_params=true` adds `params`: the request options the model's spec
  declares under `options.request`, as the spec writes them (`name`, `type`,
  `required`, `description`, and `default`/`min`/`max` where given). An enum row
  that names a `preset` also carries the preset's `values`. A model whose spec
  declares no request options returns `"params": []`.
- `include_session_params=true` adds `session_params` from `options.session`
  with the same metadata and preset expansion. If none are declared, the
  server returns `"session_params": []`.
- `include_spec=true` adds the complete resolved model spec as `spec` when available.
  This uses the same spec as `params` and `session_params` and preserves preset
  references without expanding them. The entry's `task` and `mode` still describe
  the configured session.

```bash
curl 'http://127.0.0.1:8080/v1/models?include_spec=true'
```

The list describes options; it does not validate them. Requests are still checked
per model as before.

### Parameters

| Name | Location | Required | Type | Description |
|---|---|---|---|---|
| `include_session_options` | query | No | string | Set true or 1 to include configured session options. Values: `["true", "1"]`. |
| `include_params` | query | No | string | Set true or 1 to include declared request option metadata. Values: `["true", "1"]`. |
| `include_session_params` | query | No | string | Set true or 1 to include declared session option metadata. Values: `["true", "1"]`. |
| `include_spec` | query | No | string | Set true or 1 to include the complete resolved model spec when available. Values: `["true", "1"]`. |

### Responses

| Status | Content type | Schema | Description |
|---|---|---|---|
| 200 | `application/json` | object | Successful response. |
| default | `application/json` | [Error](#schema-error) | Error. Status depends on the handler and when the failure occurs; see the introduction. |

## `POST /v1/audio/speech`

OpenAI-style text-to-audio. The response is `audio/wav` by default.

The `model` field is a configured entry's `id`. `input` is the text to speak;
`voice` selects a [server preset, reference-library name, or model-native voice](README.md#voices).
Model-specific controls belong in `options` and must be accepted by that family.
For example, a BreezeTTS entry can receive `"options": {"instruct": "A calm narrator."}`.
A request the caller can fix (a body that is not JSON, a missing or ill-typed
field, an unknown `model`, an option the model does not accept) is answered with
400 `invalid_request_error`. For Tiny Voca, an unknown voice or a speed outside
the inclusive range 0.25 to 4 is also a caller error.

Top-level `instruct` forwards option `instruct`. It cannot be supplied together with `instructions`. The OpenAI-style top-level `instructions` field is distinct: the current server
maps it to the model option `instruction`. It is not a universal replacement for
`options.instruct`, and a model must accept that spelling. Use the model's
documented option names consistently with its configured request defaults.

Top-level `speed` (or `speaking_rate`) is a positive speech-rate multiplier when
the model spec declares support. Explicit values, including `1`, override the
configured speed default. For models without declared speed support, `1` is
accepted as omitted; other values are rejected. For Kokoro, use the
[GGUF published on September 22, 2026 (UTC)](https://huggingface.co/audio-cpp/audio.cpp-gguf/commit/406756ee8e3b16e902ce40112986c1010775f888)
or a later published version. Other model controls are not implied by OpenAI
API compatibility.

```bash
curl http://127.0.0.1:8080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -o out.wav \
  -d '{
    "model": "pocket-tts",
    "input": "audio.cpp is serving this request through the framework runtime.",
    "max_tokens": 96,
    "seed": 1234
  }'
```

For full `uint64` seed values, pass `seed` as a JSON string. JSON numeric seeds
below `2^53` are accepted, but larger JSON numbers may lose precision before
option parsing.

If no request voice is provided and the configured model has `default_voice_preset`, the server injects that preset automatically. Request-level `voice`, `voice_ref`, and `reference_text` override the configured default.
An empty string or `null` for `voice` is treated as omitted.

A preset's configured `options` fill missing request keys. Explicit request options override preset options with the same key. Different aliases are not merged; supplying conflicting aliases may produce a model validation error.

`voice_ref` accepts either a plain path string (server-side file) or an object with a `type`:

```json
"voice_ref": { "type": "path", "path": "voices/alice.wav" }
```

With `"type": "base64"`, the `data` field carries a base64-encoded WAV payload (a `data:audio/wav;base64,...` URI is also accepted), so cloning clients can inline the reference audio instead of staging a file on the server first. The decoded payload is limited to 5 MiB; larger references must use a path:

```bash
curl http://127.0.0.1:8080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -o out.wav \
  -d '{
    "model": "indextts2",
    "input": "Cloned from an inline reference.",
    "voice_ref": { "type": "base64", "data": "UklGRh..." },
    "reference_text": "Transcript of the reference audio."
  }'
```

Set `"response_format": "json"` to receive base64 WAV in a JSON response. In builds configured with `-DAUDIOCPP_BUILD_SERVER_FRONTENDS=ON -DAUDIOCPP_SERVER_FRONTENDS_DIR=external/audio.cpp-server-frontends -DAUDIOCPP_SERVER_FRONTEND_MODULES=mp3_encode`, `"response_format": "mp3"` returns `audio/mpeg` MP3 bytes for non-streaming speech requests.

For streaming-capable TTS models configured with `mode: "streaming"`, `stream_format` follows the OpenAI speech streaming shape:

```bash
curl -N http://127.0.0.1:8080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -H 'Accept: text/event-stream' \
  -d '{
    "model": "voxcpm2-stream",
    "input": "Stream this sentence as audio events.",
    "response_format": "pcm",
    "stream_format": "sse",
    "options": {
      "retry_badcase": false
    }
  }'
```

The SSE stream emits `speech.audio.delta` events with base64 PCM chunks, then `speech.audio.done`, then `data: [DONE]`. VoxCPM2 streaming requires `retry_badcase=false` because retrying a completed bad case is an offline-only behavior. Set `"stream_format": "audio"` with `"response_format": "pcm"` to receive raw PCM bytes over chunked transfer encoding instead.

Some versions of the optional `mp3_encode` frontend reject `response_format=pcm`
before the core handler. If this example returns that frontend error, use a
server built without that module for PCM streaming.

### Request: `application/json`

Schema: [SpeechRequest](#schema-speechrequest). Body required: yes.

| Field | Type | Required | Description |
|---|---|---|---|
| `model` | string | Yes | Registered model ID. |
| `input` | string | Yes | Text to synthesize, or a prompt for a compatible task. |
| `voice` | string or null | No | Configured preset, shared voice library name or native voice ID. Empty/null means omitted. |
| `voice_ref` | [SpeechVoiceReference](#schema-speechvoicereference) | No | Server-local WAV path, a typed path object, or inline Base64 WAV (including a data:audio/wav;base64 URI). The decoded inline reference limit is 5 MiB. The speech endpoint rejects explicit null; omit the field instead. |
| `reference_text` | string | No | Matching transcript for reference audio, if accepted by the model. |
| `language` | string | No | Language code passed to the model. Takes precedence over lang_code whenever present, even if empty or non-string. Without either field, the model's existing default behavior is preserved. |
| `lang_code` | string | No | Compatibility alias for language, used only when language is absent. Non-string values are ignored. |
| `options` | [Options](#schema-options) | No | Model-specific option names and values. Acceptance, ranges and defaults belong to the selected model. Explicit request keys override configured defaults; do not send conflicting aliases. |
| `instruct` | string | No | Forwarded as option instruct. Cannot be combined with instructions. |
| `instructions` | string | No | Forwarded as option instruction. Cannot be combined with instruct. |
| `speed` | number | No | Positive rate. Unsupported models accept 1 as omitted and reject other values. Takes precedence over speaking_rate when both are supplied. Greater than: `0`. |
| `speaking_rate` | number | No | Alias accepted when the model declares support; neutral 1 is allowed for unsupported models. Greater than: `0`. |
| `seed` | [Seed](#schema-seed) | No | Deterministic seed; -1 selects a fresh random seed. Use a decimal string for the full uint64 range to avoid JSON floating-point precision loss. |
| `stream` | boolean | No | True enters streaming. Requires a streaming model. Default: `false`. |
| `stream_format` | string | No | Presence enters streaming; supported values are sse and audio. Default inside the streaming handler is sse. Values: `["sse", "audio"]`. |
| `response_format` | string | No | Offline default wav; json/b64_json return Base64 WAV; pcm returns raw 16-bit little-endian PCM without a header, with the rate in `X-Audio-Sample-Rate`. Streaming requires pcm. Other offline strings currently fall through to WAV; mp3 requires the optional encoder frontend. |
| `busy_timeout_ms` | integer | No | Minimum: `0`. |
| `temperature` | [OptionValue](#schema-optionvalue) | No | JSON value converted to an option string: strings stay unchanged; numbers/booleans use their textual form; objects, arrays and null are JSON-serialized. Model validation determines whether that string is accepted. Null top-level shortcut fields are omitted instead. |
| `top_k` | [OptionValue](#schema-optionvalue) | No | JSON value converted to an option string: strings stay unchanged; numbers/booleans use their textual form; objects, arrays and null are JSON-serialized. Model validation determines whether that string is accepted. Null top-level shortcut fields are omitted instead. |
| `top_p` | [OptionValue](#schema-optionvalue) | No | JSON value converted to an option string: strings stay unchanged; numbers/booleans use their textual form; objects, arrays and null are JSON-serialized. Model validation determines whether that string is accepted. Null top-level shortcut fields are omitted instead. |
| `max_tokens` | [OptionValue](#schema-optionvalue) | No | JSON value converted to an option string: strings stay unchanged; numbers/booleans use their textual form; objects, arrays and null are JSON-serialized. Model validation determines whether that string is accepted. Null top-level shortcut fields are omitted instead. |
| `max_steps` | [OptionValue](#schema-optionvalue) | No | JSON value converted to an option string: strings stay unchanged; numbers/booleans use their textual form; objects, arrays and null are JSON-serialized. Model validation determines whether that string is accepted. Null top-level shortcut fields are omitted instead. |
| `repetition_penalty` | [OptionValue](#schema-optionvalue) | No | JSON value converted to an option string: strings stay unchanged; numbers/booleans use their textual form; objects, arrays and null are JSON-serialized. Model validation determines whether that string is accepted. Null top-level shortcut fields are omitted instead. |
| `guidance_scale` | [OptionValue](#schema-optionvalue) | No | JSON value converted to an option string: strings stay unchanged; numbers/booleans use their textual form; objects, arrays and null are JSON-serialized. Model validation determines whether that string is accepted. Null top-level shortcut fields are omitted instead. |
| `num_inference_steps` | [OptionValue](#schema-optionvalue) | No | JSON value converted to an option string: strings stay unchanged; numbers/booleans use their textual form; objects, arrays and null are JSON-serialized. Model validation determines whether that string is accepted. Null top-level shortcut fields are omitted instead. |

### Responses

| Status | Content type | Schema | Description |
|---|---|---|---|
| 200 | `audio/wav` | string | PCM16 WAV, Base64 WAV JSON, raw PCM stream or speech SSE, depending on request. |
| 200 | `application/json` | [SpeechJson](#schema-speechjson) | PCM16 WAV, Base64 WAV JSON, raw PCM stream or speech SSE, depending on request. |
| 200 | `application/octet-stream` | string | PCM16 WAV, Base64 WAV JSON, raw PCM stream or speech SSE, depending on request. |
| 200 | `text/event-stream` | string | PCM16 WAV, Base64 WAV JSON, raw PCM stream or speech SSE, depending on request. |
| default | `application/json` | [Error](#schema-error) | Error. Status depends on the handler and when the failure occurs; see the introduction. |

Response headers (200):

- `X-AudioCPP-Wall-Ms`: Inference wall time in milliseconds. Present on non-streaming WAV responses.
- `X-AudioCPP-Audio-Duration-Ms`: Output duration in milliseconds. Present on non-streaming WAV responses.
- `X-AudioCPP-RTF`: Wall time divided by audio duration. Present on non-streaming WAV responses.

### SSE event payloads

Each frame is `data: <JSON>` followed by a blank line. See the operation description for completion and error rules.

- [SpeechDelta](#schema-speechdelta)
- [SpeechDone](#schema-speechdone)
- [StreamError](#schema-streamerror)

## `POST /v1/audio/speech/live`

`POST /v1/audio/speech/live` is the live-ingest variant for speech-to-speech models: the request body is raw PCM sent with `Transfer-Encoding: chunked`, and the response can emit audio while the input stream is still open. `input` is the text a text-to-speech model speaks and is required for it. A speech-to-speech or voice-conversion entry (task `s2s`, `vc` or `svc`) takes it as an optional prompt, such as PersonaPlex's persona prompt or the system prompt of LFM2.5-Audio or LFM3-Audio, and without it the model uses its default. The route's `speech.audio.done` timing reports `ttft_ms` only when first output audio occurs after the input stream ends. If output audio starts before the input stream closes, `ttft_ms` is `null`, `first_audio_before_input_end=true`, and `overlap_ms` reports how much earlier the first output arrived. `request_start_to_first_audio_ms` is also included for transport diagnostics.

With `return_text=true` (or `1`), the stream also carries the text the model writes as it speaks, such as a spoken reply's words. `speech.text.delta` events carry the text written since the previous event, in order with the audio deltas (an event's text comes before its audio), and `speech.text.done` carries the whole text before `speech.audio.done`:

```text
data: {"type":"speech.text.delta","delta":"Sure! How about"}
data: {"type":"speech.audio.delta","audio":"<base64 PCM>"}
...
data: {"type":"speech.text.done","text":"Sure! How about ..."}
data: {"type":"speech.audio.done","timing":{...}}
data: [DONE]
```

Without `return_text` the stream is audio only. `return_text` needs `stream_format=sse`; a model that writes no text ends the stream with an error event after its audio.

Uses the same full-duplex HTTP/1.1 transport requirements, PCM declaration bounds and live_ingest limits as live transcription below. Timing keys measure first audio, not first text. Query parameters provide the request settings; this route does not read a JSON body.

See [live transcription](#post-v1audiotranscriptionslive) for live_ingest configuration and proxy requirements. Normal input parameters and returned PCM still depend on the selected speech model; query sample_rate/channels describe input, not output.

### Parameters

| Name | Location | Required | Type | Description |
|---|---|---|---|---|
| `model` | query | Yes | string | Registered streaming model ID. |
| `sample_rate` | query | No | integer | Declared PCM sample rate. Default: `16000`. Minimum: `1000`. Maximum: `384000`. |
| `channels` | query | No | integer | Interleaved channel count. Default: `1`. Minimum: `1`. Maximum: `16`. |
| `sample_format` | query | No | string | Raw PCM representation. Default: `"s16le"`. Values: `["s16le", "f32le"]`. |
| `language` | query | No | string | Model language. |
| `busy_timeout_ms` | query | No | integer | Shorten the configured model wait ceiling. Minimum: `0`. |
| `input` | query | No | string | Optional model prompt; required for a TTS task. |
| `voice` | query | No | string | Configured preset/library/native voice. |
| `response_format` | query | No | string | Only pcm is accepted. Default: `"pcm"`. Values: `["pcm"]`. |
| `stream_format` | query | No | string | SSE or raw PCM output. Default: `"sse"`. Values: `["sse", "audio"]`. |
| `return_text` | query | No | string | Include text events; requires sse. Default: `"false"`. Values: `["true", "1", "false", "0"]`. |
| `seed` | query | No | string | Forwarded to the model option of this name. |
| `temperature` | query | No | string | Forwarded to the model option of this name. |
| `top_k` | query | No | string | Forwarded to the model option of this name. |
| `top_p` | query | No | string | Forwarded to the model option of this name. |
| `max_tokens` | query | No | string | Forwarded to the model option of this name. |
| `max_steps` | query | No | string | Forwarded to the model option of this name. |
| `repetition_penalty` | query | No | string | Forwarded to the model option of this name. |
| `guidance_scale` | query | No | string | Forwarded to the model option of this name. |
| `num_inference_steps` | query | No | string | Forwarded to the model option of this name. |
| `instructions` | query | No | string | Forwarded as system_prompt. |
| `reference_text` | query | No | string | Forwarded as the model option of this name. |
| `voice_id` | query | No | string | Forwarded as the model option of this name. |
| `system_prompt` | query | No | string | Forwarded as the model option of this name. |
| `text_temperature` | query | No | string | Forwarded as the model option of this name. |
| `text_top_k` | query | No | string | Forwarded as the model option of this name. |
| `do_sample` | query | No | string | Forwarded as the model option of this name. |

### Request: `application/octet-stream`

Schema: string. Body required: yes.

### Responses

| Status | Content type | Schema | Description |
|---|---|---|---|
| 200 | `text/event-stream` | string | Live speech response. |
| 200 | `application/octet-stream` | string | Live speech response. |
| default | `application/json` | [Error](#schema-error) | Error. Status depends on the handler and when the failure occurs; see the introduction. |

### SSE event payloads

Each frame is `data: <JSON>` followed by a blank line. See the operation description for completion and error rules.

- [SpeechDelta](#schema-speechdelta)
- [SpeechTextEvent](#schema-speechtextevent)
- [SpeechDone](#schema-speechdone)
- [StreamError](#schema-streamerror)

## `POST /v1/audio/transcriptions`

JSON transcription request using a server-local WAV audio path.

```bash
curl http://127.0.0.1:8080/v1/audio/transcriptions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3-asr",
    "audio": "/path/to/input.wav"
  }'
```

Also accepts a `multipart/form-data` upload, matching the OpenAI Whisper API convention used by real clients (e.g. Open WebUI). The request is routed to the multipart path based on the `Content-Type` header; the JSON path above still works unchanged.

```bash
curl http://127.0.0.1:8080/v1/audio/transcriptions \
  -F model=qwen3-asr \
  -F language=en \
  -F file=@/path/to/input.wav
```

`file` and `model` are required; `language` is optional. Uploaded WAV bytes are decoded in memory and are not written to a temporary file. In builds configured with `-DAUDIOCPP_BUILD_SERVER_FRONTENDS=ON -DAUDIOCPP_SERVER_FRONTENDS_DIR=external/audio.cpp-server-frontends -DAUDIOCPP_SERVER_FRONTEND_MODULES=audio_decode`, the frontend also accepts MP3 and FLAC input for this route, decodes it to a temporary WAV, and forwards that normalized request to the same core transcription handler.

For streaming-capable ASR models configured with `mode: "streaming"`, pass `stream=true` to receive OpenAI-style transcription SSE:

```bash
# Nemotron requires mono 16 kHz audio; prepare it before uploading.
ffmpeg -i /path/to/input.wav -ar 16000 -ac 1 input-16k.wav
curl -N http://127.0.0.1:8080/v1/audio/transcriptions \
  -F model=nemotron-stream \
  -F language=en-US \
  -F stream=true \
  -F file=@input-16k.wav
```

The stream emits `transcript.text.delta` events, one final `transcript.text.done` event containing the full transcript, then `data: [DONE]`.

Models with revisable hypotheses, currently Phonon-2, may additionally emit
`{"type":"transcript.text.partial","text":"..."}`. This is a whole provisional
transcript to replace in the display, never append to the committed deltas.
For these models, deltas contain finalized segments only. Other models retain
their existing event behavior. See [Phonon-2](../../docs/models/phonon2_asr.md).

`stream=true` streams the *output* of an already-uploaded file: the whole
recording is sent first, and the deltas describe decoding it. It can shorten
time to the first transcript on long audio, but nothing appears during the
upload. To send audio incrementally, use [live transcription](#post-v1audiotranscriptionslive).

### Request: `application/json`

Schema: [TranscriptionRequest](#schema-transcriptionrequest). Body required: yes.

| Field | Type | Required | Description |
|---|---|---|---|
| `model` | string | Yes |  |
| `audio` | string | No | Server-local WAV path; takes precedence over audio_path and file. |
| `audio_path` | string | No | Alias used when audio is absent. |
| `file` | string | No | Server-local path alias used when audio and audio_path are absent. |
| `language` | string | No |  |
| `text` | string | No | Recognition context; JSON uses text, not prompt. |
| `options` | [Options](#schema-options) | No | Model-specific option names and values. Acceptance, ranges and defaults belong to the selected model. Explicit request keys override configured defaults; do not send conflicting aliases. |
| `stream` | boolean | No | Default: `false`. |
| `busy_timeout_ms` | integer | No | Minimum: `0`. |

### Request: `multipart/form-data`

Schema: [TranscriptionMultipart](#schema-transcriptionmultipart). Body required: yes.

| Field | Type | Required | Description |
|---|---|---|---|
| `model` | string | Yes |  |
| `file` | string | Yes | Non-empty WAV upload. |
| `language` | string | No |  |
| `prompt` | string | No | Recognition context (text is also accepted). |
| `text` | string | No | Alias for prompt; the last matching multipart field wins. |
| `stream` | string | No | Accepted literals: true, True, 1, false, False, 0. Default: `"false"`. |
| `busy_timeout_ms` | string | No | Nonnegative integer. |

### Responses

| Status | Content type | Schema | Description |
|---|---|---|---|
| 200 | `application/json` | [Transcription](#schema-transcription) | Successful response. |
| 200 | `text/event-stream` | string | Successful response. |
| default | `application/json` | [Error](#schema-error) | Error. Status depends on the handler and when the failure occurs; see the introduction. |

### SSE event payloads

Each frame is `data: <JSON>` followed by a blank line. See the operation description for completion and error rules.

- [TranscriptDelta](#schema-transcriptdelta)
- [TranscriptPartial](#schema-transcriptpartial)
- [TranscriptDone](#schema-transcriptdone)
- [DiarizationEvent](#schema-diarizationevent)
- [StreamError](#schema-streamerror)

## `POST /v1/audio/transcriptions/details`

Same request as `POST /v1/audio/transcriptions` — JSON with a server-local path, or a `multipart/form-data` upload — with a richer response. Use it when the model produces timestamps or speaker labels and the caller wants them.

`/v1/audio/transcriptions` returns `text` and `timing` and nothing else, so a model that aligned every word or separated speakers has that work discarded on the way out. This route returns those fields instead. The response schema of the plain route is unchanged; existing clients see exactly what they see today.

```bash
curl http://127.0.0.1:8080/v1/audio/transcriptions/details \
  -F model=parakeet-tdt \
  -F file=@/path/to/input.wav
```

```json
{
  "text": "the task has completed successfully",
  "language": "en",
  "words": [
    {"word": "the", "start_sample": 3200, "end_sample": 6400, "confidence": 0.98}
  ],
  "sample_rate": 16000,
  "timing": { "wall_ms": 412.7, "audio_duration_ms": 2400.0, "rtf": 0.17 }
}
```

`text` and `timing` are always present and match the plain route. The rest appear only when the model produced them:

| Field | Present when | Contents |
|---|---|---|
| `language` | the model reports a detected or configured language | Language code. |
| `segments` | the model produces speech segments | `start_sample`, `end_sample`, `confidence`, and `text` where the segment carries it. |
| `speaker_turns` | the model diarizes | `start_sample`, `end_sample`, `speaker_id`, `confidence`, and `text` where present. |
| `words` | the model aligns words | `word`, `start_sample`, `end_sample`, `confidence`. |
| `sample_rate` | any of the three arrays above is present | Rate the sample offsets are counted in. Divide an offset by it for seconds. |

Spans are sample offsets rather than seconds because that is what the models report; `sample_rate` is what converts them, which is why it only appears alongside them.

Model request options go in a JSON body's `options` object or a multipart `options` form field (a JSON object, e.g. `-F 'options={"return_timestamps":true}'`), in both streaming and non-streaming modes.

### Streaming details

With `stream=true` (a form field, or `"stream": true` in a JSON body) this route streams the same events as
`/v1/audio/transcriptions` with `stream=true` and adds what the model reports while it decodes; for an ASR model the
final event carries the fields of the response above. [`/v1/audio/transcriptions/live/details`](#post-v1audiotranscriptionslivedetails)
does the same for live PCM.

| Event | Sent when | Contents |
|---|---|---|
| `transcript.text.delta` / `transcript.text.partial` | as on the plain stream | unchanged |
| `transcript.words.delta` | the model settles words while it decodes | `index` (where these words start in the final `words`), `words`: `word`, `start`, `end` (seconds), `start_sample`, `end_sample`, `confidence`; plus `sample_rate` |
| `input_audio_buffer.speech_started` / `input_audio_buffer.speech_stopped` | the model reports voice activity (endpointing) | `audio_start_ms` / `audio_end_ms`, `sample`, `sample_rate` |
| `transcript.text.segment` | the model closes a segment (endpointing) | `id` (`seg_<n>`, the index in the final `segments`), `start`, `end`, `start_sample`, `end_sample`, `confidence`, `text` where the segment carries it (Kroko's do not), `sample_rate` |
| `transcript.text.done` | at the end (ASR models) | `text`, then `language`, `segments`, `speaker_turns`, `words` and `sample_rate` exactly as in the response above (only what the model produced), and `timing` (`ttft_ms`) |

A diarization model (`task: "diar"`) streams on both details routes exactly as on the plain ones: `diarization.delta`
events and a final `diarization.done` with the complete `speaker_turns`, `sample_rate` and `timing`
([format](#post-v1audiotranscriptionslive)), not `transcript.text.done`.

The event names are OpenAI's (Transcriptions: `transcript.text.segment`; Realtime: `input_audio_buffer.speech_*`);
`transcript.words.delta` has no OpenAI counterpart. `confidence` is the model's value as in the response above (0 when
the model gives none).

Words lag the text: each word is sent once the model has settled it. Appended words (a model that commits words in
pieces) and the words of a model that marks its word lists final (GigaAM keeps back the word it is still decoding) are
sent as they come. A model that republishes its whole word list may still change the last word (Kroko extends its end
and its text), so that word waits until a later word follows it, the phrase ends, or the stream ends. A phrase ends
with a closed segment or the end of speech: the words that start before it are sent ahead of that
`transcript.text.segment` or `speech_stopped` event. If a model later changes a word that was already sent (Kroko
moves the end of a phrase's last word to the start of the next word, and may add punctuation), the word is sent again
from its `index` once a later word settles it: a client keeps its words before `index` and replaces the rest with
`words`. `words` is empty only when the model's list became shorter than what was sent. Applied in order, the deltas
give the final `words`.

Request options decide what the model produces, as on the non-streaming route: a model whose word timestamps are
optional (`return_timestamps`, e.g. GigaAM) sends words only when the request turns them on, and a model that does not
support them while streaming refuses the option. Request options:

- `chunking_strategy`: OpenAI's `{"type":"server_vad","silence_duration_ms":N}` (form field or JSON body field) ends a
  segment after N ms of silence; it becomes the model's `endpoint_silence_ms`. `threshold` 0.5 and `prefix_padding_ms`
  are accepted (the whole stream is transcribed, there is no buffer to pad); `"auto"`, other types and settings are
  refused with 400, as are values that do not read (`silence_duration_ms` and `prefix_padding_ms` are non-negative
  integers). Without `stream=true` the field is ignored, as before. A model without an `endpoint_silence_ms` option refuses it with an
  `error` event if it checks its options, and otherwise ignores it: Kroko ends phrases with `enable_endpoint` and its
  own `rule1/2/3_*` options (e.g. `rule2_min_trailing_silence_sec`) instead.
- `options`: model request options as a JSON object (form field; in a JSON body the existing `options` object), e.g.
  `-F 'options={"return_timestamps":"true"}'`. A form field that is not a JSON object is refused with 400. Applies on both
  streaming and non-streaming `/v1/audio/transcriptions/details` requests.

```bash
curl -N http://127.0.0.1:8080/v1/audio/transcriptions/details -F model=gigaam-v4-stream -F stream=true \
  -F 'chunking_strategy={"type":"server_vad","silence_duration_ms":500}' \
  -F 'options={"return_timestamps":"true"}' -F file=@meeting.wav
```

```text
data: {"type":"input_audio_buffer.speech_started","audio_start_ms":994,"sample":15904,"sample_rate":16000}
data: {"type":"transcript.text.delta","delta":"So."}
data: {"type":"transcript.words.delta","index":0,"words":[{"word":"So.","start":1.16,"end":2.28,"start_sample":18560,"end_sample":36480,"confidence":0}],"sample_rate":16000}
data: {"type":"transcript.text.segment","id":"seg_0","start":0,"end":2.304,"start_sample":0,"end_sample":36864,"confidence":0,"text":"So.","sample_rate":16000}
...
data: {"type":"transcript.text.done","text":"So. Okay. ...","segments":[{"start_sample":0,"end_sample":36864,"confidence":0,"text":"So."},...],"words":[...],"sample_rate":16000,"timing":{"ttft_ms":...}}
data: [DONE]
```

Which models send what: `transcript.words.delta` comes from `gigaam_asr` (with `return_timestamps`; final word lists),
`kroko_asr` (whole lists with an open last word), `sense_asr` and Parakeet TDT's Phonon streaming (appended words),
Parakeet TDT's buffered streaming (whole lists without its provisional last word) and `crisperwhisper` with
`return_timestamps` (whole lists, per window). `gigaam_asr` with `chunking_strategy` (or `endpoint_silence_ms`) and a
streaming VAD in its session options also sends `speech_started` and `transcript.text.segment`, and `kroko_asr` with
`enable_endpoint` sends `transcript.text.segment`. `nemotron_asr` returns its timestamps (one per token piece) only
with the final result, so they appear in `transcript.text.done`.

### Request: `application/json`

Schema: [TranscriptionDetailsRequest](#schema-transcriptiondetailsrequest). Body required: yes.

| Field | Type | Required | Description |
|---|---|---|---|
| `model` | string | Yes |  |
| `audio` | string | No | Server-local WAV path; takes precedence over audio_path and file. |
| `audio_path` | string | No | Alias used when audio is absent. |
| `file` | string | No | Server-local path alias used when audio and audio_path are absent. |
| `language` | string | No |  |
| `text` | string | No | Recognition context; JSON uses text, not prompt. |
| `options` | [Options](#schema-options) | No | Model-specific option names and values. Acceptance, ranges and defaults belong to the selected model. Explicit request keys override configured defaults; do not send conflicting aliases. |
| `stream` | boolean | No | Default: `false`. |
| `busy_timeout_ms` | integer | No | Minimum: `0`. |
| `chunking_strategy` | any | No | Read only when stream=true; otherwise ignored. |

### Request: `multipart/form-data`

Schema: [TranscriptionDetailsMultipart](#schema-transcriptiondetailsmultipart). Body required: yes.

| Field | Type | Required | Description |
|---|---|---|---|
| `model` | string | Yes |  |
| `file` | string | Yes | Non-empty WAV upload. |
| `language` | string | No |  |
| `prompt` | string | No | Recognition context (text is also accepted). |
| `text` | string | No | Alias for prompt; the last matching multipart field wins. |
| `stream` | string | No | Accepted literals: true, True, 1, false, False, 0. Default: `"false"`. |
| `busy_timeout_ms` | string | No | Nonnegative integer. |
| `options` | string | No | JSON-encoded model request options object, read on both streaming and non-streaming /v1/audio/transcriptions/details requests. Malformed/non-object JSON is rejected with 400. seed=-1 is resolved before model parsing. |
| `chunking_strategy` | string | No | JSON-encoded chunking strategy, read only on a details stream; malformed or unsupported values are rejected with 400. |

### Responses

| Status | Content type | Schema | Description |
|---|---|---|---|
| 200 | `application/json` | [TranscriptDetails](#schema-transcriptdetails) | Successful response. |
| 200 | `text/event-stream` | string | Successful response. |
| default | `application/json` | [Error](#schema-error) | Error. Status depends on the handler and when the failure occurs; see the introduction. |

### SSE event payloads

Each frame is `data: <JSON>` followed by a blank line. See the operation description for completion and error rules.

- [TranscriptDelta](#schema-transcriptdelta)
- [TranscriptPartial](#schema-transcriptpartial)
- [TranscriptWordsDelta](#schema-transcriptwordsdelta)
- [InputAudioSpeechStarted](#schema-inputaudiospeechstarted)
- [InputAudioSpeechStopped](#schema-inputaudiospeechstopped)
- [TranscriptSegment](#schema-transcriptsegment)
- [TranscriptDetailsDone](#schema-transcriptdetailsdone)
- [DiarizationEvent](#schema-diarizationevent)
- [StreamError](#schema-streamerror)

## `POST /v1/batches/transcriptions`

Runs multiple uploaded WAV files through one native offline model batch. This is
an audio.cpp extension, not an OpenAI API endpoint. The selected model must
implement native batching; the server rejects unsupported models instead of
silently running each file separately.

Supply `file` more than once in one multipart request:

```bash
ffmpeg -i /path/to/meeting-a.wav -ar 16000 -ac 1 meeting-a-16k.wav
ffmpeg -i /path/to/meeting-b.wav -ar 16000 -ac 1 meeting-b-16k.wav
curl -N http://127.0.0.1:8080/v1/batches/transcriptions \
  -F model=nemotron-3-diar \
  -F file=@meeting-a-16k.wav \
  -F file=@meeting-b-16k.wav
```

Nemotron 3 Diarization requires mono 16 kHz WAV input. This endpoint does not
automatically resample uploaded WAV files.

`model` and at least one `file` are required. `language`, `prompt`,
`busy_timeout_ms`, and a JSON object in `options` are optional and apply to every
file. The response is an SSE stream. Each file is published as soon as the model
finishes it; `index` maps the result back to its upload position. The final event
contains aggregate batch timing measured against the combined audio duration.

```text
data: {"type":"batch.transcription.result","index":0,"filename":"meeting-a.wav","text":"","speaker_turns":[{"start_sample":0,"end_sample":32000,"speaker_id":"speaker_0","confidence":1.0}],"sample_rate":16000}

data: {"type":"batch.transcription.result","index":1,"filename":"meeting-b.wav","text":"","speaker_turns":[...],"sample_rate":16000}

data: {"type":"batch.transcription.done","result_count":2,"timing":{"wall_ms":145.5,"audio_duration_ms":70000.0,"rtf":0.0021}}

data: [DONE]
```

### Request: `multipart/form-data`

Schema: object. Body required: yes.

| Field | Type | Required | Description |
|---|---|---|---|
| `model` | string | Yes |  |
| `file` | array of string | Yes | Minimum items: `1`. |
| `language` | string | No |  |
| `prompt` | string | No |  |
| `text` | string | No | Alias for prompt. |
| `busy_timeout_ms` | string | No |  |
| `options` | string | No | A JSON object encoded as a multipart text field. |

### Responses

| Status | Content type | Schema | Description |
|---|---|---|---|
| 200 | `text/event-stream` | string | Successful response. |
| default | `application/json` | [Error](#schema-error) | Error. Status depends on the handler and when the failure occurs; see the introduction. |

### SSE event payloads

Each frame is `data: <JSON>` followed by a blank line. See the operation description for completion and error rules.

- [BatchTranscriptionResult](#schema-batchtranscriptionresult)
- [BatchDone](#schema-batchdone)
- [StreamError](#schema-streamerror)

## `POST /v1/audio/alignments`

Multipart forced-alignment request using uploaded audio bytes and a known transcript. Use this when the server cannot see the client's local audio path, for example when the server is remote or running in Docker.

```bash
curl http://127.0.0.1:8080/v1/audio/alignments \
  -F model=qwen3-align \
  -F language=en \
  -F text='The task has completed successfully.' \
  -F file=@/path/to/input.wav
```

`file`, `model`, and `text` are required. `language` is model-dependent: Qwen3 Forced Aligner requires it (for example, `English` or `Chinese`). The selected model must be configured with `task: "align"` and `mode: "offline"`. Uploaded WAV bytes are decoded in memory and are not written to a temporary file. The response includes word timestamps in seconds plus sample offsets.

### Request: `multipart/form-data`

Schema: object. Body required: yes.

| Field | Type | Required | Description |
|---|---|---|---|
| `model` | string | Yes |  |
| `file` | string | Yes |  |
| `text` | string | Yes |  |
| `language` | string | No |  |
| `busy_timeout_ms` | string | No |  |

### Responses

| Status | Content type | Schema | Description |
|---|---|---|---|
| 200 | `application/json` | [Alignment](#schema-alignment) | Successful response. |
| default | `application/json` | [Error](#schema-error) | Error. Status depends on the handler and when the failure occurs; see the introduction. |

## `POST /v1/audio/transcriptions/live`

Streams raw PCM **as it is captured** and returns transcript deltas on the same connection, so partial text can appear while the user is still speaking.

The request body is raw interleaved PCM sent with `Transfer-Encoding: chunked`; the response is the same SSE event shape as `stream=true` above, so a client can share one reader. There is no multipart form and no file — the audio never has to exist on disk, and the transport hands each chunk to the model as it arrives rather than assembling the recording first.

Because the body carries audio rather than JSON, parameters are query parameters:

| parameter | default | meaning |
| --- | --- | --- |
| `model` | required | id of a model configured with `mode: "streaming"` |
| `sample_rate` | `16000` | samples per second of the PCM being sent |
| `channels` | `1` | interleaved channel count |
| `sample_format` | `s16le` | `s16le` or `f32le` |
| `language` | unset | passed through to the model |
| `prompt` | unset | URL-encoded recognition context (hotwords, spellings), same as the multipart `prompt` field |
| `busy_timeout_ms` | model policy | how long to wait for the model lock, as elsewhere; clamped by the configured ceiling, so a request can shorten its own wait but never weaken the guard |

```bash
# macOS microphone example; device selection is platform-specific.
ffmpeg -f avfoundation -i ":0" -ar 16000 -ac 1 -f s16le - \
  | curl -N -X POST -H 'Expect:' -T - \
      'http://127.0.0.1:8080/v1/audio/transcriptions/live?model=voxtral-realtime&sample_rate=16000&channels=1&sample_format=s16le'
```

On Linux, use the input arguments `-f alsa -i default` instead of
`-f avfoundation -i ":0"`; on Windows, select a DirectShow audio device with
`-f dshow -i audio="<device name>"`. For a reproducible file-fed check, replace
the microphone input arguments with `-i /path/to/input.wav` and keep the PCM
output options and curl pipe unchanged.

`-T -` is what makes this live, and it is not interchangeable with `--data-binary @-`: the latter drains stdin to completion before opening the connection, which turns a live capture back into a file upload and defeats the endpoint. `-H 'Expect:'` skips the optional `100-continue` handshake so curl can send audio immediately. With `Expect: 100-continue` on HTTP/1.1, the server sends an interim response before waiting for audio. A handler can reject the request from its headers alone. (`-T .` reads stdin non-blocking; measured against this endpoint it behaves the same, so either works.)

A headerless stream carries no format, so the parameters above are a contract the server cannot verify — sending 48 kHz audio while declaring 16 kHz produces a confident, wrong transcript rather than an error.

Whether partial text actually appears *during* capture is a property of the model, not of this endpoint. Cache-aware streaming models such as `voxtral_realtime` and `nemotron_asr` emit deltas throughout the utterance; buffered models may emit only after enough audio has accumulated.

For a model configured with `task: "diar"`, this route and the file-backed
`/v1/audio/transcriptions` route with `stream=true` return speaker turns instead
of text deltas:

```text
data: {"type":"diarization.delta","speaker_turns":[{"start_sample":5760,"end_sample":52480,"speaker_id":"speaker_0","confidence":0.99}],"sample_rate":16000}
data: {"type":"diarization.done","speaker_turns":[...],"sample_rate":16000,"timing":{"ttft_ms":3606}}
data: [DONE]
```

Each delta contains newly emitted turns. The final event contains the complete
result, including any turn still open when input ended; do not append it to the
deltas. TTFT measures the first speaker-turn result, not the first internal
probability prediction. A model that emits only completed turns waits for a turn
to end. If no turns are detected, the final array is empty and `ttft_ms` is `null`.
ASR responses keep their `transcript.text.delta` / `transcript.text.done` format.

The request ends when the client sends the terminating chunk. Closing the connection without one is an error, not an end of speech — a truncated transcript that arrives as a normal `transcript.text.done` would be indistinguishable from the speaker stopping, so the endpoint refuses to produce one. The same applies to a stall past the idle timeout, an oversized chunk, or a malformed frame: each surfaces as an SSE `error` event.

Because the model is held for the length of the request, the body is bounded on several axes:

| key | default | meaning |
| --- | --- | --- |
| `idle_timeout_ms` | 30 s | longest wait for more data once the reader asks for it |
| `total_timeout_ms` | 600 s | checked at every point the body advances, so it caps the whole request |
| `max_body_bytes` | 512 MiB | received body bytes, framing included |
| `max_chunk_bytes` | 8 MiB | largest single declared chunk |
| `send_timeout_ms` | 30 s | `SO_SNDTIMEO` on the connection, so a client that stops reading the SSE response cannot hold the model open |

Those defaults suit one dictation at a time. Continuous captioning needs a longer deadline, and a trusted deployment may want a different trade entirely, so they are configurable — server-wide under `live_ingest`, with any subset overridden per model:

```json
{
  "live_ingest": { "total_timeout_ms": 600000, "max_chunk_bytes": 8388608 },
  "models": [
    {
      "id": "voxtral-realtime",
      "family": "voxtral_realtime",
      "mode": "streaming",
      "live_ingest": { "total_timeout_ms": 1800000 }
    }
  ]
}
```

A model entry sets only the values it needs and inherits the rest, so raising one bound for a long-capture model does not mean restating the whole policy and letting it drift. `0` means *disabled*, the same convention as `busy_timeout_ms`; a negative value is rejected at startup rather than silently treated as "no bound". The exception is `max_chunk_bytes`, which must stay positive and is rejected at `0`: a chunk is materialized in memory before it is served, so an unbounded one is not implementable, and the same value backs the overflow check that rejects a declared chunk size of `SIZE_MAX`. The keys are only consulted for this route, since no other one delivers its body incrementally.

`sample_rate` and `channels` are range-checked too (1000–384000 and 1–16), and are not configurable: they size the model's per-chunk buffer, so an absurd value would be an allocation request made while the model lock is held.

**Deployment.** This endpoint streams the request body and the response on one connection at the same time. That is legal HTTP/1.1, but it needs a direct connection or a proxy that does not buffer requests. Behind nginx both of these are required, because `proxy_request_buffering off` still buffers a chunked body unless the upstream connection is HTTP/1.1:

```nginx
proxy_http_version 1.1;
proxy_request_buffering off;
proxy_buffering off;
```

A browser cannot drive it: `fetch()` request streaming requires HTTP/2 and is half-duplex by specification — the whole request is sent before the response is processed. It is intended for native clients — `curl`, an `ffmpeg` pipe, or a backend service. A WebSocket transport would suit browsers and intermediaries better and could be added alongside this without changing it.

### Parameters

| Name | Location | Required | Type | Description |
|---|---|---|---|---|
| `model` | query | Yes | string | Registered streaming model ID. |
| `sample_rate` | query | No | integer | Declared PCM sample rate. Default: `16000`. Minimum: `1000`. Maximum: `384000`. |
| `channels` | query | No | integer | Interleaved channel count. Default: `1`. Minimum: `1`. Maximum: `16`. |
| `sample_format` | query | No | string | Raw PCM representation. Default: `"s16le"`. Values: `["s16le", "f32le"]`. |
| `language` | query | No | string | Model language. |
| `busy_timeout_ms` | query | No | integer | Shorten the configured model wait ceiling. Minimum: `0`. |
| `prompt` | query | No | string | URL-encoded recognition context. |

### Request: `application/octet-stream`

Schema: string. Body required: yes.

### Responses

| Status | Content type | Schema | Description |
|---|---|---|---|
| 200 | `text/event-stream` | string | Successful response. |
| default | `application/json` | [Error](#schema-error) | Error. Status depends on the handler and when the failure occurs; see the introduction. |

### SSE event payloads

Each frame is `data: <JSON>` followed by a blank line. See the operation description for completion and error rules.

- [TranscriptDelta](#schema-transcriptdelta)
- [TranscriptPartial](#schema-transcriptpartial)
- [TranscriptDone](#schema-transcriptdone)
- [DiarizationEvent](#schema-diarizationevent)
- [StreamError](#schema-streamerror)

## `POST /v1/audio/transcriptions/live/details`

The live counterpart of [streaming details](#streaming-details): the same raw PCM input and query parameters as
`/v1/audio/transcriptions/live`, and the events and final fields of `/v1/audio/transcriptions/details` with
`stream=true`. `/v1/audio/transcriptions/live` itself is unchanged. Two more query parameters, URL-encoded JSON:

| parameter | default | meaning |
| --- | --- | --- |
| `chunking_strategy` | unset | OpenAI's `{"type":"server_vad","silence_duration_ms":N}`, as above |
| `options` | unset | model request options as a JSON object, e.g. `%7B%22return_timestamps%22%3A%22true%22%7D` (`{"return_timestamps":"true"}`) |

```bash
ffmpeg -i meeting.wav -ar 16000 -ac 1 -f s16le - | curl -N -X POST -H 'Expect:' -T - \
  'http://127.0.0.1:8080/v1/audio/transcriptions/live/details?model=gigaam-v4-stream&sample_rate=16000&chunking_strategy=%7B%22type%22%3A%22server_vad%22%2C%22silence_duration_ms%22%3A500%7D&options=%7B%22return_timestamps%22%3A%22true%22%7D'
```

The deployment notes of the live route apply unchanged.

### Parameters

| Name | Location | Required | Type | Description |
|---|---|---|---|---|
| `model` | query | Yes | string | Registered streaming model ID. |
| `sample_rate` | query | No | integer | Declared PCM sample rate. Default: `16000`. Minimum: `1000`. Maximum: `384000`. |
| `channels` | query | No | integer | Interleaved channel count. Default: `1`. Minimum: `1`. Maximum: `16`. |
| `sample_format` | query | No | string | Raw PCM representation. Default: `"s16le"`. Values: `["s16le", "f32le"]`. |
| `language` | query | No | string | Model language. |
| `busy_timeout_ms` | query | No | integer | Shorten the configured model wait ceiling. Minimum: `0`. |
| `prompt` | query | No | string | URL-encoded recognition context. |
| `options` | query | No | string | URL-encoded JSON object of model request options. |
| `chunking_strategy` | query | No | string | URL-encoded JSON server_vad strategy; the same validation as streaming file details. |

### Request: `application/octet-stream`

Schema: string. Body required: yes.

### Responses

| Status | Content type | Schema | Description |
|---|---|---|---|
| 200 | `text/event-stream` | string | Successful response. |
| default | `application/json` | [Error](#schema-error) | Error. Status depends on the handler and when the failure occurs; see the introduction. |

### SSE event payloads

Each frame is `data: <JSON>` followed by a blank line. See the operation description for completion and error rules.

- [TranscriptDelta](#schema-transcriptdelta)
- [TranscriptPartial](#schema-transcriptpartial)
- [TranscriptWordsDelta](#schema-transcriptwordsdelta)
- [InputAudioSpeechStarted](#schema-inputaudiospeechstarted)
- [InputAudioSpeechStopped](#schema-inputaudiospeechstopped)
- [TranscriptSegment](#schema-transcriptsegment)
- [TranscriptDetailsDone](#schema-transcriptdetailsdone)
- [DiarizationEvent](#schema-diarizationevent)
- [StreamError](#schema-streamerror)

<a id="get-v1audiovoicesmodelid"></a>

## `GET /v1/audio/voices`

Lists cached voice IDs, configured model preset names, and shared `voice_dir`
WAV basenames. If the configured model path is a directory containing
`embeddings/*.safetensors` (used by PocketTTS), their filename stems are also
listed. It does not enumerate speaker tensors packed inside a GGUF; use the
[model's documented built-in IDs](README.md#built-in-voices-and-discovery) for those.

Pass `model` explicitly when several entries are configured. Omitting it selects
the only model when exactly one exists; with several models it can return an
empty list instead. Shared library entries are not filtered to the model's
voice-cloning capabilities.

```bash
curl 'http://127.0.0.1:8080/v1/audio/voices?model=pocket-tts'
```

```json
{"voices": ["alba", "cosette", "marius"]}
```

### Parameters

| Name | Location | Required | Type | Description |
|---|---|---|---|---|
| `model` | query | No | string | Configured model ID. Omit only when exactly one entry exists. |

### Responses

| Status | Content type | Schema | Description |
|---|---|---|---|
| 200 | `application/json` | object | Successful response. |
| default | `application/json` | [Error](#schema-error) | Error. Status depends on the handler and when the failure occurs; see the introduction. |

## `POST /v1/tasks/run`

For audio input, `request.audio` is a server-local WAV path. Alternatively,
`request.audio_base64` accepts a Base64-encoded WAV or a
`data:audio/wav;base64,...` URI:

```json
{
  "model": "mel_band_roformer",
  "request": {"audio_base64": "<Base64-encoded WAV>"}
}
```

Provide only one of `audio` and `audio_base64`. Invalid inline audio returns
HTTP 400. The existing `max_request_body_bytes` limit applies to the entire
JSON body, including Base64 expansion. The WAV must meet the model's input
sample-rate and channel requirements. Inline audio is supported on this endpoint;
batch and stream endpoints retain their existing input formats.

Generic framework request route. The `request` object uses the same JSON fields as the `audiocpp_cli` request sequence format.

```bash
curl http://127.0.0.1:8080/v1/tasks/run \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "pocket-tts",
    "request": {
      "text": "Generic audio.cpp request.",
      "voice_ref": "/path/to/reference.wav",
      "max_tokens": 96,
      "seed": 1234
    }
  }'
```

`voice_ref` takes the same shapes as on `/v1/audio/speech`: a server-local
path, `{"type": "path", "path": "..."}`, or `{"type": "base64", "data": "..."}`
with a Base64-encoded WAV or `data:audio/wav;base64,...` URI of at most 5 MiB.
The inline form lets a client send a reference voice, for example the target
speaker of a voice conversion, without the server having to store it on disk.
A malformed `voice_ref`, or inline data that is not a readable WAV, returns HTTP 400. CLI request files and the batch and
stream endpoints share this request format, so they accept it too.

A result's artifacts (opaque payloads such as speaker embeddings or acoustic
tokens) come back in an `artifacts` array. A request takes artifacts in the
same shape, so a client can send what one result returned in a later request:

```json
{
  "model": "my-model",
  "request": {
    "audio": "/path/to/input.wav",
    "artifacts": [
      {"id": "example.state", "kind": "custom", "payload": "<Base64 bytes>", "meta": {"format": "example/1"}},
      {"id": "example.tokens", "kind": "acoustic_tokens", "path": "/path/to/tokens.bin"}
    ]
  }
}
```

| field | meaning |
| --- | --- |
| `id` | non-empty string; ids may repeat |
| `kind` | `speaker_embedding`, `style_embedding`, `prompt_embedding`, `acoustic_tokens`, `midi`, `transcript_alignment`, `diarization_state`, `vad_state` or `custom` |
| `payload` | the bytes as Base64; a `data:...;base64,` URI is also accepted |
| `path` | instead of `payload`: a server-local file whose bytes are the payload; use an absolute path to avoid request-base ambiguity |
| `meta` | optional object of strings; a number or boolean value becomes text as in `options` (`12`, `true`; `1.0` becomes `1`) |

The model gets the artifacts in array order. Which ids and kinds it reads is up
to its family; see the model's docs. Most families that read none ignore them,
while AuK, HeartMuLa, VibeVoice, VoxCPM1, VoxCPM2 and YuE2 turn away a request
that carries any with HTTP 400. The same field works in `/v1/tasks/stream`
requests and in each `/v1/tasks/batch` entry. A malformed entry returns HTTP 400
naming it, for example `artifacts[1] (example.tokens): unknown kind 'tokens'`.
`max_request_body_bytes` bounds inline payloads, as it does `audio_base64`; a
`path` must name a regular file, and the payloads of one request, or of one
`/v1/tasks/batch` entry, may total at most 2 GiB. A batch reads all its entries
before it runs, so with `path` artifacts it can hold up to 2 GiB per entry.

Relative request paths resolve against the server's request base: normally its
working directory, or the executable directory with native UI management.
This differs from config-relative model paths. Absolute server-local paths work
in either mode.

The preferred shape is {model, request:{...}}. If request is absent, the root object supplies the inputs. When request is present, outer options and inputs are ignored; model and busy_timeout_ms remain top-level.

### Request: `application/json`

Schema: [RunRequest](#schema-runrequest). Body required: yes.

### Responses

| Status | Content type | Schema | Description |
|---|---|---|---|
| 200 | `application/json` | [TaskResult](#schema-taskresult) | Successful response. |
| default | `application/json` | [Error](#schema-error) | Error. Status depends on the handler and when the failure occurs; see the introduction. |

## `POST /v1/tasks/stream`

Runs one generic request through the model's streaming interface and returns
the events it produced with the result. The body is the one `/v1/tasks/run`
takes, artifacts included, except that `audio_base64` is not read here: it is
ignored, not rejected, so audio input goes in `audio` as a server-local path.

By default the response is one JSON body, sent once the run is over:

```text
{"events":[{"partial_text":{"text":"Sure","language":"en"},"audio":"<Base64 WAV>","is_final":false},
           {"audio":"<Base64 WAV>","is_final":false},...],
 "result":{"text":"Sure! ...","language":"en","audio":"<Base64 WAV>","sample_rate":24000,"channels":1,
           "timing":{"ttft_ms":<ms>}}}
```

An event has the fields it carries: `partial_text`, `audio` (a WAV of that
event's samples), `named_audio_outputs`, `word_timestamps` and, for a
diarization model, `speaker_turns`, and always `is_final`. With
`"include_artifacts": true`, artifact outputs are included in `artifacts`, using
the same id, kind, Base64 payload and metadata as the final result. Events do not carry voice activity,
so an event can be just `{"is_final":false}`.
`result` has the fields of the `/v1/tasks/run` result, except that its `timing`
holds only `ttft_ms`: the time from the start of the run, after the model is
free and loaded, to its first output (`null` for a diarization run that found
no speaker).

Set top-level `"include_artifacts": true` to include model artifacts in streamed
events and count artifact-only events toward first-output timing. It defaults to
false, preserving existing event fields and timing. This applies to both JSON
and SSE streaming responses; final-result artifact serialization is unchanged.

With `"stream_format": "sse"` at the top level of the body, the response is
server-sent events instead, each written as the model produces it:

```bash
curl -N http://127.0.0.1:8080/v1/tasks/stream \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "lfm2-audio-s2s-stream",
    "stream_format": "sse",
    "request": {"audio": "/path/to/question.wav", "options": {"return_codes": true}}
  }'
```

```text
data: {"type":"task.stream.event","event":{"partial_text":{"text":"Sure","language":"en"},"audio":"<Base64 WAV>","is_final":false}}
data: {"type":"task.stream.event","event":{"audio":"<Base64 WAV>","is_final":false}}
...
data: {"type":"task.stream.done","result":{"text":"Sure! ...","language":"en","audio":"<Base64 WAV>",...,"timing":{"ttft_ms":<ms>}}}
data: [DONE]
```

Each `event` is the object the JSON response puts in `events`, in the same
order, and `result` is the object it puts under `result`, artifacts included.
`task.stream.done` carries the whole result on one line, so for a spoken reply
it repeats all of the reply's audio, about 640 KB of Base64 per 10 s of 24 kHz
audio; a client that reads lines with a fixed size limit has to allow for that.
A client that closes the stream before `task.stream.done` gets no result.

Only the string `"sse"` streams. Without the field, or with `null`, the
response is the JSON body, and any other value is answered with HTTP 400. This
differs from `/v1/audio/speech`, which streams whenever `stream_format` is
present. The `Accept` header is not consulted.

A request that fails before the stream starts gets the status it gets without
`stream_format`: an unknown model, a malformed artifact, an unreadable `audio`
path. Once the stream has started, a failure ends it with
`data: {"type":"error","error":{"message":"..."}}`, without `task.stream.done`
or `[DONE]`; the event has no error type or status. That covers a model that
fails to load, a request the model turns away when it runs (HTTP 400 without
`stream_format`) and a busy model, as on streamed
`/v1/audio/speech`. A client knows the run succeeded when it gets
`task.stream.done`.

An SSE client that disconnects stops the run within the next event or two. A JSON
client does so only with `cancel_on_disconnect` on in the server config; it is off unless
the UI was asked for. An SSE client that stops
reading keeps the model busy until it reads or disconnects, as on streamed `/v1/audio/speech` and
`/v1/audio/transcriptions`, unless
[`stream_send_timeout_ms`](README.md#stalled-streaming-clients) is set. The SSE response
carries `X-Accel-Buffering: no`; a proxy in front of the server must not buffer it.

### Request: `application/json`

Schema: [StreamRequest](#schema-streamrequest). Body required: yes.

### Responses

| Status | Content type | Schema | Description |
|---|---|---|---|
| 200 | `application/json` | object | Collected JSON or live SSE. |
| 200 | `text/event-stream` | string | Collected JSON or live SSE. |
| default | `application/json` | [Error](#schema-error) | Error. Status depends on the handler and when the failure occurs; see the introduction. |

### SSE event payloads

Each frame is `data: <JSON>` followed by a blank line. See the operation description for completion and error rules.

- [TaskStreamEvent](#schema-taskstreamevent)
- [TaskStreamDone](#schema-taskstreamdone)
- [StreamError](#schema-streamerror)

## `POST /v1/tasks/batch`

Runs multiple generic requests through a model's native offline batch path. The
selected model must implement native batching; unsupported models are rejected
instead of being run sequentially. Each entry uses the same fields as the
`request` object accepted by `/v1/tasks/run`.

```bash
curl -N http://127.0.0.1:8080/v1/tasks/batch \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "reuse",
    "requests": [
      {"audio": "/path/to/first.wav"},
      {"audio": "/path/to/second.wav"}
    ]
  }'
```

The SSE response emits `task.batch.result` events with the original request
index as results become available, followed by `task.batch.done` with aggregate
batch timing. Per-result `timing` is `null` because fused execution does not
produce an independent wall time for each request.

### Request: `application/json`

Schema: object. Body required: yes.

| Field | Type | Required | Description |
|---|---|---|---|
| `model` | string | Yes |  |
| `requests` | array of [TaskRequest](#schema-taskrequest) | Yes | Minimum items: `1`. |
| `busy_timeout_ms` | integer | No | Minimum: `0`. |

### Responses

| Status | Content type | Schema | Description |
|---|---|---|---|
| 200 | `text/event-stream` | string | Successful response. |
| default | `application/json` | [Error](#schema-error) | Error. Status depends on the handler and when the failure occurs; see the introduction. |

### SSE event payloads

Each frame is `data: <JSON>` followed by a blank line. See the operation description for completion and error rules.

- [TaskBatchResult](#schema-taskbatchresult)
- [BatchDone](#schema-batchdone)
- [StreamError](#schema-streamerror)

## `POST /v1/tasks/unload_models`

Unload specific models from memory to free resources (e.g. VRAM on GPU backends). Subsequent requests to an unloaded model will trigger a transparent reload. The server waits for any in-flight inference on each target model to complete before unloading it.

The request body must contain a `model_ids` array of strings. Unknown ids are reported in the response rather than causing an error. Models that are not yet loaded (e.g. lazy-loaded models that have not been requested yet) are skipped silently.

```bash
curl http://127.0.0.1:8080/v1/tasks/unload_models \
  -H 'Content-Type: application/json' \
  -d '{
    "model_ids": ["pocket-tts", "qwen3-asr"]
  }'
```

Response:

```json
{
  "unloaded": ["pocket-tts", "qwen3-asr"],
  "not_found": []
}
```

### Request: `application/json`

Schema: object. Body required: yes.

| Field | Type | Required | Description |
|---|---|---|---|
| `model_ids` | array of string | Yes |  |

### Responses

| Status | Content type | Schema | Description |
|---|---|---|---|
| 200 | `application/json` | object | Successful response. |
| default | `application/json` | [Error](#schema-error) | Error. Status depends on the handler and when the failure occurs; see the introduction. |

## `POST /v1/tasks/unload_all_models`

Unload all currently loaded models from memory. No request body is required. As with the selective endpoint, subsequent requests will reload models transparently.

```bash
curl -X POST http://127.0.0.1:8080/v1/tasks/unload_all_models
```

Response:

```json
{
  "unloaded": ["pocket-tts", "qwen3-asr"]
}
```

### Responses

| Status | Content type | Schema | Description |
|---|---|---|---|
| 200 | `application/json` | object | Successful response. |
| default | `application/json` | [Error](#schema-error) | Error. Status depends on the handler and when the failure occurs; see the introduction. |

## `GET /v1/recipes`

Lists recipe IDs and their required model roles, tasks and modes.

### Responses

| Status | Content type | Schema | Description |
|---|---|---|---|
| 200 | `application/json` | [RecipeList](#schema-recipelist) | Successful response. |
| default | `application/json` | [Error](#schema-error) | Error. Status depends on the handler and when the failure occurs; see the introduction. |

## `POST /v1/recipes/run`

Recipes connect named model roles. `GET /v1/recipes` lists available recipes
and their required tasks and modes. With `stream: true`, this endpoint returns
the same event/done SSE envelope as `/v1/tasks/stream`; set
`include_artifacts: true` to include streamed video payloads.

The `speaking-avatar` recipe connects a streaming TTS model to a streaming
`gen` model through a bounded PCM pipe. It starts avatar generation
while speech synthesis continues. Example with configured model IDs:

```json
{
  "recipe": "speaking-avatar",
  "stream": true,
  "include_artifacts": true,
  "models": {"tts": "chat-voice", "avatar": "chat-avatar"},
  "request": {
    "text": "Hello! How can I help you today?",
    "voice_id": "american_english_female",
    "options": {"avatar.reference_image_file": "/path/to/portrait.png"}
  }
}
```

Use `tts.` and `avatar.` prefixes for role-specific request options.
`avatar_sample_rate` defaults to 16000. `speaking_speed` defaults to 1.0 and
accepts values from 0.5 to 2.0. Other speeds require libsonic for pitch-preserving
streaming tempo adjustment before both playback and avatar input. Normal speed
bypasses the processor without loading libsonic. Different producer/consumer rates require
libsoxr for continuous resampling; missing resampling support raises an error.
The final response includes the complete synthesized audio for replay, while
playback can begin from earlier streamed blocks.

The `voice-chat-avatar` recipe connects three streaming roles: `conversation`
(`s2s`), `tts` (`tts`) and `avatar` (`gen`). Conversation text is forwarded
immediately and queued incrementally for TTS using the framework's UTF-8/tag-aware
text chunker. TTS audio feeds the avatar while conversation generation continues;
there is no complete-reply barrier between stages.

Using model IDs from [the example config](../../examples/server/voice-chat-avatar.json):

```json
{
  "recipe": "voice-chat-avatar",
  "stream": true,
  "include_artifacts": true,
  "models": {
    "conversation": "chat-conversation",
    "tts": "chat-voice",
    "avatar": "chat-avatar"
  },
  "request": {
    "audio": "/path/to/question.wav",
    "voice_id": "american_english_female",
    "options": {
      "conversation.return_codes": true,
      "avatar.reference_image_file": "/path/to/portrait.png"
    }
  }
}
```

Audio and portrait paths refer to files accessible to the server. Optional
`request.text` is forwarded to the conversation model; LFM3 uses it as the
system prompt, not as text to synthesize. Prefix conversation-specific options
with `conversation.`. For LFM3, set
`conversation.return_codes: true` to retain its reply artifact. On subsequent
turns, send the accumulated `lfm3_audio.question` and `lfm3_audio.reply` artifacts
in `request.artifacts`, as described in the
[LFM3 conversation guide](../../docs/models/lfm3_audio.md). The recipe forwards
input artifacts only to the conversation role and retains that role's output
artifacts in its final response. All three roles require separate streaming
sessions.

The streamed final result carries timing.wall_ms; it does not use the generic task stream's ttft_ms-only timing.

### Request: `application/json`

Schema: object. Body required: yes.

| Field | Type | Required | Description |
|---|---|---|---|
| `recipe` | string | Yes |  |
| `models` | object | Yes | Role name to registered model ID. |
| `request` | [TaskRequest](#schema-taskrequest) | Yes | Inputs consumed by the generic request parser. Required inputs depend on the selected model/task. Extra fields are not automatically forwarded: put model-specific fields in options. Paths resolve against the server request base, normally its working directory or executable directory in native UI management. A nested request object takes precedence over outer input/options fields. audio_base64 is handled separately only by /v1/tasks/run. Supplying the same option through a shortcut and options with different string values can fail with conflicting request option value; avoid duplicate spellings. |
| `stream` | boolean | No | Default: `false`. |
| `include_artifacts` | boolean | No | Default: `false`. |
| `busy_timeout_ms` | integer | No | Minimum: `0`. |

### Responses

| Status | Content type | Schema | Description |
|---|---|---|---|
| 200 | `application/json` | [TaskResult](#schema-taskresult) | Final JSON or streamed task events. |
| 200 | `text/event-stream` | string | Final JSON or streamed task events. |
| default | `application/json` | [Error](#schema-error) | Error. Status depends on the handler and when the failure occurs; see the introduction. |

### SSE event payloads

Each frame is `data: <JSON>` followed by a blank line. See the operation description for completion and error rules.

- [TaskStreamEvent](#schema-taskstreamevent)
- [TaskStreamDone](#schema-taskstreamdone)
- [StreamError](#schema-streamerror)

## `POST /v1/models/load`

Requires ui_management. Load a server-local model path, or an installed package_id when native model management is compiled in. Existing registrations are reconfigured only when relevant model settings differ; active inference is synchronized before unloading. Package-specific resolved settings fill omitted load_options/session_options; explicit keys win. Supplying both package_id and path is rejected.

### Request: `application/json`

Schema: [ModelLoad](#schema-modelload). Body required: yes.

| Field | Type | Required | Description |
|---|---|---|---|
| `id` | string | Yes | Registered model ID. |
| `path` | string | No | Server-local model path; mutually exclusive with package_id. |
| `package_id` | string | No | Installed package ID; requires native model-manager build. |
| `family` | string | No |  |
| `task` | string | No | Default: `"tts"`. |
| `mode` | string | No | Default: `"offline"`. |
| `device` | integer | No | Minimum: `0`. |
| `device_name` | string | No | Exact device name or unique description match. Mutually exclusive with device. |
| `model_spec_override` | string | No | Spec path or embedded. |
| `config` | string | No |  |
| `weight` | string | No |  |
| `load_options` | [Options](#schema-options) | No | Model-specific option names and values. Acceptance, ranges and defaults belong to the selected model. Explicit request keys override configured defaults; do not send conflicting aliases. |
| `session_options` | [Options](#schema-options) | No | Model-specific option names and values. Acceptance, ranges and defaults belong to the selected model. Explicit request keys override configured defaults; do not send conflicting aliases. |

### Responses

| Status | Content type | Schema | Description |
|---|---|---|---|
| 200 | `application/json` | object | Successful response. |
| default | `application/json` | [Error](#schema-error) | Error. Status depends on the handler and when the failure occurs; see the introduction. |

## `POST /v1/models/unload`

Requires ui_management. Waits for model activity before unloading; the registration remains available for later reload. Unknown IDs return 404.

### Request: `application/json`

Schema: object. Body required: yes.

| Field | Type | Required | Description |
|---|---|---|---|
| `id` | string | Yes |  |

### Responses

| Status | Content type | Schema | Description |
|---|---|---|---|
| 200 | `application/json` | object | Successful response. |
| default | `application/json` | [Error](#schema-error) | Error. Status depends on the handler and when the failure occurs; see the introduction. |

## `POST /v1/ui/path-status`

Requires ui_management. Reports whether the resolved server-local path exists and is a file or directory.

### Request: `application/json`

Schema: object. Body required: yes.

| Field | Type | Required | Description |
|---|---|---|---|
| `path` | string | Yes |  |

### Responses

| Status | Content type | Schema | Description |
|---|---|---|---|
| 200 | `application/json` | object | Successful response. |
| default | `application/json` | [Error](#schema-error) | Error. Status depends on the handler and when the failure occurs; see the introduction. |

## `POST /v1/ui/upload`

Requires UI uploads to be enabled. Send non-empty raw file bytes, not multipart. The response is a temporary server-local path suitable for subsequent requests. Maximum upload is 2 GiB, also constrained by the buffered HTTP body limit. Files are removed when the server upload workspace is cleaned up.

### Parameters

| Name | Location | Required | Type | Description |
|---|---|---|---|---|
| `X-AudioCpp-Filename` | header | No | string | Suggested basename; sanitized by the server. Default: `"audio.wav"`. |

### Request: `application/octet-stream`

Schema: string. Body required: yes.

### Responses

| Status | Content type | Schema | Description |
|---|---|---|---|
| 200 | `application/json` | object | Successful response. |
| default | `application/json` | [Error](#schema-error) | Error. Status depends on the handler and when the failure occurs; see the introduction. |

## `GET /v1/ui/voice-preview`

Requires --ui and configured voice_dir. Returns a shared WAV with byte-range support; it does not synthesize model-native voice previews.

### Parameters

| Name | Location | Required | Type | Description |
|---|---|---|---|---|
| `voice` | query | Yes | string | Shared library voice name. |
| `Range` | header | No | string | Optional bytes=start-end range; suffix ranges are not implemented. |

### Responses

| Status | Content type | Schema | Description |
|---|---|---|---|
| 200 | `audio/wav` | string | Complete WAV. |
| 206 | `audio/wav` | string | Requested byte range. |
| 416 | — | — | Unsatisfiable byte range; Content-Range reports file size. |
| default | `application/json` | [Error](#schema-error) | Error. Status depends on the handler and when the failure occurs; see the introduction. |

Response headers (200):

- `Accept-Ranges`: bytes

Response headers (206):

- `Accept-Ranges`: bytes
- `Content-Range`: Selected byte range and total file size.

## `GET /v1/ui/models-root`

Read the current and default model-package root.

Availability: Requires a native model-manager build and ui_management; unavailable routes return 404 without native management, and disabled management returns 403.

### Responses

| Status | Content type | Schema | Description |
|---|---|---|---|
| 200 | `application/json` | object | Successful response. |
| default | `application/json` | [Error](#schema-error) | Error. Status depends on the handler and when the failure occurs; see the introduction. |

## `POST /v1/ui/models-root`

Change the package-management root. This does not rewrite already registered model paths.

Availability: Requires a native model-manager build and ui_management; unavailable routes return 404 without native management, and disabled management returns 403.

### Request: `application/json`

Schema: object. Body required: yes.

| Field | Type | Required | Description |
|---|---|---|---|
| `path` | string | No | New root; omitted/empty restores the default. |

### Responses

| Status | Content type | Schema | Description |
|---|---|---|---|
| 200 | `application/json` | object | Successful response. |
| default | `application/json` | [Error](#schema-error) | Error. Status depends on the handler and when the failure occurs; see the introduction. |

## `POST /v1/ui/browse-directories`

Browse server-side directories, not client files. Relative paths resolve against the server request base.

Availability: Requires a native model-manager build and ui_management; unavailable routes return 404 without native management, and disabled management returns 403.

### Request: `application/json`

Schema: object. Body required: yes.

| Field | Type | Required | Description |
|---|---|---|---|
| `path` | string | No | Directory to inspect; omitted/empty uses models_root. |

### Responses

| Status | Content type | Schema | Description |
|---|---|---|---|
| 200 | `application/json` | object | Successful response. |
| default | `application/json` | [Error](#schema-error) | Error. Status depends on the handler and when the failure occurs; see the introduction. |

## `POST /v1/ui/models/install`

Starts asynchronous package installation or import/conversion. Poll install-status for progress and completion.

Availability: Requires a native model-manager build and ui_management; unavailable routes return 404 without native management, and disabled management returns 403.

### Request: `application/json`

Schema: object. Body required: yes.

| Field | Type | Required | Description |
|---|---|---|---|
| `id` | string | Yes | Package ID. |
| `source_directory` | string | No |  |
| `source_file` | string | No |  |
| `output_file` | string | No |  |
| `variant` | string | No |  |
| `overwrite` | boolean | No | Default: `false`. |

### Responses

| Status | Content type | Schema | Description |
|---|---|---|---|
| 200 | `application/json` | [InstallJob](#schema-installjob) | Successful response. |
| default | `application/json` | [Error](#schema-error) | Error. Status depends on the handler and when the failure occurs; see the introduction. |

## `POST /v1/ui/models/install/stop`

Request installation cancellation. The operation acts on the server models root.

Availability: Requires a native model-manager build and ui_management; unavailable routes return 404 without native management, and disabled management returns 403.

### Request: `application/json`

Schema: object. Body required: yes.

| Field | Type | Required | Description |
|---|---|---|---|
| `id` | string | Yes | Package ID. |

### Responses

| Status | Content type | Schema | Description |
|---|---|---|---|
| 200 | `application/json` | [InstallJob](#schema-installjob) | Successful response. |
| default | `application/json` | [Error](#schema-error) | Error. Status depends on the handler and when the failure occurs; see the introduction. |

## `POST /v1/ui/models/clean-partial`

Remove an interrupted package download. The operation acts on the server models root.

Availability: Requires a native model-manager build and ui_management; unavailable routes return 404 without native management, and disabled management returns 403.

### Request: `application/json`

Schema: object. Body required: yes.

| Field | Type | Required | Description |
|---|---|---|---|
| `id` | string | Yes | Package ID. |

### Responses

| Status | Content type | Schema | Description |
|---|---|---|---|
| 200 | `application/json` | [CleanPackageResult](#schema-cleanpackageresult) | Successful response. |
| default | `application/json` | [Error](#schema-error) | Error. Status depends on the handler and when the failure occurs; see the introduction. |

## `POST /v1/ui/models/delete`

Remove an installed package. The operation acts on the server models root.

Availability: Requires a native model-manager build and ui_management; unavailable routes return 404 without native management, and disabled management returns 403.

### Request: `application/json`

Schema: object. Body required: yes.

| Field | Type | Required | Description |
|---|---|---|---|
| `id` | string | Yes | Package ID. |

### Responses

| Status | Content type | Schema | Description |
|---|---|---|---|
| 200 | `application/json` | [RemovePackageResult](#schema-removepackageresult) | Successful response. |
| default | `application/json` | [Error](#schema-error) | Error. Status depends on the handler and when the failure occurs; see the introduction. |

## `GET /v1/ui/models/install-status`

Returns one job when id is supplied or a data array of tracked jobs otherwise. A not-yet-started package reports state=idle.

Availability: Requires a native model-manager build and ui_management; unavailable routes return 404 without native management, and disabled management returns 403.

### Parameters

| Name | Location | Required | Type | Description |
|---|---|---|---|---|
| `id` | query | No | string | Specific package; omit for all tracked jobs. |

### Responses

| Status | Content type | Schema | Description |
|---|---|---|---|
| 200 | `application/json` | [InstallJob](#schema-installjob) or object | Successful response. |
| default | `application/json` | [Error](#schema-error) | Error. Status depends on the handler and when the failure occurs; see the introduction. |

## `GET /v1/ui/models/package-sizes`

Returns package inventory and download sizes. A resolvable package gains load_target with family, model_path, load_options and session_options; an unresolved one gains load_target_error.

Availability: Requires a native model-manager build and ui_management; unavailable routes return 404 without native management, and disabled management returns 403.

### Responses

| Status | Content type | Schema | Description |
|---|---|---|---|
| 200 | `application/json` | [PackageInventory](#schema-packageinventory) | Successful response. |
| default | `application/json` | [Error](#schema-error) | Error. Status depends on the handler and when the failure occurs; see the introduction. |

## `GET /`

Serves the embedded WebUI when --ui is enabled; otherwise 404. Cache-Control disables cached shells; Clear-Site-Data clears cache only, preserving browser storage.

### Responses

| Status | Content type | Schema | Description |
|---|---|---|---|
| 200 | `text/html` | string | Successful response. |
| default | `application/json` | [Error](#schema-error) | Error. Status depends on the handler and when the failure occurs; see the introduction. |

## `GET /index.html`

Serves the embedded WebUI when --ui is enabled; otherwise 404. Cache-Control disables cached shells; Clear-Site-Data clears cache only, preserving browser storage.

### Responses

| Status | Content type | Schema | Description |
|---|---|---|---|
| 200 | `text/html` | string | Successful response. |
| default | `application/json` | [Error](#schema-error) | Error. Status depends on the handler and when the failure occurs; see the introduction. |

## `GET /sw.js`

With --ui enabled, serves a script that clears old caches and unregisters a stale service worker. Otherwise the route is unavailable.

### Responses

| Status | Content type | Schema | Description |
|---|---|---|---|
| 200 | `application/javascript` | string | Successful response. |
| default | `application/json` | [Error](#schema-error) | Error. Status depends on the handler and when the failure occurs; see the introduction. |

## `GET /service-worker.js`

With --ui enabled, serves a script that clears old caches and unregisters a stale service worker. Otherwise the route is unavailable.

### Responses

| Status | Content type | Schema | Description |
|---|---|---|---|
| 200 | `application/javascript` | string | Successful response. |
| default | `application/json` | [Error](#schema-error) | Error. Status depends on the handler and when the failure occurs; see the introduction. |

## `GET /favicon.ico`

Returns 204 with no body.

### Responses

| Status | Content type | Schema | Description |
|---|---|---|---|
| 204 | — | — | No content. |

## Shared schemas

<a id="schema-error"></a>

### Error

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `error` | object | Yes |  |

<a id="schema-optionvalue"></a>

### OptionValue

JSON value converted to an option string: strings stay unchanged; numbers/booleans use their textual form; objects, arrays and null are JSON-serialized. Model validation determines whether that string is accepted. Null top-level shortcut fields are omitted instead.

Type: any.

<a id="schema-options"></a>

### Options

Model-specific option names and values. Acceptance, ranges and defaults belong to the selected model. Explicit request keys override configured defaults; do not send conflicting aliases.

Type: object or null.

<a id="schema-voicereference"></a>

### VoiceReference

Server-local WAV path, a typed path object, or inline Base64 WAV (including a data:audio/wav;base64 URI). The decoded inline reference limit is 5 MiB. Null means omitted.

Type: string or object or object or null.

<a id="schema-seed"></a>

### Seed

Deterministic seed; -1 selects a fresh random seed. Use a decimal string for the full uint64 range to avoid JSON floating-point precision loss.

Type: integer or string or null.

<a id="schema-artifactinput"></a>

### ArtifactInput

Supply exactly one of payload and path. Combined payloads per request (or batch entry) are limited to 2 GiB. A batch loads every entry before running, so path artifacts can retain up to 2 GiB per entry. Model families decide which artifact IDs/kinds they accept.

Type: any or any.

| Field | Type | Required | Description |
|---|---|---|---|
| `id` | string | Yes | Non-empty identifier; repeated IDs retain array order. |
| `kind` | string | Yes | Artifact semantics. Values: `["speaker_embedding", "style_embedding", "prompt_embedding", "acoustic_tokens", "midi", "transcript_alignment", "diarization_state", "vad_state", "custom"]`. |
| `payload` | string | No | Base64 bytes or a Base64 data URI. |
| `path` | string | No | Regular server-local file, used instead of payload. |
| `meta` | object | No | Optional object of strings, numbers or booleans. Numbers/booleans become strings; null, arrays and objects are rejected. |

<a id="schema-artifact"></a>

### Artifact

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `id` | string | Yes |  |
| `kind` | string | Yes |  |
| `payload` | string | Yes | Base64 bytes. |
| `meta` | object | Yes |  |

<a id="schema-taskrequest"></a>

### TaskRequest

Inputs consumed by the generic request parser. Required inputs depend on the selected model/task. Extra fields are not automatically forwarded: put model-specific fields in options. Paths resolve against the server request base, normally its working directory or executable directory in native UI management. A nested request object takes precedence over outer input/options fields. audio_base64 is handled separately only by /v1/tasks/run. Supplying the same option through a shortcut and options with different string values can fail with conflicting request option value; avoid duplicate spellings.

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `text` | string | No | Input text or model-specific prompt. |
| `audio` | string | No | Server-local WAV path; no automatic resampling is promised. |
| `language` | string | No | Language code/name accepted by the selected family. |
| `voice_id` | string | No | Model-native cached/built-in voice ID. |
| `voice_ref` | [VoiceReference](#schema-voicereference) | No | Server-local WAV path, a typed path object, or inline Base64 WAV (including a data:audio/wav;base64 URI). The decoded inline reference limit is 5 MiB. Null means omitted. |
| `style_language` | string | No | Style-condition language. |
| `emotion` | string | No | Style-condition emotion. |
| `speaking_rate` | number | No | Style-condition speaking rate; model-dependent. |
| `pitch_shift` | number | No | Style-condition pitch shift. |
| `energy_scale` | number | No | Style-condition energy scale. |
| `style_tags` | [Options](#schema-options) | No | Model-specific option names and values. Acceptance, ranges and defaults belong to the selected model. Explicit request keys override configured defaults; do not send conflicting aliases. |
| `artifacts` | array of [ArtifactInput](#schema-artifactinput) | No |  |
| `options` | [Options](#schema-options) | No | Model-specific option names and values. Acceptance, ranges and defaults belong to the selected model. Explicit request keys override configured defaults; do not send conflicting aliases. |
| `task_route` | string | No | Forwarded as option route. |
| `route` | string | No | Forwarded as option route. |
| `source_audio` | string | No | Server-local path forwarded as option source_audio. |
| `target_voice` | string | No | Forwarded to the model option of the same name; model support is required. |
| `prosody_ref` | string | No | Forwarded to the model option of the same name; model support is required. |
| `style_ref` | string | No | Forwarded to the model option of the same name; model support is required. |
| `target_text` | string | No | Forwarded to the model option of the same name; model support is required. |
| `style_ref_text` | string | No | Forwarded to the model option of the same name; model support is required. |
| `lyrics` | string | No | Forwarded to the model option of the same name; model support is required. |
| `track_name` | string | No | Forwarded to the model option of the same name; model support is required. |
| `speaker` | string | No | Forwarded to the model option of the same name; model support is required. |
| `reference_text` | string | No | Forwarded to the model option of the same name; model support is required. |
| `instruct` | string | No | Forwarded as option instruct. |
| `repaint_mode` | string | No | Forwarded as option repaint_mode. |
| `duration_sec` | number | No | Forwarded to the model option of the same name. Duration aliases are resolved by model metadata. |
| `duration_seconds` | number | No | Forwarded to the model option of the same name. Duration aliases are resolved by model metadata. |
| `repaint_start` | number | No | Forwarded as repainting_start. |
| `repaint_end` | number | No | Forwarded as repainting_end. |
| `repaint_strength` | number | No | Forwarded to the model option of the same name. Duration aliases are resolved by model metadata. |
| `max_tokens` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `max_steps` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `temperature` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `top_k` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `top_p` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `repetition_penalty` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `do_sample` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `num_beams` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `guidance_scale` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `num_inference_steps` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `text_chunk_size` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `text_chunk_mode` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `audio_chunk_seconds` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `audio_chunk_mode` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `return_timestamps` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `use_prosody_code` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `predict_target_prosody` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `use_pitch_shift` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `source_shift_steps` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `prosody_shift_steps` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `style_shift_steps` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `target_duration_seconds` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `reference_duration_seconds` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `seed` | [Seed](#schema-seed) | No | Deterministic seed; -1 selects a fresh random seed. Use a decimal string for the full uint64 range to avoid JSON floating-point precision loss. |

<a id="schema-runtaskrequest"></a>

### RunTaskRequest

Type: [TaskRequest](#schema-taskrequest) + object.

| Field | Type | Required | Description |
|---|---|---|---|
| `text` | string | No | Input text or model-specific prompt. |
| `audio` | string | No | Server-local WAV path; no automatic resampling is promised. |
| `language` | string | No | Language code/name accepted by the selected family. |
| `voice_id` | string | No | Model-native cached/built-in voice ID. |
| `voice_ref` | [VoiceReference](#schema-voicereference) | No | Server-local WAV path, a typed path object, or inline Base64 WAV (including a data:audio/wav;base64 URI). The decoded inline reference limit is 5 MiB. Null means omitted. |
| `style_language` | string | No | Style-condition language. |
| `emotion` | string | No | Style-condition emotion. |
| `speaking_rate` | number | No | Style-condition speaking rate; model-dependent. |
| `pitch_shift` | number | No | Style-condition pitch shift. |
| `energy_scale` | number | No | Style-condition energy scale. |
| `style_tags` | [Options](#schema-options) | No | Model-specific option names and values. Acceptance, ranges and defaults belong to the selected model. Explicit request keys override configured defaults; do not send conflicting aliases. |
| `artifacts` | array of [ArtifactInput](#schema-artifactinput) | No |  |
| `options` | [Options](#schema-options) | No | Model-specific option names and values. Acceptance, ranges and defaults belong to the selected model. Explicit request keys override configured defaults; do not send conflicting aliases. |
| `task_route` | string | No | Forwarded as option route. |
| `route` | string | No | Forwarded as option route. |
| `source_audio` | string | No | Server-local path forwarded as option source_audio. |
| `target_voice` | string | No | Forwarded to the model option of the same name; model support is required. |
| `prosody_ref` | string | No | Forwarded to the model option of the same name; model support is required. |
| `style_ref` | string | No | Forwarded to the model option of the same name; model support is required. |
| `target_text` | string | No | Forwarded to the model option of the same name; model support is required. |
| `style_ref_text` | string | No | Forwarded to the model option of the same name; model support is required. |
| `lyrics` | string | No | Forwarded to the model option of the same name; model support is required. |
| `track_name` | string | No | Forwarded to the model option of the same name; model support is required. |
| `speaker` | string | No | Forwarded to the model option of the same name; model support is required. |
| `reference_text` | string | No | Forwarded to the model option of the same name; model support is required. |
| `instruct` | string | No | Forwarded as option instruct. |
| `repaint_mode` | string | No | Forwarded as option repaint_mode. |
| `duration_sec` | number | No | Forwarded to the model option of the same name. Duration aliases are resolved by model metadata. |
| `duration_seconds` | number | No | Forwarded to the model option of the same name. Duration aliases are resolved by model metadata. |
| `repaint_start` | number | No | Forwarded as repainting_start. |
| `repaint_end` | number | No | Forwarded as repainting_end. |
| `repaint_strength` | number | No | Forwarded to the model option of the same name. Duration aliases are resolved by model metadata. |
| `max_tokens` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `max_steps` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `temperature` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `top_k` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `top_p` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `repetition_penalty` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `do_sample` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `num_beams` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `guidance_scale` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `num_inference_steps` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `text_chunk_size` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `text_chunk_mode` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `audio_chunk_seconds` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `audio_chunk_mode` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `return_timestamps` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `use_prosody_code` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `predict_target_prosody` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `use_pitch_shift` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `source_shift_steps` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `prosody_shift_steps` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `style_shift_steps` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `target_duration_seconds` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `reference_duration_seconds` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `seed` | [Seed](#schema-seed) | No | Deterministic seed; -1 selects a fresh random seed. Use a decimal string for the full uint64 range to avoid JSON floating-point precision loss. |
| `audio_base64` | string | No | Base64 WAV or data:audio/wav;base64 URI; only /v1/tasks/run consumes this field. Do not also provide audio. The buffered HTTP body limit applies. |

<a id="schema-timing"></a>

### Timing

Fields vary by endpoint. Offline task results use wall_ms and, when applicable, audio duration/RTF. Generic streamed results carry only ttft_ms; live speech uses the additional overlap fields. Native batch per-item timing is null.

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `wall_ms` | number | No | Measured inference wall time in milliseconds. |
| `audio_duration_ms` | number | No | Duration of the selected audio output (or input for transcription). |
| `rtf` | number | No | Wall time / audio duration. |
| `ttft_ms` | number or null | No | First model output latency; may be text, audio, artifact or a diarization turn depending on route. Null when no qualifying output exists. |
| `first_audio_before_input_end` | boolean | No |  |
| `request_start_to_first_audio_ms` | number | No |  |
| `input_end_ms` | number | No |  |
| `overlap_ms` | number | No |  |

<a id="schema-word"></a>

### Word

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `word` | string | Yes |  |
| `start_sample` | integer | Yes |  |
| `end_sample` | integer | Yes |  |
| `confidence` | number | Yes |  |

<a id="schema-segment"></a>

### Segment

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `start_sample` | integer | Yes |  |
| `end_sample` | integer | Yes |  |
| `confidence` | number | Yes |  |
| `text` | string | No |  |

<a id="schema-speakerturn"></a>

### SpeakerTurn

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `start_sample` | integer | Yes |  |
| `end_sample` | integer | Yes |  |
| `speaker_id` | string | Yes |  |
| `confidence` | number | Yes |  |
| `text` | string | No |  |

<a id="schema-taskresult"></a>

### TaskResult

Only outputs produced by the model appear. Timestamp arrays use sample offsets; sample_rate accompanies detail arrays. Stream final results can contain the full audio/artifacts again; clients must allow sufficiently large SSE lines.

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `text` | string | No |  |
| `language` | string | No |  |
| `audio` | string | No | Base64 PCM16 WAV. |
| `sample_rate` | integer | No |  |
| `channels` | integer | No |  |
| `named_audio_outputs` | array of object | No |  |
| `artifacts` | array of [Artifact](#schema-artifact) | No |  |
| `custom_schema_output` | object | No |  |
| `words` | array of [Word](#schema-word) | No |  |
| `segments` | array of [Segment](#schema-segment) | No |  |
| `speaker_turns` | array of [SpeakerTurn](#schema-speakerturn) | No |  |
| `timing` | [Timing](#schema-timing) or null | Yes |  |

<a id="schema-streamevent"></a>

### StreamEvent

Fields are conditional; an empty-output event can contain only is_final. Unlike final results, named audio events contain format=wav rather than sample_rate/channels. Events do not serialize voice-activity data.

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `partial_text` | object | No |  |
| `partial_text_snapshot` | object | No | Whole provisional text; replace rather than append. |
| `audio` | string | No | Base64 PCM16 WAV for this event. |
| `named_audio_outputs` | array of object | No |  |
| `artifacts` | array of [Artifact](#schema-artifact) | No | Only when include_artifacts=true. |
| `word_timestamps` | array of [Word](#schema-word) | No |  |
| `speaker_turns` | array of [SpeakerTurn](#schema-speakerturn) | No | Only for a diarization task. |
| `is_final` | boolean | Yes |  |

<a id="schema-taskstreamevent"></a>

### TaskStreamEvent

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `type` | string | Yes | Value: `"task.stream.event"`. |
| `event` | [StreamEvent](#schema-streamevent) | Yes | Fields are conditional; an empty-output event can contain only is_final. Unlike final results, named audio events contain format=wav rather than sample_rate/channels. Events do not serialize voice-activity data. |

<a id="schema-taskstreamdone"></a>

### TaskStreamDone

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `type` | string | Yes | Value: `"task.stream.done"`. |
| `result` | [TaskResult](#schema-taskresult) | Yes | Only outputs produced by the model appear. Timestamp arrays use sample offsets; sample_rate accompanies detail arrays. Stream final results can contain the full audio/artifacts again; clients must allow sufficiently large SSE lines. |

<a id="schema-streamerror"></a>

### StreamError

Once streaming starts, HTTP status remains 200. This error payload has no error.type/status. No success done event or [DONE] follows a generic task error.

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `type` | string | Yes | Value: `"error"`. |
| `error` | object | Yes |  |

<a id="schema-transcriptdelta"></a>

### TranscriptDelta

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `type` | string | Yes | Value: `"transcript.text.delta"`. |
| `delta` | string | Yes |  |

<a id="schema-transcriptpartial"></a>

### TranscriptPartial

Replace the displayed provisional transcript. Do not append to finalized deltas.

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `type` | string | Yes | Value: `"transcript.text.partial"`. |
| `text` | string | Yes |  |

<a id="schema-transcriptdone"></a>

### TranscriptDone

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `type` | string | Yes | Value: `"transcript.text.done"`. |
| `text` | string | Yes |  |
| `timing` | [Timing](#schema-timing) | Yes | Fields vary by endpoint. Offline task results use wall_ms and, when applicable, audio duration/RTF. Generic streamed results carry only ttft_ms; live speech uses the additional overlap fields. Native batch per-item timing is null. |

<a id="schema-diarizationevent"></a>

### DiarizationEvent

Delta arrays are new turns; done contains the complete result, not another delta.

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `type` | string | Yes | Values: `["diarization.delta", "diarization.done"]`. |
| `speaker_turns` | array of [SpeakerTurn](#schema-speakerturn) | Yes |  |
| `sample_rate` | integer | Yes |  |
| `timing` | [Timing](#schema-timing) | No | Fields vary by endpoint. Offline task results use wall_ms and, when applicable, audio duration/RTF. Generic streamed results carry only ttft_ms; live speech uses the additional overlap fields. Native batch per-item timing is null. |

<a id="schema-speechdelta"></a>

### SpeechDelta

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `type` | string | Yes | Value: `"speech.audio.delta"`. |
| `audio` | string | Yes | Base64 raw interleaved PCM16 little-endian samples, not WAV. |

<a id="schema-speechdone"></a>

### SpeechDone

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `type` | string | Yes | Value: `"speech.audio.done"`. |
| `timing` | [Timing](#schema-timing) | Yes | Fields vary by endpoint. Offline task results use wall_ms and, when applicable, audio duration/RTF. Generic streamed results carry only ttft_ms; live speech uses the additional overlap fields. Native batch per-item timing is null. |

<a id="schema-speechtextevent"></a>

### SpeechTextEvent

Live speech only, requested with return_text=true and stream_format=sse.

Type: object or object.

<a id="schema-speechrequest"></a>

### SpeechRequest

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `model` | string | Yes | Registered model ID. |
| `input` | string | Yes | Text to synthesize, or a prompt for a compatible task. |
| `voice` | string or null | No | Configured preset, shared voice library name or native voice ID. Empty/null means omitted. |
| `voice_ref` | [SpeechVoiceReference](#schema-speechvoicereference) | No | Server-local WAV path, a typed path object, or inline Base64 WAV (including a data:audio/wav;base64 URI). The decoded inline reference limit is 5 MiB. The speech endpoint rejects explicit null; omit the field instead. |
| `reference_text` | string | No | Matching transcript for reference audio, if accepted by the model. |
| `language` | string | No | Language code passed to the model. Takes precedence over lang_code whenever present, even if empty or non-string. Without either field, the model's existing default behavior is preserved. |
| `lang_code` | string | No | Compatibility alias for language, used only when language is absent. Non-string values are ignored. |
| `options` | [Options](#schema-options) | No | Model-specific option names and values. Acceptance, ranges and defaults belong to the selected model. Explicit request keys override configured defaults; do not send conflicting aliases. |
| `instruct` | string | No | Forwarded as option instruct. Cannot be combined with instructions. |
| `instructions` | string | No | Forwarded as option instruction. Cannot be combined with instruct. |
| `speed` | number | No | Positive rate. Unsupported models accept 1 as omitted and reject other values. Takes precedence over speaking_rate when both are supplied. Greater than: `0`. |
| `speaking_rate` | number | No | Alias accepted when the model declares support; neutral 1 is allowed for unsupported models. Greater than: `0`. |
| `seed` | [Seed](#schema-seed) | No | Deterministic seed; -1 selects a fresh random seed. Use a decimal string for the full uint64 range to avoid JSON floating-point precision loss. |
| `stream` | boolean | No | True enters streaming. Requires a streaming model. Default: `false`. |
| `stream_format` | string | No | Presence enters streaming; supported values are sse and audio. Default inside the streaming handler is sse. Values: `["sse", "audio"]`. |
| `response_format` | string | No | Offline default wav; json/b64_json return Base64 WAV; pcm returns raw 16-bit little-endian PCM without a header, with the rate in `X-Audio-Sample-Rate`. Streaming requires pcm. Other offline strings currently fall through to WAV; mp3 requires the optional encoder frontend. |
| `busy_timeout_ms` | integer | No | Minimum: `0`. |
| `temperature` | [OptionValue](#schema-optionvalue) | No | JSON value converted to an option string: strings stay unchanged; numbers/booleans use their textual form; objects, arrays and null are JSON-serialized. Model validation determines whether that string is accepted. Null top-level shortcut fields are omitted instead. |
| `top_k` | [OptionValue](#schema-optionvalue) | No | JSON value converted to an option string: strings stay unchanged; numbers/booleans use their textual form; objects, arrays and null are JSON-serialized. Model validation determines whether that string is accepted. Null top-level shortcut fields are omitted instead. |
| `top_p` | [OptionValue](#schema-optionvalue) | No | JSON value converted to an option string: strings stay unchanged; numbers/booleans use their textual form; objects, arrays and null are JSON-serialized. Model validation determines whether that string is accepted. Null top-level shortcut fields are omitted instead. |
| `max_tokens` | [OptionValue](#schema-optionvalue) | No | JSON value converted to an option string: strings stay unchanged; numbers/booleans use their textual form; objects, arrays and null are JSON-serialized. Model validation determines whether that string is accepted. Null top-level shortcut fields are omitted instead. |
| `max_steps` | [OptionValue](#schema-optionvalue) | No | JSON value converted to an option string: strings stay unchanged; numbers/booleans use their textual form; objects, arrays and null are JSON-serialized. Model validation determines whether that string is accepted. Null top-level shortcut fields are omitted instead. |
| `repetition_penalty` | [OptionValue](#schema-optionvalue) | No | JSON value converted to an option string: strings stay unchanged; numbers/booleans use their textual form; objects, arrays and null are JSON-serialized. Model validation determines whether that string is accepted. Null top-level shortcut fields are omitted instead. |
| `guidance_scale` | [OptionValue](#schema-optionvalue) | No | JSON value converted to an option string: strings stay unchanged; numbers/booleans use their textual form; objects, arrays and null are JSON-serialized. Model validation determines whether that string is accepted. Null top-level shortcut fields are omitted instead. |
| `num_inference_steps` | [OptionValue](#schema-optionvalue) | No | JSON value converted to an option string: strings stay unchanged; numbers/booleans use their textual form; objects, arrays and null are JSON-serialized. Model validation determines whether that string is accepted. Null top-level shortcut fields are omitted instead. |

<a id="schema-speechjson"></a>

### SpeechJson

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `audio` | string | Yes | Base64 WAV. |
| `format` | string | Yes | Value: `"wav"`. |
| `timing` | [Timing](#schema-timing) | Yes | Fields vary by endpoint. Offline task results use wall_ms and, when applicable, audio duration/RTF. Generic streamed results carry only ttft_ms; live speech uses the additional overlap fields. Native batch per-item timing is null. |

<a id="schema-transcriptionrequest"></a>

### TranscriptionRequest

Supply one audio path spelling. Model-specific options are read from options for JSON requests.

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `model` | string | Yes |  |
| `audio` | string | No | Server-local WAV path; takes precedence over audio_path and file. |
| `audio_path` | string | No | Alias used when audio is absent. |
| `file` | string | No | Server-local path alias used when audio and audio_path are absent. |
| `language` | string | No |  |
| `text` | string | No | Recognition context; JSON uses text, not prompt. |
| `options` | [Options](#schema-options) | No | Model-specific option names and values. Acceptance, ranges and defaults belong to the selected model. Explicit request keys override configured defaults; do not send conflicting aliases. |
| `stream` | boolean | No | Default: `false`. |
| `busy_timeout_ms` | integer | No | Minimum: `0`. |

<a id="schema-transcriptionmultipart"></a>

### TranscriptionMultipart

Other multipart fields, including options, response_format and timestamp_granularities[], are not consumed by this core handler. Use the details endpoint for model-produced timestamps/speakers.

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `model` | string | Yes |  |
| `file` | string | Yes | Non-empty WAV upload. |
| `language` | string | No |  |
| `prompt` | string | No | Recognition context (text is also accepted). |
| `text` | string | No | Alias for prompt; the last matching multipart field wins. |
| `stream` | string | No | Accepted literals: true, True, 1, false, False, 0. Default: `"false"`. |
| `busy_timeout_ms` | string | No | Nonnegative integer. |

<a id="schema-transcription"></a>

### Transcription

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `text` | string | Yes |  |
| `timing` | [Timing](#schema-timing) | Yes | Fields vary by endpoint. Offline task results use wall_ms and, when applicable, audio duration/RTF. Generic streamed results carry only ttft_ms; live speech uses the additional overlap fields. Native batch per-item timing is null. |

<a id="schema-transcriptdetails"></a>

### TranscriptDetails

Type: [Transcription](#schema-transcription) + object.

| Field | Type | Required | Description |
|---|---|---|---|
| `text` | string | Yes |  |
| `timing` | [Timing](#schema-timing) | Yes | Fields vary by endpoint. Offline task results use wall_ms and, when applicable, audio duration/RTF. Generic streamed results carry only ttft_ms; live speech uses the additional overlap fields. Native batch per-item timing is null. |
| `language` | string | No |  |
| `words` | array of [Word](#schema-word) | No |  |
| `segments` | array of [Segment](#schema-segment) | No |  |
| `speaker_turns` | array of [SpeakerTurn](#schema-speakerturn) | No |  |
| `sample_rate` | integer | No |  |

<a id="schema-alignment"></a>

### Alignment

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `text` | string | No |  |
| `language` | string | No |  |
| `words` | array of [Word](#schema-word) + object | Yes |  |
| `timing` | [Timing](#schema-timing) | Yes | Fields vary by endpoint. Offline task results use wall_ms and, when applicable, audio duration/RTF. Generic streamed results carry only ttft_ms; live speech uses the additional overlap fields. Native batch per-item timing is null. |

<a id="schema-model"></a>

### Model

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `id` | string | Yes |  |
| `object` | string | Yes | Value: `"model"`. |
| `owned_by` | string | Yes | Value: `"engine"`. |
| `family` | string | Yes |  |
| `task` | string | Yes |  |
| `mode` | string | Yes |  |
| `device` | integer | Yes |  |
| `loaded` | boolean | Yes |  |
| `configured` | boolean | Yes |  |
| `path` | string | Yes | Server-local model path. |
| `session_options` | object | No |  |
| `params` | array of object | No |  |
| `session_params` | [params](#schema-params) | No |  |
| `spec` | object | No |  |

<a id="schema-health"></a>

### Health

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `status` | string | Yes | Value: `"ok"`. |
| `backend` | string | Yes |  |
| `models` | integer | Yes |  |
| `ui` | boolean | Yes |  |
| `ui_management` | boolean | Yes |  |
| `version` | string | Yes |  |
| `git` | string | Yes |  |
| `git_date` | string | Yes |  |

```json
{
  "status": "ok",
  "backend": "cpu",
  "models": 0,
  "ui": false,
  "ui_management": false,
  "version": "dev",
  "git": "1bbd8517",
  "git_date": "2026-10-25"
}
```

<a id="schema-modelload"></a>

### ModelLoad

Requires UI management. Supply path or package_id. Resolved package defaults fill omitted load/session options; explicit keys win. Existing configured-entry defaults and device assignment may be retained.

Type: any or any.

| Field | Type | Required | Description |
|---|---|---|---|
| `id` | string | Yes | Registered model ID. |
| `path` | string | No | Server-local model path; mutually exclusive with package_id. |
| `package_id` | string | No | Installed package ID; requires native model-manager build. |
| `family` | string | No |  |
| `task` | string | No | Default: `"tts"`. |
| `mode` | string | No | Default: `"offline"`. |
| `device` | integer | No | Minimum: `0`. |
| `device_name` | string | No | Exact device name or unique description match. Mutually exclusive with device. |
| `model_spec_override` | string | No | Spec path or embedded. |
| `config` | string | No |  |
| `weight` | string | No |  |
| `load_options` | [Options](#schema-options) | No | Model-specific option names and values. Acceptance, ranges and defaults belong to the selected model. Explicit request keys override configured defaults; do not send conflicting aliases. |
| `session_options` | [Options](#schema-options) | No | Model-specific option names and values. Acceptance, ranges and defaults belong to the selected model. Explicit request keys override configured defaults; do not send conflicting aliases. |

<a id="schema-installjob"></a>

### InstallJob

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `id` | string | Yes |  |
| `state` | string | Yes | Job state such as idle, queued, running, cancelling, cancelled, complete or failed. |
| `message` | string | Yes |  |
| `exit_code` | integer | Yes |  |
| `downloaded_bytes` | integer | Yes |  |
| `total_bytes` | integer | Yes |  |
| `progress_percent` | integer | Yes | -1 when unknown. |
| `started_at_ms` | integer | Yes |  |
| `finished_at_ms` | integer | Yes |  |

<a id="schema-taskbatchresult"></a>

### TaskBatchResult

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `type` | string | Yes | Value: `"task.batch.result"`. |
| `index` | integer | Yes |  |
| `result` | [TaskResult](#schema-taskresult) | Yes | Only outputs produced by the model appear. Timestamp arrays use sample offsets; sample_rate accompanies detail arrays. Stream final results can contain the full audio/artifacts again; clients must allow sufficiently large SSE lines. |

<a id="schema-batchdone"></a>

### BatchDone

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `type` | string | Yes | Values: `["task.batch.done", "batch.transcription.done"]`. |
| `result_count` | integer | Yes |  |
| `timing` | [Timing](#schema-timing) | Yes | Fields vary by endpoint. Offline task results use wall_ms and, when applicable, audio duration/RTF. Generic streamed results carry only ttft_ms; live speech uses the additional overlap fields. Native batch per-item timing is null. |

<a id="schema-batchtranscriptionresult"></a>

### BatchTranscriptionResult

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `type` | string | Yes | Value: `"batch.transcription.result"`. |
| `index` | integer | Yes |  |
| `filename` | string | Yes |  |
| `text` | string | Yes |  |
| `language` | string | No |  |
| `segments` | array of [Segment](#schema-segment) | No |  |
| `words` | array of [Word](#schema-word) | No |  |
| `speaker_turns` | array of [SpeakerTurn](#schema-speakerturn) | No |  |
| `sample_rate` | integer | No |  |

<a id="schema-speechvoicereference"></a>

### SpeechVoiceReference

Server-local WAV path, a typed path object, or inline Base64 WAV (including a data:audio/wav;base64 URI). The decoded inline reference limit is 5 MiB. The speech endpoint rejects explicit null; omit the field instead.

Type: string or object or object.

<a id="schema-recipelist"></a>

### RecipeList

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `object` | string | Yes | Value: `"list"`. |
| `data` | array of object | Yes |  |

<a id="schema-cleanpackageresult"></a>

### CleanPackageResult

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `id` | string | Yes |  |
| `cleaned` | boolean | Yes | Value: `true`. |
| `message` | string | Yes |  |

<a id="schema-removepackageresult"></a>

### RemovePackageResult

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `id` | string | Yes |  |
| `removed` | boolean | Yes | Value: `true`. |
| `message` | string | Yes |  |

<a id="schema-packageinventory"></a>

### PackageInventory

Package sizes are collected asynchronously. state/message describe the inventory scan; each data row includes installation status, size availability, revision metadata and a resolved load target or its resolution error.

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `state` | string | Yes |  |
| `message` | string | Yes |  |
| `data` | array of object | Yes |  |

<a id="schema-nestedrunrequest"></a>

### NestedRunRequest

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `model` | string | Yes |  |
| `busy_timeout_ms` | integer | No | Minimum: `0`. |
| `request` | [RunTaskRequest](#schema-runtaskrequest) | Yes |  |

```json
{
  "model": "pocket-tts",
  "request": {
    "text": "Hello world!",
    "seed": 42
  }
}
```

<a id="schema-flatrunrequest"></a>

### FlatRunRequest

Legacy flattened input form; model and control fields remain at the root.

Type: object + [RunTaskRequest](#schema-runtaskrequest).

| Field | Type | Required | Description |
|---|---|---|---|
| `model` | string | Yes |  |
| `busy_timeout_ms` | integer | No | Minimum: `0`. |
| `text` | string | No | Input text or model-specific prompt. |
| `audio` | string | No | Server-local WAV path; no automatic resampling is promised. |
| `language` | string | No | Language code/name accepted by the selected family. |
| `voice_id` | string | No | Model-native cached/built-in voice ID. |
| `voice_ref` | [VoiceReference](#schema-voicereference) | No | Server-local WAV path, a typed path object, or inline Base64 WAV (including a data:audio/wav;base64 URI). The decoded inline reference limit is 5 MiB. Null means omitted. |
| `style_language` | string | No | Style-condition language. |
| `emotion` | string | No | Style-condition emotion. |
| `speaking_rate` | number | No | Style-condition speaking rate; model-dependent. |
| `pitch_shift` | number | No | Style-condition pitch shift. |
| `energy_scale` | number | No | Style-condition energy scale. |
| `style_tags` | [Options](#schema-options) | No | Model-specific option names and values. Acceptance, ranges and defaults belong to the selected model. Explicit request keys override configured defaults; do not send conflicting aliases. |
| `artifacts` | array of [ArtifactInput](#schema-artifactinput) | No |  |
| `options` | [Options](#schema-options) | No | Model-specific option names and values. Acceptance, ranges and defaults belong to the selected model. Explicit request keys override configured defaults; do not send conflicting aliases. |
| `task_route` | string | No | Forwarded as option route. |
| `route` | string | No | Forwarded as option route. |
| `source_audio` | string | No | Server-local path forwarded as option source_audio. |
| `target_voice` | string | No | Forwarded to the model option of the same name; model support is required. |
| `prosody_ref` | string | No | Forwarded to the model option of the same name; model support is required. |
| `style_ref` | string | No | Forwarded to the model option of the same name; model support is required. |
| `target_text` | string | No | Forwarded to the model option of the same name; model support is required. |
| `style_ref_text` | string | No | Forwarded to the model option of the same name; model support is required. |
| `lyrics` | string | No | Forwarded to the model option of the same name; model support is required. |
| `track_name` | string | No | Forwarded to the model option of the same name; model support is required. |
| `speaker` | string | No | Forwarded to the model option of the same name; model support is required. |
| `reference_text` | string | No | Forwarded to the model option of the same name; model support is required. |
| `instruct` | string | No | Forwarded as option instruct. |
| `repaint_mode` | string | No | Forwarded as option repaint_mode. |
| `duration_sec` | number | No | Forwarded to the model option of the same name. Duration aliases are resolved by model metadata. |
| `duration_seconds` | number | No | Forwarded to the model option of the same name. Duration aliases are resolved by model metadata. |
| `repaint_start` | number | No | Forwarded as repainting_start. |
| `repaint_end` | number | No | Forwarded as repainting_end. |
| `repaint_strength` | number | No | Forwarded to the model option of the same name. Duration aliases are resolved by model metadata. |
| `max_tokens` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `max_steps` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `temperature` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `top_k` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `top_p` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `repetition_penalty` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `do_sample` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `num_beams` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `guidance_scale` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `num_inference_steps` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `text_chunk_size` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `text_chunk_mode` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `audio_chunk_seconds` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `audio_chunk_mode` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `return_timestamps` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `use_prosody_code` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `predict_target_prosody` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `use_pitch_shift` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `source_shift_steps` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `prosody_shift_steps` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `style_shift_steps` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `target_duration_seconds` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `reference_duration_seconds` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `seed` | [Seed](#schema-seed) | No | Deterministic seed; -1 selects a fresh random seed. Use a decimal string for the full uint64 range to avoid JSON floating-point precision loss. |
| `audio_base64` | string | No | Base64 WAV or data:audio/wav;base64 URI; only /v1/tasks/run consumes this field. Do not also provide audio. The buffered HTTP body limit applies. |

<a id="schema-runrequest"></a>

### RunRequest

Type: [NestedRunRequest](#schema-nestedrunrequest) or [FlatRunRequest](#schema-flatrunrequest).

<a id="schema-nestedstreamrequest"></a>

### NestedStreamRequest

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `model` | string | Yes |  |
| `stream_format` | string or null | No | Only sse enables SSE. Omitted/null selects collected JSON. Values: `["sse", null]`. |
| `include_artifacts` | boolean | No | Default: `false`. |
| `busy_timeout_ms` | integer | No | Minimum: `0`. |
| `request` | [TaskRequest](#schema-taskrequest) | Yes | Inputs consumed by the generic request parser. Required inputs depend on the selected model/task. Extra fields are not automatically forwarded: put model-specific fields in options. Paths resolve against the server request base, normally its working directory or executable directory in native UI management. A nested request object takes precedence over outer input/options fields. audio_base64 is handled separately only by /v1/tasks/run. Supplying the same option through a shortcut and options with different string values can fail with conflicting request option value; avoid duplicate spellings. |

```json
{
  "model": "lfm2-audio-s2s-stream",
  "stream_format": "sse",
  "request": {
    "audio": "/path/to/question.wav",
    "options": {
      "return_codes": true
    }
  }
}
```

<a id="schema-flatstreamrequest"></a>

### FlatStreamRequest

Legacy flattened input form; model and control fields remain at the root.

Type: object + [TaskRequest](#schema-taskrequest).

| Field | Type | Required | Description |
|---|---|---|---|
| `model` | string | Yes |  |
| `stream_format` | string or null | No | Only sse enables SSE. Omitted/null selects collected JSON. Values: `["sse", null]`. |
| `include_artifacts` | boolean | No | Default: `false`. |
| `busy_timeout_ms` | integer | No | Minimum: `0`. |
| `text` | string | No | Input text or model-specific prompt. |
| `audio` | string | No | Server-local WAV path; no automatic resampling is promised. |
| `language` | string | No | Language code/name accepted by the selected family. |
| `voice_id` | string | No | Model-native cached/built-in voice ID. |
| `voice_ref` | [VoiceReference](#schema-voicereference) | No | Server-local WAV path, a typed path object, or inline Base64 WAV (including a data:audio/wav;base64 URI). The decoded inline reference limit is 5 MiB. Null means omitted. |
| `style_language` | string | No | Style-condition language. |
| `emotion` | string | No | Style-condition emotion. |
| `speaking_rate` | number | No | Style-condition speaking rate; model-dependent. |
| `pitch_shift` | number | No | Style-condition pitch shift. |
| `energy_scale` | number | No | Style-condition energy scale. |
| `style_tags` | [Options](#schema-options) | No | Model-specific option names and values. Acceptance, ranges and defaults belong to the selected model. Explicit request keys override configured defaults; do not send conflicting aliases. |
| `artifacts` | array of [ArtifactInput](#schema-artifactinput) | No |  |
| `options` | [Options](#schema-options) | No | Model-specific option names and values. Acceptance, ranges and defaults belong to the selected model. Explicit request keys override configured defaults; do not send conflicting aliases. |
| `task_route` | string | No | Forwarded as option route. |
| `route` | string | No | Forwarded as option route. |
| `source_audio` | string | No | Server-local path forwarded as option source_audio. |
| `target_voice` | string | No | Forwarded to the model option of the same name; model support is required. |
| `prosody_ref` | string | No | Forwarded to the model option of the same name; model support is required. |
| `style_ref` | string | No | Forwarded to the model option of the same name; model support is required. |
| `target_text` | string | No | Forwarded to the model option of the same name; model support is required. |
| `style_ref_text` | string | No | Forwarded to the model option of the same name; model support is required. |
| `lyrics` | string | No | Forwarded to the model option of the same name; model support is required. |
| `track_name` | string | No | Forwarded to the model option of the same name; model support is required. |
| `speaker` | string | No | Forwarded to the model option of the same name; model support is required. |
| `reference_text` | string | No | Forwarded to the model option of the same name; model support is required. |
| `instruct` | string | No | Forwarded as option instruct. |
| `repaint_mode` | string | No | Forwarded as option repaint_mode. |
| `duration_sec` | number | No | Forwarded to the model option of the same name. Duration aliases are resolved by model metadata. |
| `duration_seconds` | number | No | Forwarded to the model option of the same name. Duration aliases are resolved by model metadata. |
| `repaint_start` | number | No | Forwarded as repainting_start. |
| `repaint_end` | number | No | Forwarded as repainting_end. |
| `repaint_strength` | number | No | Forwarded to the model option of the same name. Duration aliases are resolved by model metadata. |
| `max_tokens` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `max_steps` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `temperature` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `top_k` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `top_p` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `repetition_penalty` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `do_sample` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `num_beams` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `guidance_scale` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `num_inference_steps` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `text_chunk_size` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `text_chunk_mode` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `audio_chunk_seconds` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `audio_chunk_mode` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `return_timestamps` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `use_prosody_code` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `predict_target_prosody` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `use_pitch_shift` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `source_shift_steps` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `prosody_shift_steps` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `style_shift_steps` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `target_duration_seconds` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `reference_duration_seconds` | [OptionValue](#schema-optionvalue) | No | Forwarded as a request option; accepted values and types depend on the selected model. |
| `seed` | [Seed](#schema-seed) | No | Deterministic seed; -1 selects a fresh random seed. Use a decimal string for the full uint64 range to avoid JSON floating-point precision loss. |

<a id="schema-streamrequest"></a>

### StreamRequest

Type: [NestedStreamRequest](#schema-nestedstreamrequest) or [FlatStreamRequest](#schema-flatstreamrequest).

<a id="schema-chunkingstrategy"></a>

### ChunkingStrategy

Details streams only: silence_duration_ms becomes endpoint_silence_ms. Prefix padding is validated but adds no padding because the whole stream is transcribed. Only threshold 0.5 is accepted. Actual endpoint support remains model-dependent.

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `type` | string | Yes | Value: `"server_vad"`. |
| `silence_duration_ms` | integer | Yes | Minimum: `0`. Maximum: `2147483647`. |
| `threshold` | number | No | Value: `0.5`. |
| `prefix_padding_ms` | integer | No | Minimum: `0`. Maximum: `2147483647`. |

<a id="schema-transcriptiondetailsrequest"></a>

### TranscriptionDetailsRequest

JSON details request. Existing options apply in both modes. chunking_strategy is interpreted only with stream=true.

Type: [TranscriptionRequest](#schema-transcriptionrequest) + object.

| Field | Type | Required | Description |
|---|---|---|---|
| `model` | string | Yes |  |
| `audio` | string | No | Server-local WAV path; takes precedence over audio_path and file. |
| `audio_path` | string | No | Alias used when audio is absent. |
| `file` | string | No | Server-local path alias used when audio and audio_path are absent. |
| `language` | string | No |  |
| `text` | string | No | Recognition context; JSON uses text, not prompt. |
| `options` | [Options](#schema-options) | No | Model-specific option names and values. Acceptance, ranges and defaults belong to the selected model. Explicit request keys override configured defaults; do not send conflicting aliases. |
| `stream` | boolean | No | Default: `false`. |
| `busy_timeout_ms` | integer | No | Minimum: `0`. |
| `chunking_strategy` | any | No | Read only when stream=true; otherwise ignored. |

<a id="schema-transcriptiondetailsmultipart"></a>

### TranscriptionDetailsMultipart

Multipart details request. The options form field applies in both streaming and non-streaming modes; chunking_strategy applies only with stream=true and is ignored without streaming.

Type: [TranscriptionMultipart](#schema-transcriptionmultipart) + object.

| Field | Type | Required | Description |
|---|---|---|---|
| `model` | string | Yes |  |
| `file` | string | Yes | Non-empty WAV upload. |
| `language` | string | No |  |
| `prompt` | string | No | Recognition context (text is also accepted). |
| `text` | string | No | Alias for prompt; the last matching multipart field wins. |
| `stream` | string | No | Accepted literals: true, True, 1, false, False, 0. Default: `"false"`. |
| `busy_timeout_ms` | string | No | Nonnegative integer. |
| `options` | string | No | JSON-encoded model request options object, read on both streaming and non-streaming /v1/audio/transcriptions/details requests. Malformed/non-object JSON is rejected with 400. seed=-1 is resolved before model parsing. |
| `chunking_strategy` | string | No | JSON-encoded chunking strategy, read only on a details stream; malformed or unsupported values are rejected with 400. |

<a id="schema-streamword"></a>

### StreamWord

Type: [Word](#schema-word) + object.

| Field | Type | Required | Description |
|---|---|---|---|
| `word` | string | Yes |  |
| `start_sample` | integer | Yes |  |
| `end_sample` | integer | Yes |  |
| `confidence` | number | Yes |  |
| `start` | number | Yes | Start in seconds at the input sample rate. |
| `end` | number | Yes | End in seconds at the input sample rate. |

<a id="schema-transcriptwordsdelta"></a>

### TranscriptWordsDelta

Keep client words before index and replace the remaining suffix with words. This supports appended words, corrections and retractions (an empty words array). Applying deltas in order reconstructs the final words list.

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `type` | string | Yes | Value: `"transcript.words.delta"`. |
| `index` | integer | Yes | Minimum: `0`. |
| `words` | array of [StreamWord](#schema-streamword) | Yes |  |
| `sample_rate` | integer | Yes | Minimum: `1`. |

<a id="schema-transcriptsegment"></a>

### TranscriptSegment

A closed segment. id is seg_<index> in final segments. Its settled words are sent before this event. Text is present only if the model supplies it.

Type: [Segment](#schema-segment) + object.

| Field | Type | Required | Description |
|---|---|---|---|
| `start_sample` | integer | Yes |  |
| `end_sample` | integer | Yes |  |
| `confidence` | number | Yes |  |
| `text` | string | No |  |
| `type` | string | Yes | Value: `"transcript.text.segment"`. |
| `id` | string | Yes |  |
| `start` | number | Yes |  |
| `end` | number | Yes |  |
| `sample_rate` | integer | Yes | Minimum: `1`. |

<a id="schema-inputaudiospeechstarted"></a>

### InputAudioSpeechStarted

Model-reported speech activity. Milliseconds are the integer input-sample offset multiplied by 1000 and divided by sample_rate.

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `type` | string | Yes | Value: `"input_audio_buffer.speech_started"`. |
| `audio_start_ms` | integer | Yes |  |
| `sample` | integer | Yes |  |
| `sample_rate` | integer | Yes | Minimum: `1`. |

<a id="schema-inputaudiospeechstopped"></a>

### InputAudioSpeechStopped

Model-reported speech activity. Milliseconds are the integer input-sample offset multiplied by 1000 and divided by sample_rate.

Type: object.

| Field | Type | Required | Description |
|---|---|---|---|
| `type` | string | Yes | Value: `"input_audio_buffer.speech_stopped"`. |
| `audio_end_ms` | integer | Yes |  |
| `sample` | integer | Yes |  |
| `sample_rate` | integer | Yes | Minimum: `1`. |

<a id="schema-transcriptdetailsdone"></a>

### TranscriptDetailsDone

Final ASR details: text and timing, plus only the detail arrays/language the model produced. Stream timing uses ttft_ms. Diarization sessions finish with diarization.done instead.

Type: [TranscriptDetails](#schema-transcriptdetails) + object.

| Field | Type | Required | Description |
|---|---|---|---|
| `text` | string | Yes |  |
| `timing` | [Timing](#schema-timing) | Yes | Fields vary by endpoint. Offline task results use wall_ms and, when applicable, audio duration/RTF. Generic streamed results carry only ttft_ms; live speech uses the additional overlap fields. Native batch per-item timing is null. |
| `language` | string | No |  |
| `words` | array of [Word](#schema-word) | No |  |
| `segments` | array of [Segment](#schema-segment) | No |  |
| `speaker_turns` | array of [SpeakerTurn](#schema-speakerturn) | No |  |
| `sample_rate` | integer | No |  |
| `type` | string | Yes | Value: `"transcript.text.done"`. |
