# Native WebUI Guide

audio.cpp ships one browser interface: a SvelteKit/TypeScript single-page app embedded directly in
`audiocpp_server`. The compiled server needs neither Python, Node.js, nor separate frontend files for
inference and normal UI operation.

## Run

Configure the optional native manager when you want model downloads and dynamic
model management from the browser:

```bash
cmake -S . -B build -DAUDIOCPP_BUILD_NATIVE_MODEL_MANAGER=ON
cmake --build build --target audiocpp_server
```

```powershell
.\build\windows-cuda-release\bin\audiocpp_server.exe --ui --ui-management --backend <backend>
```

```bash
./build/bin/audiocpp_server --ui --ui-management --backend <backend>
```

Open **http://127.0.0.1:8080**. `--ui-management` enables on-demand model loading,
unloading, package management, and temporary browser uploads. Models default to a `models/` directory
beside the server executable. The Models page can select and remember a different directory.

Without `AUDIOCPP_BUILD_NATIVE_MODEL_MANAGER=ON`, the server can still serve the
embedded UI with `--ui`, but the model-management endpoints are unavailable. Use
that mode for config-driven deployments or direct model paths.

An existing server configuration exposes the embedded UI by default:

```bash
audiocpp_server --config server.json
```

Configured models retain their eager or lazy behavior. Add `--ui-management` when the UI should be
allowed to load, switch, unload, download, or delete model packages. Use `--no-ui` for an API-only
server.

## Features

The native UI supports the shared model catalog and spec-driven controls for TTS, cloning, ASR,
generation, conversion, separation, VAD, diarization, alignment, and voice design. It also provides:

- background model downloads with progress, cancellation, partial-download cleanup, version status,
  precision selection, and package deletion;
- on-demand model loading with automatic unloading when switching model or precision;
- sentence-aware long-text synthesis with browser-side WAV merging;
- microphone capture and near-live input for streaming-capable ASR models;
- embedded demo voices with matching transcripts;
- a Voices page for importing, previewing, editing, downloading, and deleting
  reference recordings and transcripts stored in browser IndexedDB; select
  **Use in Studio**, or select a saved voice alongside demo voices in Studio
  and Arena's voice dropdowns;
- multilingual UI resources under `native/lang/`;
- structured results, generated artifacts, and request timing.

Uploaded request files use a per-process temporary directory and are deleted when the server exits.
Saved voices remain in the current browser profile and are only uploaded when selected for a request.

### Streaming and autoplay

Studio's **Streaming mode** option receives audio and displays text as it arrives for
models whose specs support streaming. **Auto play** independently controls
automatic playback in both streaming and offline mode. With streaming on and
autoplay off, press **Play live** to start listening during generation. **Cancel** stops generation and queued audio;
**Stop playback** mutes the rest of that request while generation continues. The
completed audio remains available for replay and download and is not played twice.
Configured server entries must already use streaming mode.

With streaming off, **Auto play** plays the completed output automatically,
including after switching browser tabs. Audio is unlocked by the Run click; if the
browser blocks playback, Studio reports it and the output player remains available.
Both options are off by default, preserving the ordinary request and manual playback.
Model-specific panels retain their existing playback controls.

Streaming synthesis uses the existing task API: built-in voices use `voice_id`,
and reference recordings use `voice_ref`. Server-only speech presets that cannot
be resolved to reference audio through the voice-preview endpoint require selecting
a built-in voice or supplying reference audio instead.

## Model downloads

Inference and normal embedded UI operation do not require Python. When native
model management is enabled, browser downloads use the same C++ package manager
as `audiocpp_model_manager`.

The managed catalog offers GGUF variants by default. A catalog entry can set
`package_ids` to list the exact packages to offer in Models and Studio, including
GGUF and Safetensors choices for the same model. List unique package IDs from the
entry's family in `model_specs`, with the default first. Each package must contain
the files its model loader needs to open the installed checkpoint.

The Python managers remain available for CLI workflows and legacy conversion
packages:

- `tools/model_manager_v2.py` can install spec-backed packages from the command line.
- `tools/model_manager_deprecated.py` is only for legacy checkpoint conversion layouts.

Loading an existing model directory or standalone GGUF does not invoke Python.

### Enhancement and denoising

The **Enhancement / denoising** studio tab contains Apollo, UniverSR, AudioSR,
RNNoise, DeepFilterNet2, ZipEnhancer, GTCRN, and FlashSR. This grouping does not
change their API tasks or endpoints.

The built-in utilities use SafeTensors rather than downloadable GGUF packages.
Use their **Download SafeTensors weights** links, place the files on the server,
and set **Weights path on server** before loading. Keep the original filenames;
the default paths are under `Audio-Utilities/` in the selected models folder.
Then choose an input recording and run it from the studio.

### ACE-Step adapters

In Studio, expand **LoRA** and enter the adapter's server path and strength.
For PEFT, use the directory containing `adapter_model.safetensors` and
`adapter_config.json`. Changing or clearing the adapter reloads the model on
the next Run when UI management is enabled. Config-driven servers must update
their session configuration instead.

### Drama 3

Select **Fish Audio Drama 3** in the **Text to speech** Studio tab. Its
model-specific panel separates **Single-voice clone** from
**Multi-speaker** generation. Each reference recording needs its matching
transcript; saved voices can also be selected from the Voices library.

Multi-speaker mode supports up to 16 cast members, matching the
[official speaker IDs](https://huggingface.co/fishaudio/drama-3).
Assign a speaker to each dialogue turn; references and speaker tags are submitted
together in one request. Multi-speaker generation is still under testing.
Model parameters include text chunk size, sampling, expert-weight offload, and
context capacity. The workspace uses offline generation and the shared Run,
Cancel, and output controls.

## Frontend development

Node.js is needed only to modify and rebuild the frontend:

```bash
cd webui/native
npm ci
npm run check
npm run build
```

The build creates `webui/native/dist/index.html`. CMake converts that single-file application into an
embedded byte array for `audiocpp_server`; rebuild the server after changing it. For live development,
run `npm run dev`; Vite proxies `/health` and `/v1` to a server on port 8080.

The frontend consumes:

- `webui/configs/models_catalog.json` for model/task entries;
- `webui/configs/model_params.json` for model-specific controls;
- `webui/native/lang/lang_<code>.json` for optional translations;
- `webui/native/demo_voices/` for demo reference voices embedded in the server.

English strings are built into `native/src/lib/i18n.ts` and are the fallback for missing translations.
