# Chotu TTS: C++ reference and Python parity

Native GGML development and complete encoder/duration validation: [NATIVE.md](NATIVE.md).
Duration expansion, decoder and chained predictor validation: [DECODER.md](DECODER.md).
Native vocoder and full streaming PCM comparison: [VOCODER.md](VOCODER.md).
Registered native CLI/server sessions, Model Spec v1 and long-form validation:
[SESSION.md](SESSION.md). Runtime usage: [model guide](../../docs/models/chotu_tts.md).
Reproducible American/British Python/native audio comparisons: [LISTENING.md](LISTENING.md).

This page documents the ONNX baseline for the Chotu community port.
`chotu_ort_probe` is **not the GGML implementation or a registered CLI/server
model**. It runs the upstream ONNX graph
through ONNX Runtime's C++ API; `cpp_parity.py` runs it through the Python API.
This establishes a reproducible baseline for future GGML work, not independent
validation of ONNX Runtime's neural operations. See [RESULTS.md](RESULTS.md).

The executable is gated exclusively by `ENGINE_BUILD_MODEL_TESTS` and an
explicit SDK. Normal builds gain no ONNX dependency. It reuses repository JSON,
SHA256, WAV, Unicode and English eSpeak helpers. Generated artifacts stay in
ignored directories. The scripts accept explicit model/input/output paths.

## Setup

Tested with Python 3.12.9 on Windows x64. `requirements.txt` pins direct reference
dependencies, including the English spaCy model; it is not a transitive lockfile.
From the repository root in PowerShell:

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r tests/chotu_tts/requirements.txt
$env:HF_HOME = "$PWD/.cache/huggingface"
```

Download with the following Python snippet (using that environment):

```python
from huggingface_hub import snapshot_download
from pathlib import Path
revision = '1af3810a58e16ab40b0585a3601f8b1fe97d27fd'
root = Path(snapshot_download(
    'KingNish/Chotu-TTS-v0.3', revision=revision,
    local_dir='models/Chotu-TTS-v0.3',
    allow_patterns=['*.onnx', '*.json', 'voices/*']))
(root / 'revision.txt').write_text(revision)
```

The [checkpoint](https://huggingface.co/KingNish/Chotu-TTS-v0.3) is Apache-2.0.
The pinned config reports 806,015 parameters while the card says 792,489. Actual
files are 3,687,316 bytes FP32, 991,390 bytes INT8-all and 1,246,743 bytes INT8-MM.

Use the [official ONNX Runtime 1.32.0 Windows x64 SDK](https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-win-x64-1.32.0.zip).
Tested ZIP SHA256: `aaa1d04fcf86bd31e84b90bc0cbde80e632bd0720dcc5d8ba05c4fe45c09d127`.
Extract under `.cache/onnxruntime-win-x64-1.32.0`; retain its licenses/notices.

## Build

In a **Visual Studio Developer PowerShell**, with compiler/linker/SDK paths
initialized, use a fresh directory or the CMake/generator of an existing build:

```powershell
cmake -S . -B build/chotu-reference -G Ninja `
    -DCMAKE_BUILD_TYPE=Release -DENGINE_ENABLE_CUDA=OFF `
    -DENGINE_ENABLE_VULKAN=OFF -DAUDIOCPP_MODEL_SET=custom `
    -DAUDIOCPP_MODELS=kokoro_tts -DENGINE_BUILD_MODEL_TESTS=ON `
    -DAUDIOCPP_CHOTU_ORT_ROOT="$PWD/.cache/onnxruntime-win-x64-1.32.0"
cmake --build build/chotu-reference --target chotu_ort_probe -j 12
```

The build copies `onnxruntime.dll` beside the executable. Other platforms need
their corresponding SDK/runtime search path; only Windows CPU is validated.
Raw tensor dumps are little-endian. Peak working set is measured on Windows;
unsupported platforms report `null`, not zero usage.

## Controlled comparison

Run processes sequentially to avoid benchmark contention:

```powershell
.venv/Scripts/python.exe tests/chotu_tts/cpp_parity.py export `
    --model-dir models/Chotu-TTS-v0.3 --texts tests/chotu_tts/texts.json `
    --output .cache/chotu-pr/cases.json
$exe = 'build/chotu-reference/bin/chotu_ort_probe.exe'
foreach ($v in @('fp32', 'int8_all', 'int8_mm')) {
    $model = "models/Chotu-TTS-v0.3/chotu_tts_v0_3_$v.onnx"
    $voice = 'models/Chotu-TTS-v0.3/voices/af_heart.bin'
    & $exe --model $model --voice $voice --cases .cache/chotu-pr/cases.json `
        --out-dir ".cache/chotu-pr/$v/cpp" --repeats 5
    if ($LASTEXITCODE -ne 0) { throw 'C++ reference failed' }
    .venv/Scripts/python.exe tests/chotu_tts/cpp_parity.py run --model $model `
        --voice $voice --cases .cache/chotu-pr/cases.json `
        --output ".cache/chotu-pr/$v/python" --repeats 5
    if ($LASTEXITCODE -ne 0) { throw 'Python reference failed' }
    .venv/Scripts/python.exe tests/chotu_tts/cpp_parity.py compare `
        --cpp ".cache/chotu-pr/$v/cpp" --python ".cache/chotu-pr/$v/python" `
        --output ".cache/chotu-pr/$v/comparison.json"
    if ($LASTEXITCODE -ne 0) { throw 'Parity failed' }
}
```

`texts.json` contains synthetic conversational, numeric, name and long-form
inputs. Export adds eight- and nine-ID boundary cases. Manifests record text,
phones, filtered symbols and BOS/EOS-inclusive IDs. `--british` selects British
Misaki for bf_/bm_ voices. The upstream protocol drops out-of-vocabulary symbols;
the exporter records them. In Misaki 0.9.4, `3:30` produces one unknown colon
marker. For this fixture its filtered IDs equal the number-expanded sentence.

Both sessions use CPUExecutionProvider, one intra-op/inter-op thread, full graph
optimization, eight committed phones and eight lookahead phones. `--threads`,
`--chunk-size` and `--lookahead` must match on both runners. A cold request is
recorded separately; subsequent requests reuse the session. Nine states reset
per request and persist between chunks, paired by name and checked by shape/type.
Repeated audio must remain identical after reset.

The comparator requires nonempty audio, every raw F32 sample, chunk accounting,
all nine final state tensors and matching SHA256 hashes of model, voice and IDs.
It rejects incomplete reports, malformed IDs, unsafe names, corrupt dumps and
non-finite data/tolerances. Checks remain active under `python -O`. Default
bounds: `atol=1e-5, rtol=1e-4`; integer states must match exactly. Reports include
exact equality and max/RMS errors. Model files may live at different paths.

For extra boundary checks, create a manifest containing only `boundary_8` and
`boundary_9`. Run both programs with `am_fenrir.bin`, `--repeats 2`, and each
of `(chunk-size, lookahead) = (1,8), (16,8), (8,0)`. Use separate output folders
per combination and the same comparator. These test state/loop boundaries,
not alternative-quality claims.

Synthesis-only Python runs in a fresh process without Misaki/Torch imports.
Request timing includes state initialization, synthesis and output assembly;
it excludes model load, G2P, WAV/dump writes and equality checks. TTFA ends at
the first nonempty PCM block, not the first audible sound. Text is already
available: this is not an LLM duplex/playback benchmark. RSS includes process
and retained outputs. Differences of a few percent are not a speedup claim.

## Comparator failure checks

Validate the comparator itself by corrupting copies of real reference outputs:

```powershell
.venv/Scripts/python.exe tests/chotu_tts/check_report_validation.py `
    --cpp .cache/chotu-pr/fp32/cpp --python .cache/chotu-pr/fp32/python `
    --output .cache/chotu-pr/report-validation
```

Choose a fresh output directory. This checks a positive control plus nine
failure scenarios under `python -O`, without altering the source artifacts.

## Native text smoke path

```powershell
$env:AUDIOCPP_ESPEAK_LIBRARY = (Resolve-Path .venv/Lib/site-packages/espeakng_loader/espeak-ng.dll).Path
$env:AUDIOCPP_ESPEAK_DATA = (Resolve-Path .venv/Lib/site-packages/espeakng_loader/espeak-ng-data).Path
& $exe --model models/Chotu-TTS-v0.3/chotu_tts_v0_3_int8_all.onnx `
    --voice models/Chotu-TTS-v0.3/voices/af_heart.bin `
    --vocab models/Chotu-TTS-v0.3/vocab.json `
    --text 'Hello! This voice is generated in C plus plus.' `
    --out-dir .cache/chotu-pr/native-text --repeats 2
```

Only native DLL/data files are used; Python is not launched. Independent paths
also work. eSpeak carries its own GPL license. Use `--british 1` for bf_/bm_
voices. The frontend is English only and rejects unknown phones. It reuses
Kokoro's eSpeak-to-Misaki mapping, which differs from Misaki's Python dictionary/
spaCy path: pronunciation/timing may change. `native_cases.json` records those
IDs for inspection or Python replay. G2P time is reported separately.

## Scope of the draft contribution

No public model package, spec or loader is added. Chotu is not advertised in
the supported model table. The eventual community model needs GGUF conversion,
native graphs/DSP, spec v1, loader/session registration, package/license docs
and framework long-form/session-reuse tests. The 1,367-node ONNX graph cannot
be loaded directly by GGML. Encoder/decoder loops, FiLM conditioning, duration
expansion and phase/overlap-add state need independent validation during that port.
