# Chotu C++ reference validation — 2026-12-16

Scope: optional ONNX Runtime reference probe; no GGML implementation or public
model family. Reproduction commands and measurement boundaries: [README.md](README.md).

Host: AMD Ryzen 9 3900XT, Windows x64, MSVC 19.43 Release, one inference thread.
Upstream base: `76364fe9`. ONNX Runtime 1.32.0 in both languages. Model revision:
`1af3810a58e16ab40b0585a3601f8b1fe97d27fd`.

## Numerical checks

- All 27 comparisons passed with **exact float32 audio equality**, identical
  chunk sample counts and zero error in all nine final state tensors.
- 21 main cases: seven inputs × FP32, INT8-all and INT8-MatMul; voice af_heart.
- Six additional cases: eight-/nine-token boundaries × chunk/lookahead 1/8,
  16/8 and 8/0; INT8-all, voice am_fenrir.
- Five warmed repeats per main case remain identical after state reset within
  one loaded session. Extra boundary cases use two repeats.
- Long input: 673 phoneme tokens, about 39 seconds of generated audio.
- Native text smoke paths pass for af_heart and bf_emma (English US/UK), with
  two repeats, without launching Python. This uses eSpeak, not Python Misaki.

## Timing and memory

Conversation input, median of five warmed runs. State initialization, synthesis
and output assembly are included; G2P, model loading, dump/WAV writing and
playback are excluded. Peak working set covers the complete seven-case process.

| Variant | Audio | Python | C++ | Python peak | C++ peak |
|---|---:|---:|---:|---:|---:|
| fp32 | 6.1375 s | 84.58 ms | 84.08 ms | 103.1 MB | 61.0 MB |
| int8_all | 6.1000 s | 77.08 ms | 81.39 ms | 100.9 MB | 59.8 MB |
| int8_mm | 6.1500 s | 76.90 ms | 79.62 ms | 101.2 MB | 58.5 MB |

No synthesis speed gain is established: both APIs execute the same ONNX graph.
The C++ process uses less memory. This comparison excludes Misaki/Torch imports
from Python. Full text frontends differ and are not a controlled quality or
end-to-end performance comparison. No statistical claim is made for small
timing differences. No CPU affinity was enforced.

## Build and rejection checks

- Windows Release C++ build and all runtime sequences above passed.
- Model-test gate OFF: probe absent even with an invalid SDK path.
- Model-test gate ON, empty SDK: probe absent. Both enabled: probe present.
- Loader/catalog synchronization and its self-tests passed.
- Comparator validation: positive control plus nine corrupted-report cases
  passed under Python -O (empty report, missing state, voice/ID mismatch,
  non-finite audio/state, malformed dump, wrong chunk counts, infinite tolerance).
- C++ rejects out-of-vocabulary IDs and malformed integer arguments.

## Checkpoint identities

| Variant | SHA256 |
|---|---|
| fp32 | `6b58e02fed437fca06aa0d98881608af10d6367e9b412aac77c6e65ff6009f4f` |
| int8_all | `6683ac199bbf523ef74e01fb4ec79880e7cb7ec1f8dadcd0650b940988db8ac4` |
| int8_mm | `77ce2894585d9bf7b53cf64314e48957fcd03536ef4614fd1fe9fb14c3f58874` |

The SDK DLL and Python wheel have different binary hashes despite the same ORT
version. Actual numerical comparison, not version equality alone, establishes
parity for these cases. No Linux, macOS, GPU or browser runtime is claimed.

## Artifacts and commands

All outputs are reproducible, local and uncommitted under `.cache/chotu-pr/`:
`cases.json`; `{fp32,int8_all,int8_mm}/{cpp,python}/` (WAV/F32/state/timing files);
each variant's `comparison.json`; `boundary-*/`; `native-us/`; `native-uk/`;
`report-validation/results.json`; build/gate logs. No checkpoint or generated
audio/tensor file is included in this PR.

The README build uses a fresh `build/chotu-reference/` directory. This machine
reused `build/windows-cpu-release/` with the same model-test/SDK flags and the
repository build helper:

```powershell
scripts/build_windows.ps1 -Preset windows-cpu-release -ModelSet custom `
    -Models 'tiny_voca,kokoro_tts' -Target chotu_ort_probe -Jobs 12 `
    -VsInstall 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools'
```

Run commands are exactly the README comparison sequence, with `$exe` pointing
to `build/windows-cpu-release/bin/chotu_ort_probe.exe`. Adjust the Visual Studio
installation location on another host.

## Integration limitations

This is a draft reference contribution. The neural engine is ONNX Runtime;
it is not independent GGML parity. There is no model spec, managed package,
CLI/server registration or framework text-chunker integration. Those belong
to the subsequent native community model port and must be validated separately.
Live LLM duplex streaming, perceptual quality, WER, GPU/VRAM, and browser behavior
were not measured.
