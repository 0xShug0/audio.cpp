# MT-Sidon validation

Run from the audio.cpp root after [preparing the GGUFs and building the CLI](../../docs/models/mt_sidon.md).
Use a fresh output directory for each run. Keep checkpoints and generated audio
outside the source tree or under the ignored build directory.
For the Tesla V100 run, add `-G Ninja -DCMAKE_CUDA_ARCHITECTURES=70-real` to
the CMake configure command. Use CUDA 12.8 and these settings for all probes.

## Activity masks and attention

```sh
cmake --build build-mt --target mt_sidon_activity_test mt_sidon_attention mt_sidon_resident -j4
ctest --test-dir build-mt -R mt_sidon_activity_test --output-on-failure
export CUDA_LAUNCH_BLOCKING=1 CUDA_DEVICE_MAX_CONNECTIONS=1
build-mt/bin/mt_sidon_attention build-mt/weights/mt-sidon.gguf
```

The activity test uses no weights. The CUDA probe loads two encoder layers
and both conditioning kernels. It compares all output elements from the
original and blocked attention graphs at 65, 769, 1499, 1500, 1536 and
1537 frames, including a one-query tail before balancing.

## Independent reference

The reference calls `sidon.mtsidon.infer.separate` on the original release.
Use Python 3.12 with **PyTorch 2.8.0+cu126** and **torchaudio 2.8.0+cu126**.
The tested environment also used Transformers 4.57.6, Lightning 2.6.5,
descript-audio-codec 1.0.0 (decoder and layers), safetensors 0.8.0,
NumPy 2.5.2 and SciPy 1.18.1. Use the upstream inference dependencies.
The reference sets three CPU threads and uses math SDPA on CUDA.

Under `build-mt/reference`, place the following inputs.

- [Sidon source at 94770548](https://github.com/sarulab-speech/Sidon/tree/947705486d6a9955398ea2f573109160f4bee992)
  in `Sidon/` with its `src/` directory.
- [MT-Sidon release](https://huggingface.co/sarulab-speech/MT-Sidon/tree/ef5b08a3e1847e0fe448c3ea4ded6627c6c959b8)
  files `config.json` and `model.safetensors` in `mt/`. Include
  [Nemotron-3-Diarization.nemo](https://huggingface.co/nvidia/Nemotron-3-Diarization/tree/52a432672732425e4c19765b9fec9b5810e6f4ba)
  in that same directory.
- [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/)
  recording `ES2004a.Mix-Headset.wav` in its original mono 16 kHz PCM format.

Extract two non-overlapping 24 s inputs starting at 780 s and 810 s.

```sh
python3 - <<'PY'
from pathlib import Path
import wave

base = Path("build-mt/reference")
with wave.open(str(base / "ES2004a.Mix-Headset.wav")) as audio:
    assert (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) == (16000, 1, 2)
    for offset in (0, 30):
        audio.setpos((780 + offset) * 16000)
        with wave.open(str(base / f"ami-{offset}.wav"), "wb") as clip:
            clip.setparams(audio.getparams())
            clip.writeframes(audio.readframes(24 * 16000))
PY

ref=build-mt/reference
python3 tests/mt_sidon/parity.py reference --upstream "$ref/Sidon" \
  --model "$ref/mt" --audio "$ref/ami-0.wav" "$ref/ami-30.wav" \
  --output "$ref/pytorch" --device cuda

for clip in ami-0 ami-30; do
  build-mt/bin/audiocpp_cli --family mt_sidon --task sep --backend cuda --threads 4 \
    --model build-mt/weights/mt-sidon.gguf \
    --session-option mt_sidon.diarizer=build-mt/weights/nemotron-3-diarization-bf16.gguf \
    --audio "$ref/$clip.wav" --out-dir "$ref/$clip" --out-format float32 --log
  python3 tests/mt_sidon/parity.py check --audio "$ref/$clip.wav" \
    --reference "$ref/pytorch/$clip.npz" --native "$ref/$clip" \
    --min-waveform 0.99 --min-envelope 0.999
done
```

The check requires matching input hashes, speaker counts, track lengths and sample
rates. It compares output tracks in arrival order with no permutation, gain fit
or time alignment. The thresholds apply to these clips. The envelope is the
per-track RMS over non-overlapping 20 ms frames. This measures agreement with
the original model. It does not measure ground-truth separation quality.

## Resident CUDA memory

```sh
for clip in ami-0 ami-30; do
  python3 tests/mt_sidon/residency.py --runner build-mt/bin/mt_sidon_resident \
    --model build-mt/weights/mt-sidon.gguf \
    --diarizer build-mt/weights/nemotron-3-diarization-bf16.gguf \
    --audio "build-mt/reference/$clip.wav" --output build-mt/reference \
    --window 30 --repeats 5
done
```

One process loads the separator and diarizer once, warms up once, then repeats
the same input five times. The probe checks PCM equality and retained VRAM
after each request. It samples process memory every 100 ms using `nvidia-smi`
on a single GPU. The reported median excludes model loading and WAV writing.
Short allocations can fall between samples.
