# MT-Sidon

The experimental `mt_sidon` community model separates overlapping speech
into synchronized 24 kHz mono WAV tracks. It uses Nemotron 3 Diarization
to estimate speaker activity, then restores one voice at a time with the
same Wav2Vec2-BERT encoder and DAC decoder weights. For transcription, send
the resulting tracks to an ASR session.

## Prepare the models

The [MT-Sidon weights](https://huggingface.co/sarulab-speech/MT-Sidon)
use CC BY-NC 4.0. The separate [Nemotron 3 Diarization checkpoint](https://huggingface.co/nvidia/Nemotron-3-Diarization)
uses OpenMDW-1.1.

Download these files into `build-mt/weights` from the repository root.

- [CSTR MT-Sidon Q8_0](https://huggingface.co/cstr/MT-Sidon-GGUF/resolve/1d4b0199b739201231ce5c099061bba22e3b2c37/mt-sidon-q8_0.gguf)
- [Nemotron 3 Diarization BF16](https://huggingface.co/audio-cpp/Nemotron-3-Diarization-GGUF/resolve/main/nemotron-3-diarization-bf16.gguf)
  (tested SHA-256 `84f6f0f12b9ecf2615548427e884534a72fedbca32d00872d95c0f72a078c953`)

Repack the pinned CSTR file once. The converter maps long names to short
GGUF identifiers, embeds the audio.cpp model spec, restores singleton
dimensions and adds the decoder's reciprocal Snake parameters. It verifies
all 880 source tensors byte for byte. The original CSTR file cannot be
loaded directly. No Python dependencies are required for inference.

```sh
uv run tools/gguf/mt_sidon_convert.py \
  --source build-mt/weights/mt-sidon-q8_0.gguf \
  --output build-mt/weights/mt-sidon.gguf
```

## Build and run

```sh
cmake -S . -B build-mt -DCMAKE_BUILD_TYPE=Release \
  -DAUDIOCPP_MODEL_SET=custom -DAUDIOCPP_MODELS=mt_sidon \
  -DENGINE_ENABLE_CUDA=ON -DENGINE_ENABLE_CUDA_GRAPHS=OFF \
  -DENGINE_ENABLE_OPENMP=OFF -DENGINE_BUILD_TESTS=ON -DENGINE_BUILD_MODEL_TESTS=ON
cmake --build build-mt --target audiocpp_cli -j4

build-mt/bin/audiocpp_cli --family mt_sidon --task sep --backend cuda \
  --model build-mt/weights/mt-sidon.gguf \
  --session-option mt_sidon.diarizer=build-mt/weights/nemotron-3-diarization-bf16.gguf \
  --audio conversation.wav --out-dir build-mt/separated --log
```

For CPU inference, turn off `ENGINE_ENABLE_CUDA` and use `--backend cpu`.
See [validation](../../tests/mt_sidon/README.md) for PyTorch parity checks,
attention tests and resident memory measurements.

## Options and limits

- `--request-option speakers=0` detects up to four voices with more than
  one second above 0.5 activity. If none qualify, it keeps the strongest one.
  Values 1–8 force the most active channels. Outputs are named
  `speaker_1.wav`, `speaker_2.wav`, etc. in order of first activity.
- `--request-option audio_chunk_duration_sec=30` bounds the encoder window.
  The range is 1–120 s. For a full two-minute context set the option to
  `120`. CUDA processes at most 768 queries at once, each attending to all
  keys in the window. CPU memory usage can grow quadratically with window
  duration. The decoder processes blocks with real context on both sides.
- The diarizer processes up to 120 s in full context. Longer audio uses its
  streaming speaker cache. Separation windows share the same speaker timeline
  and crossfade with up to 1 s of overlap. Speaker identity can drift on long
  recordings. Enrollment and reference-speaker extraction are not implemented.
