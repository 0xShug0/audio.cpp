# Beat This!

[Beat This!](https://github.com/CPJKU/beat_this)
tracks beats and downbeats in music recordings. The `beat_this`
community model uses the offline `midi` task and writes JSON timestamps in seconds.

## Build and install

From the repository root:

```bash
cmake -S . -B build/beat_this -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DAUDIOCPP_MODEL_SET=custom -DAUDIOCPP_MODELS=beat_this \
  -DENGINE_BUILD_TESTS=ON -DENGINE_BUILD_MODEL_TESTS=ON
cmake --build build/beat_this --target audiocpp_cli audiocpp_gguf beat_this_processing_test beat_this_probe

variant=final0
python tools/model_manager_v2.py install "beat_this_$variant" --models-root models
```

The [GGUF packages](https://huggingface.co/shiwano/beat-this-gguf) are self-contained
F32 models. Set `variant=small0` for the smaller model.

### Optional local conversion

With PyTorch and safetensors installed, you can also convert the official
checkpoint. The converter verifies its SHA-256 before loading it.

```bash
variant=final0
mkdir -p models/Beat-This-GGUF
curl -fL "https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/$variant.ckpt" -o "$variant.ckpt"
python tools/gguf/beat_this_convert.py --checkpoint "$variant.ckpt" \
  --converter build/beat_this/bin/audiocpp_gguf --output "models/Beat-This-GGUF/beat_this-$variant.gguf"
```

The [upstream MIT license](https://github.com/CPJKU/beat_this/blob/b95c8ab0c58c2d9fcfd40508ae8dffbc05ac4f5c/LICENSE)
covers the code and published weights.

## Run

```bash
build/beat_this/bin/audiocpp_cli --task midi --family beat_this \
  --model "models/Beat-This-GGUF/beat_this-$variant.gguf" --backend cpu --threads 8 \
  --audio song.wav --request-option output_format=json --out beats.json
```

The JSON artifact and `beat_this.beats.v1` custom output contain the same data.

```json
{"beats":[0.48,0.98,1.48,1.98,2.46],"downbeats":[0.48,2.46]}
```

Audio is mixed to mono at 22,050 Hz and must contain at least 513 samples
after resampling. For other sample rates, make libsoxr
available to the runtime. Its linear fallback can change detections.
The model processes 50 log-mel frames per second in chunks of up to 1,500
frames, discards six frames at each edge and keeps the first prediction in
overlaps. Only upstream's `minimal` postprocessor is supported. Streaming,
DBN and quantized packages are unavailable.

## Validation

For each reference build, add one set of flags to the CMake command above
and use a fresh build directory.

- CPU (AVX2): `-DENGINE_ENABLE_CUDA=OFF -DENGINE_ENABLE_NATIVE_CPU=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON`
- CUDA (RTX 5090): `-DENGINE_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120`

### Reference parity

Use FFmpeg, soundfile, the upstream inference dependencies and the matching
`.ckpt` from the conversion step. The first 34 seconds cover two overlapping chunks.

```bash
git clone https://github.com/CPJKU/beat_this.git build/beat_this_ref
git -C build/beat_this_ref checkout b95c8ab0c58c2d9fcfd40508ae8dffbc05ac4f5c
export PYTHONPATH="$PWD/build/beat_this_ref"
song="$PYTHONPATH/tests/It Don't Mean A Thing - Kings of Swing.mp3"
ffmpeg -i "$song" -ar 22050 -ac 1 -t 34 build/beat_this/bt34.wav

backend=cpu
variant=final0
ctest --test-dir build/beat_this -R beat_this --output-on-failure
python tests/beat_this/parity.py --bin build/beat_this/bin --checkpoint "$variant.ckpt" \
  --model "models/Beat-This-GGUF/beat_this-$variant.gguf" \
  --audio build/beat_this/bt34.wav --backend "$backend"
```

The script compares logits and exact event times with `File2Beats(dbn=False)`.
Use `variant=small0` for the smaller checkpoint. For the full recording, omit
`-t 34` and use `btfull.wav` in both commands.

For CUDA, set `backend=cuda`. The parity script defaults to `NVIDIA_TF32_OVERRIDE=0`.
With TF32 enabled, a detected peak can shift by one frame (20 ms).

For Vulkan, configure with `-DENGINE_ENABLE_VULKAN=ON` and set `backend=vulkan`.
To test query tiling under a 128 MiB buffer limit, use at least 30 seconds of audio and set
`GGML_VK_FORCE_MAX_BUFFER_SIZE=134217728` and `GGML_VK_SUBALLOCATION_BLOCK_SIZE=134217728`.
On Mesa Lavapipe 26.1.5, set `GGML_VK_DISABLE_COOPMAT=1` and `GGML_VK_DISABLE_F16=1`
for parity checks. Default settings produced incorrect detections even on short inputs.

### Session reuse

Use the 34-second WAV and `backend` from the parity check. GNU time reports
peak RSS. For warm RTF, divide the mean `session.wall_ms` of requests 2 and 3
by 34,000.

```bash
echo '[{"audio":"bt34.wav"},{"audio":"bt34.wav"},{"audio":"bt34.wav"}]' > build/beat_this/requests.json
NVIDIA_TF32_OVERRIDE=0 /usr/bin/time -v build/beat_this/bin/audiocpp_cli \
  --task midi --family beat_this --model models/Beat-This-GGUF/beat_this-final0.gguf \
  --backend "$backend" --threads 8 --request-sequence build/beat_this/requests.json --log
```
