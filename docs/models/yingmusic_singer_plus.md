# YingMusic-Singer-Plus

YingMusic-Singer-Plus generates singing with new lyrics from a melody recording and a separate reference voice recording. The model uses a SOME melody encoder, a non-autoregressive DiT flow model and an Oobleck audio VAE. It produces stereo audio at 44.1 kHz.

Native lyric processing supports English, Mandarin and mixed English/Mandarin text.

English text in either the reference transcript or target lyrics requires the shared eSpeak-ng phonemizer; Chinese-only requests do not initialize it. Use an installed eSpeak-ng library and matching data, or a build with `AUDIOCPP_STATIC_ESPEAK=ON`. Nonstandard installations can use session options `yingmusic_singer_plus.espeak_library_path` and `yingmusic_singer_plus.espeak_data_path`. Missing or invalid English phonemizer resources fail explicitly; no substitute phonemizer is used. See [eSpeak setup](../espeak_phonemizer.md).

Provide isolated vocals as melody input, target lyrics as text, and reference audio with its matching transcript. This model does not separate vocals or mix a backing track. Ordinary requests without timed lyrics require the reference and target together to fit the upstream 4096-latent-frame context, approximately 190 seconds.

```bash
build/debug/bin/audiocpp_cli --family yingmusic_singer_plus --task gen \
  --model /path/to/yingmusic-singer-plus-f16.gguf --backend cuda --threads 8 \
  --audio melody.wav --voice-ref reference.wav --text "New lyrics" \
  --reference-text "Lyrics in the reference recording" --out singing.wav --log
```

Use `num_inference_steps` for Euler steps (default 32), `guidance_scale` for guidance strength (default 3), and `seed` for the generation seed (default 666). `lyric_alignment=sentence_level` places lyrics relative to the two recordings; `put_to_front` concatenates lines separated by `|`.

Upstream: [code](https://github.com/ASLP-lab/YingMusic-Singer-Plus), [checkpoint](https://huggingface.co/ASLP-lab/YingMusic-Singer-Plus). Preserve the upstream attribution and Stability AI codec license notices when distributing converted packages.

GGUF packages: [audio-cpp/audio.cpp-gguf](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/main/YingMusic-Singer-Plus-GGUF).
F16 is the default package; Q8_0 is also available. Each GGUF embeds its frontend resources.

## Timed long-form lyrics

Callers can supply a `transcript_alignment` input artifact with
ID `lyrics`. Its JSON payload contains `sample_rate` matching the melody input
and ordered `segments`, each with `start_sample`, `end_sample`, `text` and `line`.
Segments from the same lyric line share its zero-based `line` index. Their joined
text must match the requested lyrics. If `line` is omitted, each segment is a
separate line. Timed lyrics require `lyric_alignment=sentence_level` (the default);
`put_to_front` is for requests without the lyric alignment artifact.

This path retains one reference and song-noise timeline, samples bounded windows,
places each lyric line at its supplied start, blends overlapping latent frames
and decodes the assembled vocals once. `audio_chunk_duration_sec` controls the
generation window (default 15 seconds); it requires the lyric artifact. A single
segment must fit within that window. Ordinary requests without the artifact keep
the upstream whole-recording behavior and its context limit. The codec already
uses bounded internal windows for encoding and decoding. The melody encoder
still processes the full recording, so its resource use grows with song length.

## Conversion

Download the official checkpoint and a matching upstream source checkout, including its lyric-frontend resources. Run the converter in an environment containing the upstream frontend dependencies, PyTorch, ONNX and safetensors:

```bash
python tools/gguf/yingmusic_singer_plus_convert.py \
  --source /path/to/official-checkpoint --upstream /path/to/YingMusic-Singer-Plus \
  --staging /path/to/prepared-model --output /path/to/yingmusic-singer-plus-f16.gguf \
  --type f16
```

The converter folds weight normalization, removes unused student weights and packages the English/Mandarin frontend resources. `--type f32`, `f16` and `q8_0` are supported. F16/Q8 packages use mixed precision: the melody teacher, codec, polyphone classifier and sensitive conditioning tables retain F32; the main DiT matrices use the selected type. No Python or ONNX runtime is needed for C++ inference. English phonemization uses the framework's eSpeak frontend.

## Validation

CUDA controlled checks use identical upstream inputs for lyric tokens, melody features, conditioning, a denoising step, codec encoding and codec decoding. Ordinary generation is not expected to be waveform-identical across implementations. Singing transcription also makes errors in the official Python output.

On an RTX 5090, with 8 threads, F32 weights, 32 steps and guidance 3, a matched 72.54-second output took 2.310 seconds warm in audio.cpp (RTF 0.03185), versus 2.934 seconds in official Python (RTF 0.04045). Peak process VRAM was 4,712 versus 13,034 MiB. Measurements were serial and include the complete inference pipeline. TTFA does not apply: this port provides offline output.

F16 generation has also completed on CPU and Vulkan. CUDA shape-changing request reuse and unloading/reloading preserve the repeated request's output exactly. See [model checks](../../tests/yingmusic_singer_plus/README.md) for reproducing component comparisons.
