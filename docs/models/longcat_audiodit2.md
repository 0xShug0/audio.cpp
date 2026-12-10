# LongCat-AudioDiT2 NAR 3.5B DMDR

LongCat-AudioDiT2 is a Chinese and English diffusion speech model from Meituan LongCat. This integration targets the merged NAR 3.5B DMDR checkpoint and its trained two-pass schedule. It combines a UMT5 text encoder, a diffusion transformer and a mono 24 kHz waveform VAE. The AR and NFT checkpoints are not supported by this family yet.

## Usage

```bash
build/debug/bin/audiocpp_cli --family longcat_audiodit2 --task tts \
  --model longcat-audiodit2-nar-3.5b-dmdr-f16.gguf --backend cuda --threads 8 \
  --text "The station is just across the bridge." --seed 1024 --out speech.wav --log
```

Voice cloning additionally takes `--voice-ref reference.wav` and `--reference-text "Transcript of the reference recording"`. The model estimates duration from the text and reference; `duration_sec` can explicitly select each chunk's generated duration. Inference is offline. Checkpoint context, including the reference, is at most 60 seconds.

Long text is split with the framework word-budget chunker and the generated audio is concatenated automatically. `text_chunk_size` defaults to 200 Unicode code points and is reduced when the reference leaves less context. `text_chunk_mode` selects the framework splitting policy. The reference is encoded once per request and reused across chunks.

## Conversion

```bash
python tools/gguf/longcat_audiodit2_convert.py \
  --source /path/to/LongCat-AudioDiT2-NAR-3.5B-source/dmdr \
  --staging /path/to/LongCat-AudioDiT2-NAR-3.5B-native \
  --type f16 --output longcat-audiodit2-nar-3.5b-dmdr-f16.gguf
```

The converter folds waveform-VAE weight normalization offline and packages the configuration, tokenizer and weights into one GGUF. No Python or ONNX runtime is used by C++ inference.

## License

The model and code are MIT licensed. The bundled Google UMT5 components and tokenizer use Apache-2.0. Keep both license files and the upstream third-party notices with redistributed packages.

[Upstream code](https://github.com/meituan-longcat/LongCat-AudioDiT2) · [Checkpoint](https://huggingface.co/meituan-longcat/LongCat-AudioDiT2-NAR-3.5B/tree/main/dmdr)
