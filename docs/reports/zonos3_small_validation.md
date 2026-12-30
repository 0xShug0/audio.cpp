# ZONOS3-Small validation

See the [model guide](../models/zonos3_small.md) for setup, package selection and usage. These results describe the checkpoints and hardware used during the original port.

## Performance

Q8_0 package unless noted. CPU: a 224-core x86 host with AMX, 64 threads, other jobs running. CUDA: one H100 80 GB
(CUDA 12.2), with the wave encoder and reference compressor on the CPU (the default `exec_plan`) unless noted. Rows
marked (280500) were measured with the step-280500 GGUFs, whose tensors have the same shapes; the others with step
307900.

| Measure | CPU | CUDA |
|---|---|---|
| Load (65 GB from network storage) (280500) | 2.5-3.5 min (with AMX repack) | 33-35 s |
| Memory, one session | 66-69 GiB resident | 61-64 GiB VRAM, 1.3-1.8 GiB resident |
| Decode step (one audio or text row) (280500) | 73-102 ms | 11-13 ms |
| Prefill (280500) | 85-130 rows/s | 720-820 rows/s |
| TTS real-time factor, long-lived server, 7 sentences after the first | 1.06-1.35 | 0.20-0.23 |
| Shared long-form case (783 characters in 3 chunks): real-time factor, peak resident set | 1.08-1.19 (cloning), 67.3 GiB | 0.23-0.30, 1.8 GiB |
| Streaming TTS, time to first audio | 1.07-1.16 s | 0.17 s |
| Wave encoder, 14 s clip / 300 s of audio | 0.7-0.9 s / 13-15 s (peak resident 3.7 GiB) | 0.03 s / 0.5 s placed on CUDA |
| Reference compressor, 4500 frames (300 s) | 1.8 s | 0.05 s |
| Transcription of a 14 s LibriSpeech clip, long-lived server | 3.6 s | 1.7 s |
| First clone request with a new 14 s clip (encoding included), long-lived server | 9.4 s | 2.8 s |
| Q4_0 package: load, memory, decode step (280500) | 1.5 min, 38 GiB resident, 52 ms | 16 s, 36 GiB VRAM, 10-13 ms |
| Staged experts (`moe_disk_experts=true`, 16 slots): expert cache or VRAM, decode step | 3.7 GB cache, about 400 ms (280500) | 8.9 GiB VRAM, 190-290 ms |

Cloning and transcription no longer wait for an encoder: the wave encoder reads a 14 s clip in under a second on the
CPU, so leaving it there costs a GPU session little. A server with all three CPU sessions loaded (offline TTS,
streaming TTS, transcription) peaked at 195 GiB resident; the CUDA server held 61-64 GiB on each of its three GPUs and
4.1 GiB of host memory.

## Validation

### Parity

`tests/zonos3_small/make_goldens.py` runs the runtime's stateless torch reference (`zonos3.wave_encoder`,
`zonos3.refcomp.refcomp_rows` and `zonos3.reference.forward`, a transcription of the training forward) in float32 on
the CPU over the step-307900 artifact (BF16 experts): the wave encoder on the 14 s `assets/resources/sample.wav` and a
14 s LibriSpeech clip, the reference compressor on the first clip's latents, a cloning prompt with those latents plus
48 teacher-forced audio rows, and a transcription prompt of the second clip plus its 12 teacher-forced transcript ids.
`zonos3_small_parity` compares audio.cpp against it (configure with
`-DAUDIOCPP_ZONOS3_SMALL_MODEL_DIR=<gguf dir> -DAUDIOCPP_ZONOS3_SMALL_GOLDENS=<goldens>`):

| Check | Min cosine | Mean cosine | Argmax (reference top-1 ahead by >= 1 logit) |
|---|---:|---:|---:|
| `wave`, TTS / ASR clip (212 / 214 frames; relative L2 1.1e-6) | 1.00000000 / 1.00000000 | 1.00000000 / 1.00000000 | - |
| `refcomp`, latents, x2 / x4 | 0.99999999 / 0.99999999 | 0.99999999 / 0.99999999 | - |
| `backbone`, Q8_0, TTS (49 steps x 10 codebooks) | 0.97964 | 0.99920 | 100% (198/198) |
| `backbone`, Q8_0, ASR (13 steps) | 0.99990 | 0.99997 | 100% (11/11) |
| `backbone`, Q4_0, TTS / ASR | 0.96043 / 0.99812 | 0.99879 / 0.99978 | 100% / 100% |
| `backbone`, F16 (48 layers), TTS / ASR | 0.99976 / 1.00000 | 0.999997 / 1.000000 | 100% / 100% |
| CUDA: `wave`, TTS / ASR clip (relative L2 2.5e-3 / 1.4e-3) | 0.99996 / 0.999996 | 0.999997 / 0.999999 | - |
| CUDA: `refcomp`, latents x2 / x4 | 0.99999998 / 0.99999999 | 0.99999999 / 0.99999999 | - |
| CUDA: `backbone`, Q8_0, TTS / ASR | 0.95978 / 0.99961 | 0.99924 / 0.99995 | 100% / 100% |
| CUDA: `backbone`, Q4_0, TTS / ASR | 0.97649 / 0.99705 | 0.99889 / 0.99969 | 100% / 100% |
| CUDA: `backbone`, Q8_0 staged experts, TTS / ASR | 0.96091 / 0.99965 | 0.99936 / 0.99994 | 100% / 100% |

`zonos3_small_parity ... --device CUDA0` runs the CUDA rows. The wave encoder keeps F32 weights: on the CPU it
matches the reference to rounding, a bound that already fails when every attention window loses its oldest key; on
CUDA it reads F16 attention keys and values and multiplies in TF32, still closer to the reference than the
runtime's own BF16 GPU path (relative L2 2.4e-2). The backbone with F16 weights matches the reference to 0.99976 on
its most sensitive vector, so the Q8_0 rows measure quantization (ggml also quantizes activations); the test bounds
are sized for them. On the CPU, staged experts (`--disk-experts`) and CPU expert layers reproduce the resident
logits exactly; on CUDA, staged experts run other expert kernels than resident ones (cosine 0.989 / 0.9999 to the
resident logits). The parity thresholds fail on a NEOX RoPE, a flipped router bias, tiled GDN value heads or an
AttnRes query off by one; the wave encoder's on no lookahead or NEOX rotary pairs.

`zonos3_small_prompt_test` (no checkpoint) checks prompt rows, programs, text masks, tag respelling, pause and quote
handling and the sampler against cases written by `tests/zonos3_small/make_prompt_cases.py` from the runtime's
Python; `zonos3_small_chat_test` repeats the tokenizer-dependent cases with the GGUF's tokenizer.

### CPU prefill reuse

The following smoke test uses the step-307900 GGUFs above, Python 3.9+ (standard library), a 1–20 s PCM
speech WAV and an empty output directory. It compares two sessions, one with the defaults and one with
reuse enabled. It checks for one hit when only the seed changes, misses for changes to the text, instruction
and reference audio, and byte-identical WAV files across the two runs. Each output is limited to 12 frames.
Experts are staged by default. Add `--resident` to check resident weights. You may pass
`--session-option` repeatedly to apply the same additional settings to both runs.

```bash
M=models/ZONOS3-Small-GGUF/backbone-q8_0.gguf
python3 tests/zonos3_small/reuse_prefill.py --cli build/zonos3/bin/audiocpp_cli \
  --model "$M" --voice voice.wav --out-dir build/zonos3/reuse-prefill
```

### Output quality

Speech transcribed with Whisper large-v3 (`faster-whisper`, Whisper English normalizer), Q8_0, step 307900, one
`audiocpp_server` process with three model entries (offline TTS with 20 requests, streaming TTS with 3,
transcription with 9), on the CPU and on CUDA (one H100 per model entry):

| Case | Files | CPU | CUDA |
|---|---:|---|---|
| TTS, 8 English sentences | 8 | one word changed in one file ("The quick" heard as "A quick") | 0% WER |
| Cloning from a 14 s reference, 4 sentences | 4 | 0% WER | 0% WER |
| Streaming TTS, 3 sentences | 3 | one word dropped ("quick") | one word changed ("dog" heard as "doll") |
| 886-character paragraph (47-65 s): one chunk / three chunks (`text_chunk_size=400`) | 2 | 0% / 0% WER | 0.6% / 0.6% WER |

On the CPU, Whisper also wrote "sea-shells" with hyphens in one sentence, which the normalizer counts as six errors.
Cloned speech scored a speaker cosine of 0.70-0.80 (CPU) and 0.74-0.77 (CUDA) to the reference (ZONOS3-Mini's
MECT-B2 encoder), against 0.02-0.20 for speech without a voice. Spanish and Japanese sentences came back exactly,
apart from Whisper writing the numbers as digits, and so did the sentence with `[laughs]`. `[pause:2]` produced a
2.4 s (CPU) and 2.7 s (CUDA) pause, against 0.35 s without the tag.

On the shared long-form case (`tools/audiocpp_cli/audiocpp_cli_longform_tts_clone_cases.json`, one paragraph three
times, 783 characters in 3 chunks with `text_chunk_size=400`), the clones scored 10-12.5% WER on both backends and
the voiceless takes 6.7% on CUDA. Most errors are the repeated text continuing (part of the paragraph again after the
last chunk) and Whisper writing "station master" as one word. On the CPU, both voiceless takes (seed 1234) came out
silent: the first chunk never started speaking and ran to its frame budget, and so did the two later ones. Six other
seeds on that first chunk spoke it.

Transcription:

| Case | Result |
|---|---|
| LibriSpeech test-clean (2) and test-other (2) clips in `assets/asr_validation` | 0% WER |
| Common Voice Japanese clip | exact |
| `four_speaker_short.wav` (28 s, four speakers) | 0% WER; with `speaker_labels` four labels at the four turns; with `pauses` gaps marked |
| LibriSpeech clip, `target_language=French` | fluent French translation |

ZONOS3-Mini's same-seed CPU output was bit-identical before and after this change.
