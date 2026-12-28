# ZONOS3-Small

`zonos3_small` is a community port of Zyphra's ZONOS3-Small, a 61B-parameter speech and text model, from the
[ZONOS3-Small runtime](https://github.com/Zyphra/ZONOS3-Small) (PyTorch + CuTe DSL). It covers text-to-speech,
cloning from reference audio, transcription (optionally with speaker labels or pause marks) and speech translation.

ZONOS3-Small shares its codec decoder and SuperBPE tokenizer with [ZONOS3-Mini](zonos3.md), so this family lives in
the same `zonos3` build target and reuses those components unchanged. Its code is in
`src/community_models/zonos3_small/`; the components it shares with ZONOS3-Mini are in
`src/community_models/zonos3/shared/`. Its own parts are:

- **Backbone.** 48 layers at width 2560. Every fourth layer (3, 7, ..., 47) is global grouped-query attention
  (32 query heads, 4 KV heads, qk-norm with a learned temperature, a sigmoid gate per head); the others are Gated
  DeltaNet (12 key heads, 24 value heads). Layers are joined by Block AttnRes: four layers form a block, and every
  attention or FFN input is a learned softmax mix of the completed blocks and the running residual. Layer 0 has a
  dense SwiGLU FFN; layers 1-47 a latent MoE with 256 experts, top-8, on a 640-wide latent. Each row embeds the
  first two of the 10 audio codebooks and a text id; an audio head (10 x 4098) and a text head (41088) share the
  final hidden state.
- **Wave encoder.** Every input clip (voice references and audio to transcribe or translate) is read by the
  checkpoint's own encoder: the 44.1 kHz audio is resampled to 44.16 kHz, cut into 92-sample patches (480 per second)
  and passed through six transformer stages with banded local attention (each token sees up to 480 tokens back and 4
  ahead) and token merges down to 1024-wide latents at 15 Hz. It has 109M parameters, kept in F32.
- **Reference compressor.** A 16-layer bidirectional encoder turns those latents into backbone input rows: 2 frames
  per row for voice references, 4 for audio to transcribe.
- **Chat format v1.** Prompts and generation follow the runtime's `prompt.py` and `program.py`: system/user/assistant
  turns, delayed codebooks with an end-of-audio flush, pause mode with `[pause:x]` tags, speaker turns, and text
  masks for transcripts.

The MoE layers use the framework's `MoeEngine`, so resident, CPU-layer and staged expert placement work as for
ZONOS3-Mini.

## Build

```bash
cmake -S . -B build/zonos3 -DCMAKE_BUILD_TYPE=Release \
  -DAUDIOCPP_MODEL_SET=custom -DAUDIOCPP_MODELS=zonos3_small
cmake --build build/zonos3 -j 8 --target audiocpp_cli audiocpp_server
# CUDA: add -DENGINE_ENABLE_CUDA=ON (and, for example, -DCMAKE_CUDA_ARCHITECTURES=90 on H100)
```

`zonos3_small` is an alias of the `zonos3` target; the build also contains ZONOS3-Mini.

## Download

```bash
python3 tools/model_manager_v2.py install zonos3_small_q8_0 --models-root models
```

| Package | Backbone | Size | Use |
|---|---|---:|---|
| `zonos3_small_q8_0` (default) | `backbone-q8_0.gguf` (65.2 GB): Q8_0 experts and matrices | 68 GB | Closest to the reference |
| `zonos3_small_q4_0` | `backbone-q4_0.gguf` (35.6 GB): Q4_0 experts, Q8_0 matrices | 39 GB | Less memory |

Both packages also hold `refcomp.gguf` (0.51 GB), the wave encoder `wave-encoder.gguf` (0.44 GB) and the full-size
MR-iSTFT decoder `zac.gguf` (2.2 GB, the ZONOS3-Mini file). A session loads all four.

Pass the backbone file as `--model`; the other files are found next to it. The backbones embed
`model_specs/zonos3_small.json`, so the CLI and server run from any directory.

### Converting a checkpoint

`tools/gguf/zonos3_small_convert.py` converts an artifact directory of the ZONOS3-Small runtime (the `zonos3/` folder
of the model repository, or the output of `python -m zonos3.convert`) on the CPU, in one to three minutes per backbone
on a many-core host. The packages were converted from the step-307900 artifact of this revision:

```bash
pip install numpy gguf
hf download Zyphra/ZONOS3-Small --revision 39209811e793187767dc8cd633aee2314c5b44ae --include "zonos3/*" \
  --exclude zonos3/lm_experts_q8.safetensors zonos3/lm_experts_nvfp4.safetensors --local-dir ZONOS3-Small
python tools/gguf/zonos3_small_convert.py --artifact ZONOS3-Small/zonos3 \
  --out-dir models/ZONOS3-Small-GGUF --model-spec model_specs/zonos3_small.json
python tools/gguf/zonos3_small_convert.py --artifact ZONOS3-Small/zonos3 \
  --out-dir models/ZONOS3-Small-GGUF --only backbone --experts q4_0 --model-spec model_specs/zonos3_small.json
# then place zac.gguf from Zyphra/ZONOS3-Mini (gguf/) next to them
```

The first command writes `refcomp.gguf`, `wave-encoder.gguf` (the encoder's F32 weights and its 44.1 to 44.16 kHz
resampling kernel) and `backbone-q8_0.gguf`.

`--experts` takes `q8_0`, `q4_0`, `f16` or `bf16`, `--dense` `q8_0`, `f16` or `bf16`. An artifact with only 8-bit
experts (`lm_experts_q8.safetensors`) is dequantized before re-quantizing.

## Run

```bash
M=models/ZONOS3-Small-GGUF/backbone-q8_0.gguf

# Text to speech (no voice: the model picks one)
build/zonos3/bin/audiocpp_cli --task tts --family zonos3_small --model $M --backend cpu --threads 32 \
  --text "Hello from audio.cpp." --seed 7 --out out.wav

# Cloning from reference audio (1-240 s); the transcript is optional
build/zonos3/bin/audiocpp_cli --task clon --family zonos3_small --model $M --backend cpu --threads 32 \
  --text "Hello from audio.cpp." --voice-ref voice.wav --reference-text "What the voice says." --out clone.wav

# Streaming
build/zonos3/bin/audiocpp_cli --task tts --family zonos3_small --model $M --mode streaming \
  --text "Hello from audio.cpp." --out stream.wav

# Transcription, with speaker labels, with pause marks, or translated
build/zonos3/bin/audiocpp_cli --task asr --family zonos3_small --model $M --audio speech.wav
build/zonos3/bin/audiocpp_cli --task asr --family zonos3_small --model $M --audio meeting.wav \
  --request-option speaker_labels=true
build/zonos3/bin/audiocpp_cli --task asr --family zonos3_small --model $M --audio speech.wav \
  --request-option target_language=French
```

Output is 44.1 kHz mono. Input and reference audio are mixed to mono and resampled to 44.1 kHz.

### Text

Requests are prepared as in the runtime's `Engine.speak`:

- Non-speech tags are respelled the way training spelled them: `[laughs]`, `<laugh>` and `[LAUGHING]` become
  `[Laughter]`, `[door slams]` becomes `[Door Slams]`, and markup such as `**bold**` or `<b>` is removed.
- With `language` set, the text between `[speaker:k]` / `[pause:x]` tags goes through the
  [shared text normalizer](../framework/text_normalization.md) of [ZONOS3-Mini](zonos3.md) (or zyphra-textnorm when
  linked), which writes numbers and symbols as words. Without it the text is read as typed.
- `[pause:x]` tags under 0.35 s are dropped, and a quotation mark enclosing the whole text is removed.
- A `[pause:x]` tag of 0.35 s or more (or `pauses=true`) turns on pause mode: the model pauses at the tags and
  nowhere else. A paused text with `[speaker:k]` tags must open with one; each speaker turn is then its own exchange.
- `instruction` (the server's OpenAI-style `instructions` field) adds free text to the system turn, such as a
  speaking style.

Text longer than `text_chunk_size` code points (1000) is split with the framework chunker. Each chunk keeps the
voice: without `--voice-ref`, later chunks clone the first chunk's speech with its text as the transcript. A text
with speaker tags is never split.

### Voices

ZONOS3-Small has no built-in voices. `--voice-ref` audio is encoded by the wave encoder into 15 Hz latents, which the
reference compressor turns into prompt rows; a session caches the latents of its most recent clips
(`zonos3_small.voice_cache_slots`). To encode a voice once, write its latents and reuse them:

```bash
build/zonos3/bin/audiocpp_cli --task clon --family zonos3_small --model $M \
  --voice-ref voice.wav --request-option encode_reference_only=true --out-dir voice/
# voice/zonos3_small_reference_latents.npy, float32 [T,1024]
build/zonos3/bin/audiocpp_cli --task clon --family zonos3_small --model $M --text "..." \
  --request-option reference_latents_file=voice/zonos3_small_reference_latents.npy --out out.wav
```

Without a voice, the later chunks of a long text clone the first chunk's speech, read back through the wave encoder.
Codec codes (such as ZONOS3-Mini's `encode_reference_only` output) are not accepted as a voice: the runtime still
reads them through the reference compressor's dequantizer, but this checkpoint was trained on wave-encoder latents,
and a clone from the codes of the sample voice came out unintelligible (speaker cosine 0.12, against 0.73 from its
latents).

### Transcription

Audio longer than 300 s is transcribed in windows cut at the quietest half second of each window's last 30 s; each
window receives the most recent words of the transcript so far, within a 256-token instruction budget shared with
`instruction` and `speaker_labels`. The request text (`--text`, or the server's `prompt` / `text` field) is the speech
just before the recording and starts that context. `speaker_labels` and `pauses` exclude each other. Translation takes
up to 600 s in one prompt. Transcripts are decoded greedily unless `temperature` is set.

## Model

| Field | Value |
|---|---|
| Family | `zonos3_small` |
| Tasks | `tts`, `clon`, `asr` |
| Modes | `offline`; `streaming` for `tts` and `clon` |
| Languages | Trained multilingual; validated here on `en`, `es`, `ja`. `language` only selects the text normalizer. |
| Default package | `zonos3_small_q8_0` |
| Output | 44.1 kHz mono |

## Request Options (use with `--request-option`)

| Option | Type / values | Default | Description |
|---|---|---|---|
| `language` | `auto`, `en_us`, `en_gb`, `fr_fr`, `de`, `es`, `it`, `pt_br`, `ja`, `cmn`, `ko` (aliases `en`, `fr`, `pt`, `zh`) | `auto` | TTS text normalizer; `auto` reads the text as typed. |
| `text_normalization` | `bool` | `true` | Apply the normalizer when `language` is set. |
| `seed` | `int` | random | Sampler seed. Chunk or window `i` uses `seed + i`. |
| `max_tokens` | `int` | see description | TTS: 15 Hz frames per chunk, default `15 * (5 + 0.3 * code points)`, at most 9000 (the cap on all turns of a paused dialogue). ASR: tokens per window, default `64 + 12` per second. |
| `temperature` | `float` | 0.75 speech, 0 text | Sampling temperature; 0 decodes greedily. |
| `top_k` | `int` | 80 speech, 0 text | Candidates per codebook, capped at 128 (ties keep the lowest id); 0 = no limit. |
| `top_p` | `float` | 0.69 speech, 1 text | Nucleus probability (mass before each candidate). |
| `repetition_penalty` | `float` | `2.4` | Penalty on codes of codebooks 0-5 seen in the last 96 frames. |
| `instruction` | `string` | - | Free text in the system turn. |
| `pauses` | `bool` | `false` | TTS: pause mode. ASR: mark gaps of 0.35 s or more as `[pause:x]`. |
| `reference_text` | `string` | - | Transcript of the reference clip or latents. |
| `reference_latents_file` | path | - | `.npy` wave-encoder latents `[T,1024]` instead of `--voice-ref`; the first 3600 frames (240 s) are used. |
| `encode_reference_only` | `bool` | `false` | Return the `--voice-ref` latents as an `.npy` artifact without generating speech. |
| `speaker_labels` | `bool` | `false` | ASR: label speaker turns as `[speaker:k]`. |
| `target_language` | `string` | - | ASR: translate into this language (a name such as `French`) instead of transcribing. |
| `headroom_db` | `float` 0..24 | `3.0` | Output attenuation in dB (the codec's headroom). |
| `text_chunk_size` | `int` | `1000` | Maximum code points per long-form chunk. |
| `text_chunk_mode` | `word_budget`, `tag_aware`, `japanese`, `endline` | `word_budget` | Framework chunking policy. |

## Session Options (use with `--session-option`)

| Option | Type / values | Default | Description |
|---|---|---|---|
| `zonos3_small.exec_plan` | JSON | `{}` | Placement of the wave encoder (`wave_encoder`) and reference compressor (`refcomp`): `impl` is `ggml`, and `backend` is `cpu` (the default) or the session backend. On a GPU, `{"wave_encoder":{"backend":"cuda"},"refcomp":{"backend":"cuda"}}` encodes a 300 s window in 0.5 s instead of about 14 s, for about 1 GiB more memory. |
| `zonos3_small.voice_cache_slots` | `int` | `4` | Clips whose latents a session keeps; 0 disables the cache. |
| `zonos3_small.reuse_prefill` | `bool` | `false` | Keep one exact cloning prefill in CPU memory for repeated requests in the same session. |
| `zonos3_small.stream_chunk_frames` | `int` 1..64 | `16` | Maximum frames per streamed decoder chunk. |

The [shared MoE session controls](../usage.md#shared-moe-session-controls) (`moe_disk_experts`,
`moe_cpu_expert_layers`, ...) apply to the 47 MoE layers. The staged expert cache needs at least 16 slots (twice
top-8).

### Repeated cloning prompts

To try different seeds for one line, run [a request sequence](../usage.md#batch-inputs) with
`--task clon --backend cpu --session-option zonos3_small.reuse_prefill=true`. Each request still compresses
its reference, samples fresh codes and decodes the audio. If the token rows, override mask and compressed
reference match the saved prompt byte for byte, the backbone restores its state and first audio logits.
With `--log`, `zonos3_small.prefill_reused` is 1 on a hit and 0 on a miss. The staged expert cache resets at
the start of every generation, including on a hit.

The snapshot stays in the session's RAM until replaced, until the backbone grows its state allocation, or
until the session closes. Its payload is limited to 160 MiB per session, independently of the voice latent
cache. Even if `voice_cache_slots` is zero, an enabled snapshot retains prompt tokens and the
compressed voice in memory. Leave reuse off for sessions shared across callers.

Reuse requires 2–256 prompt rows and an allocated capacity of at most 1024 rows. Capacity includes
the generation budget, rounds up in blocks of 256 and never shrinks within a session. Larger prompts,
larger allocations and non-CPU backends use the ordinary prefill path.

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

## Known limitations

- Run on the CPU and on CUDA (H100); Metal and Vulkan have not been run. The wave encoder and reference compressor
  need flash attention on their backend.
- On the CPU, speech is generated slightly slower than real time (real-time factor 1.06-1.35 on the host above).
- Text that repeats itself can run on at chunk boundaries (see the long-form case above).
- Without a voice, a take can stay silent until its frame budget (one seed of seven on the long-form case's first
  chunk). A voice, or another seed, avoids it.
- Not implemented: chat and captioning (`chat`/`caption` tasks), sound generation, audio and text continuation,
  incremental text input (the runtime's `⟨stream⟩` layout), history turns and several voices in one request.
- Streaming is for speech only; transcription is offline.
- Sampled outputs are not bit-identical to the runtime's: its uniforms come from a torch generator and its logits
  from bf16 GPU kernels.

## License

The weights are Apache-2.0 ([model card](https://huggingface.co/Zyphra/ZONOS3-Small)). The runtime code is ported
from [Zyphra/ZONOS3-Small](https://github.com/Zyphra/ZONOS3-Small) at commit `99ff37c7be17` (Apache-2.0); the codec
files are those of [Zyphra/ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini) (Apache-2.0). The optional
zyphra-textnorm normalizer (MIT) is linked only with `AUDIOCPP_ZONOS3_TEXTNORM`.
