# GigaAM ASR manifest inputs

`path_cases.json` uses `assets/resources/sample_16k.wav` for six repeated
requests in one session. The case is now `gigaam_shared_repeat`, replacing
`gigaam_official_repeat`; the input is shared English speech rather than the
external official example formerly at `build/logs/gigaam_asr/inputs/example.wav`.
This preserves repeated-request/session-reuse coverage only. It does not
establish official-example transcription quality or Russian-language accuracy.
Official-example or Russian-language acceptance requires a separate official
or licensed Russian fixture with its matching transcript.

`gigaam_v4_e2e_repeat` and `gigaam_v4_raw_repeat` run the same shared input
through the GigaAM-v4 package (`gigaam-v4-rnnt-f16.gguf`, converted locally as
described in `docs/models/gigaam_asr.md`), once per head; the raw case selects
its head and tokenizer with `gigaam_asr.head=raw`.

`python_reference.py` also accepts a GigaAM-v4 snapshot (`model.safetensors`
and the checkpoint's `modeling_gigaam.py`) with `--head e2e|raw`. With F16 or
Q8_0 v4 packages on CPU, the CLI transcripts of `sample_16k.wav` and of the
official GigaAM Russian example matched this reference byte for byte for both
heads. The official example is not committed; download it to an ignored
directory such as `build/logs/gigaam_asr/inputs/`.

`gigaam_asr_offline_vad_session_test` checks that the default
`audio_chunk_mode=auto` is quiet-energy chunking (same text, word timestamps
and segments as `quiet_energy`), and the opt-in `audio_chunk_mode=vad` with the
bundled Silero VAD: 3 s of pink noise at -40 dBFS, which GigaAM-v4 transcribes
as "Okay." without a VAD, gives no text and no segments, and `sample_16k.wav`
(its quiet start and end are shorter than a second and stay in its one chunk)
gives the same text and word timestamps as with `quiet_energy`. If the noise
gives no text without the VAD either, the test prints a note: its noise check
then proves nothing on that build. It also prints what `vad` gives for
`sample_16k.wav` 30 dB quieter, the case the VAD may lose.

`gigaam_v4_streaming_160_e2e` and `gigaam_v4_streaming_640_raw` run the same
input through `--mode streaming` (160 ms chunks with word timestamps, and the
default 640 ms with the raw head). Their reference is the checkpoint's own
streaming, `GigaAMStreaming.transcribe_partial` packet by packet and `flush`:

```bash
python tests/gigaam_asr/python_reference.py --model models/GigaAM-v4-rnnt \
  --audio assets/resources/sample_16k.wav --backend cpu --threads 8 --repeat 0 \
  --head e2e --future-context-ms 160 --word-timestamps \
  --out-dir build/logs/gigaam_asr/v4-stream-160 --log
```

With the F16 package on CPU both the text and the word timestamps (to the
sample) matched this reference for both heads at 160, 320 and 640 ms.

The Multilingual-v2 path cases exercise language changes in one offline
session and the raw head in a 160 ms stream. `gigaam_asr_multilingual_v2_session_test`
checks alias weights and verifies that `auto → en → auto` preserves the
original text and word timestamps. It also compares the English result with
a fresh session. Pass a GGUF path as the first argument to test a local package.

To compare the raw case against
the upstream Multilingual-v2 RNN-T snapshot:

```bash
python tests/gigaam_asr/python_reference.py --model models/GigaAM-Multilingual-v2-rnnt \
  --audio assets/resources/sample_16k.wav --backend cpu --threads 4 --repeat 0 \
  --head raw --language en --future-context-ms 160 --packet-ms 20 --word-timestamps \
  --out-dir build/logs/gigaam_asr/multilingual-v2-stream-160 --log
```
