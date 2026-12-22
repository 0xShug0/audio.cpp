# Cohere Transcribe 2.0 checks

Use the official BF16 checkpoint and its `tests/audio` examples from
[Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
or [Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano).
No checkpoint, generated reference tensor or audio copy is stored in this directory.

## Python reference and teacher-forced comparison

The upstream Transformers implementation must be installed. Run from the repository
root, setting `MODEL` to the official checkpoint directory and `GGUF` to the matching
audio.cpp BF16 or Q8 package. The same Python reference can validate both precisions.

```bash
python tests/cohere_asr2/reference.py --model "$MODEL" \
  --audio "$MODEL/tests/audio/en_us-1671__row_000110.wav" \
  --output /tmp/cohere-reference.json --reference /tmp/cohere-reference.safetensors --log

cmake -S . -B build/debug -DCMAKE_BUILD_TYPE=Debug \
  -DAUDIOCPP_MODEL_SET=custom -DAUDIOCPP_MODELS=cohere_asr2 \
  -DENGINE_BUILD_MODEL_TESTS=ON
cmake --build build/debug --target cohere_asr2_reference_test --parallel 8

build/debug/bin/cohere_asr2_reference_test --model "$GGUF" \
  --audio "$MODEL/tests/audio/en_us-1671__row_000110.wav" \
  --other-audio "$MODEL/tests/audio/en_us-1852__row_000300.wav" \
  --reference /tmp/cohere-reference.safetensors --backend cuda --log
```

The reference runs upstream's normal processor and greedy generation. It then scores
the generated decoder sequence in one teacher-forced forward pass. C++ scores that
same complete sequence without sampling or instrumenting an AR loop, reports logit
cosine and next-token agreement, rejects nonfinite results and gross disagreement,
and checks A → A → B → A reuse with another real recording at the same input length.
B is cropped to A's length solely for the reuse check; its transcript is not scored
against A's text. BF16 arithmetic and Q8 quantization need not produce identical logits.

Normal CLI/server transcription should also be checked against the official examples,
including a recording longer than 35 seconds to exercise chunk joining. Model tests
are gated by `ENGINE_BUILD_MODEL_TESTS`; they are not checkpoint-free unit tests.

## Timestamps and forced alignment

The same reference runner exercises the official alignment heads and processor:

```bash
python tests/cohere_asr2/reference.py --model "$MODEL" --audio "$AUDIO" \
  --timestamps --repeats 1 --output /tmp/cohere-alignment.json \
  --alignment-reference /tmp/cohere-alignment.safetensors --log

build/debug/bin/cohere_asr2_reference_test --model "$GGUF" \
  --audio "$AUDIO" --other-audio "$OTHER_AUDIO" --backend cuda \
  --alignment-reference /tmp/cohere-alignment.safetensors \
  --alignment-expected /tmp/cohere-alignment.json --log
```

The comparison checks both neural heads, exact word text and exact postprocessing
on the official logits. It reports native timestamp differences separately and
checks changed audio/valid-frame count followed by restoration in the same session.
Pass `--language ja` or `--language zh` to both commands for tokenizer-piece timing.
Use `--align-text "the supplied transcript"` instead of `--timestamps` in Python
for encoder-only forced alignment, including a complete long-form transcript.
Compare that with CLI `--task align --text "the supplied transcript" --words-out`.

FP32 and BF16 upstream execution can produce different CTC anchors and word
boundaries. Preserve these results and use `--dtype float32` for the FP32 control;
do not change expected timestamps to hide a compute-precision difference.

## Beam search

```bash
python tests/cohere_asr2/reference.py --model "$MODEL" --audio "$AUDIO" \
  --num-beams 4 --repeats 1 --output /tmp/cohere-beam.json --log

build/debug/bin/cohere_asr2_reference_test --model "$GGUF" --audio "$AUDIO" \
  --other-audio "$OTHER_AUDIO" --beam-reference /tmp/cohere-beam.json \
  --num-beams 4 --check-kv --check-reuse --backend cuda --log
```

The beam check compares the complete selected token sequence with Python.
`--check-kv` teacher-forces four distinct sequences, selects duplicate/reordered
parents at the last step, and compares final logits with complete-sequence
teacher forcing for each selected history. `--check-reuse` changes same-bucket
audio and valid-frame count, switches beam width, then checks that enabling
alignment preserves the original beam result. Both flags are optional, so they
need only run once for the changed beam path rather than for every package.

For token-limit and scoring checks, pass the same `--max-tokens` and
`--length-penalty` values to Python and C++. Free-running numerical differences
can change a close beam ranking; report the exact differing text separately
from teacher-forced KV correctness.

## Hotwords

```bash
build/debug/bin/cohere_asr2_reference_test --model "$GGUF" --audio "$AUDIO" \
  --other-audio "$CONTROL_AUDIO" --backend cuda --check-hotwords \
  --hotwords "Tailscale,GGUF" --hotwords-score 3 --hotwords-expect Tailscale \
  --check-hotword-control --log
```

`--audio` should contain the expected term; biased greedy and 4-beam decoding
must both produce the `--hotwords-expect` text. `--other-audio` must contain
none of the terms (ideally words sharing a first letter with a term); with
`--check-hotword-control` its token IDs must be byte-identical with and
without biasing. The check always verifies that a zero-score policy reproduces
the unbiased greedy result. The checkpoint-free automaton unit test is
`cohere_asr2_hotwords_test`.

## Streaming lifecycle

The model reference target also checks native streaming against offline fixed
windows, including every word and timestamp. It covers packet segmentation,
callback and returned events, changed audio followed by reuse, quiet-window beam
search, a short final remainder, and stereo 48 kHz timestamp scaling.

```bash
conda run --no-capture-output -n qwen3-tts build/debug/bin/cohere_asr2_reference_test \
  --model "$GGUF" --audio "$AUDIO" --backend cuda --check-streaming --log
```

Use an English recording longer than six seconds. Streaming emits committed
window transcripts; the encoder does not support causal per-packet decoding.

Use `--check-stream-tail` for 40 ms window boundaries: 40/45/50 ms inputs, a
75 ms input with an earlier emitted window, a fixed-window control, and rejection
of an entire recording shorter than 20 ms. This checks input sizing, not ASR quality.

`--check-vad-final-tail` runs offline and streaming VAD with the supplied audio
at its original sample rate, using the default 35-second window. Regression inputs:
9.058 seconds of 16 kHz speech with a detected padded speech end at 9.048 seconds,
and 220,501 samples of 44.1 kHz speech (5 seconds plus one sample). Both must
finalize without creating a sub-20 ms remainder; timestamps must stay on the source clock.

Also cover rounded VAD endpoints with 220,502 frames of 44.1 kHz mono speech
and 240,002 frames of 48 kHz stereo speech. Their 80,001-frame model-rate
representations project one frame beyond the source; neighboring lengths with
zero or one extra frame cover exact and undershooting projections.

## Native offline batching

Build `cohere_asr2_batch_test` with `ENGINE_BUILD_MODEL_TESTS=ON` and run:

```bash
build/debug/bin/cohere_asr2_batch_test --model "$GGUF" --backend cuda \
  --audio "$MODEL/tests/audio/en_us-1671__row_000110.wav" \
  --other-audio "$MODEL/tests/audio/en_us-1852__row_000300.wav" \
  --third-audio "$MODEL/tests/audio/cmn_hans_cn-1759__row_000709.wav" --log
```

For the hotword isolation check, use the Nano Q8_0 package on CPU with
`--smoke --check-hotwords` and the three recordings below. The test first
requires distinct single-request transcripts for `tense` and `tens`, then
compares A/B/A rows against those controls for greedy and three-beam decoding.

```bash
--audio assets/asr_validation/librispeech/librispeech_test_clean_6930-75918-0000.wav \
--other-audio assets/asr_validation/librispeech/librispeech_test_other_7902-96591-0000.wav \
--third-audio assets/asr_validation/librispeech/librispeech_test_other_7902-96591-0001.wav
```

The test covers independently batched recordings, greedy and beam decoding,
different prompts and lengths, optional timestamps, chunk rounds, source-clock
bounds, early callbacks, singleton equivalence, same-shape content changes,
lane swaps, repeated batches, single/batch transitions, invalid-request recovery
and native forced alignment. Single-request controls are warmed before timing;
complete transcripts and word sequences must match the single-request controls. Batch lifecycle
comparisons require exact transcripts and word timestamps.

Use `--controls-only --record-controls controls.json` on the unchanged baseline,
then `--compare-controls controls.json` on the candidate to check that existing
single-request results remain identical. `--smoke` restricts the workload to the
two English recordings and their lifecycle/alignment checks for slower backends.

Add `--check-alignment-defaults` to verify that an explicit pipeline alignment
batch returns identical logits with or without transcription timestamp flags.
