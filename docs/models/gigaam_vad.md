# GigaAM VAD

GigaAM's own voice activity detector, shipped as `vad.safetensors` and
`vad_config.json` in [ai-sage/GigaAM-v4](https://huggingface.co/ai-sage/GigaAM-v4)
and [ai-sage/GigaAM-Multilingual-v2](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2)
(the same files in both, MIT license). It is the VAD of the checkpoints' own long-form
pipeline (`transcribe_longform` in `modeling_gigaam.py`).

| Field | Value |
|---|---|
| Family | `gigaam_vad` |
| Task | `vad` |
| Mode | `offline` |
| Model | `GigaAM-VAD-GGUF/gigaam-vad-f32.gguf` (F32, 5.4 MB), package `gigaam_vad_f32` |
| Input | Any sample rate and channel count; scored on 16 kHz mono |
| Output | Speech segments through `--segments-out` |

The model is the GigaAM v3 rotary Conformer, 128 wide and 5 layers deep, with a
one-class head that gives a speech probability every 40 ms. Like the Python code,
it runs on independent 10 s windows; it is not a streaming model. The family
reuses the `gigaam_asr` Conformer runtime, so building `gigaam_vad` also builds
`gigaam_asr`.

## When to use it

Use it for offline long-form transcription where quiet speech matters. Any ASR
family that takes a VAD through `<family>.vad_model_path` can load it; with
`gigaam_asr`, `audio_chunk_mode=vad` then cuts the audio exactly at
`transcribe_longform`'s segments (see below). Compared with the bundled Silero VAD
on the same GigaAM-v4 transcripts, it keeps speech that is 20 to 30 dB quieter
than a normal level and still drops background without speech
([measurements](#measured)).

Do not use it for streaming endpoints (`endpoint_silence_ms`): it has no streaming
session, so use a streaming VAD such as Silero there. Two costs to know: on pauses
that hold some sound (backchannel, breathing) it cuts finer than Silero, so short
interjections such as `Mm-hmm.` can appear; and on English it splits sentences into
smaller segments, which can change how numbers are written (`22,500` became
`Twenty-two thousand five hundred` on `sample_16k.wav`). With other families the
chunks follow that family's VAD chunker, and short chunks may cost words there:
Parakeet-TDT-0.6B-v3 on the short Russian pieces below loses words with either
VAD even at a normal level (29 of 214 with Silero, 43 with this VAD), though at
-30 dB only Silero leaves pieces empty (3 of 17, none with this VAD). Measure on
your audio before turning VAD chunking on for another family.

## Download or convert

Download the package `gigaam_vad_f32` with the model manager, or the file
`gigaam-vad-f32.gguf` from
[amx-community/GigaAM-v4-GGUF](https://huggingface.co/amx-community/GigaAM-v4-GGUF)
into `models/GigaAM-VAD-GGUF/`. To convert it yourself (needs NumPy and
safetensors):

```bash
hf download ai-sage/GigaAM-v4 --revision rnnt vad.safetensors vad_config.json \
  --local-dir models/GigaAM-v4-rnnt
python tools/gguf/gigaam_vad_convert.py models/GigaAM-v4-rnnt \
  models/GigaAM-VAD-GGUF/gigaam-vad-f32.gguf \
  --staging-dir models/GigaAM-v4-rnnt/gigaam-vad --converter build/bin/audiocpp_gguf
```

Tensors are stored as in the checkpoint (F32). The `ctc` revision and
Multilingual-v2 hold the same `vad.safetensors` and give the same GGUF.

## Run

Speech segments:

```bash
audiocpp_cli --task vad --family gigaam_vad \
  --model models/GigaAM-VAD-GGUF/gigaam-vad-f32.gguf \
  --backend cpu --threads 8 --audio speech.wav --segments-out segments.json
```

`transcribe_longform`'s segments instead of the speech spans: add
`--request-option segmentation=longform`.

Long-form GigaAM transcription with this VAD:

```bash
audiocpp_cli --task asr --family gigaam_asr \
  --model models/GigaAM-ASR-GGUF/gigaam-v4-rnnt-q8_0.gguf \
  --backend cpu --threads 8 --audio talk.wav --text-out talk.txt \
  --request-option audio_chunk_mode=vad \
  --session-option gigaam_asr.vad_model_path=models/GigaAM-VAD-GGUF/gigaam-vad-f32.gguf
```

`gigaam_asr` asks this VAD for `segmentation=longform` with
`max_segment_duration_sec` equal to its `audio_chunk_duration_sec` (25 s by
default), so the chunks are `transcribe_longform`'s: speech found with a
hysteresis (0.5 to start, below 0.35 to end, at least 100 ms), long speech cut at
its least likely frame, pauses up to 0.7 s merged, 0.2 s of padding. As with
Silero, a quiet start or end of the input up to 0.75 s stays in the first or last
chunk.

Other families use it through the framework VAD chunker with their own merge and
padding settings, for example Parakeet:

```bash
audiocpp_cli --task asr --family parakeet_tdt \
  --model models/Parakeet-TDT-0.6B-v3-GGUF/parakeet-tdt-0.6b-v3-q8_0.gguf \
  --backend cpu --threads 8 --audio talk.wav --text-out talk.txt \
  --request-option audio_chunk_mode=vad \
  --session-option parakeet_tdt.vad_model_path=models/GigaAM-VAD-GGUF/gigaam-vad-f32.gguf
```

## Request Options (use with `--request-option`)

| Option | Values | Default | Meaning |
|---|---|---:|---|
| `segmentation` | `speech`, `longform` | `speech` | `speech`: speech spans; `longform`: `transcribe_longform`'s segments. |
| `threshold` | float in `[0, 1]` | `0.5` | Speech starts at this probability. |
| `neg_threshold` | float in `[0, threshold]` | `0.35` | Speech ends below this probability. |
| `min_speech_duration_ms` | integer >= 0 | `100` | Shorter speech is dropped. |
| `min_silence_duration_ms` | integer >= 0 | `100` | Silence below `neg_threshold` that ends speech. |
| `max_segment_duration_sec` | float >= 1 | `30` | `longform` only: the longest segment. |

## Measured

GigaAM-v4 RNN-T Q8_0 (`e2e` head), offline, `audio_chunk_mode=vad` with this VAD
against the bundled Silero VAD (v6.2) and against the default chunking without a
VAD. CPU only, Xeon Gold 5412U, 8 threads. Quiet speech was made by attenuating
the clips with ffmpeg (`volume`), so it is quiet but without extra noise.

| Test | No VAD | Silero VAD | GigaAM VAD |
|---|---|---|---|
| 17 short pieces of Russian conversation at -30 dB (219 words without a VAD): words lost, empty outputs | 0, 0 | 20, 3 | 1, 0 |
| The same at -20 dB | 0, 0 | 3, 1 | 2, 0 |
| 142 clips without speech (music, room noise, pauses in videos): clips with text | 80 | 3 | 1 |
| White noise, 1.65 s, at three levels: clips with text | 3 | 0 | 0 |
| FLEURS ru test, first 200 clips: WER against `transcription` (Whisper basic normalizer, `ё` folded to `е`) | 3.35 % | 3.47 % | 3.45 % |
| FLEURS, 200 clips (38.6 min): time, model load included | 55.1 s | 55.8 s | 51.1 s |
| The 159 clips above with and without speech (17 min): time | 24.4 s | 5.3 s | 3.5 s |

Lost words are counted against the output without a VAD on the same clip. The one
word GigaAM VAD loses at -30 dB is a short `Ага.` that both VADs turn into
`Ohh. Ohh.`; Silero's losses at -30 dB are whole short replies and the start of a
long phrase. On the same pieces without attenuation, GigaAM VAD adds 6 words
(interjections such as `Ohh.` and `Mm-hmm.` on pauses with backchannel), Silero 0.
On the 142 clips without speech the one clip with text is `Yeah.` on a pause that
seems to hold a sound. Times are the mean of two runs.

## Tests

`gigaam_vad_segments_test` checks the segmentation against values produced by
`modeling_gigaam`'s own code and needs no model. `gigaam_vad_session_test` needs
`models/GigaAM-VAD-GGUF/gigaam-vad-f32.gguf` and skips without it; with
`models/GigaAM-ASR-GGUF/gigaam-v4-rnnt-f16.gguf` it also runs `gigaam_asr` with
this VAD.
