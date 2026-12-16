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
`transcribe_longform`'s segments (see below for the length limit). Compared with the bundled Silero VAD
on the same GigaAM-v4 transcripts, it keeps speech that is 20 to 30 dB quieter
than a normal level and still drops background without speech
([measurements](#measured)).

Do not use it for streaming endpoints (`endpoint_silence_ms`): it has no streaming
session, so use a streaming VAD such as Silero there. Two costs to know: on pauses
that hold some sound (backchannel, breathing) it cuts finer than Silero, so short
interjections such as `Mm-hmm.` can appear; and on English it splits sentences into
smaller segments, which can change how numbers are written (`22,500` became
`Twenty-two thousand five hundred` on `sample_16k.wav`). With other families the
chunks follow that family's VAD chunker and its `audio_chunk_duration_sec`. For
`parakeet_tdt` that limit defaults to its 2 s long-form center window, which cuts
every utterance into pieces of at most 2 s and costs words with any VAD (WER 26 to
28 % on FLEURS ru and on LibriSpeech, against 6.3 % and 2.2 % without a VAD); set
`audio_chunk_duration_sec=30` with a VAD there. Results with other families are
[below](#other-asr-families).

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
default; below 1 s it asks for 1 s and cuts each segment into pieces of the
requested length, a tail shorter than one 20 ms analysis window joining the
piece before it), so the chunks are those of `transcribe_longform` with the same
limit (`strict_limit_duration`). Python's default for GigaAM-v4 is 30 s; pass
`audio_chunk_duration_sec=30` to get its chunks exactly. The rules: speech found with a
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
  --request-option audio_chunk_mode=vad --request-option audio_chunk_duration_sec=30 \
  --session-option parakeet_tdt.vad_model_path=models/GigaAM-VAD-GGUF/gigaam-vad-f32.gguf
```

Without `audio_chunk_duration_sec`, `parakeet_tdt` caps VAD chunks at 2 s (see
above).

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

| Test (lower is better in every row) | No VAD | Silero VAD | GigaAM VAD |
|---|---|---|---|
| 17 short pieces of Russian conversation at -30 dB (219 words without a VAD): words lost, empty outputs | 0, 0 | 20, 3 | **1, 0** |
| The same at -20 dB | 0, 0 | 3, 1 | **2, 0** |
| 142 clips without speech (music, room noise, pauses in videos): clips with text | 80 | 3 | **1** |
| White noise, 1.65 s, at three levels: clips with text | 3 | **0** | **0** |
| FLEURS ru test, first 200 clips: WER against `transcription` (Whisper basic normalizer, `ё` folded to `е`) | **3.35 %** | 3.47 % | 3.45 % |
| FLEURS, 200 clips (38.6 min): time, model load included | 55.1 s | 55.8 s | **51.1 s** |
| The 159 clips above with and without speech (17 min): time | 24.4 s | 5.3 s | **3.5 s** |

Lost words are counted against the output without a VAD on the same clip, so No VAD
is the reference in those rows; bold there marks the better VAD, elsewhere the best
value. The one
word GigaAM VAD loses at -30 dB is a short `Ага.` that both VADs turn into
`Ohh. Ohh.`; Silero's losses at -30 dB are whole short replies and the start of a
long phrase. On the same pieces without attenuation, GigaAM VAD adds 6 words
(interjections such as `Ohh.` and `Mm-hmm.` on pauses with backchannel), Silero 0.
On the 142 clips without speech the one clip with text is `Yeah.` on a pause that
seems to hold a sound. Times are the mean of two runs.

### Other ASR families

The same Russian sets with GigaAM-v4 (from the table above), Parakeet-TDT-0.6B-v3 Q8_0
(`audio_chunk_duration_sec=30`), Qwen3-ASR-1.7B Q8_0 (`language=Russian`) and TheWhisper large-v3-turbo Q8_0
(`crisperwhisper`, `language=ru`), CPU, one run each. Parakeet and Qwen3 use
`audio_chunk_mode=vad` with the VAD in `<family>.vad_model_path`. Whisper has no VAD
chunk mode, so its chunks were cut with the framework chunker
(`--task vad --vad-chunks-out`: 0.25 s padding, pauses up to 0.5 s merged, at most
30 s), transcribed one by one and joined. WER is on the 200 FLEURS clips against the
raw reference and against the normalized one (`ё` folded to `е`). Lower is better in every column. Lost words and empty outputs are counted against the output without a VAD, so the No VAD rows are the reference there (0 by definition); bold marks the better VAD in those two columns and the best value for that ASR in the others.

| ASR | VAD | Words lost at −30 dB ↓ | Empty outputs at −30 dB ↓ | Clips with text, of 142 without speech ↓ | FLEURS WER, raw / normalized ↓ |
|---|---|---|---|---|---|
| GigaAM-v4 RNN-T Q8_0 | No VAD | 0 | 0 | 80 | **4.78** / **3.35** % |
|  | Silero VAD | 20 | 3 | 3 | 4.85 / 3.47 % |
|  | GigaAM VAD | **1** | **0** | **1** | 4.83 / 3.45 % |
| Parakeet-TDT-0.6B-v3 Q8_0 (`audio_chunk_duration_sec=30`) | No VAD | 0 | 0 | 4 | 6.26 / 4.91 % |
|  | Silero VAD | 27 | 3 | 3 | 6.18 / 4.81 % |
|  | GigaAM VAD | **6** | **0** | **1** | **6.13** / **4.78** % |
| Qwen3-ASR-1.7B Q8_0 | No VAD | 0 | 0 | 142 | **5.34** / **4.45** % |
|  | Silero VAD | 22 | 3 | 3 | 5.93 / 4.78 % |
|  | GigaAM VAD | **2** | **0** | **1** | 6.03 / 4.88 % |
| TheWhisper large-v3-turbo Q8_0 | No VAD | 0 | 0 | 42 | **4.88** / **3.65** % |
|  | Silero VAD | 19 | 3 | **1** | 5.24 / 3.95 % |
|  | GigaAM VAD | **2** | **0** | **1** | 5.08 / 3.80 % |

Without a VAD, Qwen3-ASR writes text on all 142 clips without speech and Whisper on
42 (12 of them loops of one phrase on dither); with GigaAM VAD one clip is left (with
Silero 3 and 1), and
Whisper gets through those clips 7 to 8 times faster (908 s, against 121 s with
Silero and 109 s with GigaAM VAD). On English (LibriSpeech test-clean, 200
utterances, `language=en` for Whisper) the two VADs are even: WER 1.95 % with GigaAM
VAD, 2.00 % with Silero and 1.97 % without a VAD for Whisper; 2.27 %, 2.35 % and
2.22 % for Parakeet; one clip of 142 with text with either VAD. The gain of GigaAM
VAD is on quiet Russian speech and on audio without speech; on loud read speech
(FLEURS) neither VAD lowers the WER except with Parakeet, and GigaAM VAD stays
within +0.7 points of no VAD, close to Silero.

### Backends

Checked on CPU (x86 with AVX-512 and with AVX2) and on CUDA (RTX 5060 Ti, cc 12.0):
on CUDA the longform segments of the 159 clips and the 200 FLEURS clips are the
same as on CPU, and `gigaam_asr` with this VAD gives the same text on the 200 FLEURS
clips. On Metal (Apple M1) the segments and the `gigaam_asr` text on two test
files are the same as on CPU. Vulkan is not checked yet.

## Tests

`gigaam_vad_segments_test` checks the segmentation against values produced by
`modeling_gigaam`'s own code and needs no model. `gigaam_vad_session_test` needs
`models/GigaAM-VAD-GGUF/gigaam-vad-f32.gguf` and skips without it; with
`models/GigaAM-ASR-GGUF/gigaam-v4-rnnt-f16.gguf` it also runs `gigaam_asr` with
this VAD.
