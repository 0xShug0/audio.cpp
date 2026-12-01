# GigaEdge TTS

`gigaedge_tts` runs the speech synthesis part of [ai-sage/GigaEdge-Models](https://huggingface.co/ai-sage/GigaEdge-Models)
(`tts/model`, MIT): a compact Russian VITS-family voice with BERT prosody features and two built-in voices, together
with its own Russian text preparation. The reference implementation is the `vits` backend of the
[GigaEdge SDK](https://github.com/salute-developers/giga-edge-sdk) (ONNX Runtime); this port runs the same graphs on
ggml and reproduces its audio.

## What is inside

| Stage | Graph of the part | Here |
|---|---|---|
| Text preparation | C++ code of the SDK: numbers, dates, units, money, abbreviations, Latin words, stress, 'ё', homographs, pauses | the SDK's own code (MIT), see `src/community_models/gigaedge_tts/sdk/NOTICE` |
| Stress of unknown words | `text/ru/stress.onnx` (RUAccent, RoFormer, int8) | ggml, float weights dequantized at conversion |
| Homographs | `text/ru/homographs.onnx` (Silero Stress) and `homographs2.onnx` (RUAccent, int8) | ggml |
| BERT features | `bert.onnx` (first layer of ruBert-base) | ggml |
| Pause model | `pause_predictor.onnx` (convolutions + BiLSTM) | ggml + LSTM on the host |
| Text encoder and prosody labels | `text_qf0.onnx` | ggml |
| Prior and durations | `full_text.onnx` (one transformer layer, two GRUs, stochastic duration predictor) | ggml; GRUs and the spline on the host |
| Length regulator | `length_regulator.onnx` | host |
| Flow and decoder | `flow.onnx`, `decoder.onnx` (streaming windows with states) | ggml, window by window as the SDK runs them |

The two voices: `voice_1` (female) and `voice_2` (male). There is no voice cloning.

## Convert

Converted GGUFs (F32 and F16, without the CC BY-SA dictionaries) are published at
[amx-community/GigaEdge-TTS-GGUF](https://huggingface.co/amx-community/GigaEdge-TTS-GGUF). To convert yourself:

```bash
hf download ai-sage/GigaEdge-Models --revision d73a095e41605a0c943b3058d37b63e62c77fb5f --include "tts/*" \
  --local-dir GigaEdge-Models
python tools/gguf/gigaedge_tts_convert.py GigaEdge-Models/tts/model gigaedge-tts-f32.gguf \
  --staging-dir /tmp/gigaedge-staging --converter build/bin/audiocpp_gguf --spec model_specs/gigaedge_tts.json
```

Dependencies of the converter: `numpy`, `onnx`, `safetensors`. No model code is run. `--type f16` stores the matrices
in F16 (306 → 208 MB; 2–3 % relative L2 in the audio against F32, same durations); F32 is the default.
`--no-text-models` leaves the stress and homograph models out (the text stage then uses the rules and the dictionaries
only).

### The CC BY-SA dictionaries

The part has two dictionaries under CC BY-SA 4.0: `text/ru/yo.dict` (words with 'ё') and `text/ru/morph.dict` (the
morphology used to agree numbers with nouns). **The published GGUFs do not carry them**: a GGUF that did would be an
adapted database under a share-alike license, and the GGUF is meant to stay under the permissive licenses of the rest
of the part. The runtime reads them from the original download instead: `tts/model/text/ru/` of
[ai-sage/GigaEdge-Models](https://huggingface.co/ai-sage/GigaEdge-Models/tree/main/tts/model/text/ru) (the same
`hf download` as for the conversion above). Their license is CC BY-SA 4.0, built from OpenCorpora (CC BY-SA 3.0),
Wiktionary through Kaikki, the Russian Hunspell dictionary and FrequencyWords; the authors and the changes are listed in
`tts/model/NOTICE`, the license texts in `tts/model/licenses/`. Point the session at that directory:

```bash
--session-option gigaedge_tts.text_data_path=GigaEdge-Models/tts/model/text/ru
```

Without them the text stage works in a soft mode: 'ё' comes only from the stress dictionary and `yo_extra.tsv`, and
numbers agree with nouns by the built-in tables. On 462 sentences of mixed Russian text 4 came out differently
(«спёк» → «спек», «галёрка» → «галерка», «шестидесятая» → «шестьдесят», «ста девяноста трёх» → «сто девяносто три»).
The converter never embeds them, and the runtime does not look for them inside a GGUF.

## Run

```bash
audiocpp_cli --task tts --family gigaedge_tts --model gigaedge-tts-f32.gguf --backend cpu --threads 4 \
  --text "Встреча назначена на 25 ноября в 14:30." --request-option voice_id=voice_2 \
  --session-option gigaedge_tts.text_data_path=GigaEdge-Models/tts/model/text/ru --out out.wav
```

`--mode streaming` returns the audio window by window (about 0.2 s of audio each) as it is synthesized, with the
pauses between sentences.

| Option | Where | Default | Meaning |
|---|---|---|---|
| `voice_id` | request | `voice_1` | `voice_1` (female) or `voice_2` (male) |
| `speed` | request | 1.0 | 0.25 to 4; as the SDK, letters scale by `length_scale / speed`, other symbols by `1 / speed`, and slow speech gets shorter sentences |
| `gain_db` | request | 0 | on top of the gain of the voice |
| `noise_scale`, `noise_scale_w` | request | 0.2, 0.4 (the voice) | 0 gives the same audio on every run |
| `seed` | request | 1234 | noise seed |
| `sentence_pause_ms` | request | 500 | silence after a sentence |
| `homographs` | session | `model` | `rules`: the rules and the prevailing readings only |
| `text_data_path` | session | none | the directory with `yo.dict` and `morph.dict` (see above) |

The output is 24 kHz mono.

### Stress marks and the text the model reads

A `+` right before a vowel in the input sets the stress of that word and wins over the dictionaries and the models
(as in RUAccent and Silero): `Я открыл гитх+аб.` and `Я открыл г+итхаб.` read with the stress where the `+` is.
`ё` written in the text is kept. A Latin word is read by `english.dict` (letter and stress rules learned from CMUdict):
write it in Cyrillic with a `+` to change its reading.

With `--log`, the session prints what the text stage made of every sentence: `gigaedge_tts.normalized` (numbers and
abbreviations read out), `gigaedge_tts.stressed` (`+` before the stressed vowels), `gigaedge_tts.marked` (the input of
the acoustic model: upper-case stressed vowels, `^` pauses), and `gigaedge_tts.homograph` for every word the homograph
models were asked of, with their answers, probabilities and the reading taken.

The default tempo is that of the voice: `length_scale` 1.0 in its `voice.json` and `speed` 1.0, as in the SDK; the
durations equal the SDK's (see Validation). Use `speed` (e.g. 1.1) for faster speech.

## Validation

Reference: the SDK at commit `2b6ffad3`, its ONNX Runtime built from source, driven through `VitsTtsInterpreter`, and
an ONNX Runtime 1.20 replica of its acoustic model that writes every intermediate tensor (it reproduces the SDK audio
within 1.4e-3). Both noise scales at 0.

- **Acoustic chain, stage by stage** (`tests/gigaedge_tts/acoustic_parity_probe.cpp`, each stage on the reference input
  of that stage), 12 phrases × 2 voices, 32 sentences: BERT max |Δ| 2.4e-6, text encoder 7.9e-6, prior 2.0e-4,
  durations 2228 of 2228 equal, flow 7.1e-5, audio 2.3e-5 (relative L2 1.4e-5).
- **Text stage** (`tests/gigaedge_tts/frontend_probe.cpp`), 200 lines of mixed Russian text with numbers, dates and
  Latin words, 462 sentences: without the stress and homograph models (against the SDK without them) normalized text,
  stressed text, the acoustic input and the prosody labels are equal in 462 of 462. With the models 445 of 462: the
  rest are homograph and stress decisions near the 0.9 threshold, where the int8 models give different probabilities in
  different ONNX Runtime builds (one case: the SDK's build gives 0.453 and 0.453 for two readings in a batch and
  0.493 and 0.901 one by one, onnxruntime 1.20 from PyPI 0.442 and 0.876, this port 0.44 and 0.87).
- **End to end** through `audiocpp_cli`, 12 phrases × 2 voices: same length in all 24, correlation ≥ 0.999998,
  max |Δ| ≤ 3.6e-3 against the SDK's audio.

## Known limits

- Russian only, as the model.
- The decoder runs the SDK's streaming windows (32 frames, 13 overlapping); it is the hot spot on the CPU.
