# mesm-tts

`mesm_tts` provides native GGML inference for mesm-tts
(https://huggingface.co/mesmertech/mesm-tts), a family of tiny English
text-to-speech voices distilled from Kokoro-82M (the "Heart" line) and
gradium/phonon-31m-en (the Phonon voices). Output is mono 24 kHz. The
frontend is the framework's shared espeak-ng phonemizer folded into the
models' misaki alphabet; no Python or ONNX Runtime is needed at inference.
Everything below is implemented in C++ against the pinned exports and
parity-verified stage-by-stage against onnxruntime.

## Model

| Family | Task | Lang | Variants | Package |
|---|---|---|---|---|
| `mesm_tts` | TTS | en | Heart v2f, v2f_lite, v2g; 9 Phonon voices | local GGUF FP32/F16/Q8 |

One GGUF per variant/voice (12-33 MB); a build serves every variant — the
session detects the variant from marker weights and infers widths from the
weight shapes. There is no model-manager package yet: convert the pinned
export yourself (below).

## Build and convert

Build `audiocpp_gguf` and `audiocpp_cli` with `mesm_tts` in the model set
(`AUDIOCPP_MODEL_SET=full`, or `-DAUDIOCPP_MODELS=mesm_tts`). The converter
needs Python with `onnx` and `numpy`, plus the repository's `tokenizer.json`
from the mesm-tts checkout:

```bash
pip install onnx numpy

# One GGUF per pinned source; the converter validates each file by sha256
# and rejects anything else. Sources (rev 40a3b2a of mesmertech/mesm-tts):
#   onnx/heart/v2f_noint8.onnx | v2f_lite_noint8.onnx | v2g_noint8.onnx
#   onnx/voices/<voice>.onnx  (bryony edwin everly hadley hugh maeve miles trevor wren)
python3 tools/gguf/mesm_tts/mesm_tts_convert.py \
    --source onnx/voices/trevor.onnx --tokenizer tokenizer.json \
    --converter build/bin/audiocpp_gguf \
    --output models/mesm-tts/mesm-phonon-trevor-f32.gguf
```

`--type orig|f16|q8_0` (default `orig`) only changes weight *storage* — the
session dequantizes at load, so the math is identical (see Quantized
packages). The converter embeds the conversion manifest and, for the Phonon
voices, the per-voice gain/join metadata from the upstream `voices.json`.

## Quick Start

Install espeak-ng when it is not part of the build (or point the session at
it with `AUDIOCPP_ESPEAK_LIBRARY`/`AUDIOCPP_ESPEAK_DATA`):

```bash
sudo apt install espeak-ng libespeak-ng1

audiocpp_cli --task tts --family mesm_tts \
    --model models/mesm-tts/mesm-phonon-trevor-f32.gguf \
    --backend cpu --text "The quick brown fox jumps over the lazy dog." \
    --out trevor.wav
```

Long text is split into sentences (then into <=510-codepoint phoneme chunks
that fit the 512-position window) and synthesized in order. Raw text goes
through espeak-ng; supplying upstream misaki phonemes instead bypasses G2P:

```bash
audiocpp_cli --task tts --family mesm_tts \
    --model models/mesm-tts/mesm-tts-v2f-f32.gguf --backend cpu \
    --request-option 'phonemes=["hɛl oʊ wɜɹld"]' --out out.wav
```

Synthesis runs at 10-17x realtime on an ordinary CPU (see Speed). The model
draws its own excitation noise, so two runs differ slightly in the noisy
parts; `--seed` makes a run reproducible.

## Voices

The Phonon voices are separate GGUFs with distinct characters (gain values
are applied automatically from the embedded metadata):

| voice | gender/accent | character | head | gain |
|---|---|---|---|---:|
| bryony | female, uk | Warm — full, mid-range, brisk | 160x4 | +0.1 dB |
| edwin | male, uk | Crisp — efficient, firm articulation | 256x6 | −1.8 dB |
| everly | female, us | Soft — rounded, gentle phrase lifts | 160x4 | +1.7 dB |
| hadley | female, us | Calm — settled, even, crisp consonants | 160x4 | +2.2 dB |
| hugh | male, uk | Gentle — soft, airy, lively pitch | 160x4 | −1.8 dB |
| maeve | female, uk | Bright — sparky, to the point | 160x4 | +1.4 dB |
| miles | male, us | Resonant — decisive, wide dynamics | 160x4 | +2.8 dB |
| trevor | male, us | Lively — buoyant over a mid-low core | 160x4 | +1.2 dB |
| wren | female, us | Phonon's built-in default voice | 160x4 | +1.4 dB |

The Heart variants are not separate voices of one checkpoint: v2f is the
af_heart distillation, v2f_lite the same architecture at narrower widths, and
v2g a structurally distinct re-export (see Variants).

## Request Options (use with `--request-option`)

| option | type | default | meaning |
|---|---|---|---|
| `phonemes` | string_list | — | prephonemized misaki English strings, one per sentence; bypasses G2P and chunking |
| `language` | string | `en` | English only (`en`, `en-us`, `en-GB`) |
| `speed` | float | `1` | speech rate multiplier; finite and positive |
| `seed` | int | random | vocoder noise seed |

## Notes and limitations

- The frontend is plain espeak-ng folded into the misaki alphabet, not full
  misaki 0.9.4 G2P: numbers and abbreviations can differ from Kokoro ("Dr."
  is pronounced "doctor", "1990" may be read as "nineteen hundred"), worth
  roughly 1 pp WER.
- Phonon multi-sentence input concatenates the sentences directly; the
  upstream inter-sentence join rule is not applied (its reference
  implementation is unavailable — see Phonon voices below). The coefficients
  ship in the GGUF sidecar for a later increment.

---

The rest of this document records the reverse-engineered architecture of the
exported ONNX graphs; it is reference material for maintaining the port, not
needed to use it.

## Provenance

The exports are produced by mesmertech's private `paradee-pack_weights` (producer
string in every graph). The architecture descends from
https://github.com/sahilmahendrakar/paradee (Apache-2.0), whose training tree contains
the text-side student, the decoder student, and the "v2" source-filter head
(`training/scripts/vhead.py`) this family's vocoder implements. Paradee v1.1's
178-token vocabulary is byte-identical to mesm-tts's `tokenizer.json`.

The released graphs hide their weights behind int4/int6/int8 grids that are unpacked by
pure-constant op chains at run time, and they generate their noise excitation in-graph.
`tools/gguf/mesm_tts_unpack.py` constant-folds those chains and emits a clean ONNX that
is bit-for-bit identical to the original under onnxruntime (verified for v2f, v2g and
the Phonon voices with matched noise). All descriptions below are of the clean graphs.

## Interface

- Input `input_ids` int64 `[1, T]`, T <= 512: misaki 0.9.4 English G2P phonemes mapped
  through the 178-symbol character vocabulary, `$`/0 at both ends.
- Input `speed` float32 `[1]`: scales predicted durations (duration / speed).
- Output `waveform` float32 `[1, samples]` at 24 kHz. The model draws its own noise;
  two runs differ slightly in the noisy parts.
- Long text is split into sentences (and over-long phoneme strings at clause
  punctuation) to fit the 512-id window; joining/gain rules live in the reference
  `tts.py` (`join`, `level`).

## Architecture (Heart v2f; v2g removes the LSTM and widens some convs)

### Text side (`ts.`)

| stage | shapes |
|---|---|
| token embedding + LN | (178, 128), LN(128) |
| position embedding | (512, 128), sliced to T |
| input projection | 128 -> 256 |
| 3 transformer layers, **all weights shared** | QKV 256->768 (4 heads x 64), attn out 256->256, post-LN(256), FFN 256->768 GELU ->256, post-LN(256) |
| prosody MLP | 256->512 GELU->512 (the 512-dim "teacher phonetic feature space") |
| projection | 256 -> 192 |
| 4 WaveNet-ish blocks | depthwise conv k5 (dilations 1, 2, 4, 1) + LN(192) + FFN 192->384 GELU->192 |
| duration head | 192->50, sigmoid, expected duration; `round(duration / speed)`, clipped; cumsum gives the length regulator |

GELU is the erf form (exact), epsilon 1e-12 LN in the transformer, 1e-5 elsewhere.

### Frame expansion and decoder trunk (`dec.`)

- The 512-dim features and the 192-dim hidden are gathered per frame (length regulator,
  80 fps grid; frame count = sum of rounded durations).
- Source summary: 1x1 conv 512 -> 64 (`pb`, reused by every trunk block).
- Bidirectional LSTM over the 192-dim hidden: W (2, 384, 192), R (2, 384, 96), B (2, 768).
- Trunk at 192ch: IN(192)+LeakyReLU(0.2)+conv3x3(192->192)+IN+LReLU+conv3x3+residual.
- Upsample x2: nearest Resize; skip 1x1 conv 192->96; depthwise ConvTranspose k3
  stride 2; conv3x3 192->96; two 96ch residual blocks (IN/LReLU/conv3x3).
- Scalar heads off the 96ch stream: 1x1 conv 96->1, then a stride-2 conv k3 (one
  channel is the F0-ish curve at 160 fps before halving; the other a second scalar).

### Main synthesis trunk (`dec.blocks`)

Concatenation `[residual(128) + src(64) + 2 scalars]` = 194 channels is rebuilt before
every block:

1. Initial: concat `[512 feat + 2 scalars]` = 514 -> IN(514)+affine+LReLU ->
   pointwise 514->128 -> IN(128)+affine+LReLU -> conv3x3 (im2col, 1542->128) ->
   IN(128)+affine+LReLU -> conv3x3 (384->128) -> residual.
2. 3x residual blocks: pointwise 194->128, conv3x3 582->128, conv3x3 384->128, each
   followed by IN+affine+LReLU.
3. Final block narrows to 64ch: pointwise 194->64, conv3x3 582->64, conv3x3 192->64.
4. Resize x2 + depthwise ConvTranspose (194,1,3) -> IN(64).

Every linear/conv in this section runs as an in-graph int8 matmul in the released
graphs: the float weights are quantized absmax/127 (round-half-even, clip ±127) and
activations via DynamicQuantizeLinear; results dequantize with per-channel scales. The
`*_noint8` twins carry the same weights as plain fp32 with real Conv/MatMul nodes and
no quantization ops; they differ from the int8 path by ~3e-3 mean waveform error.
The C++ port converts from the `*_noint8` graph and runs fp32 math (the quantization is
a browser-speed artifact); parity is exact against the noint8 graphs with matched
noise.

### Source-filter head (`head.`)

Four ConvNeXt blocks at dim 160 (input conv k7 64->160; per block: LN, depthwise conv
k7, LN, 160->480 GELU ->160 with gamma residual), final LN(160), linear 160->642.

642 = 2 x 321. The 321-bin half-spectra are reorganized into 4 bands of 80 bins and
mapped through shared band matrices (76, 80) / (75, 80) onto 76/75-bin analysis rows
(n_fft = 150, hop = 75). Combined with the F0-driven harmonic sine bank (64 harmonics,
muted above 11 kHz, Kokoro's cumulative-phase convention — see paradee `vhead.py`),
predicted log-gains and phase corrections, and the noise path below, the spectra are
overlap-added through the 150-sample analysis window to produce the waveform.

### Noise (`nz.`)

The excitation is a 2048 x 64 table generated **in-graph** by an integer modular-hash
Box-Muller ladder over `Range()` (values exceed 2^53; integer semantics matter).
Per synthesis, `RandomUniformLike` indices select rows; the folder/converter must
reproduce the table bit-for-bit or regenerate it from the same integer ladder.

## Frontend

Phonemization target is misaki 0.9.4 English G2P (espeak-ng based, US lexicon, with the
repo's usual caveat that plain espeak-ng costs ~1 pp WER; full misaki parity deferred).
Tokenization is the 178-position char map in `tokenizer.json` (115 used symbols, ids
sparse in 0..177) with 0 at both ends; the reference caps the filtered symbol list at
510 so both pads fit the 512-position window.

The session's raw-text path (`src/community_models/mesm_tts/frontend.cpp`) follows the
reference `tts.py`: sentences split after `.!?…` + whitespace (or the Hindi danda, or
newlines), each sentence phonemized with the framework `EspeakPhonemizer` (en-us,
tied IPA, vocabulary punctuation kept inline) and folded into the misaki alphabet with
the espeak-fallback E2M map (diphthong ties `a^ɪ`→`I` etc., affricates, palatal glides,
syllabic marks, American adjustments), then chunked at ≤510 code points on the last
fitting space. espeak-ng is located via `AUDIOCPP_ESPEAK_LIBRARY`/`AUDIOCPP_ESPEAK_DATA`
or the system defaults. Pure pieces are unit-tested in `mesm_tts_frontend_parity`.
The prephonemized `phonemes` option bypasses G2P and chunking, like `generate_from_phonemes`.

## Integration

- `family: mesm_tts`, task `tts`, English only; GGUF weights produced by
  `tools/gguf/mesm_tts/mesm_tts_convert.py` from the unpacked graph, with the semantic name
  map, a sha256-pinned source and the embedded conversion/runtime sidecars. The
  session, frontend and chunking are shared by every variant; variant detection uses
  marker weights, never manifest strings.

## Variants

The v2f-family exports (v2f, v2f_lite) share one clean graph structure; only the
widths differ. v2g is structurally distinct and is covered in its own subsection
below. v2f_lite
narrows the transformer (`model_dim` 256→192, loop FFN 768→576), the projection
(192→160), the WaveNet FFN (384→320), the BiLSTM (hidden 96→64) and the decoder trunk
(front 192→128, up 96→64). The embedding, position table, MLP, head and vocoder are
identical.

- **Converter**: `tools/gguf/mesm_tts/mesm_tts_variant_maps.py` freezes the
  initializer-name bijection between the v2f and v2f_lite exports (derived by walking
  the two clean graphs in parallel; 311 entries, 0 conflicts). The converter translates
  raw names through the map before applying `NAME_MAP`, pins both sources by sha256 in
  `SOURCES`, and records the export's `raw_name` plus the variant key in the manifest.
- **Session**: width-sensitive components infer their dimensions from the weight shapes
  (text side: `ts.in_proj.bias`, `ts.loop.ffn_up.bias`, `ts.proj.bias`,
  `ts.wnet.0.ffn_up.bias`, `dec.lstm.r`; decoder: `dec.trunk.conv1`, `dec.up.res0.conv1`)
  instead of hard-coding them, so one binary runs both variants. `load_assets` accepts
  either variant and validates the width-invariant anchors.
- **Parity fixtures**: the exports anonymize intermediate node names independently, so
  `tests/mesm_tts/text_side_reference.py` takes an optional `--trace-map` JSON translating
  the reference anchor names to the variant's (derived by node-index correspondence
  between the two raw graphs; the correspondence is validated by shape probes).
- Parity reference: the `*_noint8` ONNX under onnxruntime with the in-graph noise
  replaced by a graph input (the harness in the branch history), checked on the repo
  check sentences with matched noise (exact), then statistically (WER/UTMOS) with free
  noise.

### Phonon voices (second distillation family)

The nine Phonon voices (bryony, edwin, everly, hadley, hugh, maeve, miles, trevor,
wren; engine "pv") are distilled from gradium/phonon-31m-en. They share the
interface, the 178-symbol tokenizer (the embedding is byte-identical to Heart's) and
the frontend, but the internals differ from the v2f family:

- **Text side**: same transformer and WaveNet blocks (identical widths), but no
  prosody MLP — the decoder consumes the token-level pre-projection norm output
  (256-dim). The duration head is a scalar 192→1 projection: `exp`, `/speed`,
  `round`, clipped at 1 — in **half-frame** units, and the frame count is the number
  of global token-boundary pairs, `(sum(d)+1)/2`, so a pair may straddle a token
  boundary. The frame-level BiLSTM output additionally passes through an
  InstanceNorm + LeakyReLU on the frame path.
- **Decoder front**: the v2g gup stage's structural twin (front convs with the
  residual on the *pre-norm* BiLSTM output, two-path 2x upsample), but the
  upsampled stream feeds two scalar heads (a gated log-energy and a mean), the
  position encoding is a closed-form linear phase, and a new **content path** runs
  token features → 256→128 projection → per-frame gather → concat with the timing,
  position and scalar channels (139 total) → 1x1 conv → BiLSTM → a second
  4-block WaveNet stack.
- **Trunk + head**: 322-channel residual blocks with a content-noise modulation
  branch, then the familiar ConvNeXt head family — 160×4 blocks for eight voices,
  **256×6 for edwin** (widths inferred from weight shapes; edwin also anonymizes
  its initializer names independently, so it carries its own name map), and the
  head output widens 642 → 962.
- **Vocoder**: a generator-style iSTFT vocoder (~520 nodes carved from
  `head_out`/`head_scalar`/`energy`/`trunk_out` plus noise) rather than the Heart
  F0-driven source-filter. The excitation noise is **four Gaussian streams**
  (content `(2,2,38,8F+1)`, per-sample `600F`, and 76-/75-band `(2,{76,75},4F+1)`),
  not the Heart uniform table rows. One `prog_phonon` program serves all nine
  voices (edwin's cone is structurally identical to the others; only the boundary
  tensor names differ), selected by the `dec.content.mod.weight` marker.
- **Parity reference**: unlike Heart there is no `*_noint8` twin; the unpacker
  keeps the in-graph quantize ops, so the *packed* graph under onnxruntime is the
  reference and clean-vs-packed is bit-identical (verified for all nine voices).
- **Per-voice post-processing**: the converter embeds the upstream `voices.json`
  subset (`gain_db` and the join coefficients) in the runtime sidecar; the session
  applies `gain_db` and then the upstream soft knee (above |0.9|: bend toward 1.0 via
  `0.9 + 0.1·tanh((|y|−0.9)/0.1)`). The inter-sentence `join_rule` ships in the
  sidecar but is **not applied**: the upstream reference (`web/pv/flow.mjs`) is
  unavailable and its silence threshold cannot be reconstructed, so Phonon
  sentences concatenate exactly as Heart's.
- **Quality sweep** (whisper large-v3-turbo, seed 42): all nine voices
  synthesize intelligibly; the four G2P stress sentences aggregate 9.6-15.4%
  WER per voice (Heart scores 17.8% on the same set) and the lighthouse passage
  is clean apart from the usual transcriber normalization artifacts.

### v2g (structurally distinct Heart variant)

v2g keeps the text-side transformer, the ConvNeXt head and the vocoder math but
replaces the frame-expansion/upsample stage and drops two normalizations:

- **Text side**: same transformer + WaveNet blocks, but no length-regulator BiLSTM
  and no `ts.wnet.out_norm`; the frame graph is skipped and the decoder gathers the
  *token-level* MLP features (512) and the last WaveNet block's pre-conv norm
  output directly.
- **Decoder**: a new frame-expansion + upsampler (1x1 gfront over the 259-channel
  concat, four depthwise-dilated bottleneck blocks, two-path 2x upsample to 48ch),
  an F0 head pair (the `dec.scalar1.proj` width differs: 48 vs 96), and a **norm-free
  trunk** (concat → affine → LeakyReLU → convs → residual; no InstanceNorm, no
  affine2). The trunk conv shapes are v2f-identical.
- **Vocoder**: same source-filter math, but only 4 band-bin branches (lacks
  `bin76_3`/`bin75_1`/`bin75_2`). The export's anonymized names are unrelated to
  v2f's, so the vocoder generator carves the `head_out → waveform` cone at a
  different boundary (`u4/s2/nz_u/sZ` instead of `sr/q5/nz_u/rm`; the boundary
  tensors are the same math under different names) and emits a second program
  table set; `Vocoder::Impl` selects it via the `dec.gfront.weight` marker.
- **Variant detection** everywhere uses an unambiguous marker weight
  (`dec.gfront.weight` present ⇒ v2g), never the manifest variant string.
- **Converter**: v2g carries its own semantic name map
  (`tools/gguf/mesm_tts/mesm_tts_v2g_map.py`, 232 tensors) because a name
  translation from v2f is not safe (see the map's header comment for how it was
  derived).

## Quantized packages

The converter takes `--type orig|f16|q8_0` (default `orig`). All non-`orig`
types only change weight *storage*: the session loads tensors through
`require_f32`, which dequantizes at load, so the session math — and its parity
against the `*_noint8` graphs — is untouched.

- **f16** (v2f 8.7 MB vs 17.4 MB; Phonon 12.0 MB vs 23.8 MB): every tensor
  converted **except the band-bin tensors carrying the sine-bank angular
  frequencies in rad/s** (up to ~75 400, past f16's finite maximum 65 504) —
  `voc.bin75_0`/`voc.bin76_2` for Heart, and four of Phonon's differently
  split bins (`voc.bin76_0`, `voc.bin75_4/8/9`). Converting them yields
  infinities that saturate the waveform; the converter keeps them f32 and
  rejects any other out-of-range tensor up front.
- **q8_0** (v2f 10.3 MB): the framework quantizes rank-2 `*.weight` tensors
  whose rows divide the block size — the linear stack (transformer, MLP,
  WaveNet FFNs, ConvNeXt pointwise). The rank-3 packed convolutions and the
  vocoder matrices stay f32, which caps the compression at ~1.7x.
- **No Q4 package**: under that same policy Q4_K needs row lengths divisible by
  256, which qualifies only 7 text-side tensors — the resulting file is *larger*
  than q8_0 with no quality gain. Quantizing the packed convolutions would need
  a framework-level policy change and is future work.

The Phonon voices carry q8_0 and f16 packages too (q8_0: 16.3 MB vs 23.8 MB
fp32, edwin 18.8 vs 31.2 — the rank-3 packed convolutions stay f32, same
cap; f16: 12.0 MB, edwin 15.7). Their check sentences transcribe clean for
both types, with fp32-matching frame counts everywhere except hugh's q8_0,
which flips one frame — the same perturbation class as Heart.

Verified (whisper large-v3-turbo, seed 42): all six Heart quantized packages
(3 variants x f16/q8_0) are statistically indistinguishable from their fp32
references — lighthouse passage 0–1.96% WER (fp32: 0%), stress sentences
13.5–15.4% (fp32: 15.4%; the residual words are the known espeak/whisper
artifacts, identical across types), and matching durations. The strict
stage-trace parity suites are exact-math assertions and apply to the fp32
reference only.

Runtime cost is unaffected by the weight type (dequantization happens once at
load; the graphs and the vocoder interpreter run f32 regardless), so the
packages are a disk/memory-footprint choice, not a speed choice.

## Speed

Ryzen 7 5800X, 8 threads, Release build, seed 42, the five-sentence bench set
(lighthouse passage through "Hello.", ~34-37 s of audio per config). Mean
realtime factor (higher is better):

| variant | CPU | Vulkan |
|---|---:|---:|
| Heart v2f (fp32) | 15.1x | 13.3x |
| Heart v2f_lite | 14.3x | — |
| Heart v2g | 16.5x | — |
| Phonon (all 9 voices, fp32) | 9.5-10.1x | 9.1-9.3x |

The Phonon voices are ~1.5x slower than Heart despite only ~1.4x the parameters:
the generator vocoder's interpreter cone is larger than Heart's source-filter
path, and it dominates. The Vulkan backend is again no help — the graphs are
small and fragmented and the vocoder interpreter is CPU-pinned — so the CPU
number is the one that matters. All variants synthesize comfortably faster
than realtime on ordinary CPUs.

## Tensor name plan

GGUF tensors carry semantic names (`ts.loop.qkv.weight`, `dec.blocks.2.conv1.weight`,
`voc.band76.weight`, ...); the full source-name map lives in
`tools/gguf/mesm_tts/mesm_tts_convert.py` and every conversion records it in an
embedded `mesm_conversion.json` sidecar (same pattern as chotu). The converter
validates that the pinned `*_noint8` source matches by SHA-256, unpacks it with
`tools/gguf/mesm_tts_unpack.py`, fails on any unmapped meaningful tensor, and keeps the
in-graph noise-ladder constants (`nz_*`) and the materialized 2048x64 noise table
(`voc.noise_table`) as-is. Small structural constants (reshape/pad/slice indices, GELU
and clip scalars) are not stored; the port hard-codes them.