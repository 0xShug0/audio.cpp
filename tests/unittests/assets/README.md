# Test reference fixtures

These compact fixtures are independent correctness oracles, not a collection of
example recordings. General audio inputs live in `assets/resources/` and the
licensed audio/transcript corpus in `assets/asr_validation/`.

- `tokenizers/tokenizer-1.model`: SentencePiece model for tokenizer unit checks.
  It is the tokenizer of the English PocketTTS model, which the PocketTTS text
  chunking test also uses.
- `tokenizers/script-marks-char.model`: a 43-piece SentencePiece character model
  with the identity normalizer, in which the sentence marks `。！？।؟` are pieces
  of their own, as in the Gradium Phonon tokenizers. The Gradium Phonon chunking
  checks in the PocketTTS text chunking test use it. Trained with the Python
  `sentencepiece` package from these four lines:
  `SentencePieceTrainer.train(input=..., model_type='char', vocab_size=60, hard_vocab_limit=False, character_coverage=1.0, bos_id=-1, eos_id=-1, normalization_rule_name='identity')`

  ```text
  一 二 。 三 四 。 五 六 ！ 七 八 ？
  क ख । ग घ । च छ ।
  ا ب ؟ ت ث ؟ ج ح .
  one two. three four! five six?
  ```
- `index_tts_tn_corpus.tsv`: text-normalization input/expected-output cases.
- `earshot_vad/upstream_reference.json`: per-frame scores and segment boundaries
  from the pinned Rust reference in `tests/earshot_vad/reference_rs`. Each entry
  identifies a shared WAV and its SHA-256. Regenerate from that reference when
  changing an input; never use the C++ detector to populate expected scores.
- `framework/audio_utilities/`: input and expected-output tensors for FlashSR,
  GTCRN, RNNoise and ZipEnhancer checks. The reference preparation scripts are
  under `tests/audio_utilities/`; runtime weights remain under
  `assets/framework/audio_utilities/`.
- `metal_im2col/`: source identity/provenance for the Metal regression check.

Generate silence, deterministic noise and format variants during test setup.
Changing a recorded input requires regenerating its independent expectations;
changing only a path while retaining identical bytes does not.
