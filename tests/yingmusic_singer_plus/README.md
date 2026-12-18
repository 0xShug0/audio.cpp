# YingMusic-Singer-Plus model checks

These are checkpoint-dependent model checks, gated by `ENGINE_BUILD_MODEL_TESTS`. They are not unit tests and do not store checkpoint tensors or generated fixtures in the repository.

Build `yingmusic_singer_plus_components` in the Debug build. Prepare a native checkpoint using `tools/gguf/yingmusic_singer_plus_convert.py`. Install upstream dependencies in the Python environment and generate independent controls from an unmodified upstream checkout:

```bash
python tests/yingmusic_singer_plus/reference.py \
  --upstream /path/to/YingMusic-Singer-Plus --source /path/to/official-checkpoint \
  --reference-audio reference.wav --melody-audio melody.wav \
  --reference-text 'Reference lyrics' --text 'Target lyrics' \
  --output /tmp/yingmusic-python.wav --component-reference /tmp/yingmusic-reference.safetensors --log

build/debug/bin/yingmusic_singer_plus_components \
  --model /path/to/prepared-model/model.safetensors \
  --reference /tmp/yingmusic-reference.safetensors --mode step --backend cuda \
  --log --log-file /tmp/yingmusic-step.log
```

Other component modes: `melody`, `frontend` (spectral frontend and teacher), `conditioning`, `codec`, `codec_encode`, `codec_posterior`, and `denoise`. The default control is original F32 weights. `conditioning` checks exact repeated reuse. Add `--mandarin-text` when generating controls to enable `mandarin`, which checks polyphone logits and A/A and A/B/A reuse.

The full 32-step `denoise` comparison can accumulate drift below the strict 0.99999 cosine gate despite the first-step and isolated components passing. Report that result explicitly; do not weaken the gate or tune precision to hide it. Ordinary output quality requires complete audio checks separately.

For tokenization, supply `--frontend-inputs /path/to/text-list.json` to the Python reference. The input list can also contain timed cases with `lines`, `start_frames` and `frames`; these compare the model-local timed frontend against upstream’s sentence aligner. Its JSON output contains upstream token IDs. Pass that output as `--cases`, with `--mode text_cases --vocabulary /path/to/prepared-model/phone_vocab.json`, to the component binary. It compares complete token sequences exactly. The regular `--reference` fixture remains required by the component executable.

Run each backend separately. For end-to-end lifecycle, compare a repeated deterministic request after a different-length request and after server model unload/reload. Compare the resulting audio, not just successful teardown.

Run the same component with `--cases tests/yingmusic_singer_plus/mandarin_cases.json`
to check potential complements, numbers, calendar dates and trailing or repeated 不.
The first 31 cases use upstream token IDs. The last three use the packaged
phone vocabulary to preserve every character. Upstream drops standalone 不 in these positions, which can also
shift the polyphone prediction for 重庆.
