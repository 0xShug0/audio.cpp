# DBS reference comparison

Both backbones are compared with the original PyTorch implementation at
`JusperLee/Dynamic-Band-Splitting`, revision
`ff526463a58ee0278e7bd05c4b8bce112b743e34`.

Install that repository and its dependencies in the model environment. Download
`JusperLee/DBS-BSRNN-DnR` and `JusperLee/DBS-TIGER-DnR`, then convert them using
`tools/gguf/dbs/dbs_convert.py`. Generated weights, WAVs and numerical dumps are
external inputs/outputs, not repository fixtures.

The original TIGER repository provides a real 60-second cinematic mixture at
`https://raw.githubusercontent.com/JusperLee/TIGER/main/test/test_mixture_466.wav`.
It contains speech, music and effects at 44.1 kHz. The commands also accept any
user-supplied 44.1 kHz audio; no machine-specific checkpoint path is required.

```bash
python tests/dbs/reference.py --variant tiger \
  --model-dir /path/to/DBS-TIGER-DnR --audio mixture.wav \
  --output-dir /path/to/python-stems --backend cuda --threads 8 \
  --log /path/to/python.log

build/debug/bin/audiocpp_cli --task sep --family dbs \
  --model /path/to/dbs-tiger-dnr-f32.gguf --audio mixture.wav \
  --backend cuda --threads 8 --out-dir /path/to/cpp-stems --log
```

Repeat with `--variant bsrnn` and its corresponding checkpoint. Compare every
stem's complete waveform, sample rate and length. The sum of the three outputs
should reconstruct the downmixed input within numerical error. The reference
runs upstream's `separate(..., mode="chunked")`, retaining its short-input,
zero-padding and uniform overlap-add behavior.

For lifecycle validation, compare reused-session output with fresh-session
output after both a repeated request and a change between an unpadded short
input and a multiwindow input. These cover the fixed graph reuse and exact-shape
rebuild paths; changing prompts or seeds would not exercise another path.

```bash
python tests/dbs/lifecycle.py --server build/debug/bin/audiocpp_server \
  --model /path/to/dbs-tiger-dnr-f32.gguf --variant tiger \
  --audio mixture.wav --backend cuda --out /path/to/lifecycle-results
```

The sequence is A, A, B at the same length, the full recording, then A again.
One additional B request in a fresh session checks that same-shape replacement
matches a clean session. All server runs enable logging.
