#!/usr/bin/env python3
"""Convert Earshot 2 VAD weights and frontend tables to safetensors.

Earshot (https://github.com/pykeio/earshot, MIT OR Apache-2.0) embeds its
network as ``src/predictor/weights.bin`` and its Hann window, mel tables and
sigmoid table as literal tables in ``src/filters.rs``. This script copies them
into one safetensors file so the C++ port uses the exact upstream values. The
FFT twiddle factors are not literals upstream: ``src/preprocess/twiddles.rs``
computes them at compile time, and this script repeats that computation step by
step in IEEE double precision, so the stored values are the same bits.

Usage:
    python tools/gguf/earshot2_vad_weights_prepare.py \
        --output assets/framework/models/earshot2_vad/earshot2_vad.safetensors

By default the sources are downloaded from the pinned upstream tag. Pass
``--source <earshot checkout>`` to use a local checkout instead. Both files must
have the pinned SHA-256; ``--allow-unpinned`` converts other sources and marks
the output as such. The output is byte-for-byte deterministic. Only the Python
standard library is needed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
import sys
import urllib.request
from pathlib import Path

UPSTREAM_TAG = "2.0.0"
UPSTREAM_RAW = "https://raw.githubusercontent.com/pykeio/earshot/{tag}/{path}"
WEIGHTS_PATH = "src/predictor/weights.bin"
FILTERS_PATH = "src/filters.rs"
WEIGHTS_SHA256 = "f9ffd251e93f31ec5570d234cb32a094035fb571bae81d382e52f286cfcb34fb"
FILTERS_SHA256 = "f01e912e35a9fab46816c89108b9340d01359bd0dfb61badfe06f91bc427ad98"
WEIGHTS_BYTES = 19322

# weights.bin is 272 little-endian Q15 int16 values followed by 18778 Q7 int8
# values. Offsets are in elements of each block, as in src/predictor/mod.rs.
Q15_COUNT = 272
Q15_LAYOUT = [
    ("norm_weight", [40], 0),
    ("norm_bias", [40], 40),
    ("rnn1_rate", [32], 80),
    ("rnn1_h0", [64], 112),
    ("rnn2_rate", [32], 176),
    ("rnn2_h0", [64], 208),
]
Q7_LAYOUT = [
    ("layer1_kernel", [3, 3], 0),
    ("layer1_weight", [16], 9),
    ("layer1_bias", [16], 25),
    ("layer2_kernel", [3, 16], 41),
    ("layer2_weight", [16, 16], 89),
    ("layer2_bias", [16], 345),
    ("layer3_kernel", [3, 16], 361),
    ("layer3_weight", [16, 16], 409),
    ("rnn1_weight", [64, 80], 665),
    ("rnn1_gate", [32, 80], 5785),
    ("rnn1_u", [64], 8345),
    ("rnn2_weight", [64, 64], 8409),
    ("rnn2_gate", [32, 64], 12505),
    ("rnn2_u", [64], 14553),
    ("head1_weight", [128, 32], 14617),
    ("head1_bias", [32], 18713),
    ("head2_weight", [32], 18745),
    ("head2_bias", [1], 18777),
]
N_MELS = 40
WINDOW_SIZE = 768
N_PACKED = WINDOW_SIZE // 2
N_BINS = N_PACKED + 1
SIGMOID_SIZE = 177

# (name, K, M) for twiddles::<K, M>() in src/preprocess/twiddles.rs.
TWIDDLES = [
    ("fft_radix8", 7, 48),
    ("fft_radix4_48", 3, 12),
    ("fft_radix4_12", 3, 3),
    ("fft_unpack", 1, N_PACKED),
]


def read_source(source: Path | None, rel: str) -> bytes:
    if source is not None:
        return (source / rel).read_bytes()
    url = UPSTREAM_RAW.format(tag=UPSTREAM_TAG, path=rel)
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def parse_table(text: str, name: str, element: str, count: int) -> list[str]:
    match = re.search(rf"{name}:\s*\[{element};\s*{count}\]\s*=\s*\[(.*?)\];", text, re.S)
    if match is None:
        raise ValueError(f"filters.rs does not contain the expected {name} table")
    items = [item.strip() for item in match.group(1).replace("\n", " ").split(",") if item.strip()]
    if len(items) != count:
        raise ValueError(f"expected {count} values in {name}, found {len(items)}")
    return items


def const_sin_cos(x: float) -> tuple[float, float]:
    """twiddles.rs const_sin_cos: a 20-term Taylor series, in the same order."""
    x = math.fmod(x, 2.0 * math.pi)
    if x >= math.pi:
        x -= 2.0 * math.pi
    elif x < -math.pi:
        x += 2.0 * math.pi
    sin = 0.0
    cos = 0.0
    term_sin = x
    term_cos = 1.0
    for i in range(20):
        sin += term_sin
        cos += term_cos
        term_sin *= -x * x / float((2 * i + 2) * (2 * i + 3))
        term_cos *= -x * x / float((2 * i + 1) * (2 * i + 2))
    return sin, cos


def twiddles(k_count: int, m_count: int) -> tuple[list[float], list[float]]:
    """exp(-2 pi i p (k + 1) / (M (K + 1))) as [K, M] real and imaginary parts."""
    re_part = [0.0] * (k_count * m_count)
    im_part = [0.0] * (k_count * m_count)
    for p in range(m_count):
        for k in range(k_count):
            sin, cos = const_sin_cos(-2.0 * math.pi * float(p * (k + 1)) / float(m_count * (k_count + 1)))
            re_part[k * m_count + p] = cos
            im_part[k * m_count + p] = sin
    return re_part, im_part


def pack(dtype: str, values) -> bytes:
    code = {"F32": "f", "I32": "i"}[dtype]
    return struct.pack(f"<{len(values)}{code}", *values)


def build_tensors(weights: bytes, filters_text: str) -> list[tuple[str, str, list[int], bytes]]:
    if len(weights) != WEIGHTS_BYTES:
        raise ValueError(f"weights.bin has {len(weights)} bytes, expected {WEIGHTS_BYTES}")
    q7 = weights[Q15_COUNT * 2:]
    if sum(math.prod(shape) for _, shape, _ in Q15_LAYOUT) != Q15_COUNT:
        raise ValueError("Q15 layout does not cover the int16 block")
    if sum(math.prod(shape) for _, shape, _ in Q7_LAYOUT) != len(q7):
        raise ValueError("Q7 layout does not cover the int8 block")
    tensors = []
    for name, shape, offset in Q15_LAYOUT:
        tensors.append((name, "I16", shape, weights[offset * 2:(offset + math.prod(shape)) * 2]))
    for name, shape, offset in Q7_LAYOUT:
        tensors.append((name, "I8", shape, q7[offset:offset + math.prod(shape)]))

    segments = [int(item) for item in parse_table(filters_text, "MEL_SEGMENTS", "u16", N_MELS + 2)]
    if segments != sorted(segments) or segments[0] < 0 or segments[-1] > N_BINS:
        raise ValueError("MEL_SEGMENTS is not an ascending list of FFT bins")
    rise = [float(item) for item in parse_table(filters_text, "MEL_RISE_FLOAT", "f32", N_BINS)]
    hann = [float(item) for item in parse_table(filters_text, "HANN_WINDOW_FLOAT", "f32", WINDOW_SIZE)]
    sigmoid = [int(item) for item in parse_table(filters_text, "SIGMOID_TABLE", "u16", SIGMOID_SIZE)]
    tensors.append(("mel_segments", "I32", [N_MELS + 2], pack("I32", segments)))
    tensors.append(("mel_rise", "F32", [N_BINS], pack("F32", rise)))
    # Planar: the window for even samples, then the window for odd samples.
    tensors.append(("hann_window", "F32", [2, N_PACKED], pack("F32", hann)))
    tensors.append(("sigmoid_table", "I32", [SIGMOID_SIZE], pack("I32", sigmoid)))
    for name, k_count, m_count in TWIDDLES:
        re_part, im_part = twiddles(k_count, m_count)
        tensors.append((f"{name}_re", "F32", [k_count, m_count], pack("F32", re_part)))
        tensors.append((f"{name}_im", "F32", [k_count, m_count], pack("F32", im_part)))
    return tensors


def write_safetensors(path: Path, tensors, metadata: dict[str, str]) -> None:
    header: dict[str, object] = {"__metadata__": metadata}
    blobs = []
    offset = 0
    for name, dtype, shape, data in sorted(tensors, key=lambda item: item[0]):
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(data)]}
        blobs.append(data)
        offset += len(data)
    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    header_bytes += b" " * ((8 - len(header_bytes) % 8) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        for blob in blobs:
            handle.write(blob)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, help="Local earshot checkout (default: download the pinned tag)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-unpinned", action="store_true",
                        help=f"Convert sources that differ from the pinned {UPSTREAM_TAG} files")
    args = parser.parse_args()

    weights = read_source(args.source, WEIGHTS_PATH)
    filters = read_source(args.source, FILTERS_PATH)
    digest = hashlib.sha256(weights).hexdigest()
    changed = [path for path, got, pinned in ((WEIGHTS_PATH, digest, WEIGHTS_SHA256),
                                              (FILTERS_PATH, hashlib.sha256(filters).hexdigest(), FILTERS_SHA256))
               if got != pinned]
    if changed:
        what = f"{' and '.join(changed)} {'differs' if len(changed) == 1 else 'differ'} from the pinned {UPSTREAM_TAG} sources"
        if not args.allow_unpinned:
            print(f"error: {what}; pass --allow-unpinned to convert them anyway", file=sys.stderr)
            return 1
        print(f"warning: {what}", file=sys.stderr)
    tensors = build_tensors(weights, filters.decode("utf-8"))
    write_safetensors(
        args.output,
        tensors,
        {
            "format": "pt",
            "source": "https://github.com/pykeio/earshot",
            "source_version": UPSTREAM_TAG if not changed else f"{UPSTREAM_TAG}+unpinned",
            "source_weights_sha256": digest,
            "license": "MIT OR Apache-2.0",
        },
    )
    print(f"wrote {args.output} ({args.output.stat().st_size} bytes, {len(tensors)} tensors)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())