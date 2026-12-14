"""Print the reference literals used by test_duration.cpp.

Mirrors Irodori-TTS 671c62b: build_duration_token_layout and scope_token_pairs
(irodori_tts/duration_units.py) on synthetic token ids, and the target length
rules of InferenceRuntime._predicted_target_length / _manual_target_length
(irodori_tts/inference_runtime.py). Needs the Irodori-TTS package and torch; no
checkpoint.

    python tests/irodori_tts_v5/generate_duration_reference.py
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import torch

from irodori_tts.duration_predictor import DurationPredictor
from irodori_tts.duration_units import bracket_code, build_duration_token_layout, scope_token_pairs

SAMPLE_RATE = 48000
HOP_LENGTH = 1920

# Token strings of a synthetic vocabulary; ids are list indices.
VOCAB = ["<s>", "a", "b", "[", "]", "[x", "y]", "]z", "[w]", "q[", "c", "]["]
SPECIAL_TOKENS = ["<slow>", "</slow>", "<soft>", "</soft>", "<x>"]
BASE = len(VOCAB)
SLOW, SLOW_END, SOFT, SOFT_END, LONE = (BASE + i for i in range(len(SPECIAL_TOKENS)))

ROWS = [
    [0, 1, 2, 1],
    [0, 3, 1, 4, 2],
    [0, 5, 1, 6, 2],
    [0, 8, 1, 7, 1],
    [0, 3, 1, 2],
    [0, 9, 1, 4, 3, 10, 4],
    [0, 3, 11, 1, 4],
    [0, SLOW, 1, 2, SLOW_END, 1],
    [0, SLOW, 1, SLOW, 2, SLOW_END, 1, SLOW_END, 2],
    [0, SLOW_END, 1, SLOW, 2, SOFT, 1, SLOW_END, 2, SOFT_END, 1],
    [0, SOFT, 3, 1, 4, SOFT_END, LONE, 1],
]


def layout_literals() -> None:
    codes = torch.tensor([bracket_code(token) for token in VOCAB + SPECIAL_TOKENS], dtype=torch.int8)
    pairs = scope_token_pairs(SPECIAL_TOKENS, BASE)
    print("// bracket codes of the vocabulary")
    print("    {" + ", ".join(str(int(c)) for c in codes) + "}")
    print("// scope pairs")
    print("    {" + ", ".join(f"{{{o}, {c}}}" for o, c in pairs) + "}")
    opens = torch.tensor([o for o, _ in pairs])
    closes = torch.tensor([c for _, c in pairs])
    print("// rows: ids, silent, unit, scope_source (tokens x pairs)")
    for row in ROWS:
        ids = torch.tensor([row])
        mask = torch.ones_like(ids, dtype=torch.bool)
        layout = build_duration_token_layout(
            ids, mask, bracket_codes=codes, scope_open_ids=opens, scope_close_ids=closes
        )
        fmt = lambda values: "{" + ", ".join(str(int(v)) for v in values) + "}"  # noqa: E731
        print(
            f"    {{{fmt(row)}, {fmt(layout.silent.tolist())}, {fmt(layout.unit.tolist())}, "
            f"{fmt(layout.scope_source.reshape(-1).tolist())}}},"
        )


def head_literals() -> None:
    """log1p(frames) of DurationPredictor.sum_token_frames with stand-in heads.

    The token value h_i is the token logit, the scope rate logit is
    0.5 * h_i - 0.2 and a bracket unit's logit is 0.3 * mean(h) - 1.
    """
    codes = torch.tensor([bracket_code(token) for token in VOCAB + SPECIAL_TOKENS], dtype=torch.int8)
    pairs = scope_token_pairs(SPECIAL_TOKENS, BASE)
    opens = torch.tensor([o for o, _ in pairs])
    closes = torch.tensor([c for _, c in pairs])
    identity = lambda x: x  # noqa: E731
    heads = SimpleNamespace(
        token_out_norm=identity,
        token_out_proj=identity,
        scope_rate_norm=identity,
        scope_rate_out_proj=lambda x: 0.5 * x - 0.2,
        unit_out_norm=identity,
        unit_out_proj=lambda x: 0.3 * x - 1.0,
    )
    print("// head: row index, h values -> log1p(frames)")
    for index, values in (
        (0, [0.5, 1.0, -2.0, 3.0]),
        (5, [0.1, 2.0, -1.0, 0.7, 1.5, -0.3, 0.9]),
        (8, [0.0, 4.0, 1.0, 5.0, 0.5, -3.0, 2.0, 6.0, 1.0]),
        (9, [0.2, 1.0, 0.4, 2.0, -0.5, 9.0, 1.2, -1.0, 0.8, 3.0, 0.6]),
        (10, [1.0, 2.0, 0.3, -0.7, 1.1, 0.4, 0.9, 2.2]),
    ):
        row = ROWS[index]
        ids = torch.tensor([row])
        mask = torch.ones_like(ids, dtype=torch.bool)
        layout = build_duration_token_layout(
            ids, mask, bracket_codes=codes, scope_open_ids=opens, scope_close_ids=closes
        )
        h = torch.tensor(values, dtype=torch.float32)[:, None]
        rows = torch.zeros(len(values), dtype=torch.long)
        total, _ = DurationPredictor.sum_token_frames(heads, h, rows, 1, layout)
        log_frames = torch.log1p(total.clamp_min(0.0))[0].item()
        print(f"    {{{index}, {{{', '.join(repr(v) for v in values)}}}, {log_frames!r}F}},")


def predicted_length(frames, scale, min_seconds, max_seconds):
    frames = torch.tensor([frames], dtype=torch.float32).mean().item()
    max_samples = math.floor(max_seconds * SAMPLE_RATE)
    min_frames = max(1, math.ceil(min_seconds * SAMPLE_RATE / HOP_LENGTH))
    max_frames = max(1, max_samples // HOP_LENGTH)
    target_frames = int(round(frames * scale))
    target_frames = max(min_frames, min(max_frames, target_frames))
    return target_frames, min(int(target_frames * HOP_LENGTH), max_samples)


def manual_length(seconds, min_seconds, max_seconds):
    clamped = min(max_seconds, max(min_seconds, seconds))
    target_samples = max(1, int(clamped * SAMPLE_RATE))
    return math.ceil(target_samples / HOP_LENGTH), target_samples


def length_literals() -> None:
    print("// predicted: frames, scale, min_seconds, max_seconds -> frames, samples")
    for case in (
        (20.5, 1.0, 0.5, 60.0),
        (21.5, 1.0, 0.5, 60.0),
        (40.0, 1.3, 0.5, 60.0),
        (3.0, 1.0, 0.5, 60.0),
        (2000.0, 1.0, 0.5, 60.0),
        (100.0, 1.0, 0.5, 2.01),
        (5.0, 1.0, 0.5, 0.51),
        (31.25, 0.8, 0.5, 58.8),
    ):
        print(f"    {{{', '.join(repr(v) for v in case)}, {', '.join(map(str, predicted_length(*case)))}}},")
    print("// manual: seconds, min_seconds, max_seconds -> frames, samples")
    for case in ((2.5, 0.5, 60.0), (0.1, 0.5, 60.0), (75.0, 0.5, 60.0), (1.234567, 0.5, 60.0)):
        print(f"    {{{', '.join(repr(v) for v in case)}, {', '.join(map(str, manual_length(*case)))}}},")


if __name__ == "__main__":
    layout_literals()
    head_literals()
    length_literals()
