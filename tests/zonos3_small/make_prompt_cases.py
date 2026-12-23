#!/usr/bin/env python3
"""Cases for tests/zonos3_small/prompt_test.cpp and tests/zonos3_small/chat_test.cpp (prompt_cases.json).

Runs the ZONOS3-Small runtime's pure-Python modules (``zonos3.prompt``, ``zonos3.program``, ``zonos3.tags``,
``zonos3.tokenizer``, ``zonos3.config``) and records their results:

- prompt rows (``build_rows`` / ``shear``), the text masks, tag normalization, pause / quote / chunk helpers;
- generation programs (AudioOnce, TurnsTTS, TextOnce) replayed on scripted sampled rows, with their controls, events
  and queued rows after every step;
- tokenizer-dependent prompts (``chat_text_ids``, ``tts``, ``asr``, ``asr_instructions``, ``StreamDecoder``) with a
  synthetic byte-level tokenizer (every byte one id; stored as ``tokenizer_json``) for the unit test, and with the
  checkpoint tokenizer (section ``chat``) for the model test;
- the host sampler: a NumPy transcription of the ``zonos3/kernels/sample.py`` docstring on generated logits (only draws
  whose float32 and float64 decisions agree with a margin are kept), and the ``Uniforms`` stream (mt19937).

Requirements: Python 3.10+, torch (CPU), numpy, and a checkout of the ZONOS3-Small runtime
(https://github.com/Zyphra/ZONOS3-Small at commit 99ff37c7be173d4f408ccf70aa843b8043643475) on PYTHONPATH; only its
pure-Python modules are imported. The checkpoint tokenizer is the ``tokenizer.json`` of a converted artifact (the same
file from step 235400 to 307900). The fixture records the runtime commit and the tokenizer's sha256 under ``source``.

Example:
  PYTHONPATH=../ZONOS3-Small python tests/zonos3_small/make_prompt_cases.py \\
      --tokenizer ZONOS3-Small/zonos3/tokenizer.json --out tests/zonos3_small/prompt_cases.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from zonos3 import config, program, prompt, tags
from zonos3.tokenizer import SuperBPE, StreamDecoder, bytes_to_unicode

N_CB = 10
LATENT_DIM = 16  # any width: prompt rows do not depend on it
MASK = (1 << 64) - 1
RUNTIME_COMMIT = "99ff37c7be173d4f408ccf70aa843b8043643475"  # the Zyphra/ZONOS3-Small checkout on PYTHONPATH


# ------------------------------------------------------------------------------------------------ helpers
def synthetic_tokenizer() -> tuple[SuperBPE, str]:
    """Byte-level tokenizer: id 0/1 the added tokens, id 2 + b the byte b, and one merge (bytes 01 02, id 258) that
    no case text holds, since a GGUF vocabulary needs merges."""
    symbols = bytes_to_unicode()
    vocab = {"<|endoftext|>": 0, "<|pad|>": 1, **{symbols[b]: 2 + b for b in range(256)}}
    merge = [symbols[1], symbols[2]]
    vocab[merge[0] + merge[1]] = 258
    doc = {"model": {"type": "BPE", "vocab": vocab, "merges": [merge]},
           "added_tokens": [{"id": 0, "content": "<|endoftext|>"}, {"id": 1, "content": "<|pad|>"}]}
    return SuperBPE(vocab, [merge]), json.dumps(doc, ensure_ascii=False, separators=(",", ":"))


def codes(rng: np.random.Generator, frames: int) -> torch.Tensor:
    return torch.from_numpy(rng.integers(0, 4096, size=(frames, N_CB)).astype(np.int64))


def latents(frames: int) -> torch.Tensor:
    """Wave-encoder latents of a context segment; the rows depend only on the frame count."""
    return torch.zeros(frames, LATENT_DIM)


def flat(t) -> list[int]:
    return [int(v) for v in torch.as_tensor(t).reshape(-1).tolist()]


def rows_record(rows: prompt.Rows) -> dict:
    return {"tokens": flat(rows.tokens), "ctx": [[s.row, s.rows, s.x, len(s.codes)] for s in rows.ctx]}


def ranges(mask: torch.Tensor) -> list[list[int]]:
    out, ids = [], mask.nonzero().flatten().tolist()
    for i in ids:
        if out and out[-1][1] == i:
            out[-1][1] = i + 1
        else:
            out.append([i, i + 1])
    return out


def program_kind(p) -> str:
    return {program.AudioOnce: "audio_once", program.TurnsTTS: "turns", program.TextOnce: "text_once"}[type(p)]


def prompt_record(p: prompt.Prompt) -> dict:
    rec = rows_record(prompt.build_rows(p.ops))
    rec.update(cut=p.cut, program=program_kind(p.program))
    if not isinstance(p.program, program.TextOnce):
        rec["max_rows"] = p.program.max_rows
    return rec


def events_record(events) -> dict:
    out = {"frames": [], "text": "", "finished": None}
    for e in events:
        if isinstance(e, program.Frames):
            out["frames"] += flat(e.codes)
        elif isinstance(e, program.TextDelta):
            out["text"] += e.text
        else:
            out["finished"] = e.reason
    return out


def run_audio(prog, rng: random.Random, p_eoa: float) -> list[dict]:
    """Drives an audio program as the engine does, with random sampled rows (EOA only where allowed)."""
    steps = []
    while prog.mode is program.Mode.AUDIO:
        force, allow = prog.audio_controls()
        row = [rng.randrange(4096) for _ in range(N_CB)]
        for c in range(N_CB):
            if allow[c] and rng.random() < p_eoa:
                row[c] = program.EOA
            if force[c] >= 0:
                row[c] = int(force[c])
        step = {"row": row, "force": flat(force), "allow": [int(a) for a in allow.tolist()]}
        step.update(events_record(prog.on_audio(torch.tensor(row))))
        step["pending"] = [flat(r) for r in prog.pending]
        prog.pending.clear()
        steps.append(step)
    return steps


def run_text(prog, ids: list[int]) -> list[dict]:
    steps = []
    for i in ids:
        if prog.mode is not program.Mode.TEXT:
            break
        step = {"id": i}
        step.update(events_record(prog.on_text(i)))
        step["pending"] = [flat(r) for r in prog.pending]
        prog.pending.clear()
        steps.append(step)
    return steps


def try_record(fn):
    try:
        return fn()
    except (ValueError, KeyError):
        return {"error": True}


# ------------------------------------------------------------------------------------------------ sampler reference
def splitmix(seed: int, i: int) -> int:
    z = (seed * (1 << 20) + i + 0x9E3779B97F4A7C15) & MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


def gen_logits(seed: int, n: int, coarse: bool) -> np.ndarray:
    """Generated soft-capped logits (also computed by the C++ test): [-12, 12] in steps of 1e-3, or 9 levels."""
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        z = splitmix(seed, i)
        out[i] = np.float32((z % 9 - 4) * 1.5) if coarse else np.float32((z % 24001 - 12000) / 1000.0)
    return out


def draw(x: np.ndarray, temperature: float, top_k: int, top_p: float, u: float, dtype) -> tuple[int, float]:
    """Steps 4-5 of the sample.py docstring on masked/penalized logits x; returns (id, decision margin)."""
    if temperature <= 0:
        return int(np.argmax(x)), 1.0
    y = (x / np.float32(max(temperature, 1e-8))).astype(np.float32)
    k = min(top_k if top_k > 0 else 128, 128, len(y))
    order = sorted(range(len(y)), key=lambda i: (-float(y[i]), i))[:k]
    vals = np.array([y[i] for i in order], dtype=dtype)
    e = [dtype(np.exp(v - vals[0])) for v in vals]
    denom = dtype(0)
    for v in e:
        denom = dtype(denom + v)
    probs, cum, kept, margin = [], dtype(0), dtype(0), 1.0
    for q, v in enumerate(e):
        p = dtype(v / denom)
        cum = dtype(cum + p)
        before = dtype(cum - p)
        if q and p > 1e-4:  # a flip of a smaller candidate moves the draw by less than the draw margin
            margin = min(margin, abs(float(before) - top_p))
        keep = q == 0 or before <= dtype(top_p)
        probs.append(p if keep else dtype(0))
        kept = dtype(kept + probs[-1])
    target = dtype(dtype(u) * kept)
    run, last = dtype(0), 0
    for q, p in enumerate(probs):
        run = dtype(run + p)
        if p > 0:
            margin = min(margin, abs(float(run) - float(target)))
            last = q
    run = dtype(0)
    for q, p in enumerate(probs):
        run = dtype(run + p)
        if p > 0 and run > target:
            return order[q], margin
    return order[last], margin


def robust_draw(x, temperature, top_k, top_p, rng: random.Random) -> tuple[float, int]:
    for _ in range(100):
        u = float(np.float32(rng.random()))
        a, m32 = draw(x, temperature, top_k, top_p, u, np.float32)
        b, m64 = draw(x, temperature, top_k, top_p, u, np.float64)
        if a == b and min(m32, m64) > 1e-4:
            return u, a
    raise RuntimeError("no draw clear of the rounding margins: change the case")


def audio_sampler_cases(rng: random.Random) -> list[dict]:
    out = []
    settings = [(0.75, 80, 0.69, 2.4), (1.0, 0, 1.0, 1.0), (0.0, 80, 0.69, 2.4), (0.5, 5, 0.9, 1.5)]
    for case, (t, k, p, rep) in enumerate(settings):
        seed = 100 + case
        logits = gen_logits(seed, N_CB * 4098, coarse=case == 3).reshape(N_CB, 4098)
        # window rows built from each column's best codes, so that the penalty changes the draw
        window = []
        for r in range(100):
            row = [int(np.argsort(-logits[c, :4096], kind="stable")[rng.randrange(12)]) for c in range(N_CB)]
            if r % 17 == 0:
                row[rng.randrange(6)] = rng.choice([4096, 4097])
            window.append(row)
        recent = window[-96:]
        force = [-1] * N_CB
        force[7] = 1234
        allow = [int(c % 3 != 0) for c in range(N_CB)]
        u, expected = [], []
        for c in range(N_CB):
            if force[c] >= 0:
                u.append(0.5)
                expected.append(force[c])
                continue
            x = logits[c].copy()
            x[4097] = -np.inf
            if not allow[c]:
                x[4096] = -np.inf
            if c < 6:
                for code in dict.fromkeys(row[c] for row in recent):
                    if code < 4096:
                        v = logits[c, code]
                        x[code] = np.float32(v / np.float32(rep)) if v > 0 else np.float32(v * np.float32(rep))
            uc, pick = robust_draw(x, t, k, p, rng)
            u.append(uc)
            expected.append(pick)
        out.append({"seed": seed, "coarse": case == 3, "sampling": [t, k, p, rep], "window": window,
                    "force": force, "allow": allow, "u": u, "out": expected})
    return out


def text_sampler_cases(rng: random.Random) -> list[dict]:
    out = []
    for case, (t, k, p, mask, force) in enumerate([(0.0, 0, 1.0, "PLAIN", -1), (0.8, 0, 0.9, "TRANSCRIPT", -1),
                                                   (1.2, 40, 0.5, "RAW", -1), (0.7, 0, 1.0, None, -1),
                                                   (0.7, 0, 1.0, "PLAIN", 41000)]):
        seed = 200 + case
        x = gen_logits(seed, program.TEXT_VOCAB, coarse=False)
        if mask is not None:
            x = np.where(program.text_mask(mask).numpy(), x, np.float32(-np.inf)).astype(np.float32)
        if force >= 0:
            u, pick = 0.5, force
        else:
            u, pick = robust_draw(x, t, k, p, rng)
        out.append({"seed": seed, "sampling": [t, k, p], "mask": mask or "NONE", "force": force, "u": u,
                    "out": pick})
    return out


def column_cases(rng: random.Random) -> list[dict]:
    out = []
    for case, (n, coarse, t, k, p) in enumerate([(4098, True, 0.75, 3, 1.0), (4098, True, 0.0, 0, 1.0),
                                                 (4098, False, 1.0, 200, 0.95), (300, True, 2.0, 0, 0.3),
                                                 (50, False, 0.3, 10, 0.69), (4098, True, 1.5, 128, 0.99)]):
        seed = 300 + case
        x = gen_logits(seed, n, coarse)
        u, pick = robust_draw(x, t, k, p, rng)
        out.append({"seed": seed, "n": n, "coarse": coarse, "sampling": [t, k, p], "u": u, "out": pick})
    return out


def mt19937(seed: int, n: int) -> list[int]:
    mt = [seed & 0xFFFFFFFF]
    for i in range(1, 624):
        mt.append((1812433253 * (mt[-1] ^ (mt[-1] >> 30)) + i) & 0xFFFFFFFF)
    out, index = [], 624
    while len(out) < n:
        if index >= 624:
            for i in range(624):
                y = (mt[i] & 0x80000000) | (mt[(i + 1) % 624] & 0x7FFFFFFF)
                mt[i] = mt[(i + 397) % 624] ^ (y >> 1) ^ (0x9908B0DF if y & 1 else 0)
            index = 0
        y = mt[index]
        index += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        y ^= y >> 18
        out.append(y)
    return out


# ------------------------------------------------------------------------------------------------ cases
TAG_INPUTS = [
    "", "plain text", "  padded  ", "a\x01b\x07c\rd\u200be\ufeff\ue000f\u00adg\x85h\u202ai\x1cj",
    "[Speaker 1] hi", "[SPEAKER_2] x", "[Speaker:3] y", "[speaker_4] z", "[speaker5] w", "[Speaker12] v",
    "[Speaker 123] u", "[Speaker \u0661] arabic digit", "[SPEAKER] t",
    "<spk: 3> hi", "<spk:12>there", "[SPEAKER A] hi", "[Speaker_B] hey", "[Speaker AB] no",
    "**Host:** Hello", "  **Guest Name:**   reply\n**Other:** x", "word**X:**word", "**Name: x:** y",
    "**a name that is much longer than forty characters in total:** x", "**:** z", "line\n\t**Host:**\tok",
    "<|en|> hello <|transcribe|>", "a<|notimestamps|>b", "<||>", "<|" + "x" * 41 + "|>",
    "<ruby>漢<rt>かん</rt></ruby>字", "<rかん>漢</r>字", "x<rp>(</rp>y", "<rt>unclosed", "<r a>b",
    "気<き>に入<い>って", "a<き>b", "々<くり>返", "字<" + "か" * 13 + ">",
    "<b>bold</b> and <i>it</i>", "word<br>word", "<font color=red>x</font>", "<span style='a'>y</span>",
    "<s1>x</s1>", "<@user.name>hi", "<STRONG>X</STRONG>", "a</>b", "<br/>", "<p class=\"x\">para</p>",
    "<div>中文</div>中文", "<center>", "<b =x>y", "<SIZE=3>big", "<ſpan>long s", "<\u0130>dotted", "<i x<y>",
    "<laugh>", "<Laughing>", "< laughs >", "<hestitation>", "<unintelligable>", "<unintelligble speech>",
    "<hesitaton>", "<um> yes", "<mhm>", "<Uh-Huh>", "<mouth sound>", "<door slams shut>", "<😀>", "<123>",
    "<x>", "<some 5 words>", "a<icon>b", "word<3>word", "<笑い>", "<ワラ>", "<one two three four five>",
    "<a-b's>", "<" + "y" * 61 + ">", "<\u0130NHALE>", "<KI\u1e9e>", "<smack>",
    "［笑］", "【拍手】", "［注］", "【音楽】", "【news】", "［］", "【a【b】",
    "*[laughs]*", "**[sighs]**", "this is **bold** text", "***", "**unterminated", "*[x]", "[y]*",
    "**[Door Slams]**", "*" * 3 + "[a]" + "*",
    "[FF00AA]text", "[ff00aa11]", "[12345]", "[123456789]", "x[ABCDEF]y",
    "[laughs]", "[LAUGHING]", "[door slams]", "[Door slams]", "retard[s]", "[ ]", "[]", "a[ ]b",
    "[Illustration: a cat]", "[speaker 1] hi", "[speaker:1] hi", "[backchannel:speaker:2]", "[pause:0.5]",
    "[pause]", "[music playing]", "[ab]", "[applause] [cheering]", "[gelächter]", "[СМЕХ]", "[KI\u1e9e]",
    "[straße]", "[\u00dftest]", "[ﬁx it]", "[one two three four five]", "[don't stop]", "[a1b]", "[_x]",
    "[" + "z" * 81 + "]", "[\u01c5ab]", "[ébranlement]", "[laugh] [Laughs] [inaudible]", "[*]",
    "a   b\t\tc\u3000\u3000d", "\r\nline", "x\u3000y", "[speaker 1][speaker 12]", "[speaker \u0662]",
]

PAUSE_TEXTS = ["a [pause:0.2] b", "a [pause:0.5] b", "a [pause:0.2s]  b [pause:0.1]", "[pause:0.3]",
               "x\t[pause:0.1]\t y", "[pause:\u0661.\u0665] arabic", "no tags", "a [pause:0.34999] b",
               "  lead [pause:0.1]  ", "[speaker:1] [pause:0.2] hi", "[pause:3.] [pause:.5] [pause:0.2.1]"]

QUOTES = ["“Hello”", "„Hallo“", "«Bonjour»", "‹a›", "「你好」", "『x』", "‘q’", '"x"', '"', "“unclosed",
          "  “ spaced ”  ", "no quote", "", "「a」b", "“”", "「", "  plain  "]

CHUNK_TEXTS = ["", "a", "hello world", "x" * 3000, "你好", "😀😀", "x" * 1997, "x" * 1996]

CHAT_TEXTS = ["Hello there.", "[speaker:1] Hi [speaker 2] yo", "[backchannel:speaker:3] mhm",
              "wait [pause:0.2] here [pause:0.8] now [pause:6s]", "[speaker:0] [speaker:17] [speaker:16]",
              "héllo 世界 🎉", "<|endoftext|>x<|pad|>", "[pause:1.5s][pause:2]", "", "[speaker:\u0663] x"]


def tts_cases(tok, rng: np.random.Generator) -> tuple[list[dict], list[int], list[int]]:
    v = [latents(5), latents(3), latents(4)]
    h = codes(rng, 2)
    specs = [
        dict(text="Hello there.", voices=[], instructions=None),
        dict(text="Hi.", voices=[(0, "Ref words.")], instructions=["Speak slowly.", ""], max_frames=120),
        dict(text="Hi again.", voices=[(2, None)], instructions=None, x_tts=4),
        dict(text="[speaker:2] Hi. [speaker:1] Hello.", voices=[(0, None), (1, "")], instructions=None,
             history=[("[speaker:2] earlier", 2, True), ("plain", 1, False)]),
        dict(text="[speaker:1] Hi there. [pause:1.2] More. [speaker:2] Yes [pause:0.2] ok.",
             voices=[(0, None), (1, None)], instructions=None),
        dict(text="Hello [pause:0.8] world", voices=[], instructions=None),
        dict(text="Hello world", voices=[], instructions=None, pauses=True, max_frames=0),
        dict(text="Hi [speaker:1] there [pause:1]", voices=[(0, None)], instructions=None),
        dict(text="[speaker 3] a [backchannel:speaker:1] b [speaker:2] c", voices=[(0, None), (1, "t"), (2, None)],
             instructions=None),
        dict(text="[speaker:20] hi [pause:1] x", voices=[], instructions=None),
        dict(text="[speaker:2] a [pause:1] [speaker:1] b", voices=[(0, None), (1, None)], instructions=None,
             pauses=True, max_frames=30, history=[("old", 1, False)]),
        dict(text="[speaker:1] solo [pause:2]", voices=[(0, None), (1, None), (2, None)], instructions=None,
             history=[("[speaker:3] x", 2, False)]),
        dict(text="[speaker:1] a [speaker:2]", voices=[], instructions=None, pauses=True),
    ]
    out = []
    for spec in specs:
        voices = [prompt.Reference(v[i], t) for i, t in spec["voices"]]
        history = [prompt.HistoryTurn(t, s, h if a else None) for t, s, a in spec.get("history", [])]
        rec = {"text": spec["text"], "voices": [[i, t or ""] for i, t in spec["voices"]],
               "instructions": spec["instructions"] or [], "pauses": spec.get("pauses", False),
               "history": [[t, s, int(a)] for t, s, a in spec.get("history", [])],
               "max_frames": spec.get("max_frames"), "x_tts": spec.get("x_tts", prompt.X_TTS)}
        rec.update(try_record(lambda: prompt_record(prompt.tts(
            tok, spec["text"], voices, spec["instructions"], spec.get("pauses", False), history,
            spec.get("max_frames"), x_tts=spec.get("x_tts", prompt.X_TTS)))))
        out.append(rec)
    return out, [len(x) for x in v], flat(h)


def asr_instruction_cases(tok, long_words: str, cjk: str) -> list[dict]:
    specs = [([], True, "", False), (["Transcribe verbatim."], False, long_words, False),
             ([], False, cjk, True), (["x"], True, "", True), (["y" * 300], False, "", False),
             (["z" * 240], False, "some context words here", False), ([], False, "  spaced \n\t words  ", False),
             (["Mixed."], True, "English then 中文混合的上下文 and more words", False)]
    out = []
    for instructions, labels, context, pauses in specs:
        rec = {"instructions": instructions, "speaker_labels": labels, "context": context, "pauses": pauses}
        try:
            rec["out"] = prompt.asr_instructions(tok, instructions, labels, context, pauses)
        except ValueError:
            rec["out"] = None
        out.append(rec)
    return out


def asr_cases(tok) -> tuple[list[dict], int]:
    a = latents(13)
    out = []
    for instructions, pauses, x_user in [([], False, 4), (["Label each speaker turn as [speaker:k].", "Be exact."], True, 4),
                                         ([], False, 8)]:
        rec = {"instructions": instructions, "pauses": pauses, "x_user": x_user}
        rec.update(prompt_record(prompt.asr(tok, a, instructions, pauses, 77, x_user=x_user)))
        out.append(rec)
    return out, len(a)


def stream_cases(tok, texts_ids: list[list[int]]) -> list[dict]:
    out = []
    for ids in texts_ids:
        d = StreamDecoder(tok)
        out.append({"ids": ids, "deltas": [d.push(i) for i in ids], "flush": d.flush()})
    return out


def byte_ids(data: bytes) -> list[int]:
    return [config.BPE_OFFSET + 2 + b for b in data]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokenizer", type=Path, required=True, help="checkpoint tokenizer.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    prng = random.Random(0)
    tok, tokenizer_json = synthetic_tokenizer()
    cases: dict = {
        "source": {
            "generator": "tests/zonos3_small/make_prompt_cases.py",
            "runtime": f"https://github.com/Zyphra/ZONOS3-Small/tree/{RUNTIME_COMMIT}",
            "tokenizer_sha256": hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
        },
        "tokenizer_json": tokenizer_json,
    }

    # build_rows / shear
    c3, c5 = codes(rng, 3), codes(rng, 5)
    row_specs = [
        [prompt.Text((1, 2, 3))],
        [prompt.Text((40964, 40969)), prompt.Ctx(latents(5), 2), prompt.Text((40968,)), prompt.Span(c3, True)],
        [prompt.Ctx(latents(9), 8), prompt.Span(c3, False), prompt.Text((7,))],
        [prompt.Span(c5, False), prompt.Ctx(latents(3), 2), prompt.Ctx(latents(9), 2)],
        [prompt.Text((40964, 40970)), prompt.Ctx(latents(7), 4), prompt.Text((40966,))],
    ]

    def op_record(op) -> list:
        if isinstance(op, prompt.Text):
            return ["t", list(op.ids)]
        if isinstance(op, prompt.Ctx):
            return ["l", int(op.codes.shape[0]), int(op.codes.shape[1]), op.x]
        return ["s", flat(op.codes), int(op.closed)]

    cases["rows"] = [{"ops": [op_record(o) for o in ops], **rows_record(prompt.build_rows(ops))} for ops in row_specs]
    cases["rows_too_long"] = {"ops": [op_record(o) for o in row_specs[1]],
                              "max_rows": prompt.count_rows(row_specs[1]) - 1}
    cases["shear"] = [{"codes": flat(c), "closed": int(cl), "out": flat(prompt.shear(c, cl))}
                      for c in (c3, codes(rng, 1)) for cl in (True, False)]

    # programs
    progs = []
    for max_frames, prefix, p_eoa in [(12, 0, 0.05), (6, 0, 0.0), (8, 4, 0.04), (1, 0, 0.0), (30, 0, 0.3),
                                      (5, 2, 0.5)]:
        pre = codes(rng, prefix) if prefix else None
        p = program.AudioOnce(max_frames, pre)
        progs.append({"kind": "audio_once", "max_frames": max_frames, "prefix": flat(pre) if prefix else [],
                      "max_rows": p.max_rows, "steps": run_audio(p, prng, p_eoa)})
    for turns, max_frames, p_eoa in [([(1, "Hi there."), (2, "Yes [pause:1] ok."), (1, "Bye.")], None, 0.08),
                                     ([(2, "One two three."), (1, "Four.")], 7, 0.02),
                                     ([(1, "A."), (3, "B.")], 40, 0.06)]:
        p = program.TurnsTTS(tok, turns, max_frames)
        progs.append({"kind": "turns", "turns": [list(t) for t in turns], "max_frames": max_frames,
                      "max_rows": p.max_rows, "steps": run_audio(p, prng, p_eoa)})
    text = "héllo 世界 🎉".encode()
    for mask, stop, max_tokens, ids in [
            ("TRANSCRIPT", config.END, 100, byte_ids(text[:5]) + [40976, 41015] + byte_ids(text[5:]) + [config.END]),
            ("RAW", config.EOS, 9, byte_ids(text)),
            ("PLAIN", config.END, 4, byte_ids("世界".encode())),
            ("PLAIN", config.END, 50, [config.END])]:
        p = program.TextOnce(tok, mask, stop, max_tokens)
        progs.append({"kind": "text_once", "mask": mask, "stop": stop, "max_tokens": max_tokens,
                      "steps": run_text(p, ids)})
    cases["programs"] = progs
    cases["masks"] = {name: ranges(program.text_mask(name)) for name in program.MASK_NAMES}

    # text helpers
    cases["tags"] = [[t, tags.normalize(t)] for t in TAG_INPUTS]
    cases["pause_bucket"] = [[x, config.pause_bucket(x) or 0]
                             for x in (0.0, 0.34, 0.349999999, 0.35, 0.5, 0.64999, 0.65, 1.0, 2.0, 4.99, 5.0, 10.0)]
    cases["pause_surface"] = [config.pause_surface(k) for k in range(1, 11)]
    cases["drop_short_pauses"] = [[t, prompt.drop_short_pauses(t)] for t in PAUSE_TEXTS]
    cases["drop_enclosing_quote"] = [[t, prompt.drop_enclosing_quote(t)] for t in QUOTES]
    cases["chunk_max_frames"] = [[t, program.chunk_max_frames(t)] for t in CHUNK_TEXTS]
    cases["translate"] = prompt.TRANSLATE_INSTRUCTION.format(language="German")

    # synthetic-tokenizer prompts
    long_words = " ".join(f"word{i}" for i in range(400))
    cjk = "我们今天讨论的是语音合成技术。" * 30
    cases["chat_ids"] = [[t, tok.chat_text_ids(t)] for t in CHAT_TEXTS]
    cases["tts"], cases["voice_frames"], cases["history_codes"] = tts_cases(tok, rng)
    cases["asr"], cases["asr_frames"] = asr_cases(tok)
    cases["asr_instructions"] = asr_instruction_cases(tok, long_words, cjk)
    cases["stream"] = stream_cases(tok, [
        byte_ids(text) + [40975, 41012, 40996, 40964, 3],
        byte_ids(b"ab\xe4\xb8") + [40990] + byte_ids(b"\xff\xfe x \xf0\x9f\x8e"),
        byte_ids(b"\xe4") + byte_ids(b"\xb8\x96") + [2, 0, 41021],
        byte_ids(b"\x80\x80\x80\x80\xc3"),
        [4, 5] + byte_ids(b"z"),
    ])

    # sampler
    cases["sampler"] = {"audio": audio_sampler_cases(prng), "text": text_sampler_cases(prng),
                        "column": column_cases(prng)}
    cases["uniforms"] = {"seed": 1234, "values": [(v >> 8) * 2.0 ** -24 for v in mt19937(1234, 22)]}

    # checkpoint tokenizer
    real = SuperBPE.load(args.tokenizer)
    zh = "今天天气很好，我们去公园散步吧！🎉 Ünïcödé café."
    cases["chat"] = {
        "text_ids": [[t, real.text_ids(t)] for t in ("Hello there.", zh, "  spaced   out\n\nlines 12345", "")],
        "chat_ids": [[t, real.chat_text_ids(t)] for t in CHAT_TEXTS + [zh + " [pause:1] [speaker:2] ok"]],
        "token_bytes": [[i, real.tokens[i].hex()] for i in (0, 1, 2, 100, 1000, 40000, real.vocab_size - 1)],
        "vocab_size": real.vocab_size,
        "asr_instructions": asr_instruction_cases(real, long_words, cjk),
        "stream": stream_cases(real, [real.text_ids(zh) + [40976, 41015] + real.text_ids(zh[::-1]) + [40967]]),
    }
    chat = cases["chat"]
    chat["tts"], chat["voice_frames"], chat["history_codes"] = tts_cases(real, np.random.default_rng(1))

    args.out.write_text(json.dumps(cases, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"wrote {args.out} ({args.out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
