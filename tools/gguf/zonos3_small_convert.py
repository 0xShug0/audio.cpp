#!/usr/bin/env python3
"""Convert a ZONOS3-Small artifact directory into the GGUF files audio.cpp loads.

Input: the converted artifact directory of Zyphra/ZONOS3-Small (the `zonos3/` folder of the
Hugging Face repository; artifact format `zonos3-1`, the `format` metadata of every safetensors file):

    config.json                  model dimensions (`model`), `step`, `name`
    tokenizer.json               byte-level BPE tokenizer (embedded as metadata)
    lm_dense.safetensors         embeddings, AttnRes queries, heads, mixers, routers
    lm_experts_bf16.safetensors  routed experts in BF16 (used when present), else
    lm_experts_q8.safetensors    routed experts as I8 + per-row F32 scales
    refcomp.safetensors          reference compressor (dequantizer + encoder)
    wave_encoder.safetensors     wave encoder of context audio (named by config.json model.wave_encoder)

Outputs in --out-dir:

    backbone-<experts>.gguf  architecture `zonos3_small`: the language model
    refcomp.gguf             architecture `zonos3_refcomp`: the reference compressor's encoder and projections (its
                             codec-code dequantizer is not used: context audio goes through the wave encoder)
    wave-encoder.gguf        architecture `zonos3_wave_encoder`: 44.1 kHz audio -> 15 Hz latents, F32 weights plus
                             its 44.1 -> 44.16 kHz resampling kernel

The codec decoder is the ZONOS3-Mini zac.gguf.

Validated with the step-307900 artifact written by `python -m zonos3.convert` of
https://github.com/Zyphra/ZONOS3-Small at commit 99ff37c7be173d4f408ccf70aa843b8043643475.

Requirements: pip install numpy gguf

Examples (run from the repository root):

    python tools/gguf/zonos3_small_convert.py --artifact ZONOS3-Small/zonos3 \\
        --out-dir models/ZONOS3-Small-GGUF --model-spec model_specs/zonos3_small.json
    python tools/gguf/zonos3_small_convert.py --artifact ZONOS3-Small/zonos3 \\
        --out-dir models/ZONOS3-Small-GGUF --only backbone --experts q4_0 --model-spec model_specs/zonos3_small.json
    # first 8 layers only, for parity debugging
    python tools/gguf/zonos3_small_convert.py --artifact ZONOS3-Small/zonos3 \\
        --out-dir /tmp/ZONOS3-Small-GGUF-L8 --only backbone --max-layers 8

Tensor data is streamed: tensor infos are written first, then worker processes
read row blocks of the memory-mapped sources, quantize them and write them in
place, so the model is never held in memory. q8 expert sources are dequantized
(q * scale per row) before re-quantization. Every output is written to
`<name>.part` and renamed when complete.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import re
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    import gguf
except ImportError:  # pragma: no cover - guidance path
    gguf = None  # reported in main(), so --help still works without it

ARCH = "zonos3_small"
REFCOMP_ARCH = "zonos3_refcomp"
WAVE_ARCH = "zonos3_wave_encoder"
ARTIFACT_FORMAT = "zonos3-1"

# Chat format v1 constants of the upstream tokenizer (zonos3/config.py, zonos3/prompt.py).
CHAT_FORMAT = 1
BOS = 2
EOS = 3
BPE_OFFSET = 4
# Constants of the upstream modules that config.json does not carry.
QK_NORM_EPS = 1e-6
WAVE_LN_EPS = 1e-5  # zonos3/wave_encoder.py LAYER_NORM_EPSILON
WAVE_ROPE_BASE = 10000.0  # zonos3/wave_encoder.py ROTATION_PERIOD

GGML_MAX_NAME = 64
CHUNK_ELEMENTS = 1 << 23  # elements per worker task

DENSE_TYPES = ("q8_0", "f16", "bf16")
EXPERT_TYPES = ("q8_0", "q4_0", "f16", "bf16")
FILE_TYPES = {
    "q8_0": "MOSTLY_Q8_0",
    "q4_0": "MOSTLY_Q4_0",
    "f16": "MOSTLY_F16",
    "bf16": "MOSTLY_BF16",
}
SOURCE_DTYPES = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32, "I8": np.int8}
FLOAT_DTYPES = ("BF16", "F16", "F32")


# ------------------------------------------------------------------------------------------- sources
class SafeTensors:
    """Header of a safetensors file plus positioned row reads (pread, not mmap: many processes mapping one large
    file on a network filesystem spend their time in page-table maintenance)."""

    def __init__(self, path: Path):
        self.path = path
        with open(path, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(n))
        self.metadata = header.pop("__metadata__", {})
        self.header = header
        self.base = 8 + n
        self._fd = -1

    def shape(self, name: str) -> tuple[int, ...]:
        return tuple(self.header[name]["shape"])

    def dtype(self, name: str) -> str:
        return self.header[name]["dtype"]

    def rows(self, name: str, width: int, begin: int, end: int) -> np.ndarray:
        """Rows [begin, end) of tensor `name` flattened to [-1, width], in the source dtype."""
        if self._fd < 0:
            self._fd = os.open(self.path, os.O_RDONLY)
        info = self.header[name]
        dtype = np.dtype(SOURCE_DTYPES[info["dtype"]])
        row = width * dtype.itemsize
        offset = self.base + info["data_offsets"][0] + begin * row
        data = bytearray((end - begin) * row)
        view = memoryview(data)
        while view:
            n = os.preadv(self._fd, [view], offset)
            if n == 0:
                raise EOFError(f"{self.path}: truncated tensor {name}")
            view, offset = view[n:], offset + n
        return np.frombuffer(data, dtype).reshape(end - begin, width)


def to_f32(values: np.ndarray) -> np.ndarray:
    if values.dtype == np.uint16:  # BF16 bit patterns
        return (values.astype(np.uint32) << 16).view(np.float32)
    return values.astype(np.float32)


@dataclass(frozen=True)
class Rows:
    """Rows of `width` values read from a source tensor flattened to [-1, width].

    Output row r reads source row (r // inner) * outer + offset + step * (r % inner); the identity is
    inner = outer = step = 1. `scale` names the per-row F32 scales of an I8 source (value = q * scale).
    """

    path: str
    name: str
    width: int
    inner: int = 1
    outer: int = 1
    offset: int = 0
    step: int = 1
    scale: str | None = None
    absolute: bool = False

    def read(self, source: SafeTensors, r0: int, r1: int) -> np.ndarray:
        if self.step == 1 and self.inner == self.outer:
            lo, hi, index = r0 + self.offset, r1 + self.offset, slice(None)
        else:
            r = np.arange(r0, r1)
            index = (r // self.inner) * self.outer + self.offset + self.step * (r % self.inner)
            lo, hi = int(index.min()), int(index.max()) + 1
            index -= lo
        values = to_f32(source.rows(self.name, self.width, lo, hi)[index])
        if self.scale is not None:
            values *= source.rows(self.scale, 1, lo, hi)[index]
        if self.absolute:
            np.abs(values, out=values)
        return values


@dataclass(frozen=True)
class Tensor:
    name: str
    shape: tuple[int, ...]  # row-major (PyTorch) order; ggml ne is reversed
    qtype: "gguf.GGMLQuantizationType"
    rows: Rows

    @property
    def n_rows(self) -> int:
        return int(np.prod(self.shape[:-1], dtype=np.int64))

    @property
    def row_bytes(self) -> int:
        block, size = gguf.GGML_QUANT_SIZES[self.qtype]
        if self.shape[-1] % block:
            raise ValueError(f"{self.name}: row of {self.shape[-1]} is not a multiple of the {self.qtype.name} block")
        return self.shape[-1] // block * size

    @property
    def nbytes(self) -> int:
        return self.n_rows * self.row_bytes


class Artifact:
    """The artifact directory: config, tokenizer and safetensors headers, with shape-checked tensor access."""

    def __init__(self, root: Path):
        self.root = root
        self.config = json.loads((root / "config.json").read_text(encoding="utf-8"))
        if self.config.get("format") != 1:
            raise ValueError(f"{root / 'config.json'}: unsupported artifact format {self.config.get('format')!r}")
        self.files: dict[str, SafeTensors] = {}
        self.used: set[tuple[str, str]] = set()

    def file(self, filename: str) -> SafeTensors:
        if filename not in self.files:
            source = SafeTensors(self.root / filename)
            if source.metadata.get("format") != ARTIFACT_FORMAT:
                raise ValueError(f"{source.path}: format {source.metadata.get('format')!r}, expected {ARTIFACT_FORMAT}")
            self.files[filename] = source
        return self.files[filename]

    def check(self, filename: str, name: str, shape: tuple[int, ...], dtypes=FLOAT_DTYPES) -> SafeTensors:
        source = self.file(filename)
        if name not in source.header:
            raise KeyError(f"{source.path}: missing tensor {name}")
        if source.shape(name) != tuple(shape) or source.dtype(name) not in dtypes:
            raise ValueError(f"{source.path}: {name} is {source.dtype(name)} {list(source.shape(name))}, "
                             f"expected {'|'.join(dtypes)} {list(shape)}")
        self.used.add((filename, name))
        return source

    def rows(self, filename: str, name: str, shape: tuple[int, ...], **select) -> Rows:
        source = self.check(filename, name, shape)
        return Rows(str(source.path), name, int(shape[-1]), **select)

    def unused(self, filename: str) -> list[str]:
        return [n for n in self.file(filename).header if (filename, n) not in self.used]


# ------------------------------------------------------------------------------------------- writing
_worker_sources: dict[str, SafeTensors] = {}
_worker_fd = -1


def _worker_init(path: str) -> None:
    global _worker_fd
    _worker_fd = os.open(path, os.O_WRONLY)


def _worker_run(task: tuple[Tensor, int, int, int]) -> int:
    tensor, r0, r1, offset = task
    source = _worker_sources.get(tensor.rows.path)
    if source is None:
        source = _worker_sources[tensor.rows.path] = SafeTensors(Path(tensor.rows.path))
    data = np.ascontiguousarray(gguf.quants.quantize(tensor.rows.read(source, r0, r1), tensor.qtype))
    view = memoryview(data).cast("B")
    while view:
        written = os.pwrite(_worker_fd, view, offset)
        view, offset = view[written:], offset + written
    return data.nbytes


def write_gguf(path: Path, arch: str, metadata, tensors: list[Tensor], threads: int) -> None:
    """Write metadata and tensor infos, then fill the tensor data in parallel; rename `<path>.part` when done."""
    for t in tensors:
        if len(t.name) >= GGML_MAX_NAME:
            raise ValueError(f"tensor name too long for ggml: {t.name}")
    part = path.with_name(path.name + ".part")
    writer = gguf.GGUFWriter(str(part), arch)
    metadata(writer)
    for t in tensors:
        writer.add_tensor_info(t.name, t.shape, np.dtype(np.float32), t.nbytes, raw_dtype=t.qtype)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    out = writer.fout[0]
    data_start = gguf.GGUFWriter.ggml_pad(out.tell(), writer.data_alignment)
    tasks = []
    offset = data_start
    for t in tensors:
        chunk = max(1, CHUNK_ELEMENTS // t.shape[-1])
        for r0 in range(0, t.n_rows, chunk):
            r1 = min(t.n_rows, r0 + chunk)
            tasks.append((t, r0, r1, offset + r0 * t.row_bytes))
        offset += gguf.GGUFWriter.ggml_pad(t.nbytes, writer.data_alignment)
    out.truncate(offset)
    writer.close()

    total = sum(t.nbytes for t in tensors)
    done, start, last = 0, time.monotonic(), 0.0
    print(f"{path.name}: {len(tensors)} tensors, {total / 2**30:.2f} GiB, {len(tasks)} tasks, {threads} workers",
          flush=True)
    with multiprocessing.Pool(threads, initializer=_worker_init, initargs=(str(part),)) as pool:
        for nbytes in pool.imap_unordered(_worker_run, tasks):
            done += nbytes
            now = time.monotonic() - start
            if now - last >= 30 or done == total:
                last = now
                print(f"  {done / 2**30:8.2f} / {total / 2**30:.2f} GiB  {now:7.1f} s", flush=True)
    if done != total or part.stat().st_size != offset:
        raise RuntimeError(f"{part}: wrote {done} of {total} tensor bytes")
    os.replace(part, path)
    print(f"wrote {path} in {time.monotonic() - start:.1f} s", flush=True)


# ------------------------------------------------------------------------------------------- backbone
@dataclass(frozen=True)
class Dims:
    n_layers: int
    dim: int
    head_dim: int
    n_heads: int
    n_kv_heads: int
    ffn_hidden: int
    n_experts: int
    topk: int
    expert_hidden: int
    latent: int
    moe_start: int
    n_codebooks: int
    codebook_size: int
    context_codebooks: int
    text_vocab: int
    gdn_qk_heads: int
    gdn_v_heads: int
    gdn_head_dim: int
    block_layers: int

    @classmethod
    def from_config(cls, m: dict) -> "Dims":
        """Model dimensions as derived by the upstream ModelConfig (zonos3/config.py)."""
        checks = {
            "attention_pattern": "gdn3_global1", "residual_type": "block_attnres", "gdn_split_ab": True,
            "embedding_norm": True, "qknorm": True, "qwen_gating_style": "headwise", "speaker_enabled": False,
            "moe_router_type": "linear", "rope_head_dim": None, "refcomp_encoder": "transformer",
            "use_xsa": False, "sliding_window": -1, "ffn_out_norm": False, "attn_out_norm": False,
        }
        for key, expected in checks.items():
            if m.get(key) != expected:
                raise ValueError(f"config model.{key} = {m.get(key)!r}, this converter supports {expected!r}")

        def rounded(value: float, multiple: int) -> int:
            return int(multiple * ((value + multiple - 1) // multiple))

        if m["gdn_inner_dim"] % m["gdn_head_dim"] or m["block_attnres_block_size"] % 2:
            raise ValueError("config: gdn_inner_dim / block_attnres_block_size are not whole multiples")
        return cls(
            n_layers=m["n_layers"], dim=m["dim"], head_dim=m["head_dim"], n_heads=m["n_heads"],
            n_kv_heads=m["n_kv_heads"],
            ffn_hidden=rounded(int(m["ffn_dim_multiplier"] * m["dim"]), m["multiple_of"]),
            n_experts=m["moe_n_experts"], topk=m["moe_router_topk"],
            expert_hidden=rounded(m["dim"] * m["moe_ffn_dim_multiplier"], m["moe_multiple_of"]),
            latent=max(1, int(round(m["dim"] * m["moe_alpha"]))), moe_start=m["moe_start_from_layer"],
            n_codebooks=m["n_codebooks"], codebook_size=m["codebook_size"],
            context_codebooks=m["context_codebooks"], text_vocab=m["text_vocab"],
            gdn_qk_heads=m["gdn_inner_dim"] // m["gdn_head_dim"], gdn_v_heads=m["gdn_v_heads"],
            gdn_head_dim=m["gdn_head_dim"], block_layers=m["block_attnres_block_size"] // 2,
        )

    @property
    def audio_vocab(self) -> int:
        return self.codebook_size + 2

    def is_gdn(self, layer: int) -> bool:
        return (layer + 1) % 4 != 0

    def is_moe(self, layer: int) -> bool:
        return layer >= self.moe_start and self.n_experts > 1


def backbone_tensors(art: Artifact, d: Dims, n_layers: int, dense_type, expert_type) -> tuple[list[Tensor], str]:
    F16, F32 = gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.F32
    D, L = d.dim, "lm_dense.safetensors"
    gdn_conv = (2 * d.gdn_qk_heads + d.gdn_v_heads) * d.gdn_head_dim
    gdn_value = d.gdn_v_heads * d.gdn_head_dim
    gdn_in = gdn_conv + gdn_value + 2 * d.gdn_v_heads
    attn_in = (d.n_heads + 2 * d.n_kv_heads) * d.head_dim + d.n_heads
    experts = "lm_experts_bf16.safetensors"
    source_experts = "bf16"
    if not (art.root / experts).is_file():
        experts, source_experts = "lm_experts_q8.safetensors", "q8"
    out: list[Tensor] = []

    def add(name: str, shape, qtype, rows: Rows) -> None:
        out.append(Tensor(name, tuple(int(s) for s in shape), qtype, rows))

    def plain(name: str, src: str, shape, qtype) -> None:
        add(name, shape, qtype, art.rows(L, src, shape))

    for c in range(d.context_codebooks):
        plain(f"audio_embd.{c}.weight", f"emb.audio{c}", (d.audio_vocab, D), F16)
    plain("text_embd.weight", "emb.text", (d.text_vocab + 1, D), F16)
    add("attnres_q.weight", (2 * n_layers + 1, D), F32, art.rows(L, "queries", (2 * d.n_layers + 1, D)))
    plain("output_norm.weight", "out_norm", (D,), F32)
    plain("output.weight", "head.audio", (d.n_codebooks * d.audio_vocab, D), dense_type)
    plain("output_text.weight", "head.text", (d.text_vocab, D), dense_type)

    conv_kernel = None
    for layer in range(n_layers):
        b, s = f"blk.{layer}.", f"l{layer}."
        plain(b + "attn_norm.weight", s + "attn_norm", (D,), F32)
        plain(b + "ffn_norm.weight", s + "ffn_norm", (D,), F32)
        if d.is_gdn(layer):
            kernel = art.file(L).shape(s + "conv")[-1]
            if conv_kernel not in (None, kernel):
                raise ValueError(f"{s}conv: kernel {kernel} differs from {conv_kernel}")
            conv_kernel = kernel
            plain(b + "gdn_in.weight", s + "gdn_in", (gdn_in, D), dense_type)
            plain(b + "gdn_conv.weight", s + "conv", (gdn_conv, kernel), F32)
            plain(b + "gdn_A_log", s + "A_log", (d.gdn_v_heads,), F32)
            plain(b + "gdn_dt_bias", s + "dt_bias", (d.gdn_v_heads,), F32)
            plain(b + "gdn_norm.weight", s + "out_weight", (d.gdn_head_dim,), F32)
            plain(b + "attn_output.weight", s + "wo", (D, gdn_value), dense_type)
        else:
            plain(b + "attn_in.weight", s + "attn_in", (attn_in, D), dense_type)
            plain(b + "attn_temp", s + "temp_abs", (d.n_heads,), F32)
            plain(b + "attn_output.weight", s + "wo", (D, d.n_heads * d.head_dim), dense_type)
        if not d.is_moe(layer):
            ffn_in, rows = (2 * d.ffn_hidden, D), {"inner": d.ffn_hidden, "outer": 2 * d.ffn_hidden, "step": 2}
            add(b + "ffn_up.weight", (d.ffn_hidden, D), dense_type, art.rows(L, s + "ffn_in", ffn_in, **rows))
            add(b + "ffn_gate.weight", (d.ffn_hidden, D), dense_type,
                art.rows(L, s + "ffn_in", ffn_in, offset=1, **rows))
            plain(b + "ffn_down.weight", s + "ffn_out", (D, d.ffn_hidden), dense_type)
            continue
        E, H, R = d.n_experts, d.expert_hidden, d.latent
        ffn_in = (R + E, D)
        add(b + "ffn_latent_down.weight", (R, D), dense_type, art.rows(L, s + "ffn_in", ffn_in))
        add(b + "router.weight", (E, D), F32, art.rows(L, s + "ffn_in", ffn_in, offset=R))
        plain(b + "router_bias", s + "router_bias", (E,), F32)
        plain(b + "ffn_latent_up.weight", s + "latent_up", (D, R), dense_type)
        for proj, shape, selections in (
            ("w13", (E, 2 * H, R), (("ffn_up_exps", 0), ("ffn_gate_exps", 1))),
            ("w2", (E, R, H), (("ffn_down_exps", None),)),
        ):
            name = s + proj
            if source_experts == "q8":
                art.check(experts, name + ".s", shape[:-1], ("F32",))
                source = art.check(experts, name + ".q", shape, ("I8",))
                base = Rows(str(source.path), name + ".q", shape[-1], scale=name + ".s")
            else:
                base = art.rows(experts, name, shape)
            for out_name, parity in selections:
                if parity is None:
                    add(b + out_name + ".weight", shape, expert_type, base)
                else:
                    rows = Rows(base.path, base.name, R, inner=H, outer=2 * H, offset=parity, step=2,
                                scale=base.scale)
                    add(b + out_name + ".weight", (E, H, R), expert_type, rows)

    def layer_of(name: str) -> int | None:
        match = re.match(r"l(\d+)\.", name)
        return int(match.group(1)) if match else None

    for filename in (L, experts):
        leftover = [n for n in art.unused(filename) if (layer_of(n) or 0) < n_layers]
        if leftover:
            raise ValueError(f"{art.root / filename}: unconverted tensors {leftover[:8]}")
    return out, source_experts


def convert_backbone(args, art: Artifact, out_path: Path) -> None:
    m = art.config["model"]
    d = Dims.from_config(m)
    n_layers = d.n_layers if args.max_layers is None else args.max_layers
    if not 1 <= n_layers <= d.n_layers:
        raise ValueError(f"--max-layers must be in 1..{d.n_layers}")
    qtype = {k: gguf.GGMLQuantizationType[k.upper()] for k in EXPERT_TYPES}
    tensors, source_experts = backbone_tensors(art, d, n_layers, qtype[args.dense], qtype[args.experts])
    tokenizer = (art.root / "tokenizer.json").read_text(encoding="utf-8")
    spec = load_model_spec_json(args.model_spec) if args.model_spec else None
    conv_kernel = next(t.shape[-1] for t in tensors if t.name.endswith("gdn_conv.weight"))
    step, name = int(art.config["step"]), str(art.config["name"])
    label = f"ZONOS3-Small step {step} experts {args.experts} dense {args.dense}"
    if n_layers != d.n_layers:
        label += f" first {n_layers} layers"

    def metadata(w: "gguf.GGUFWriter") -> None:
        w.add_name(label)
        w.add_file_type(gguf.LlamaFileType[FILE_TYPES[args.experts]])
        w.add_quantization_version(gguf.GGML_QUANT_VERSION)
        p = ARCH + "."
        for key, value in (
            ("block_count", n_layers), ("embedding_length", d.dim), ("head_dim", d.head_dim),
            ("attention.head_count", d.n_heads), ("attention.head_count_kv", d.n_kv_heads),
            ("feed_forward_length", d.ffn_hidden), ("expert_count", d.n_experts), ("expert_used_count", d.topk),
            ("expert_feed_forward_length", d.expert_hidden), ("expert_latent_length", d.latent),
            ("context_length", m["max_seqlen"]), ("n_codebooks", d.n_codebooks),
            ("codebook_size", d.codebook_size), ("audio_vocab", d.audio_vocab), ("eoa_id", m["eoa_id"]),
            ("audio_pad_id", m["audio_pad_id"]), ("text_vocab", d.text_vocab),
            ("context_codebooks", d.context_codebooks), ("gdn.head_count_k", d.gdn_qk_heads),
            ("gdn.head_count", d.gdn_v_heads), ("gdn.head_dim", d.gdn_head_dim), ("gdn.conv_kernel", conv_kernel),
            ("attnres.block_layers", d.block_layers), ("moe.start_layer", d.moe_start),
            ("chat_format", CHAT_FORMAT), ("tokenizer.offset", BPE_OFFSET), ("tokenizer.bos", BOS),
            ("tokenizer.eos", EOS), ("source.step", step),
        ):
            w.add_uint32(p + key, int(value))
        for key, value in (
            ("rope.freq_base", m["rope_theta"]), ("attention.layer_norm_rms_epsilon", m["norm_eps"]),
            ("attention.qk_norm_epsilon", QK_NORM_EPS), ("logit_softcap", m["loss_softcap"]),
        ):
            w.add_float32(p + key, float(value))
        for key, value in (
            ("attention.pattern", m["attention_pattern"]), ("residual.type", m["residual_type"]),
            ("tokenizer.json", tokenizer), ("source.name", name), ("source.experts", source_experts),
        ):
            w.add_string(p + key, value)
        if spec is not None:
            w.add_uint32("audiocpp.model_spec.version", 1)
            w.add_string("audiocpp.model_spec.family", ARCH)
            w.add_string("audiocpp.model_spec.json", spec)

    print(f"backbone: {n_layers}/{d.n_layers} layers, experts {source_experts} -> {args.experts}, "
          f"dense -> {args.dense}", flush=True)
    write_gguf(out_path, ARCH, metadata, tensors, args.threads)


def load_model_spec_json(path: str) -> str:
    text = Path(path).read_text(encoding="utf-8")
    spec = json.loads(text)
    if spec.get("family") != ARCH or spec.get("schema_version") != 1:
        raise ValueError(f"{path}: expected a schema_version 1 spec of family {ARCH!r}")
    return text


# ------------------------------------------------------------------------------------------- refcomp
def convert_refcomp(args, art: Artifact, out_path: Path) -> None:
    m, q = art.config["model"], art.config["dequantizer"]
    if q["latent_dim"] != m["refcomp_latent_dim"]:
        raise ValueError("config: dequantizer.latent_dim differs from model.refcomp_latent_dim")
    D, X, Z = m["dim"], m["refcomp_x"], m["refcomp_latent_dim"]
    C, hd = m["refcomp_enc_dim"], m["refcomp_enc_head_dim"]
    ff = m["refcomp_enc_ffn"] or 64 * ((int(2.75 * C) + 63) // 64)
    W, K = q["width"], q["kernel"]
    x_user = m.get("refcomp_x_asr") or X  # ModelConfig.x_user: frames per row of user / ASR audio
    if C % hd or not 1 <= m["refcomp_x_tts"] <= X or not 1 <= x_user <= X:
        raise ValueError("config: refcomp_enc_dim / refcomp_x / refcomp_x_tts / refcomp_x_asr are inconsistent")
    heads = C // hd
    expected = {
        "proj.weight": (D, X * Z), "proj.bias": (D,),
        "enc.in_norm.weight": (C,), "enc.w_in.weight": (C, Z), "enc.out_norm.weight": (C,),
        "enc.proj1.weight": (D, X * C), "enc.proj2.weight": (D, D),
        "deq.sem_codebook.weight": (q["codebook_size"], q["codebook_dim"]),
        "deq.sem_out.weight": (W, q["codebook_dim"]), "deq.sem_out.bias": (W,),
        "deq.head_out.weight": (Z, W), "deq.head_out.bias": (Z,),
    }
    for i in range(m["refcomp_enc_layers"]):
        p = f"enc.layers.{i}."
        expected |= {
            p + "attention_norm.weight": (C,), p + "ffn_norm.weight": (C,), p + "temp": (1, heads, 1),
            p + "wqkv.weight": (3 * C, C), p + "wo.weight": (C, C), p + "w13.weight": (2 * ff, C),
            p + "w2.weight": (C, ff),
        }
    for i in range(q["depth"]):
        p = f"deq.head.{i}."
        expected |= {
            p + "dwconv.weight": (W, 1, K), p + "dwconv.bias": (W,), p + "norm.weight": (W,), p + "norm.bias": (W,),
            p + "pwconv1.weight": (q["hidden"], W), p + "pwconv1.bias": (q["hidden"],),
            p + "pwconv2.weight": (W, q["hidden"]), p + "pwconv2.bias": (W,),
        }
    for i in range(q["n_residual"]):
        expected |= {
            f"deq.res_codebooks.{i}.weight": (q["codebook_size"], q["codebook_dim"]),
            f"deq.res_out.{i}.weight": (Z, q["codebook_dim"]), f"deq.res_out.{i}.bias": (Z,),
        }
    filename = "refcomp.safetensors"
    source = art.file(filename)
    if set(source.header) != set(expected):
        raise ValueError(f"{source.path}: tensor set differs: missing {sorted(set(expected) - set(source.header))}, "
                         f"unexpected {sorted(set(source.header) - set(expected))}")
    tensors = []
    for name in source.header:
        shape = expected[name]
        art.check(filename, name, shape)
        if name.startswith("deq."):  # the codec-code dequantizer: context audio goes through the wave encoder
            continue
        qtype = gguf.GGMLQuantizationType.F16 if source.dtype(name) != "F32" else gguf.GGMLQuantizationType.F32
        if name.endswith(".temp"):
            tensors.append(Tensor(name + "_abs", (heads,), qtype, Rows(str(source.path), name, heads, absolute=True)))
        else:
            tensors.append(Tensor(name, shape, qtype, Rows(str(source.path), name, shape[-1])))

    def metadata(w: "gguf.GGUFWriter") -> None:
        w.add_name(f"ZONOS3-Small refcomp step {int(art.config['step'])} f16")
        w.add_file_type(gguf.LlamaFileType.MOSTLY_F16)
        p = REFCOMP_ARCH + "."
        for key, value in (
            ("latent_dim", Z), ("enc.dim", C), ("enc.layers", m["refcomp_enc_layers"]), ("enc.head_dim", hd),
            ("enc.ff", ff), ("x", X), ("x_tts", m["refcomp_x_tts"]), ("x_user", x_user), ("out_dim", D),
        ):
            w.add_uint32(p + key, int(value))
        for key, value in (
            ("norm_eps", m["norm_eps"]), ("qk_norm_eps", QK_NORM_EPS), ("rope.freq_base", m["rope_theta"]),
        ):
            w.add_float32(p + key, float(value))

    write_gguf(out_path, REFCOMP_ARCH, metadata, tensors, args.threads)


# ------------------------------------------------------------------------------------------- wave encoder
def sinc_resample_kernel(orig_freq: int, new_freq: int, lowpass_filter_width: int, rolloff: float) -> np.ndarray:
    """``zonos3.audio.sinc_kernel`` (torchaudio's Hann-windowed sinc kernel) for reduced rates: float32
    [new_freq, 2 * width + orig_freq], computed in float64 where the reference does (its phase offsets j / new_freq
    are float32 quotients)."""
    base = min(orig_freq, new_freq) * rolloff
    width = math.ceil(lowpass_filter_width * orig_freq / base)
    idx = np.arange(-width, width + orig_freq, dtype=np.float64)[None, :] / orig_freq
    t = (np.arange(0, -new_freq, -1).astype(np.float32) / np.float32(new_freq)).astype(np.float64)[:, None] + idx
    t *= base
    t = np.clip(t, -lowpass_filter_width, lowpass_filter_width)
    window = np.cos(t * math.pi / lowpass_filter_width / 2) ** 2
    t *= math.pi
    with np.errstate(divide="ignore", invalid="ignore"):
        kernels = np.where(t == 0, 1.0, np.sin(t) / t)
    kernels *= window * (base / orig_freq)
    return kernels.astype(np.float32)


def convert_wave_encoder(args, art: Artifact, out_path: Path) -> None:
    m = art.config["model"]
    if not m.get("wave_encoder"):
        raise ValueError(f"{art.root / 'config.json'}: model.wave_encoder is not set; the checkpoint has no wave encoder")
    # Written by zonos3.wave_encoder.export_wave_encoder: F32 tensors, the layout JSON in its metadata (no artifact
    # format tag).
    source = SafeTensors(art.root / m["wave_encoder"])
    layout = json.loads(source.metadata["layout"])
    sr, isr = int(layout["sample_rate"]), int(layout["internal_sample_rate"])
    frame, iframe, patch = int(layout["frame_samples"]), int(layout["internal_frame_samples"]), int(layout["patch_samples"])
    gcd = math.gcd(sr, isr)
    orig, new = sr // gcd, isr // gcd
    kernel = sinc_resample_kernel(orig, new, int(layout["resample"]["lowpass_filter_width"]),
                                  float(layout["resample"]["rolloff"]))
    taps = kernel.shape[1]
    if (sr != 44100 or frame * isr != iframe * sr or frame % orig or iframe % new or frame // orig != iframe // new
            or iframe % patch or (taps - orig) // 2 > frame):
        raise ValueError(f"{source.path}: unsupported wave encoder sample layout {layout}")

    tensors: list[Tensor] = []
    used: set[str] = set()

    def add(gguf_name: str, name: str, shape: tuple[int, ...]) -> None:
        if name not in source.header:
            raise KeyError(f"{source.path}: missing tensor {name}")
        if source.shape(name) != shape or source.dtype(name) != "F32":
            raise ValueError(f"{source.path}: {name} is {source.dtype(name)} {list(source.shape(name))}, "
                             f"expected F32 {list(shape)}")
        used.add(name)
        tensors.append(Tensor(gguf_name, shape, gguf.GGMLQuantizationType.F32, Rows(str(source.path), name, shape[-1])))

    stages = layout["stages"]
    width_in = patch  # stage input: patches, then the merged output of the previous stage
    merged = 1
    for i, stage in enumerate(stages):
        p, g = stage["prefix"], f"stage.{i}."
        width = source.shape(f"{p}.layers.0.qkv.weight")[1]
        ff = source.shape(f"{p}.layers.0.ffn.0.weight")[0]
        out = source.shape(f"{p}.output_proj.weight")[0]
        layers = len({n[len(p):].split(".")[2] for n in source.header if n.startswith(f"{p}.layers.")})
        heads, merge = int(stage["heads"]), int(stage["merge_after"])
        if width % heads or (width // heads) % 2 or layers < 1 or merge < 1:
            raise ValueError(f"{source.path}: stage {p}: width {width} / heads {heads} / merge {merge} are invalid")
        if f"{p}.input_proj.weight" in source.header:
            add(g + "in_proj.weight", f"{p}.input_proj.weight", (width, width_in))
        elif width_in != width:
            raise ValueError(f"{source.path}: stage {p} has no input projection from width {width_in}")
        for j in range(layers):
            lp, lg = f"{p}.layers.{j}.", f"{g}layer.{j}."
            for gname, name, shape in (
                ("attn_norm.weight", "norm1.weight", (width,)), ("attn_norm.bias", "norm1.bias", (width,)),
                ("qkv.weight", "qkv.weight", (3 * width, width)), ("attn_out.weight", "attention_out.weight", (width, width)),
                ("attn_scale", "attention_scale", (width,)),
                ("ffn_norm.weight", "norm2.weight", (width,)), ("ffn_norm.bias", "norm2.bias", (width,)),
                ("ffn_up.weight", "ffn.0.weight", (ff, width)), ("ffn_down.weight", "ffn.3.weight", (width, ff)),
                ("ffn_scale", "ffn_scale", (width,)),
            ):
                add(lg + gname, lp + name, shape)
        add(g + "out_proj.weight", f"{p}.output_proj.weight", (out, width))
        width_in = out * merge
        merged *= merge
    if merged != iframe // patch:
        raise ValueError(f"{source.path}: the stage merges ({merged}) do not reduce patches to frames ({iframe // patch})")
    if width_in != m["refcomp_latent_dim"]:
        raise ValueError(f"{source.path}: latent width {width_in} differs from model.refcomp_latent_dim")
    if unused := sorted(set(source.header) - used):
        raise ValueError(f"{source.path}: unexpected tensors {unused}")

    kernel_path = out_path.with_name(out_path.name + ".kernel.safetensors")
    header = json.dumps({"kernel": {"dtype": "F32", "shape": list(kernel.shape), "data_offsets": [0, kernel.nbytes]}})
    header += " " * (-len(header) % 8)
    with open(kernel_path, "wb") as f:
        f.write(struct.pack("<Q", len(header)) + header.encode() + kernel.tobytes())
    tensors.append(Tensor("resample.kernel", kernel.shape, gguf.GGMLQuantizationType.F32,
                          Rows(str(kernel_path), "kernel", taps)))

    def metadata(w: "gguf.GGUFWriter") -> None:
        w.add_name(f"ZONOS3-Small wave encoder step {int(art.config['step'])} f32")
        w.add_file_type(gguf.LlamaFileType.ALL_F32)
        p = WAVE_ARCH + "."
        for key, value in (
            ("sample_rate", sr), ("internal_sample_rate", isr), ("frame_samples", frame),
            ("internal_frame_samples", iframe), ("patch_samples", patch), ("lookahead", layout["lookahead"]),
            ("latent_dim", width_in), ("stage_count", len(stages)), ("source.step", int(art.config["step"])),
        ):
            w.add_uint32(p + key, int(value))
        for i, stage in enumerate(stages):
            layers = len({n[len(stage["prefix"]):].split(".")[2] for n in source.header
                          if n.startswith(f"{stage['prefix']}.layers.")})
            for key, value in (("heads", stage["heads"]), ("context", stage["context"]),
                               ("merge", stage["merge_after"]), ("layers", layers)):
                w.add_uint32(f"{p}stage.{i}.{key}", int(value))
        w.add_float32(p + "layer_norm_epsilon", WAVE_LN_EPS)
        w.add_float32(p + "rope.freq_base", WAVE_ROPE_BASE)

    try:
        write_gguf(out_path, WAVE_ARCH, metadata, tensors, args.threads)
    finally:
        kernel_path.unlink(missing_ok=True)


# ------------------------------------------------------------------------------------------- main
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--artifact", type=Path, required=True, help="converted ZONOS3-Small artifact directory")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--experts", choices=EXPERT_TYPES, default="q8_0", help="routed expert tensor type")
    parser.add_argument("--dense", choices=DENSE_TYPES, default="q8_0", help="dense matrix tensor type")
    parser.add_argument("--only", choices=("backbone", "refcomp", "wave-encoder", "all"), default="all")
    parser.add_argument("--model-spec", help="model_specs/zonos3_small.json to embed in the backbone")
    parser.add_argument("--max-layers", type=int, help="debug: convert only the first N layers")
    parser.add_argument("--threads", type=int, default=os.cpu_count(), help="worker processes")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if gguf is None:
        print("the gguf package is required: pip install gguf", file=sys.stderr)
        return 2

    art = Artifact(args.artifact)
    suffix = args.experts if args.dense == "q8_0" else f"{args.experts}-dense-{args.dense}"
    jobs = []
    if args.only in ("refcomp", "all"):
        jobs.append((convert_refcomp, args.out_dir / "refcomp.gguf"))
    if args.only in ("wave-encoder", "all"):
        jobs.append((convert_wave_encoder, args.out_dir / "wave-encoder.gguf"))
    if args.only in ("backbone", "all"):
        jobs.append((convert_backbone, args.out_dir / f"backbone-{suffix}.gguf"))
    for _, path in jobs:
        if path.exists() and not args.overwrite:
            print(f"{path} exists; pass --overwrite", file=sys.stderr)
            return 2
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for convert, path in jobs:
        convert(args, art, path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
