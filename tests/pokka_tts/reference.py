"""Independent NumPy FP32 reference for Pokka (Prefix-LM backbone, LSD flow head, EOS, Pokka Vocos).

Written from the upstream Rust runtime semantics (bgub/pokka v1.2.0, rust/pokka-core) and run against
the original PyTorch checkpoints, so it shares no code with the audio.cpp port. It reproduces the
upstream noise stream (MLX-compatible Threefry2x32 + Giles erfinv) so a given seed gives the same
latents as the upstream runtime.

Usage:
  python3 tests/pokka_tts/reference.py --checkpoint pokka-mini-pytorch/model.safetensors \
      --vocos pokka-vocos/pokka-vocos.safetensors --vocos-config pokka-vocos/config.json \
      --tokens tokens.i32 --voice pokka-mini-q8/voices/presets/en-us-f.safetensors \
      --out-dir dump/ [--seed 470 --temp 0.25]

--tokens takes token ids as .npy or as raw little-endian int32 (pokka_tts_parity_probe --text ...
--tokens-only writes one, or use the upstream frontend). --voice takes a [frames, 32] .npy or an
upstream voice preset .safetensors.

Writes (all float32 unless noted):
  ref_prefix.npy        [P, d]     conditioning prefix [bos_before_voice, voice @ speaker_proj^T, embed(ids)]
  ref_noise.npy         [S, 32]    per-step noise (already scaled by sqrt(temp))
  ref_step_input.npy    [S, d]     input_linear(prev latent) per step
  ref_hidden.npy        [S, d]     out_norm(transformer output) per step (flow/EOS conditioning)
  ref_eos.npy           [S]        EOS logits
  ref_latents.npy       [S, 32]    normalized latents produced by the flow head
  ref_latents_denorm.npy[S, 32]    latents * emb_std + emb_mean (Vocos input)
  ref_vocos_spec.npy    [8S, 962]  Vocos head output (log-magnitude | phase)
  ref_wav.npy           [S*1920]   waveform
  ref_layer0_k.npy etc. optional per-layer prefill K/V for layer 0 and last layer
  tokens.i32, noise.f32, latents.f32   raw inputs for pokka_tts_parity_probe
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

F32 = np.float32


# ----------------------------------------------------------------------------------------------
# Noise: port of rust/pokka-core/src/sampling.rs (MLX keyed normal, one key split per frame).
# ----------------------------------------------------------------------------------------------
_ROT = (13, 15, 26, 6, 17, 29, 16, 24)
_M32 = 0xFFFFFFFF


def _rotl(v: int, r: int) -> int:
    return ((v << r) | (v >> (32 - r))) & _M32


def _threefry(key: tuple[int, int], left: int, right: int) -> tuple[int, int]:
    a, b = key
    keys = (a, b, a ^ b ^ 0x1BD11BDA)
    x = (left + a) & _M32
    y = (right + b) & _M32
    for i in range(20):
        x = (x + y) & _M32
        y = _rotl(y, _ROT[i % 8]) ^ x
        if i % 4 == 3:
            step = i // 4 + 1
            x = (x + keys[step % 3]) & _M32
            y = (y + keys[(step + 1) % 3] + step) & _M32
    return x, y


_C_LO = [2.8102264e-8, 3.4327394e-7, -3.5233877e-6, -4.3915065e-6, 0.00021858087,
         -0.001253725, -0.0041776816, 0.24664073, 1.5014094]
_C_HI = [-0.00020021426, 0.00010095056, 0.0013493432, -0.0036734284, 0.0057395087,
         -0.0076224613, 0.009438871, 1.001674, 2.8329768]


def _normal(bits: int) -> np.float32:
    edge = np.frombuffer(np.array([0x3F7FFFFF], dtype=np.uint32).tobytes(), dtype=np.float32)[0]
    x = np.float32(np.float32(bits) * np.float32(2.0 / 4294967296.0) - edge)
    x = min(x, edge)
    w = np.float32(-np.log(np.float32((F32(1.0) - x) * (F32(1.0) + x))))
    if w < F32(5.0):
        t, coeffs = np.float32(w - F32(2.5)), _C_LO
    else:
        t, coeffs = np.float32(np.sqrt(w) - F32(3.0)), _C_HI
    p = F32(0.0)
    for c in coeffs:
        # f32::mul_add is a fused multiply-add; float64 then round reproduces it for these ranges.
        p = np.float32(np.float64(p) * np.float64(t) + np.float64(np.float32(c)))
    return np.float32(F32(np.sqrt(2.0)) * np.float32(p * x))


class UpstreamRng:
    def __init__(self, seed: int):
        self.key = ((seed >> 32) & _M32, seed & _M32)

    def fill_normal(self, n: int, std: float) -> np.ndarray:
        a, c = _threefry(self.key, 0, 2)
        b, d = _threefry(self.key, 1, 3)
        self.key = (a, b)
        out = np.zeros(n, dtype=F32)
        half = (n + 1) // 2
        right = n - half
        for i in range(half):
            x, y = _threefry((c, d), i, (i + half) if i < right else 0)
            out[i] = _normal(x) * F32(std)
            if i < right:
                out[half + i] = _normal(y) * F32(std)
        return out


# ----------------------------------------------------------------------------------------------
# Primitive ops (FP32).
# ----------------------------------------------------------------------------------------------
def rms_norm(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    inv = F32(1.0) / np.sqrt(np.mean(x * x, axis=-1, keepdims=True, dtype=F32) + F32(eps))
    return (x * inv * w).astype(F32)


def layer_norm(x: np.ndarray, w: np.ndarray | None, b: np.ndarray | None, eps: float = 1e-6) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True, dtype=F32)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True, dtype=F32)
    y = (x - mean) / np.sqrt(var + F32(eps))
    if w is not None:
        y = y * w + b
    return y.astype(F32)


def silu(x: np.ndarray) -> np.ndarray:
    return (x / (F32(1.0) + np.exp(-x))).astype(F32)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return (F32(1.0) / (F32(1.0) + np.exp(-x))).astype(F32)


def gelu_exact(x: np.ndarray) -> np.ndarray:
    from scipy.special import erf

    return (F32(0.5) * x * (F32(1.0) + erf(x / F32(np.sqrt(2.0))).astype(F32))).astype(F32)


def linear(x: np.ndarray, w: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
    y = x @ w.T
    if b is not None:
        y = y + b
    return y.astype(F32)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return (e / np.sum(e, axis=axis, keepdims=True)).astype(F32)


def rope_interleaved(x: np.ndarray, pos: np.ndarray, inv_freq: np.ndarray) -> np.ndarray:
    """x: [T, H, hd]; pos: [T]. Rotates adjacent pairs (2k, 2k+1) by pos * inv_freq[k]."""
    ang = pos.astype(F32)[:, None] * inv_freq[None, :]  # [T, hd/2]
    c = np.cos(ang).astype(F32)[:, None, :]
    s = np.sin(ang).astype(F32)[:, None, :]
    x0 = x[..., 0::2]
    x1 = x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = x0 * c - x1 * s
    out[..., 1::2] = x0 * s + x1 * c
    return out


# ----------------------------------------------------------------------------------------------
# Backbone.
# ----------------------------------------------------------------------------------------------
class Backbone:
    def __init__(self, W: dict[str, np.ndarray]):
        self.W = W
        self.d = int(W["flow_lm.out_norm.weight"].shape[0])
        self.hd = int(W["flow_lm.transformer.layers.0.self_attn.q_norm.weight"].shape[0])
        self.nh = self.d // self.hd
        in_out = int(W["flow_lm.transformer.layers.0.self_attn.in_proj.weight"].shape[0])
        self.nkv = (in_out - 2 * self.d) // (2 * self.hd)
        self.nl = len({k.split(".")[3] for k in W if k.startswith("flow_lm.transformer.layers.")})
        self.ff = int(W["flow_lm.transformer.layers.0.linear2.weight"].shape[1])
        half = self.hd // 2
        self.inv_freq = (F32(1.0) / np.power(F32(10000.0), (2 * np.arange(half, dtype=F32)) / F32(self.hd))).astype(F32)
        self.scale = F32(1.0 / np.sqrt(self.hd))
        self.k_cache = [np.zeros((0, self.nkv, self.hd), F32) for _ in range(self.nl)]
        self.v_cache = [np.zeros((0, self.nkv, self.hd), F32) for _ in range(self.nl)]

    def _layer_w(self, i: int, name: str) -> np.ndarray:
        return self.W[f"flow_lm.transformer.layers.{i}.{name}"]

    def forward(self, x: np.ndarray, pos0: int, bidirectional: bool, dumps: dict | None = None) -> np.ndarray:
        """x: [T, d] tokens at positions pos0..pos0+T-1. Appends K/V to the cache."""
        T = x.shape[0]
        d, hd, nh, nkv = self.d, self.hd, self.nh, self.nkv
        pos = np.arange(pos0, pos0 + T)
        v0 = None
        x = x.astype(F32).copy()
        for i in range(self.nl):
            h = rms_norm(x, self._layer_w(i, "norm1.weight"))
            proj = linear(h, self._layer_w(i, "self_attn.in_proj.weight"))
            q = proj[:, 0:d].reshape(T, nh, hd)
            gate = proj[:, d:2 * d]
            k = proj[:, 2 * d:2 * d + nkv * hd].reshape(T, nkv, hd)
            v = proj[:, 2 * d + nkv * hd:2 * d + 2 * nkv * hd].reshape(T, nkv, hd)
            if i == 0:
                v0 = v.copy()
            else:
                lam = sigmoid(self._layer_w(i, "self_attn.v_res_logit").reshape(nkv)).astype(F32)
                v = ((F32(1.0) - lam)[None, :, None] * v + lam[None, :, None] * v0).astype(F32)
            q = rms_norm(q, self._layer_w(i, "self_attn.q_norm.weight"))
            k = rms_norm(k, self._layer_w(i, "self_attn.k_norm.weight"))
            q = rope_interleaved(q, pos, self.inv_freq)
            k = rope_interleaved(k, pos, self.inv_freq)
            self.k_cache[i] = np.concatenate([self.k_cache[i], k], axis=0)
            self.v_cache[i] = np.concatenate([self.v_cache[i], v], axis=0)
            if dumps is not None and i in (0, self.nl - 1):
                dumps[f"layer{i}_k"] = self.k_cache[i].copy()
                dumps[f"layer{i}_v"] = self.v_cache[i].copy()
            K = self.k_cache[i]
            V = self.v_cache[i]
            S = K.shape[0]
            rep = nh // nkv
            Kh = np.repeat(K, rep, axis=1)  # [S, nh, hd]
            Vh = np.repeat(V, rep, axis=1)
            scores = np.einsum("thd,shd->hts", q, Kh).astype(F32) * self.scale  # [nh, T, S]
            if not bidirectional:
                qpos = pos[:, None]
                kpos = np.arange(S)[None, :]
                scores = np.where(kpos <= qpos, scores, F32(-np.inf))
            p = softmax(scores, axis=-1)
            o = np.einsum("hts,shd->thd", p, Vh).reshape(T, d).astype(F32)
            o = o * sigmoid(gate)
            o = linear(o, self._layer_w(i, "self_attn.out_proj.weight"))
            o = rms_norm(o, self._layer_w(i, "norm1_post.weight"))
            x = x + o
            h = rms_norm(x, self._layer_w(i, "norm2.weight"))
            f = linear(h, self._layer_w(i, "linear1.weight"))
            f = silu(f[:, : self.ff]) * f[:, self.ff:]
            f = linear(f, self._layer_w(i, "linear2.weight"))
            f = rms_norm(f, self._layer_w(i, "norm2_post.weight"))
            x = (x + f).astype(F32)
        return x


# ----------------------------------------------------------------------------------------------
# Flow head (LSD, 1 decode step) and EOS.
# ----------------------------------------------------------------------------------------------
class FlowHead:
    def __init__(self, W: dict[str, np.ndarray]):
        self.W = W
        p = "flow_lm.flow_net"
        self.p = p
        self.depth = len({k.split(".")[3] for k in W if k.startswith(f"{p}.res_blocks.")})
        self.c = int(W[f"{p}.cond_embed.weight"].shape[0])
        t0 = self._time_embed(0, 0.0)
        t1 = self._time_embed(1, 1.0)
        self.t_const = (F32(0.5) * (t0 + t1)).astype(F32)

    def _time_embed(self, idx: int, t: float) -> np.ndarray:
        W, pre = self.W, f"{self.p}.time_embed.{idx}"
        freqs = W[f"{pre}.freqs"]
        arg = F32(t) * freqs
        emb = np.concatenate([np.cos(arg), np.sin(arg)]).astype(F32)
        h = silu(linear(emb, W[f"{pre}.mlp.0.weight"], W[f"{pre}.mlp.0.bias"]))
        out = linear(h, W[f"{pre}.mlp.2.weight"], W[f"{pre}.mlp.2.bias"])
        var = np.var(out, ddof=1, dtype=F32)
        return (out * W[f"{pre}.mlp.3.alpha"] / np.sqrt(var + F32(1e-5))).astype(F32)

    def __call__(self, z: np.ndarray, noise: np.ndarray) -> np.ndarray:
        W, p, c = self.W, self.p, self.c
        hf = linear(noise, W[f"{p}.input_proj.weight"], W[f"{p}.input_proj.bias"])
        y = silu(linear(z, W[f"{p}.cond_embed.weight"], W[f"{p}.cond_embed.bias"]) + self.t_const)
        for i in range(self.depth):
            bp = f"{p}.res_blocks.{i}"
            mods = linear(y, W[f"{bp}.adaLN_modulation.1.weight"], W[f"{bp}.adaLN_modulation.1.bias"])
            sh, sc, gt = mods[:c], mods[c:2 * c], mods[2 * c:3 * c]
            u = layer_norm(hf, W[f"{bp}.in_ln.weight"], W[f"{bp}.in_ln.bias"]) * (F32(1.0) + sc) + sh
            m = linear(silu(linear(u, W[f"{bp}.mlp.0.weight"], W[f"{bp}.mlp.0.bias"])),
                       W[f"{bp}.mlp.2.weight"], W[f"{bp}.mlp.2.bias"])
            hf = (hf + gt * m).astype(F32)
        mods = linear(y, W[f"{p}.final_layer.adaLN_modulation.1.weight"], W[f"{p}.final_layer.adaLN_modulation.1.bias"])
        fsh, fsc = mods[:c], mods[c:2 * c]
        u = layer_norm(hf, None, None) * (F32(1.0) + fsc) + fsh
        vel = linear(u, W[f"{p}.final_layer.linear.weight"], W[f"{p}.final_layer.linear.bias"])
        return (noise + vel).astype(F32)


# ----------------------------------------------------------------------------------------------
# Pokka Vocos, offline (equivalent to the upstream primed streaming decoder plus flush).
# ----------------------------------------------------------------------------------------------
def causal_conv1d(x: np.ndarray, w: np.ndarray, b: np.ndarray, right_pad: int, depthwise: bool) -> np.ndarray:
    """x: [T, Cin]; w: torch layout [Cout, Cin/groups, K]. Zero left pad K-1-right_pad, zero right pad."""
    K = w.shape[-1]
    left = K - 1 - right_pad
    T, C = x.shape
    xp = np.concatenate([np.zeros((left, C), F32), x, np.zeros((right_pad, C), F32)], axis=0)
    if depthwise:
        out = np.tile(b, (T, 1)).astype(F32)
        for k in range(K):
            out += xp[k:k + T] * w[:, 0, k][None, :]
        return out.astype(F32)
    out = np.tile(b, (T, 1)).astype(F32)
    for k in range(K):
        out += xp[k:k + T] @ w[:, :, k].T
    return out.astype(F32)


def vocos_decode(V: dict[str, np.ndarray], cfg: dict, lat: np.ndarray, dumps: dict | None = None) -> np.ndarray:
    T = lat.shape[0]
    up = int(cfg["upsample_factor"])
    dim = int(cfg["dim"])
    n_fft = int(cfg["n_fft"])
    hop = int(cfg["hop_length"])
    rpads = list(cfg.get("block_right_pads", [0] * int(cfg["num_layers"])))
    h = causal_conv1d(lat, V["vocos.pre_conv.conv.weight"], V["vocos.pre_conv.conv.bias"], int(cfg.get("pre_right_pad", 0)), False)
    h = layer_norm(h, V["vocos.pre_norm.weight"], V["vocos.pre_norm.bias"])
    h = linear(h, V["vocos.up_proj.weight"], V["vocos.up_proj.bias"]).reshape(T * up, dim)
    h = layer_norm(h, V["vocos.up_norm.weight"], V["vocos.up_norm.bias"])
    for i, rp in enumerate(rpads):
        bp = f"vocos.blocks.{i}"
        r = causal_conv1d(h, V[f"{bp}.dwconv.conv.weight"], V[f"{bp}.dwconv.conv.bias"], int(rp), True)
        r = layer_norm(r, V[f"{bp}.norm.weight"], V[f"{bp}.norm.bias"])
        r = gelu_exact(linear(r, V[f"{bp}.pwconv1.weight"], V[f"{bp}.pwconv1.bias"]))
        r = linear(r, V[f"{bp}.pwconv2.weight"], V[f"{bp}.pwconv2.bias"])
        h = (h + r * V[f"{bp}.gamma"]).astype(F32)
    h = layer_norm(h, V["vocos.final_norm.weight"], V["vocos.final_norm.bias"])
    spec = linear(h, V["vocos.head.weight"], V["vocos.head.bias"])  # [T*up, n_fft + 2]
    if dumps is not None:
        dumps["vocos_spec"] = spec
    half = n_fft // 2 + 1
    mag = np.exp(np.clip(spec[:, :half], F32(cfg["log_mag_min"]), F32(cfg["log_mag_max"])))
    ph = spec[:, half:2 * half]
    re = mag * np.cos(ph)
    im = mag * np.sin(ph)
    im[:, 0] = 0.0
    im[:, half - 1] = 0.0
    frames = np.fft.irfft(re.astype(np.float64) + 1j * im.astype(np.float64), n=n_fft, axis=-1).astype(F32)
    win = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft) / n_fft)).astype(F32) / F32(1.5)
    frames = frames * win[None, :]
    n_frames = T * up
    ola = np.zeros((n_frames + 3) * hop, F32)
    for f in range(n_frames):
        ola[f * hop:f * hop + n_fft] += frames[f]
    drop = int(cfg.get("istft_lookahead_hops", 0))
    return ola[drop * hop:(drop + n_frames) * hop].astype(F32)


# ----------------------------------------------------------------------------------------------
# Generation loop (offline), matching PokkaModel::stream_until_with_attn.
# ----------------------------------------------------------------------------------------------
def generate(W, V, vcfg, token_ids, voice, *, seed=470, temp=0.25, eos_threshold=-4.0,
             steps_after_eos=2, min_steps_before_eos=6, max_steps=300, noise_override=None):
    bb = Backbone(W)
    flow = FlowHead(W)
    d = bb.d
    embed = W["flow_lm.conditioner.embed.weight"].astype(np.float16).astype(F32)  # upstream stores f16
    ids = np.minimum(np.asarray(token_ids, dtype=np.int64), embed.shape[0] - 1)
    prefix = np.concatenate([
        W["flow_lm.bos_before_voice"].reshape(1, d),
        linear(voice.astype(F32), W["flow_lm.speaker_proj_weight"]),
        embed[ids],
    ], axis=0).astype(F32)
    dumps: dict[str, np.ndarray] = {"prefix": prefix}
    bb.forward(prefix, 0, bidirectional=True, dumps=dumps)
    P = prefix.shape[0]
    rng = UpstreamRng(seed)
    std = float(np.sqrt(max(temp, 0.0)))
    prev = W["flow_lm.bos_emb"].astype(F32).copy()
    rec = {k: [] for k in ("noise", "step_input", "hidden", "eos", "latents")}
    eos_trigger = None
    for step in range(max_steps):
        if eos_trigger is not None and step >= eos_trigger + steps_after_eos:
            break
        noise = noise_override[step] if noise_override is not None else rng.fill_normal(32, std)
        x = linear(prev, W["flow_lm.input_linear.weight"])
        y = bb.forward(x[None, :], P + step, bidirectional=False)[0]
        z = rms_norm(y, W["flow_lm.out_norm.weight"])
        eos = float(linear(z, W["flow_lm.out_eos.weight"], W["flow_lm.out_eos.bias"])[0])
        nxt = flow(z, noise)
        rec["noise"].append(noise)
        rec["step_input"].append(x)
        rec["hidden"].append(z)
        rec["eos"].append(eos)
        rec["latents"].append(nxt)
        prev = nxt
        if eos_trigger is None and step >= min_steps_before_eos and eos > eos_threshold:
            eos_trigger = step
    lat = np.stack(rec["latents"]).astype(F32)
    denorm = (lat * W["flow_lm.emb_std"] + W["flow_lm.emb_mean"]).astype(F32)
    wav = vocos_decode(V, vcfg, denorm, dumps)
    out = {k: np.asarray(v, dtype=F32) for k, v in rec.items()}
    out.update({"latents_denorm": denorm, "wav": wav, "prefix": prefix,
                "vocos_spec": dumps["vocos_spec"]})
    for k in ("layer0_k", "layer0_v", f"layer{bb.nl - 1}_k", f"layer{bb.nl - 1}_v"):
        out[k.replace(f"layer{bb.nl - 1}", "layer_last")] = dumps[k][:P]
    return out, eos_trigger


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--vocos", type=Path, required=True)
    ap.add_argument("--vocos-config", type=Path, required=True)
    ap.add_argument("--tokens", type=Path, required=True)
    ap.add_argument("--voice", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=470)
    ap.add_argument("--temp", type=float, default=0.25)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--compare-wav", type=Path, default=None, help="upstream waveform .npy to compare against")
    args = ap.parse_args()

    # RNG self-check against the upstream unit test (sampling.rs::matches_mlx_seed_470).
    rng = UpstreamRng(470)
    first = rng.fill_normal(32, 1.0)[:6]
    expect = np.array([-0.09437954, -0.65780336, -1.5944144, 1.3573525, -1.7449994, 0.5507706], F32)
    assert np.max(np.abs(first - expect)) < 2e-6, (first, expect)

    W = load_file(str(args.checkpoint))
    V = load_file(str(args.vocos))
    vcfg = json.loads(args.vocos_config.read_text())["config"]
    ids = np.load(args.tokens) if args.tokens.suffix == ".npy" else np.fromfile(args.tokens, dtype=np.int32)
    if args.voice.suffix == ".safetensors":
        voice = load_file(str(args.voice))["voice_latents"]
    else:
        voice = np.load(args.voice)
    out, eos_trigger = generate(W, V, vcfg, ids, voice, seed=args.seed, temp=args.temp, max_steps=args.max_steps)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for k, v in out.items():
        np.save(args.out_dir / f"ref_{k}.npy", v)
    np.save(args.out_dir / "token_ids.npy", ids.astype(np.int32))
    np.save(args.out_dir / "voice_latents.npy", voice.astype(F32))
    ids.astype("<i4").tofile(args.out_dir / "tokens.i32")
    out["noise"].astype("<f4").tofile(args.out_dir / "noise.f32")
    out["latents_denorm"].astype("<f4").tofile(args.out_dir / "latents.f32")
    summary = {"steps": int(out["latents"].shape[0]), "eos_trigger_step": eos_trigger,
               "samples": int(out["wav"].size), "seed": args.seed, "temp": args.temp}
    if args.compare_wav is not None:
        up = np.load(args.compare_wav)
        n = min(up.size, out["wav"].size)
        diff = np.abs(up[:n] - out["wav"][:n])
        summary.update({"upstream_samples": int(up.size), "wav_max_abs": float(diff.max()),
                        "wav_mean_abs": float(diff.mean()),
                        "wav_rms_ref": float(np.sqrt(np.mean(up ** 2)))})
    (args.out_dir / "ref_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
