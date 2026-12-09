#!/usr/bin/env python3
"""Official component generation and final-waveform reference for the C++ port."""

import argparse
import logging
from pathlib import Path
import time

import flax.traverse_util as traversal
import jax
import jax.numpy as jnp
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file
import soundfile as sf

from magenta_rt import audio, musiccoca
from magenta_rt.config import ROLE_NAMES
from magenta_rt.jax import model, spectrostream, system
import sequence_layers.jax as sl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--family", choices=("magenta_realtime_2", "magenta_realtime_3"),
                        default="magenta_realtime_2")
    parser.add_argument("--variant", choices=("small", "base"),
                        help="Default: small for MR2, base for MR3")
    parser.add_argument("--use-mapper", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--style-rvq-levels", type=int,
                        help="Default: 12 for MR2, 6 for MR3; remaining style tokens are masked")
    parser.add_argument("--target-role", choices=("masked", *ROLE_NAMES), default="masked")
    parser.add_argument("--guidance-scale", type=float, default=1.4)
    parser.add_argument("--audio-guidance-scale", type=float, default=0.6)
    parser.add_argument("--role-guidance-scale", type=float, default=3.6)
    parser.add_argument("--audio", type=Path,
                        help="MR3 input audio; resampled to 48 kHz stereo and padded/cropped to --frames")
    parser.add_argument("--mono-input", action="store_true",
                        help="Use upstream JAX's declared mono encoder input, duplicated internally to stereo")
    parser.add_argument("--prompt", default="disco funk")
    parser.add_argument("--frames", type=int, default=50)
    parser.add_argument("--temperature", type=float, default=1.3)
    parser.add_argument("--top-k", type=int, help="Default: 40 for MR2, 30 for MR3")
    parser.add_argument("--compute-dtype", choices=("bf16", "f32"), default="bf16")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()
    mr3 = args.family == "magenta_realtime_3"
    args.top_k = args.top_k if args.top_k is not None else (30 if mr3 else 40)
    args.variant = args.variant or ("base" if mr3 else "small")
    if mr3 and args.variant != "base":
        parser.error("Magenta RealTime 3 supports only --variant base")
    if args.audio is not None and not mr3:
        parser.error("--audio requires --family magenta_realtime_3")
    if args.frames < 1:
        parser.error("--frames must be positive")
    if mr3 and args.audio is not None and args.frames < 2:
        parser.error("MR3 --audio requires at least two frames, including encoder priming")
    generation_frames = args.frames
    levels = args.style_rvq_levels if args.style_rvq_levels is not None else (6 if mr3 else 12)
    if not 0 <= levels <= 12:
        parser.error("--style-rvq-levels must be in [0,12]")
    logging.basicConfig(level=logging.INFO, handlers=[logging.FileHandler(args.log), logging.StreamHandler()], force=True)
    args.output.mkdir(parents=True, exist_ok=True)
    style = musiccoca.MusicCoCa(args.source / "resources/musiccoca")
    embedding = style.embed(args.prompt, use_mapper=args.use_mapper, seed=0)
    style_codes = style.tokenize(embedding).reshape(-1).astype(np.int32)
    style_codes[levels:] = -1
    config = model.get_model_class(("mrt3_" if mr3 else "mrt2_") + args.variant)()
    if args.compute_dtype == "f32":
        config.compute_dtype = jnp.float32
    decoder = config.depthformer_config().make()
    codec_config = spectrostream.stft_spectrostream_40ms_generic_48khz_stereo_config(
        rvq_truncation_level=12, encoded_truncation_level=8 if mr3 else None)
    codec = codec_config.make()
    checkpoint = args.source / "checkpoints" / f"{'mrt3' if mr3 else 'mrt2'}_{args.variant}.safetensors"
    with safe_open(checkpoint, framework="numpy") as f:
        flat = {tuple(name.split("/")): jnp.asarray(f.get_tensor(name)) for name in f.keys()}
    parameters = traversal.unflatten_dict(flat)["params"]
    decoder_params = {"params": parameters["depthformer"]}
    codec_params = {"params": parameters["soundstream"]}
    golden_inputs = {}
    if mr3:
        # Encode through the public JAX codec, including STFT and native RVQ.
        # Silence provides encoder replay data even when audio conditioning is off.
        input_waveform = np.zeros((args.frames * codec_config.waveform_to_codes_ratio, 2), dtype=np.float32)
        if args.audio is not None:
            samples = audio.Waveform.from_file(str(args.audio)).resample(48000).as_stereo().samples
            length = min(len(samples), len(input_waveform))
            input_waveform[:length] = samples[:length]
        if args.mono_input:
            input_waveform[:] = input_waveform.mean(axis=1, keepdims=True)

        encoder_input = input_waveform[:, 0] if args.mono_input else input_waveform
        encoder_input = jnp.asarray(encoder_input[None])
        frame_samples = codec_config.waveform_to_codes_ratio
        encoder_spec = sl.Sequence.from_values(encoder_input[:, :frame_samples]).channel_spec

        @jax.jit
        def codec_encoder_init(params):
            return codec.apply(params, method=lambda module: module.get_waveform_to_codes_layer().get_initial_state(
                1, encoder_spec, training=False, constants={}))

        @jax.jit
        def codec_encoder_step(params, samples, state):
            return codec.apply(params, method=lambda module: module.get_waveform_to_codes_layer().step(
                sl.Sequence.from_values(samples), state, training=False, constants={}))

        encoder_state = codec_encoder_init(codec_params)
        encoded_frames = []
        for frame in range(args.frames):
            samples = encoder_input[:, frame * frame_samples:(frame + 1) * frame_samples]
            encoded, encoder_state = codec_encoder_step(codec_params, samples, encoder_state)
            # Raw codec replay includes priming; discard belongs to the live caller.
            encoded_frames.append(encoded.values)
        input_codes = np.asarray(jnp.concatenate(encoded_frames, axis=1))[0].astype(np.int32)
        if input_codes.shape != (args.frames, 8):
            raise ValueError(f"Unexpected upstream encoder code shape: {input_codes.shape}")
        # Keep raw priming in the codec golden, but match the live caller's
        # priming discard at the boundary into model generation.
        if args.audio is not None:
            generation_frames = len(input_codes) - 1
        conditioning_columns = []
        control_columns = []
        scales = {"musiccoca": args.guidance_scale, "audio": args.audio_guidance_scale,
                  "role": args.role_guidance_scale}
        for cfg in config.input_configs:
            if cfg.key == "mulan_tokens_25hz":
                tokens = np.broadcast_to(style_codes, (generation_frames, len(style_codes)))
            elif cfg.key == "input_soundstream_tokens":
                tokens = input_codes[1:] if args.audio is not None else np.full_like(input_codes, -1)
            elif cfg.key == "role_tokens":
                role = -1 if args.target_role == "masked" else ROLE_NAMES.index(args.target_role)
                tokens = np.full((generation_frames, 1), role, dtype=np.int32)
            elif cfg.cfg_scale_keys:
                codes = [system.discretize_cfg(scales[key], cfg.step, cfg.codebook_size - 1,
                                               cfg.cfg_min) for key in cfg.cfg_scale_keys]
                tokens = np.broadcast_to(np.array(codes, dtype=np.int32), (generation_frames, len(codes)))
            else:
                raise ValueError(f"Unrecognized MR3 conditioning feature: {cfg.key}")
            if cfg.key != "mulan_tokens_25hz":
                control_columns.append(tokens)
            conditioning_columns.append(tokens + cfg.token_offset)
        controls = np.concatenate(control_columns, axis=1)
        conditioning = np.concatenate(conditioning_columns, axis=1)
        golden_inputs = {"input_waveform": input_waveform, "input_codes": input_codes,
                         "conditioning_tokens": conditioning}
        logging.info("family=%s variant=%s style_rvq_levels=%d use_mapper=%s target_role=%s audio_conditioned=%s",
                     args.family, args.variant, levels, args.use_mapper, args.target_role, args.audio is not None)
    else:
        controls = np.array([-1] * 129 + [20, 10, 2], dtype=np.int32)
        conditioning = np.concatenate((style_codes, controls)) + 7
    block = sl.Sequence.from_values(jnp.asarray(
        conditioning[None, :1] if mr3 else conditioning.reshape(1, 1, -1)))
    constants = {"temperature": jnp.array([args.temperature]), "top_k": jnp.array([args.top_k], dtype=jnp.int32)}
    rngs = {"params": jax.random.PRNGKey(42), "random": jax.random.PRNGKey(0)}

    @jax.jit
    def decoder_init(params):
        return decoder.apply(params, rngs=rngs, method=lambda module: module.get_sampler_sequence_layer().get_initial_state(
            1, block.channel_spec, training=False, constants={}))

    @jax.jit
    def decoder_step(params, state, current_block):
        return decoder.apply(params, rngs=rngs, method=lambda module: module.get_sampler_sequence_layer().step(
            current_block, state, training=False, constants=constants))

    @jax.jit
    def codec_init(params):
        return codec.apply(params, method=lambda module: module.get_codes_to_waveform_layer().get_initial_state(
            1, jax.ShapeDtypeStruct((12,), jnp.int32), training=False, constants={}))

    @jax.jit
    def codec_step(params, codes, state):
        return codec.apply(params, method=lambda module: module.get_codes_to_waveform_layer().step(
            sl.Sequence.from_values(codes), state, training=False, constants={}))

    start = time.perf_counter()
    decoder_state = decoder_init(decoder_params)
    codec_state = codec_init(codec_params)
    output_codes = []
    output_audio = []
    for frame in range(generation_frames):
        current_block = sl.Sequence.from_values(jnp.asarray(conditioning[None, frame:frame + 1])) if mr3 else block
        unique_codes, decoder_state = decoder_step(decoder_params, decoder_state, current_block)
        codes = (unique_codes.values - 6) % 1024
        waveform, codec_state = codec_step(codec_params, codes, codec_state)
        output_codes.append(codes)
        output_audio.append(waveform.values)
    waveform = np.asarray(jnp.concatenate(output_audio, axis=1))[0]
    elapsed = time.perf_counter() - start
    codes = np.asarray(jnp.concatenate(output_codes, axis=1))[0].astype(np.int32)
    save_file({**golden_inputs, "codes": codes, "waveform": waveform, "style_codes": style_codes,
               "control_tokens": controls, "style_embedding": embedding.reshape(-1)}, args.output / "reference.safetensors")
    sf.write(args.output / "python.wav", np.clip(waveform * .5, -1, 1), 48000, subtype="PCM_16")
    logging.info("session.wall_ms=%.3f audio.duration_sec=%.3f", elapsed*1000, len(waveform)/48000)


if __name__ == "__main__":
    main()
