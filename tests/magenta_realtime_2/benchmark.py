#!/usr/bin/env python3
"""Measure the unmodified official Python system using the C++ validation cases."""

import argparse
import csv
import json
import logging
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
import soundfile as sf
from ai_edge_litert.interpreter import Interpreter

from magenta_rt import audio, paths, musiccoca
from magenta_rt.config import INPUT_SPECTROSTREAM, MUSICCOCA, ROLE, ROLE_NAMES
from magenta_rt.jax import spectrostream
from magenta_rt.jax.system import MagentaRTSystem
import sequence_layers.jax as sl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--family", choices=("magenta_realtime_2", "magenta_realtime_3"),
                        default="magenta_realtime_2")
    parser.add_argument("--variant", choices=("small", "base"), help="Required for MR2; defaults to base for MR3")
    parser.add_argument("--use-mapper", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--temperature", type=float, help="Default: 1.3 for MR2, 1.0 for MR3")
    parser.add_argument("--top-k", type=int, help="Default: 40 for MR2, 30 for MR3")
    parser.add_argument("--style-rvq-levels", type=int, default=6, help="MR3 style truncation level")
    parser.add_argument("--target-role", choices=("masked", *ROLE_NAMES), default="masked")
    parser.add_argument("--guidance-scale", type=float, default=1.4)
    parser.add_argument("--audio-guidance-scale", type=float, default=0.6)
    parser.add_argument("--role-guidance-scale", type=float, default=3.6)
    parser.add_argument("--audio", type=Path, help="MR3 input clip; use all complete 1920-sample frames at 48 kHz")
    parser.add_argument("--mono-input", action="store_true", help="Average input to the upstream declared mono encoder shape")
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    mr3 = args.family == "magenta_realtime_3"
    if args.audio is not None and not mr3:
        parser.error("--audio requires --family magenta_realtime_3")
    if args.mono_input and args.audio is None:
        parser.error("--mono-input requires --audio")
    if args.variant is None:
        if not mr3:
            parser.error("--variant is required for Magenta RealTime 2")
        args.variant = "base"
    if mr3 and args.variant != "base":
        parser.error("Magenta RealTime 3 supports only --variant base")
    if not 0 <= args.style_rvq_levels <= 12:
        parser.error("--style-rvq-levels must be in [0,12]")
    args.temperature = args.temperature if args.temperature is not None else (1.0 if mr3 else 1.3)
    args.top_k = args.top_k if args.top_k is not None else (30 if mr3 else 40)
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, handlers=[logging.StreamHandler(), logging.FileHandler(args.log)], force=True)
    paths.set_magenta_home(args.source)
    def interpreter_with_threads(model_path):
        interpreter = Interpreter(model_path=str(model_path), num_threads=args.threads)
        interpreter.allocate_tensors()
        return interpreter
    musiccoca._make_interpreter = interpreter_with_threads
    setup_start = time.perf_counter()
    model = MagentaRTSystem(size=("mrt3_" if mr3 else "mrt2_") + args.variant,
                           temperature=args.temperature, top_k=args.top_k,
                           cfg_scales={"musiccoca": args.guidance_scale, "audio": args.audio_guidance_scale,
                                       "role": args.role_guidance_scale} if mr3 else None)
    if args.audio is not None:
        codec_config = spectrostream.stft_spectrostream_40ms_generic_48khz_stereo_config(
            rvq_truncation_level=12, encoded_truncation_level=8)
        codec = codec_config.make()
        # The public system's sampler names this child soundstream. Reuse its
        # existing arrays; do not reload or duplicate checkpoint parameters.
        codec_params = {"params": model._params["params"]["soundstream"]}
        frame_samples = codec_config.waveform_to_codes_ratio
        input_audio = audio.Waveform.from_file(str(args.audio)).resample(48000)
        samples = input_audio.as_mono().samples[:, 0] if args.mono_input else input_audio.as_stereo().samples
        input_frames = len(samples) // frame_samples
        if input_frames < 2:
            parser.error("--audio requires at least two complete frames, including encoder priming")
        encoder_input = jnp.asarray(samples[:input_frames * frame_samples][None])
        encoder_spec = sl.Sequence.from_values(encoder_input[:, :frame_samples]).channel_spec

        @jax.jit
        def encoder_init(params):
            return codec.apply(params, method=lambda module: module.get_waveform_to_codes_layer().get_initial_state(
                1, encoder_spec, training=False, constants={}))

        @jax.jit
        def encoder_step(params, samples, state):
            return codec.apply(params, method=lambda module: module.get_waveform_to_codes_layer().step(
                sl.Sequence.from_values(samples), state, training=False, constants={}))

        jax.block_until_ready(encoder_input)
        logging.info("input.audio_frames=%d output.audio_frames=%d mono_input=%s",
                     input_frames, input_frames - 1, args.mono_input)
    jax.block_until_ready(model._params)
    logging.info("phase=setup session.wall_ms=%.3f family=%s variant=%s temperature=%s top_k=%d use_mapper=%s",
                 (time.perf_counter() - setup_start) * 1000, args.family, args.variant,
                 args.temperature, args.top_k, args.use_mapper)
    cases = json.loads(args.cases.read_text())
    # First-use is an extra full public call; every normal case then starts a
    # fresh sampler state on the same compiled, loaded system.
    runs = ([("first_use", cases[0])] + [("warm", case) for case in cases]) if mr3 and cases else [
        ("normal", case) for case in cases]
    with (args.output / "metrics.csv").open("w") as output:
        fields = ("case", "audio_sec", "wall_ms", "rtf") + (("phase",) if mr3 else ())
        if args.audio is not None:
            fields += ("ttfa_ms",)
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for phase, case in runs:
            if case["seed"] != 0:
                raise ValueError("The upstream Python system fixes its generation RNG seed to zero")
            jax.block_until_ready(model._params)
            start = time.perf_counter()
            embedding = model.embed_style(case["text"], use_mapper=args.use_mapper)
            conditioning = {MUSICCOCA.key: embedding}
            if mr3:
                tokens = model.tokenize_style(embedding).reshape(-1).tolist()
                tokens[args.style_rvq_levels:] = [-1] * (len(tokens) - args.style_rvq_levels)
                conditioning = {MUSICCOCA.key: tokens,
                                ROLE.key: [-1 if args.target_role == "masked" else ROLE_NAMES.index(args.target_role)]}
            # Keep generation on the official, combined AR+codec streaming function.
            if args.audio is None:
                waveform, state = model.generate(conditioning=conditioning, frames=round(case["duration_sec"] * 25))
            else:
                encoder_state = encoder_init(codec_params)
                state = None
                generated = []
                ttfa_ms = None
                for frame in range(input_frames):
                    chunk = encoder_input[:, frame * frame_samples:(frame + 1) * frame_samples]
                    encoded, encoder_state = encoder_step(codec_params, chunk, encoder_state)
                    if frame == 0:
                        continue  # Raw codec priming is not model conditioning.
                    conditioning[INPUT_SPECTROSTREAM.key] = np.asarray(encoded.values)[0, 0].tolist()
                    waveform, state = model.generate(conditioning=conditioning, frames=1, state=state)
                    if len(waveform.samples):
                        if ttfa_ms is None:
                            ttfa_ms = (time.perf_counter() - start) * 1000
                        generated.append(waveform.samples)
                jax.block_until_ready(encoder_state)
                waveform = audio.Waveform(np.concatenate(generated, axis=0), sample_rate=48000)
            jax.block_until_ready(state)
            wall_ms = (time.perf_counter() - start) * 1000
            duration = len(waveform.samples) / waveform.sample_rate
            suffix = "_first_use" if phase == "first_use" else ""
            sf.write(args.output / (case["id"] + suffix + ".wav"), waveform.samples, waveform.sample_rate, subtype="PCM_16")
            row = {"case": case["id"], "audio_sec": duration, "wall_ms": wall_ms, "rtf": wall_ms / (1000 * duration)}
            if mr3:
                row["phase"] = phase
            if args.audio is not None:
                row["ttfa_ms"] = ttfa_ms
                logging.info("case=%s phase=%s audio.ttfa_ms=%.3f", case["id"], phase, ttfa_ms)
            writer.writerow(row)
            output.flush()
            logging.info("case=%s phase=%s session.wall_ms=%.3f audio.duration_sec=%.3f RTF=%.6f",
                         case["id"], phase, wall_ms, duration, row["rtf"])


if __name__ == "__main__":
    main()
