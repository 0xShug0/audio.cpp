#!/usr/bin/env python3
"""Run unmodified upstream YingMusic inference with a locally downloaded checkpoint."""
import argparse
import json
import logging
import os
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--reference-audio', type=Path)
    parser.add_argument('--melody-audio', type=Path)
    parser.add_argument('--reference-text')
    parser.add_argument('--text')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=32)
    parser.add_argument('--guidance-scale', type=float, default=3.0)
    parser.add_argument('--seed', type=int, default=666)
    parser.add_argument('--requests', type=int, default=1)
    parser.add_argument('--component-reference', type=Path)
    parser.add_argument('--mandarin-text')
    parser.add_argument('--frontend-inputs', type=Path, help='JSON list of texts; export upstream token IDs without synthesis.')
    parser.add_argument('--lyric-timing', type=Path, help='Controlled sentence-alignment input: JSON list of {start_sec, text}, relative to the melody.')
    parser.add_argument('--measure-vram', action='store_true', help='Sample this process with NVML while synthesizing.')
    parser.add_argument('--log', action='store_true')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO if args.log else logging.WARNING)
    upstream = args.upstream.resolve()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    component_reference = args.component_reference.resolve() if args.component_reference else None
    frontend_inputs = args.frontend_inputs.resolve() if args.frontend_inputs else None
    lyric_timing = json.loads(args.lyric_timing.read_text()) if args.lyric_timing else None
    source = args.source.resolve() if args.source else None
    reference = args.reference_audio.resolve() if args.reference_audio else None
    melody = args.melody_audio.resolve() if args.melody_audio else None
    os.chdir(upstream)
    sys.path.insert(0, str(upstream))
    if frontend_inputs:
        started = time.perf_counter()
        from src.YingMusicSinger.utils.cnen_tokenizer import CNENTokenizer
        tokenizer = CNENTokenizer()
        from src.YingMusicSinger.utils.lrc_align import align_lrc_sentence_level
        cases = []
        for item in json.loads(frontend_inputs.read_text()):
            if isinstance(item, str):
                cases.append({'text': item, 'tokens': tokenizer.encode(item)})
            else:
                tokens, _ = align_lrc_sentence_level(tokenizer,
                    item['start_frames'], item['lines'], item['frames'], 1.0)
                cases.append({**item, 'tokens': tokens.tolist()})
        output.write_text(json.dumps(cases, ensure_ascii=False, indent=2) + '\n')
        logging.info('session.wall_ms=%.3f frontend_cases=%d', (time.perf_counter() - started) * 1000, len(cases))
        return
    if source is None or reference is None or melody is None or args.reference_text is None or args.text is None:
        parser.error('synthesis requires --source, --reference-audio, --melody-audio, --reference-text and --text')
    import torch
    import soundfile as sf
    from safetensors.torch import load_file
    from src.YingMusicSinger.infer.YingMusicSinger import YingMusicSinger
    torch.set_num_threads(8)
    model = YingMusicSinger(**json.loads((source / 'config.json').read_text()))
    model.load_state_dict(load_file(source / 'model.safetensors'), strict=True)
    model.eval().cuda()
    if lyric_timing is not None:
        # Exercise the upstream sentence aligner with line starts instead of the
        # wrapper's single start for the entire target song. All other inputs,
        # sampling and model code remain unchanged.
        from src.YingMusicSinger.utils.lrc_align import align_lrc_sentence_level
        prepare_input = model.prepare_input

        def prepare_timed_input(*positional, **keyword):
            prepared = list(prepare_input(*positional, **keyword))
            reference_frames, frames = prepared[1], prepared[3]
            starts = [float(line['start_sec']) for line in lyric_timing]
            if not starts or starts[0] < 0 or any(b < a for a, b in zip(starts, starts[1:])):
                raise ValueError('lyric-timing requires nonnegative, ordered sentence starts')
            tokens, _ = align_lrc_sentence_level(
                model.cnen_tokenizer,
                [0.0] + [reference_frames / model.vae_frame_rate + start for start in starts],
                [args.reference_text] + [line['text'] for line in lyric_timing],
                frames, model.vae_frame_rate)
            prepared[2] = torch.tensor(tokens, dtype=torch.int64, device=model.device).unsqueeze(0)
            logging.info('lyric_alignment.sentences=%d lyric_alignment.frames=%d', len(starts), frames)
            return tuple(prepared)

        model.prepare_input = prepare_timed_input
    logging.info('model.dtype=%s', next(model.parameters()).dtype)
    if component_reference:
        from safetensors.torch import save_file
        import torchaudio
        from src.YingMusicSinger.models.model import interpolation_midi_continuous
        started = time.perf_counter()
        with torch.inference_mode():
            ref, ref_len, tokens, frames, midi_in, pitch, bounds = model.prepare_input(
                str(reference), str(melody), args.reference_text, args.text, 0.5, 'sentence_level')
            features = []
            waveforms = []
            codec_encoder_input = None
            for path, silence in [(reference, 0.5), (melody, 1.0)]:
                waveform, rate = torchaudio.load(str(path))
                waveform = torch.nn.functional.pad(waveform, (0, int(rate * silence)))
                if rate != 44100:
                    waveform = torchaudio.functional.resample(waveform, rate, 44100)
                mono = waveform.mean(0, keepdim=True)
                features.append(model.melody_spectrogram_extract(mono, 44100))
                waveforms.append(mono)
                if codec_encoder_input is None:
                    codec_encoder_input = waveform[:2].to('cuda')
                    if codec_encoder_input.shape[0] == 1:
                        codec_encoder_input = codec_encoder_input.repeat(2, 1)
                    codec_encoder_input = model.vae.normalize_audio(codec_encoder_input.unsqueeze(0), -6)
            midi, _ = interpolation_midi_continuous(pitch, bounds, frames)
            midi = model.model.smoothMelody_MIDIFuzzDisturb(midi)
            midi[:, :ref_len] = 0
            embed = model.model.transformer.text_embed_p
            positive, _ = embed(tokens, frames)
            negative, _ = embed(tokens, frames, drop_text=True)
            projected_midi = model.model.transformer.input_embed_with_midi.midi_proj(midi)
            padded_ref = torch.nn.functional.pad(ref, (0, 0, 0, frames - ref_len))
            conditions = torch.cat([
                torch.cat([padded_ref, positive, projected_midi], -1),
                torch.cat([torch.zeros_like(padded_ref), negative, torch.zeros_like(projected_midi)], -1)], 0)
            torch.manual_seed(args.seed)
            noise = torch.randn(1, frames, 64, device='cuda')
            predictions, _ = model.model.transformer(x=noise, cond=padded_ref, text=tokens,
                midi=midi, time=torch.tensor(0.0, device='cuda'), mask=None, cfg_infer=True,
                cfg_infer_ids=(True, False, False, True), cache=False)
            positive_prediction, negative_prediction = predictions.chunk(2)
            first_time = (0.5 / args.steps) / (1 - 0.5 / args.steps)
            first_step = noise + first_time * (positive_prediction +
                (positive_prediction - negative_prediction) * args.guidance_scale)
            generated, _ = model.model.sample(cond=ref, midi_in=midi_in, text=tokens, duration=frames,
                steps=args.steps, cfg_strength=args.guidance_scale, seed=args.seed, midi_p=pitch,
                bound_p=bounds, guidance_scale=args.guidance_scale, t_shift=0.5,
                sway_sampling_coef=None, use_epss=False)
            from src.YingMusicSinger.utils.smooth_ending import smooth_ending
            codec_latents = generated[:, ref_len:-21]
            codec_audio = smooth_ending(model.vae.decode_audio(codec_latents.transpose(1, 2))[0].cpu(), 44100)
            codec_statistics = model.vae.model.encoder(codec_encoder_input)
            mean, scale = codec_statistics.chunk(2, dim=1)
            torch.manual_seed(args.seed)
            posterior_noise = torch.randn_like(mean)
            posterior = mean + (torch.nn.functional.softplus(scale) + 1e-4) * posterior_noise
            tensors = {'mel_features': torch.cat(features, 2).transpose(1, 2), 'pitch': pitch,
                       'codec_encoder_input': codec_encoder_input,
                       'codec_encoder_statistics': codec_statistics,
                       'posterior_noise': posterior_noise, 'posterior': posterior.transpose(1, 2),
                       'seed': torch.tensor([args.seed], dtype=torch.int64),
                       'tokens': tokens.to(torch.int32), 'reference': padded_ref,
                       'reference_frames': torch.tensor([ref_len], dtype=torch.int32),
                       'reference_mono': waveforms[0], 'melody_mono': waveforms[1],
                       'conditions': conditions, 'noise': noise, 'generated': generated,
                       'first_step': first_step,
                       'codec_latents': codec_latents, 'codec_audio': codec_audio.transpose(0, 1),
                       'steps': torch.tensor([args.steps], dtype=torch.int32),
                       'guidance': torch.tensor([args.guidance_scale])}
            if args.mandarin_text:
                import numpy as np
                from src.YingMusicSinger.utils.f5_tts.g2p.g2p.mandarin import g2pw_poly_predict
                ids = g2pw_poly_predict.tokenizer.convert_tokens_to_ids(['[CLS]'] + list(args.mandarin_text))
                bert_tokens = np.array([ids], dtype=np.int32)
                bert_logits = g2pw_poly_predict.session.run(['outputs'], {'input_ids': bert_tokens})[0]
                tensors['bert_tokens'] = torch.from_numpy(bert_tokens)
                tensors['bert_logits'] = torch.from_numpy(bert_logits)
            component_reference.parent.mkdir(parents=True, exist_ok=True)
            save_file({k: v.detach().cpu().contiguous() for k, v in tensors.items()}, str(component_reference))
        logging.info('session.wall_ms=%.3f component_reference=%s',
                     (time.perf_counter() - started) * 1000, component_reference)
        return
    if args.measure_vram:
        import threading
        import pynvml
        pynvml.nvmlInit()
        device = pynvml.nvmlDeviceGetHandleByIndex(0)
    for request in range(args.requests):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        if args.measure_vram:
            peak = [0]
            stopped = threading.Event()
            def monitor():
                while not stopped.is_set():
                    peak[0] = max(peak[0], max((p.usedGpuMemory for p in pynvml.nvmlDeviceGetComputeRunningProcesses(device)
                                               if p.pid == os.getpid()), default=0))
                    stopped.wait(0.01)
            monitor_thread = threading.Thread(target=monitor)
            monitor_thread.start()
        start = time.perf_counter()
        try:
            audio, rate = model(str(reference), str(melody), args.reference_text, args.text,
                               nfe_step=args.steps, cfg_strength=args.guidance_scale, seed=args.seed)
            torch.cuda.synchronize()
            wall = time.perf_counter() - start
        finally:
            if args.measure_vram:
                stopped.set()
                monitor_thread.join()
        duration = audio.shape[-1] / rate
        target = output if args.requests == 1 else output.with_name(f'{output.stem}-{request}{output.suffix}')
        sf.write(target, audio.transpose(0, 1).numpy(), rate, subtype='FLOAT')
        logging.info('request=%d session.wall_ms=%.3f audio.duration_sec=%.6f rtf=%.6f peak_allocated_mib=%.3f peak_reserved_mib=%.3f output=%s',
                     request, wall * 1000, duration, wall / duration,
                     torch.cuda.max_memory_allocated() / 2**20,
                     torch.cuda.max_memory_reserved() / 2**20, target)
        if args.measure_vram:
            if peak[0] == 0:
                raise RuntimeError('NVML returned no process-memory measurement')
            logging.info('request=%d peak_process_vram_mib=%.3f', request, peak[0] / 2**20)


if __name__ == '__main__':
    main()
