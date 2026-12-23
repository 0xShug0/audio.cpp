"""Run the original VoXtream3 implementation with explicit local checkpoints.

Only checkpoint acquisition is redirected. Model, frontend, sampling, streaming
and decoder execution come from the supplied upstream checkout unchanged.
"""

import argparse
import json
import logging
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--speaker-upstream", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--mimi", type=Path, required=True)
    parser.add_argument("--speaker", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=104729)
    parser.add_argument("--language", default="en")
    parser.add_argument("--duration-sec", type=float, default=300)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--log", action="store_true", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(8)
    sys.path.insert(0, str(args.upstream.resolve()))
    sys.path.insert(0, str(args.speaker_upstream.resolve()))
    from redimnet2.redimnet2 import ReDimNet2Wrap
    from voxtream.config import SpeechGeneratorConfig
    from voxtream.generator import SpeechGenerator
    import voxtream.utils.generator.setup as setup
    config = json.loads((args.upstream / "configs/generator.json").read_text())
    config.update(model_repo=str(args.model_dir.resolve()),
                  model_weight_path=str((args.model_dir / "model.safetensors").resolve()),
                  model_config_path=str((args.model_dir / "config.json").resolve()),
                  phoneme_vocab_path=str((args.model_dir / "phoneme_vocab.json").resolve()),
                  gguf=False, max_audio_length_ms=int(args.duration_sec * 1000))

    def local_mimi(repo, filename):
        if (repo, filename) != (config["mimi_repo"], config["mimi_name"]):
            raise ValueError(f"unexpected checkpoint lookup: {repo}/{filename}")
        return str(args.mimi.resolve())

    def local_speaker(repo, name, **kwargs):
        if repo != config["spk_enc_repo"] or name != "redimnet2":
            raise ValueError(f"unexpected speaker model lookup: {repo}/{name}")
        checkpoint = torch.load(args.speaker, weights_only=True, map_location="cpu")
        encoder = ReDimNet2Wrap(**checkpoint["model_config"])
        encoder.load_state_dict(checkpoint["state_dict"])
        return encoder

    with patch.object(setup, "hf_hub_download", local_mimi), patch.object(torch.hub, "load", local_speaker):
        generator = SpeechGenerator(SpeechGeneratorConfig(**config))
    # Encode once for the same warmed-reference workload as C++ voice_cache_slots.
    encoding = generator.encode_prompt(args.reference)
    args.output.mkdir(parents=True, exist_ok=True)
    for repeat in range(args.repeats):
        torch.manual_seed(args.seed)
        torch.cuda.synchronize()
        start = time.perf_counter()
        first = None
        frames = []
        for frame, _ in generator.generate_stream(args.reference, args.text,
                prompt_encoding=encoding, language=args.language):
            if first is None:
                first = time.perf_counter() - start
            frames.append(frame.copy())
        torch.cuda.synchronize()
        wall = time.perf_counter() - start
        waveform = np.concatenate(frames)
        sf.write(args.output / f"upstream-{repeat}.wav", waveform, 24000, subtype="PCM_16")
        duration = waveform.size / 24000
        result = dict(repeat=repeat, seed=args.seed, wall_ms=wall * 1000,
                      ttfa_ms=first * 1000, duration_sec=duration, rtf=wall / duration)
        (args.output / f"upstream-{repeat}.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
