#!/usr/bin/env python3
"""Run the official Transformers Cohere Transcribe 2.0 inference path."""
import argparse
import json
import logging
import os
import importlib.metadata
from pathlib import Path
import time

import torch
import soundfile as sf
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Write a full teacher-forced decoder boundary fixture")
    parser.add_argument("--language", default="en")
    parser.add_argument("--transcript-mode", choices=("verbatim", "clean"), default="verbatim")
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--log", action="store_true", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(args.model, dtype=getattr(torch, args.dtype),
        attn_implementation="sdpa").to(args.backend).eval()
    waveform, rate = sf.read(args.audio, dtype="float32")
    if rate != 16000 or waveform.ndim != 1:
        raise ValueError("Reference input must be mono 16 kHz")
    records = []
    with torch.inference_mode():
        for repeat in range(2):
            if args.backend == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            inputs = processor.apply_transcription_request(waveform, language=None if args.language == "auto" else args.language,
                transcript_mode=args.transcript_mode).to(model.device, dtype=model.dtype)
            outputs = model.generate(**inputs)
            text = processor.decode(outputs, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])
            if args.backend == "cuda":
                torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            logging.info("session.wall_ms %.6f", elapsed)
            record = {"pid": os.getpid(), "transformers": importlib.metadata.version("transformers"), "torch": torch.__version__, "repeat": repeat, "session.wall_ms": elapsed, "text": text, "tokens": outputs.tolist(),
                "prompt": inputs["decoder_input_ids"].tolist(), "dtype": str(model.dtype),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated() if args.backend == "cuda" else None,
                "retained_allocated_bytes": torch.cuda.memory_allocated() if args.backend == "cuda" else None}
            records.append(record)
            logging.info("result %s", record)
        if args.reference:
            from safetensors.torch import save_file
            decoder_tokens = outputs[:, :-1]
            teacher = model(input_features=inputs["input_features"], attention_mask=inputs["attention_mask"],
                decoder_input_ids=decoder_tokens, use_cache=False)
            save_file({"decoder_tokens": decoder_tokens.float().cpu().contiguous(),
                "logits": teacher.logits.float().cpu().contiguous()}, args.reference)
    args.output.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
