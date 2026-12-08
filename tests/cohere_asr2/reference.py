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
    parser.add_argument("--timestamps", action="store_true")
    parser.add_argument("--align-text", help="Force-align this transcript instead of generating text")
    parser.add_argument("--alignment-reference", type=Path, help="Write the official alignment head logits")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--length-penalty", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int)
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
    generation_options = {"num_beams": args.num_beams, "length_penalty": args.length_penalty}
    if args.max_tokens is not None:
        generation_options["max_new_tokens"] = args.max_tokens
    with torch.inference_mode():
        for repeat in range(args.repeats):
            if args.backend == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            inputs = processor.apply_transcription_request(waveform, language=None if args.language == "auto" else args.language,
                transcript_mode=args.transcript_mode).to(model.device, dtype=model.dtype)
            alignment_logits = None
            if args.align_text is not None:
                encoder = model.model.encoder(inputs["input_features"], attention_mask=inputs["attention_mask"],
                    output_hidden_states=[model.config.alignment_head_config.word_timestamp_layer + 1,
                        model.config.alignment_head_config.word_boundary_layer + 1])
                alignment_logits = model.get_alignment_logits(encoder, inputs["input_features"], inputs["attention_mask"])
                outputs = torch.empty((0, 0), dtype=torch.long)
                text = [args.align_text]
            elif args.timestamps:
                generated = model.generate(**inputs, return_alignment_logits=True, **generation_options)
                outputs, alignment_logits = generated.sequences, generated.alignment_logits
                text = processor.decode(outputs, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])
            else:
                outputs = model.generate(**inputs, **generation_options)
                text = processor.decode(outputs, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])
            aligned = None
            if alignment_logits is not None:
                aligned = processor.align_word_timestamps(text, alignment_logits, inputs["attention_mask"],
                    language=None if args.language == "auto" else args.language, audio_chunk_index=inputs["audio_chunk_index"])
            if args.backend == "cuda":
                torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            logging.info("session.wall_ms %.6f", elapsed)
            record = {"pid": os.getpid(), "transformers": importlib.metadata.version("transformers"), "torch": torch.__version__, "repeat": repeat, "session.wall_ms": elapsed, "text": text, "tokens": outputs.tolist(),
                "num_beams": args.num_beams, "length_penalty": args.length_penalty, "max_tokens": args.max_tokens,
                "alignment": aligned, "prompt": inputs["decoder_input_ids"].tolist(), "dtype": str(model.dtype),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated() if args.backend == "cuda" else None,
                "retained_allocated_bytes": torch.cuda.memory_allocated() if args.backend == "cuda" else None}
            records.append(record)
            logging.info("result %s", record)
        if args.alignment_reference:
            from safetensors.torch import save_file
            if alignment_logits is None:
                parser.error("--alignment-reference needs --timestamps or --align-text")
            save_file({"ctc_logits": alignment_logits.word_timestamp_logits.float().cpu().contiguous(),
                "boundary_logits": alignment_logits.word_boundary_logits.float().cpu().contiguous(),
                "attention_mask": inputs["attention_mask"].float().cpu().contiguous()}, args.alignment_reference)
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
