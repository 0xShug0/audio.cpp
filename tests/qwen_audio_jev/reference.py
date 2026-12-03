#!/usr/bin/env python3
"""Export identical prepared inputs and decision logits from the official HF API.

Run in the upstream repository's installed environment (or set PYTHONPATH to
its src directory). Outputs belong outside the source tree, e.g. build/logs/.
"""

import argparse
import json
from pathlib import Path
import time

import torch
from safetensors.torch import save_file
from qwen_audio_jev.hf import JevForAudioDecision
from qwen_audio_jev.hf.processing_jev import JevProcessor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--dtype", choices=("bf16", "f32"), default="bf16")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    request = json.loads(args.request.read_text())
    processor = JevProcessor.from_pretrained(args.model)
    model = JevForAudioDecision.from_pretrained(
        args.model, dtype=torch.bfloat16 if args.dtype == "bf16" else torch.float32, device_map={"": "cuda:0"},
        local_files_only=True, attn_implementation="sdpa")
    if request.get("streaming"):
        from qwen_audio_jev.hf.streaming_jev import streaming_inputs
        prepare = lambda: streaming_inputs(processor, request,
            pad_final_chunk=request.get("pad_final_chunk", False))[0]
    else:
        prepare = lambda: processor(request, base_dir=args.request.parent)
    # Keep upstream's full request -> frontend -> model -> readback path.
    with torch.inference_mode():
        warm_inputs = prepare()
        model(**warm_inputs.to("cuda:0"))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        captured = {}
        def capture_embeddings(module, positional, keywords):
            captured["embeddings"] = keywords["inputs_embeds"].detach()
        hook = model.language_model.register_forward_pre_hook(capture_embeddings, with_kwargs=True)
        started = time.perf_counter()
        inputs = prepare()
        fixture = {"tokens": inputs["input_ids"].cpu().contiguous(),
                   "begins": torch.tensor(inputs["feature_beg"], dtype=torch.int64)}
        if request.get("streaming"):
            fixture["streaming"] = torch.tensor([1], dtype=torch.int64)
        for i, features in enumerate(inputs["speech"]):
            fixture[f"features.{i}"] = features.cpu().contiguous()
        device_inputs = inputs.to("cuda:0")
        torch.cuda.synchronize()
        model_started = time.perf_counter()
        output = model(**device_inputs)
        fixture.update(choice=output.choice_logits.float().cpu().contiguous(),
                       noul=output.noul_logits.float().cpu().contiguous(),
                       score=output.score_logits.float().cpu().contiguous())
        torch.cuda.synchronize()
        model_elapsed = (time.perf_counter() - model_started) * 1000
        elapsed = (time.perf_counter() - started) * 1000
        hook.remove()
        fixture["embeddings"] = captured["embeddings"].float().cpu().contiguous()
        fixture["decision_state"] = output.decision_state.float().cpu().contiguous()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_file(fixture, str(args.output))
    report = {"session.wall_ms": elapsed,
              "qwen_audio_jev.pipeline_ms": model_elapsed,
              "threads": args.threads,
              "dtype": args.dtype,
              "cuda.peak_allocated_bytes": torch.cuda.max_memory_allocated(),
              "cuda.peak_reserved_bytes": torch.cuda.max_memory_reserved(),
              "tokens": inputs["input_ids"].numel(),
              "choice": fixture["choice"].flatten().tolist(),
              "noul": fixture["noul"].flatten().tolist(),
              "score": fixture["score"].flatten().tolist()}
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
