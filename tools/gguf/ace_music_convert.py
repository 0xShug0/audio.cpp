#!/usr/bin/env python3
"""Pack the official ACE Music V1 Flash checkpoint into a self-contained GGUF.

The initial loop-state table follows the official Transformers implementation.
An existing upstream table is used unchanged. Physical transformer layers are
stored once; independent logical-visit caches belong to the inference session.
"""

import argparse
import json
import math
import importlib.metadata
from pathlib import Path
import shutil
import subprocess

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

TRAINING_LANGUAGES = (
    "en es pt ja fr ru ko de it tr id pl th hi sv vi ar he nl zh nb uk el tl fi hu cs hr da ca ro ms fa sr pa bn af ta az sk sw zu lv te bg lt kk is ur la"
).split()


def language_weights(staging):
    """Export the same py3langid classifier used by upstream dit_language()."""
    from py3langid.langid import LanguageIdentifier, MODEL_FILE
    identifier = LanguageIdentifier.from_pickled_model(MODEL_FILE)
    identifier.set_languages(TRAINING_LANGUAGES)
    states = len(identifier.tk_nextmove) // 256
    offsets, features = [0], []
    for state in range(states):
        features.extend(identifier.tk_output.get(state, ()))
        offsets.append(len(features))
    path = staging / "lyric_language.safetensors"
    save_file({
        "transitions": torch.tensor(identifier.tk_nextmove, dtype=torch.int32),
        "offsets": torch.tensor(offsets, dtype=torch.int32),
        "features": torch.tensor(features, dtype=torch.int32),
        "weights": torch.from_numpy(identifier.nb_ptc.copy()),
        "prior": torch.from_numpy(identifier.nb_pc.copy()),
    }, path)
    (staging / "lyric_language.json").write_text(json.dumps({"languages": identifier.nb_classes}) + "\n")
    distribution = importlib.metadata.distribution("py3langid")
    license_file = next(file for file in distribution.files if str(file).endswith("/LICENSE"))
    shutil.copyfile(distribution.locate_file(license_file), staging / "LICENSE-py3langid")
    return path


def decoder_weights(path):
    """Lower transposed convolutions to phase-packed ordinary convolutions.

    This is the exact stride/kernel rewrite in upstream's convert_audio_decoder.py.
    Tensor layout here is ordinary PyTorch OIHW, as used by Conv2dModule.
    """
    source = load_file(path)
    result = {}
    for name in ("act", "act2"):
        for parameter in ("alpha", "inverse_beta"):
            result[f"bottleneck.{name}.{parameter}"] = source[f"bottleneck_block.{name}.{parameter}"]
    for name in ("conv1", "conv2", "shortcut"):
        for parameter in ("weight", "bias"):
            result[f"bottleneck.{name}.{parameter}"] = source[f"bottleneck_block.{name}.{parameter}"]

    def taps(stride):
        if stride == 1:
            return [(0, (2, 1, 0))]
        pad = stride // 2
        return [((phase + pad) % stride,
                 (phase + pad + stride, phase + pad) if phase < pad
                 else (phase + pad, phase + pad - stride)) for phase in range(stride)]

    blocks = [("pre_split_block", (1, 1))] + [
        (f"decoder_stream.{i}", stride) for i, stride in
        enumerate(((2, 2), (2, 2), (1, 2), (1, 2), (1, 4), (1, 2), (1, 2)))]
    for index, (prefix, (stride_time, stride_frequency)) in enumerate(blocks):
        target = f"block.{index}"
        for parameter in ("alpha", "inverse_beta"):
            result[f"{target}.{parameter}"] = source[f"{prefix}.act.{parameter}"]
        result[f"{target}.conv1.weight"] = source[f"{prefix}.conv1.weight"].permute(0, 3, 1, 2).contiguous()
        result[f"{target}.conv1.bias"] = source[f"{prefix}.conv1.bias"]
        stored = source[f"{prefix}.transposed_conv.weight"]
        outputs, _, _, inputs = stored.shape
        time, frequency = taps(stride_time), taps(stride_frequency)
        kernel = torch.empty(outputs * stride_time * stride_frequency, inputs,
                             len(time[0][1]), len(frequency[0][1]))
        channels = torch.arange(outputs)
        for time_slot, time_taps in time:
            for frequency_slot, frequency_taps in frequency:
                rows = frequency_slot + stride_frequency * (time_slot + stride_time * channels)
                for t, time_index in enumerate(time_taps):
                    for f, frequency_index in enumerate(frequency_taps):
                        kernel[rows, :, t, f] = stored[:, time_index, frequency_index, :]
        result[f"{target}.upsample.weight"] = kernel
        result[f"{target}.shortcut.weight"] = source[f"{prefix}.projection.weight"][:, :, None, None].contiguous()
        result[f"{target}.bias"] = source[f"{prefix}.transposed_conv.bias"] + source[f"{prefix}.projection.bias"]
    result["output.weight"] = source["output_conv.weight"].permute(0, 3, 1, 2).contiguous()
    result["output.bias"] = source["output_conv.bias"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--staging", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--type", choices=("f16", "q8_0", "q4_0"), default="f16")
    parser.add_argument("--converter", type=Path, default=Path("build/debug/bin/audiocpp_gguf"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    source = args.source.resolve()
    staging = args.staging.resolve()
    if source == staging or source in staging.parents or staging in source.parents:
        parser.error("Source and staging must be separate directories")
    if args.output.exists() and not args.overwrite:
        parser.error("Output exists; pass --overwrite")

    config = json.loads((source / "lm/config.json").read_text())
    text = config["text_config"]
    loop = json.loads((source / "lm/loop/config.json").read_text())
    if sum(loop["layout"]) != text["num_hidden_layers"] or loop["injection"] != "orthoinj":
        raise ValueError("Expected the released orthogonal-injection loop layout")
    width = text["hidden_size"]
    parameters = load_file(source / "lm/loop/weights.safetensors")
    if set(parameters) != {"projection.weight", "log_a", "dt_bias"}:
        raise ValueError("Unexpected loop injection tensors")
    expected = {"projection.weight": (width, width), "log_a": (width,), "dt_bias": (width,)}
    for name, shape in expected.items():
        if tuple(parameters[name].shape) != shape:
            raise ValueError(f"Invalid loop tensor {name}: expected {shape}")
    # Match lm_transformers.LoopInjection, not NumPy's or another backend's RNG.
    table = source / "lm/loop/initial_state.safetensors"
    if table.is_file():
        initial = load_file(table)["initial_state"]
    else:
        generator = torch.Generator(device="cpu").manual_seed(42)
        initial = torch.randn(24576, width, generator=generator) / math.sqrt(width)
    if tuple(initial.shape) != (24576, width):
        raise ValueError("Initial loop state must have shape [24576, hidden_size]")
    step = torch.nn.functional.softplus(parameters["dt_bias"].float())
    parameters = {"projection.weight": parameters["projection.weight"],
                  "scale": step.to(torch.bfloat16),
                  "decay": torch.exp(-step * parameters["log_a"].float().exp()).to(torch.bfloat16),
                  "initial_state": initial.to(torch.bfloat16).contiguous()}

    # Explicit assets avoid copying unrelated/quantized upstream checkpoints.
    files = ["config.json", "LICENSE", "lm/config.json", "lm/tokenizer.json",
             "lm/tokenizer_config.json", "lm/loop/config.json", "dit/config.json",
             "dit/tokenizer/tokenizer.json", "dit/tokenizer/tokenizer_config.json",
             "dit/tokenizer/vocab.json", "dit/tokenizer/merges.txt", "decoder/config.json"]
    for name in files:
        destination = staging / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, destination)
    save_file(parameters, staging / "lm/loop/weights.safetensors")
    save_file(decoder_weights(source / "decoder/weights.safetensors"), staging / "decoder/weights.safetensors")
    # The two causal text towers have the existing Qwen35DecoderRuntime contract.
    # Align names only; embedding and normalization tensors remain unchanged.
    dit = load_file(source / "dit/weights.safetensors")
    for name in list(dit):
        for prefix in ("prompt_encoder", "lyrics_encoder"):
            old = prefix + ".transformer.layers."
            if name.startswith(old):
                dit[prefix + ".layers." + name[len(old):]] = dit.pop(name)
                break
    for name in ("model.proj_in.weight", "model.proj_out.weight"):
        if dit[name].shape[-1] != 1:
            raise ValueError(f"Expected pointwise conditioning projection: {name}")
        dit[name] = dit[name].squeeze(-1)
    # ConvTranspose1d stores input/output axes in the opposite order to Linear.
    dit["model.proj_out.weight"] = dit["model.proj_out.weight"].T.contiguous()
    for name in dit:
        if dit[name].ndim == 0:
            dit[name] = dit[name].reshape(1)
    save_file(dit, staging / "dit/weights.safetensors")
    del dit

    inputs = {"lm": source / "lm/model.safetensors",
              "loop": staging / "lm/loop/weights.safetensors",
              "dit": staging / "dit/weights.safetensors",
              "decoder": staging / "decoder/weights.safetensors",
              "language": language_weights(staging)}
    for component, path in inputs.items():
        # Opening the complete file rejects a partial download before conversion.
        with safe_open(path, framework="pt", device="cpu") as weights:
            if not weights.keys():
                raise ValueError(f"Empty {component} checkpoint: {path}")

    spec = Path(__file__).resolve().parents[2] / "model_specs/ace_music.json"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    command = [str(args.converter.resolve()), "--root", str(staging),
               "--family", "ace_music", "--model-spec", str(spec),
               "--type", args.type, "--output", str(args.output.resolve()), "--log"]
    for component, path in inputs.items():
        command += ["--input", f"{component}={path}"]
    # --keep-type accepts exact names or trailing prefixes, not shell globs.
    # Preserve codec/control tensors explicitly; decoder matrices follow the
    # official CUDA decoder's F16 storage even in the Q8 package.
    for component, path in inputs.items():
        with safe_open(path, framework="pt", device="cpu") as weights:
            for name in weights.keys():
                precision = None
                if component == "decoder":
                    precision = "f16" if name.endswith(".weight") else "orig"
                elif (component in ("loop", "language") or "norm" in name or "refiner" in name or
                      name.endswith((".bias", ".A_log", ".dt_bias", ".conv1d.weight"))):
                    precision = "orig"
                if precision:
                    command += ["--keep-type", f"{component}/{name}={precision}"]
    if args.overwrite:
        command.append("--overwrite")
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
