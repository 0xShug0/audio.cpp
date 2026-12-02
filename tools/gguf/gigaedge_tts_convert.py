#!/usr/bin/env python3
"""Convert the GigaEdge TTS model part (ai-sage/GigaEdge-Models, directory tts/model) to a self-contained GGUF.

The part is a set of ONNX graphs (bert, text_qf0, full_text, flow, decoder, pause_predictor and the text models of
text/ru) plus the voice config and the Russian text data. The weights are read from the ONNX initializers without
running any model code; anonymous initializers get the name of the layer that uses them:

  * MatMul(x, W) followed by Add(bias) -> "<bias name minus .bias>.weight", stored transposed as [out, in];
  * GRU / LSTM W, R, B -> "<node path>.W/.R/.B" in the ONNX layout (gates z, r, h for GRU; i, o, f, c for LSTM);
  * other anonymous ones -> "<node path>.<input index>".

Every graph keeps its own prefix: bert., tq. (text_qf0), ft. (full_text), fl. (flow), dc. (decoder), pp. (pause
predictor), ts. (stress model), th. / th2. (homograph models). The voice config, the question rules, the BERT vocabulary
and the text data are embedded as sidecar files. The two dictionaries under CC BY-SA (morph.dict, yo.dict) are never
embedded: a GGUF that carried them would be an adapted database under that share-alike license (see the NOTICE of the
part); the runtime reads them from the original download (session option gigaedge_tts.text_data_path).

Dependencies: numpy, onnx, safetensors. The runtime needs no Python.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

GRAPHS = (
    ("bert", "models/bert.onnx"),
    ("tq", "models/text_qf0.onnx"),
    ("ft", "models/full_text.onnx"),
    ("fl", "models/flow.onnx"),
    ("dc", "models/decoder.onnx"),
    ("pp", "models/pause_predictor.onnx"),
)
TEXT_GRAPHS = (
    ("ts", "text/ru/stress.onnx"),
    ("th", "text/ru/homographs.onnx"),
    ("th2", "text/ru/homographs2.onnx"),
)
MODEL_FILES = ("voice.json", "question_rules.json", "bert_vocab.txt")
SHARE_ALIKE = ("morph.dict", "yo.dict")
# Tables that are added to activations rather than multiplied: they stay F32 in an F16 file.
KEEP_F32 = ("position_embeddings", "token_type_embeddings", "emb_rel_", "q_embeddings", "emb_g.", "tq.emb.weight")


def node_path(name: str) -> str:
    return name.strip("/").removesuffix("/MatMul").removesuffix("/Gemm").replace("/", ".")


def initializer_names(graph, onnx, numpy_helper):
    """name of each initializer -> (semantic name, transpose)."""
    producers = {}
    consumers = {}
    for node in graph.node:
        for output in node.output:
            producers[output] = node
        for index, value in enumerate(node.input):
            consumers.setdefault(value, []).append((node, index))
    out = {}
    for init in graph.initializer:
        name = init.name
        if not (name.startswith("onnx::") or name.isdigit()):
            out[name] = (name, False)
            continue
        users = consumers.get(name, [])
        if not users:
            continue
        node, index = users[0]
        if node.op_type in ("GRU", "LSTM"):
            key = node_path(node.name) if node.name else node.output[0]
            out[name] = (f"{key or node.op_type.lower()}.{'XWRB'[index]}", False)
            continue
        if node.op_type == "MatMul" and index == 1:
            follow = consumers.get(node.output[0], [])
            bias = None
            if follow and follow[0][0].op_type == "Add":
                for value in follow[0][0].input:
                    if value.endswith(".bias") or value.endswith("bias"):
                        bias = value
            if bias is not None and bias.endswith(".bias"):
                out[name] = (bias[: -len(".bias")] + ".weight", True)
                continue
        key = node_path(node.name) if node.name else node.output[0]
        out[name] = (f"{key}.{index}", False)
    return out


def follow_to_bias(node, consumers):
    """The bias added after a MatMul or a MatMulInteger (through its Cast and scale Mul), or None."""
    current = node
    for _ in range(3):
        users = consumers.get(current.output[0], [])
        if not users:
            return None
        current = users[0][0]
        if current.op_type == "Add":
            for value in current.input:
                if value.endswith(".bias"):
                    return value
            return None
        if current.op_type not in ("Cast", "Mul"):
            return None
    return None


def dequantized(graph, values, np):
    """Float weights of the dynamically quantized text models: name -> (semantic name, array [out, in] or table).

    MatMulInteger(x, W_q, x_zp, W_zp) -> W = (W_q - W_zp) * W_scale; a quantized table read by Gather and
    DequantizeLinear -> the dequantized table. The model is then run in float: close to the quantized original, not
    bit-equal to it (the original also quantizes the activations).
    """
    consumers = {}
    for node in graph.node:
        for index, value in enumerate(node.input):
            consumers.setdefault(value, []).append((node, index))
    out = {}
    for node in graph.node:
        if node.op_type == "MatMulInteger" and node.input[1] in values:
            q = node.input[1]
            base = q[: -len("_quantized")] if q.endswith("_quantized") else q
            scale = values[base + "_scale"].astype(np.float64)
            zero = values[base + "_zero_point"].astype(np.float64) if base + "_zero_point" in values else 0.0
            weight = ((values[q].astype(np.float64) - zero) * scale).astype(np.float32).T
            bias = follow_to_bias(node, consumers)
            if bias is None:
                raise ValueError(f"no bias after the quantized MatMul of {q}")
            out[q] = (bias[: -len(".bias")] + ".weight", weight)
        elif node.op_type == "Gather" and node.input[0] in values and node.input[0].endswith("_quantized"):
            q = node.input[0]
            base = q[: -len("_quantized")]
            scale = values[base + "_scale"].astype(np.float64)
            zero = values[base + "_zero_point"].astype(np.float64) if base + "_zero_point" in values else 0.0
            out[q] = (base, ((values[q].astype(np.float64) - zero) * scale).astype(np.float32))
    return out


def read_graph(path: Path, prefix: str, tensors: dict, np, onnx, numpy_helper):
    model = onnx.load(str(path), load_external_data=True)
    graph = model.graph
    values = {init.name: numpy_helper.to_array(init) for init in graph.initializer}
    quantized = dequantized(graph, values, np)
    names = initializer_names(graph, onnx, numpy_helper)
    for init in graph.initializer:
        name = init.name
        if name in quantized:
            semantic, value = quantized[name]
            transpose = False
        elif name == "embedding_codes":
            # The palette codes of the Silero homograph table, as int8 (code - 128): the runtime looks rows up.
            tensors[f"{prefix}.embedding_codes"] = np.ascontiguousarray((values[name].astype(np.int16) - 128).astype(np.int8))
            continue
        elif name in names:
            semantic, transpose = names[name]
            value = values[name]
        else:
            continue
        if name.endswith(("_scale", "_zero_point")) and name not in quantized:
            continue
        if transpose:
            value = value.T
        key = f"{prefix}.{semantic}"
        if key in tensors:
            raise ValueError(f"duplicate tensor name {key}")
        if not np.issubdtype(value.dtype, np.floating):
            continue  # shape constants of the export, quantized weights read above
        value = value.astype(np.float32)
        if value.ndim == 0:
            value = value.reshape(1)
        tensors[key] = np.ascontiguousarray(value)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="The tts/model directory of ai-sage/GigaEdge-Models")
    parser.add_argument("output", type=Path)
    parser.add_argument("--staging-dir", required=True, type=Path)
    parser.add_argument("--converter", type=Path, default=Path("build/debug/bin/audiocpp_gguf"))
    parser.add_argument("--spec", type=Path, default=Path("model_specs/gigaedge_tts.json"))
    parser.add_argument("--type", choices=["orig", "f16"], default="orig",
                        help="orig keeps F32; f16 stores the matrices and embeddings in F16 (vectors stay F32)")
    parser.add_argument("--f16-prefix", action="append", default=[],
                        help="with --type f16: only tensors with these prefixes go F16 (default: all matrices)")
    parser.add_argument("--no-text-models", action="store_true", help="leave out the stress and homograph models")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--command-out", type=Path,
                        help="stage, then write the audiocpp_gguf command (one argument per line) here")
    args = parser.parse_args()

    import numpy as np
    import onnx
    from onnx import numpy_helper
    from safetensors.numpy import save_file

    src = args.source
    voice = json.loads((src / "models/voice.json").read_text(encoding="utf-8"))
    if voice.get("model_type") != "vits" or voice.get("model_sample_rate") != 24000:
        raise ValueError("Expected the GigaEdge TTS voice (vits, 24 kHz)")

    tensors: dict = {}
    for prefix, rel in GRAPHS:
        read_graph(src / rel, prefix, tensors, np, onnx, numpy_helper)
    if not args.no_text_models:
        for prefix, rel in TEXT_GRAPHS:
            if (src / rel).exists():
                read_graph(src / rel, prefix, tensors, np, onnx, numpy_helper)

    staging = args.staging_dir
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    save_file(tensors, str(staging / "model.safetensors"))

    config = {
        "format": "gigaedge_tts_v1",
        "voices": {"voice_1": 0, "voice_2": 1},
        "default_voice": "voice_1",
        "text_models": not args.no_text_models,
        "share_alike_dictionaries": False,
    }
    (staging / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    sidecars = [("config.json", staging / "config.json")]
    for name in MODEL_FILES:
        if (src / "models" / name).exists():
            shutil.copyfile(src / "models" / name, staging / name)
            sidecars.append((name, staging / name))
    text_dir = staging / "text"
    text_dir.mkdir()
    for path in sorted((src / "text/ru").iterdir()):
        if path.suffix == ".onnx" or path.name == "homographs.data":
            continue
        if path.name in SHARE_ALIKE:  # CC BY-SA: never in the GGUF
            continue
        if args.no_text_models and path.name in ("stress_vocab.txt", "homographs_vocab.txt", "homographs2_vocab.txt",
                                                 "homographs_variants.tsv"):
            continue
        shutil.copyfile(path, text_dir / path.name)
        sidecars.append((f"text/{path.name}", text_dir / path.name))
    for name in ("NOTICE",):
        if (src / name).exists():
            shutil.copyfile(src / name, staging / name)
            sidecars.append((name, staging / name))
    if (src / "licenses").is_dir():
        (staging / "licenses").mkdir()
        for path in sorted((src / "licenses").iterdir()):
            shutil.copyfile(path, staging / "licenses" / path.name)
            sidecars.append((f"licenses/{path.name}", staging / "licenses" / path.name))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(args.converter.resolve()),
        "--input", str(staging / "model.safetensors"),
        "--output", str(args.output), "--type", "orig" if args.type == "orig" else "f16",
        "--family", "gigaedge_tts", "--model-spec", str(args.spec),
        "--root", str(staging),
    ]
    for name, path in sidecars:
        command += ["--sidecar", f"{path}={name}"]
    if args.type == "f16":
        for name, value in tensors.items():
            small_table = any(key in name for key in KEEP_F32) or (
                bool(args.f16_prefix) and not name.startswith(tuple(args.f16_prefix)))
            if value.ndim <= 1 or small_table or name.startswith(("th.", "th2.", "ts.")):
                command += ["--keep-type", f"{name}*=orig"]
    if args.overwrite:
        command += ["--overwrite"]
    if args.command_out:
        args.command_out.write_text("\n".join(command) + "\n")
        print(f"Staged GigaEdge TTS: {len(tensors)} tensors; command in {args.command_out}")
        return
    subprocess.run(command, check=True)
    print(f"Converted GigaEdge TTS: {len(tensors)} tensors, storage={args.type}")


if __name__ == "__main__":
    main()
