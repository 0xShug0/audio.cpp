#!/usr/bin/env python3
"""Extract folded FP32 ReDimNet2+ LMFT or WeSpeaker ResNet34-LM weights. No ONNX graph at runtime."""
import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import onnx
from safetensors.numpy import save_file


def extract(path, family):
    # This port implements the fixed topology of these two exports. A different
    # export can preserve tensor shapes but change strides or the pooling math.
    expected = {
        'redimnet': '567e20568262b39b1d78fb34d0b783759ce33a8033fb6fdc0436a6bd315e17ec',
        'wespeaker': 'c0c3a728e443f50cff1b876b982d401998ce4d67eff8ec1baf765c85aea6fa81',
    }
    with path.open('rb') as src:
        digest = hashlib.file_digest(src, 'sha256').hexdigest()
    if digest != expected[family]:
        raise ValueError(f'Unsupported {family} export ({digest}). See docs/models/speaker_encoders.md')
    graph = onnx.load(path).graph
    values = {t.name: onnx.numpy_helper.to_array(t) for t in graph.initializer}
    out = {}

    def put(name, value):
        out[name] = np.ascontiguousarray(value, dtype=np.float32)

    # Traverse the folded export in topological order. Exporter-generated
    # initializer names (particularly fused conv + BN) are not stable.
    ops = iter(graph.node)

    def take(kind):
        for node in ops:
            if node.op_type == kind:
                return node
            if node.op_type in ('Conv', 'BatchNormalization', 'Gemm', 'LayerNormalization'):
                raise ValueError(f'Expected {kind}, got {node.name}')
        raise ValueError(f'Missing {kind}')

    def conv(name):
        node = take('Conv')
        w = values[node.input[1]]
        if w.ndim == 3 and w.shape[2] == 1:
            w = w[:, :, 0]
        put(name + '.weight', w)
        if len(node.input) == 3:
            put(name + '.bias', values[node.input[2]])

    def batch_norm(name):
        node = take('BatchNormalization')
        gamma, beta, mean, var = (values[k] for k in node.input[1:])
        eps = next((a.f for a in node.attribute if a.name == 'epsilon'), 1e-5)
        scale = gamma / np.sqrt(var + eps)
        put(name + '.weight', scale)
        put(name + '.bias', beta - mean * scale)

    def channel_norm(name):
        for op, suffix in [('Mul', '.weight'), ('Add', '.bias')]:
            node = take(op)
            put(name + suffix, next(values[k] for k in node.input if k in values).flatten())

    if family == 'wespeaker':
        conv('stem')
        for s, blocks in enumerate([3, 4, 6, 3]):
            for b in range(blocks):
                block = f's{s}.b{b}.'
                conv(block + 'conv1')
                conv(block + 'conv2')
                if s and not b:
                    conv(block + 'shortcut')
    else:
        for name in ['pre', 'real', 'imag', 'mel']:
            conv(name)
        conv('stem')
        channel_norm('norm')
        for s, blocks in enumerate([3, 4, 5, 5, 4, 3, 0]):
            p = f's{s}.'
            for j in range(s + 1):
                node = take('Mul')
                while node.input[1] not in values:
                    node = take('Mul')
                put(p + f'mix{j}', values[node.input[1]].flatten())
            if s == 6:
                break
            conv(p + 'down')
            for b in range(blocks):
                block = p + f'b{b}.'
                conv(block + 'dw1')
                conv(block + 'pw1')
                batch_norm(block + 'bn')
                conv(block + 'dw2')
                conv(block + 'pw2')
            if s != 3:
                conv(p + 'project')
            conv(p + 'reduce')
            channel_norm(p + 'norm')
            for j in range(4):
                t = p + f't{j}.'
                conv(t + 'dw')
                batch_norm(t + 'bn')
                conv(t + 'pw')
            for j, layer in enumerate(['q', 'k', 'v', 'out', 'fc1', 'fc2']):
                node = take('MatMul')
                while node.input[1] not in values:  # skip QK and attention times V
                    node = take('MatMul')
                put(p + layer + '.weight', values[node.input[1]].T)
                bias = take('Add')
                put(p + layer + '.bias', next(values[k] for k in bias.input if k in values))
                if j in (3, 5):
                    norm = take('LayerNormalization')
                    key = p + ('attn_norm' if j == 3 else 'ff_norm')
                    put(key + '.weight', values[norm.input[1]])
                    put(key + '.bias', values[norm.input[2]])
            conv(p + 'expand')
        conv('final')
        conv('pool1')
        conv('pool2')
        batch_norm('pool_norm')
    node = take('Gemm')
    put('head.weight', values[node.input[1]])
    put('head.bias', values[node.input[2]])
    if node.output[0] != graph.output[0].name or out['head.weight'].shape != (
            (192, 4032) if family == 'redimnet' else (256, 5120)):
        raise ValueError('Unexpected speaker encoder output')
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('family', choices=['redimnet', 'wespeaker'])
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--converter', type=Path, required=True)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    tensors = extract(args.source, args.family)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        save_file(tensors, str(root / 'model.safetensors'))
        config = root / 'config.json'
        config.write_text(json.dumps({'model_type': args.family}))
        spec = Path(__file__).resolve().parents[2] / 'model_specs' / (args.family + '.json')
        cmd = [str(args.converter.resolve()), '--input', str(root / 'model.safetensors'),
               '--output', str(args.output), '--type', 'orig', '--family', args.family,
               '--model-spec', str(spec), '--root', tmp, '--sidecar', f'{config}=config.json']
        subprocess.run(cmd + (['--overwrite'] if args.overwrite else []), check=True)


if __name__ == '__main__':
    main()
