#!/usr/bin/env python3
"""Export the feature-input encoder of pyannote/wespeaker-voxceleb-resnet34-LM."""
import argparse
import hashlib
from pathlib import Path

import torch
from pyannote.audio import Model


class Encoder(torch.nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, features):
        return self.encoder(features)[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with args.checkpoint.open('rb') as src:
        digest = hashlib.file_digest(src, 'sha256').hexdigest()
    if digest != '366edf44f4c80889a3eb7a9d7bdf02c4aede3127f7dd15e274dcdb826b143c56':
        raise ValueError('Expected ResNet34-LM pytorch_model.bin at revision 837717d')
    torch.set_num_threads(2)
    model = Model.from_pretrained(str(args.checkpoint)).eval().cpu()
    with torch.inference_mode():
        torch.onnx.export(
            Encoder(model.resnet).eval(), torch.zeros(1, 298, 80), str(args.output),
            input_names=['features'], output_names=['embedding'],
            dynamic_axes={'features': {1: 'frames'}}, opset_version=17, dynamo=False,
        )


if __name__ == '__main__':
    main()
