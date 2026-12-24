"""PyTorch parity reference for the Mini 1 C++ decoder."""
import argparse
from pathlib import Path
import struct
import gguf
import soundfile
import torch
import torch.nn.functional as F


class Decoder:
    def __init__(self, path):
        reader = gguf.GGUFReader(str(path))
        self.w = {t.name: torch.from_numpy(gguf.quants.dequantize(t.data, t.tensor_type).copy())
                  for t in reader.tensors}
        self.cfg = {k.split('.')[1]: v.contents() for k, v in reader.fields.items() if k.startswith('minidec.')}

    def seanet(self, x):
        w = self.w

        def snake(x, name):
            return x + (x * w[name+'.alpha']).sin().square() * w[name+'.inv']

        def conv(x, name, dilation=1):
            k = w[name+'.weight'].permute(1, 2, 0)
            return F.conv1d(F.pad(x.T, (dilation * (k.shape[-1]-1), 0)), k,
                            w[name+'.bias'], dilation=dilation).T

        x = conv(x, 'conv0')
        for i, stride in enumerate(self.cfg['ratios']):
            p = f'st{i}.'
            x = snake(x, p+'act')
            a, b = F.linear(x, w[p+'up.weight']).chunk(2, -1)
            x = (a + F.pad(b[:-1], (0, 0, 1, 0))).reshape(len(x)*stride, -1) + w[p+'up.bias']
            for j in range(1 + self.cfg['extra_res'][i]):
                r = p+f'res{j}.'
                y = conv(snake(x, r+'a1'), r+'conv1', 3**j)
                x = x + F.linear(snake(y, r+'a2'), w[r+'conv2.weight'], w[r+'conv2.bias'])
        return conv(snake(x, 'out.act'), 'out.conv').tanh().flatten()

    def __call__(self, latents):
        w = self.w
        latents = F.linear(F.linear(latents, w["latent.winv"]), w["latent.w_rvq"])
        x = F.linear((latents-w['norm.mean'])/w['norm.std'], w['inp.weight'], w['inp.bias'])
        up = w['up.weight'].T[:, None].contiguous()
        x = F.conv_transpose1d(x.T, up, w['up.bias'], stride=2, groups=x.shape[1]).T[:-2]
        n = len(x)
        head = x.shape[1] // self.cfg['heads']
        pos = torch.arange(n)
        angle = torch.outer(pos.float(), 10000 ** (-torch.arange(0, head, 2)/head))
        def rope(t):
            a, b = t.chunk(2, -1)
            return torch.cat((a*angle.cos()-b*angle.sin(), b*angle.cos()+a*angle.sin()), -1)
        def norm(x, key):
            return F.rms_norm(x, (x.shape[-1],), w[key], 1e-6)
        dist = pos[:, None] - pos
        mask = (dist >= 0) & (dist < self.cfg['window'])
        for i in range(self.cfg['layers']):
            p = f'tf.{i}.'
            q,k,v = F.linear(norm(x,p+'n1'), w[p+'qkv']).view(n,3,-1,head).permute(1,2,0,3)
            y = F.scaled_dot_product_attention(rope(q),rope(k),v,mask)
            x = x + F.linear(y.transpose(0,1).reshape(n,-1),w[p+'o'])*w[p+'ls1']
            y = norm(x,p+'n2')
            z = F.silu(F.linear(y,w[p+'w1g'])) * F.linear(y,w[p+'w1u'])
            x = x + F.linear(z,w[p+'w2'])*w[p+'ls2']
        return self.seanet(norm(x,'tf.norm'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('weights', type=Path)
    parser.add_argument('voice')
    parser.add_argument('output')
    parser.add_argument('--log', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(8)
    d = Decoder(args.weights/'neutts-decoder-q8_0.gguf')
    data = (args.weights/'voices'/f'{args.voice}.mtv').read_bytes()
    _, frames, width, _ = struct.unpack_from('<4sIII',data)
    x = torch.frombuffer(bytearray(data), dtype=torch.float32, count=frames*width, offset=16).view(frames,width)
    audio = d(x)
    assert torch.isfinite(audio).all() and len(audio) == frames*d.cfg['samples_per_frame']
    soundfile.write(args.output,audio.numpy(),d.cfg['sample_rate'])
    if args.log:
        print(args.voice,len(audio),audio.std().item(),audio.abs().max().item())
