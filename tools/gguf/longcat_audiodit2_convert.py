#!/usr/bin/env python3
"""Convert a merged LongCat-AudioDiT2 NAR DMDR checkpoint to self-contained GGUF."""
import argparse
import json
import shutil
import subprocess
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True,help='Directory containing dmdr/config.json or the dmdr checkpoint itself.')
    parser.add_argument('--staging',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--type',choices=['f32','f16','q8_0'],default='f16')
    parser.add_argument('--converter',type=Path,default=Path('build/debug/bin/audiocpp_gguf'))
    parser.add_argument('--overwrite',action='store_true')
    args=parser.parse_args()
    root=args.source.resolve()
    if (root/'dmdr/config.json').is_file(): root=root/'dmdr'
    config=json.loads((root/'config.json').read_text())
    if config['architecture']!='nar' or config['family']!='dmd' or not config['merged']:
        raise ValueError('Expected a merged LongCat-AudioDiT2 NAR DMDR checkpoint')
    if args.output.exists() and not args.overwrite: parser.error('Output exists; pass --overwrite')
    index=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
    args.staging.mkdir(parents=True,exist_ok=True)
    staging=args.staging.resolve()
    weights={}
    for name in sorted(set(index.values())):
        weights.update(load_file(root/name))
    for name in list(weights):
        suffix='.parametrizations.weight.original1'
        if not name.endswith(suffix): continue
        prefix=name[:-len(suffix)]
        value=weights.pop(name)
        gain=weights.pop(prefix+'.parametrizations.weight.original0')
        weights[prefix+'.weight']=torch._weight_norm(value,gain,0).contiguous()
    for name in list(weights):
        if name.endswith('.adaln_scale_shift'):
            weights[name]=weights[name].reshape(1,6,config['hparams']['dit_dim']).contiguous()
    save_file(weights,staging/'model.safetensors')
    for name in ('config.json','spiece.model','LICENSE','LICENSE-APACHE-2.0','THIRD_PARTY_NOTICES.txt'):
        shutil.copyfile(root/name,staging/name)
    spec=Path(__file__).resolve().parents[2]/'model_specs/longcat_audiodit2.json'
    args.output.parent.mkdir(parents=True,exist_ok=True)
    command=[str(args.converter.resolve()),'--root',str(staging),'--family','longcat_audiodit2',
             '--model-spec',str(spec),'--input','model='+str(staging/'model.safetensors'),
             '--type',args.type,'--output',str(args.output.resolve()),'--log']
    # Preserve the waveform codec and numerical conditioning boundaries in F32.
    for pattern in ('model/vae.*','model/*.alpha','model/*.beta','model/*norm*','model/*.bias',
                    'model/*adaln_scale_shift','model/generator.transformer.time_embed.*',
                    'model/generator.transformer.adaln_global_mlp.*','model/generator.transformer.norm_out.*'):
        command+=['--keep-type',pattern+'=f32']
    if args.overwrite: command.append('--overwrite')
    subprocess.run(command,check=True)


if __name__=='__main__': main()
