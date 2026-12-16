#!/usr/bin/env python3
"""Build the audio.cpp Q8_0 GGUF packages of Gradium's Phonon 40m language checkpoints.

Downloads a pinned revision of gradium/phonon-40m-<lang>, converts it with the Phonon
Q8_0 recipe of docs/models/gradium_phonon.md and lays out the package that
model_specs/gradium_phonon.json installs from audio-cpp/audio.cpp-gguf:

    <output>/Gradium-Phonon-GGUF/40m-<lang>/phonon-40m-<lang>-q8_0.gguf
                                           default-voice.safetensors
                                           README.md  LICENSE  UPSTREAM.md

The upstream repos are gated: accept their access conditions on Hugging Face and set
HF_TOKEN (or log in with `hf auth login`). The weights, tokenizer and voices are
CC BY-NC 4.0; converting them does not change that.

    python3 tools/gguf/gradium_phonon_convert.py --lang ja ko --output models
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_FILES = ['config.json', 'tokenizer.model', 'model.safetensors', 'default-voice.safetensors', 'README.md']
# The CC BY-NC 4.0 legal text every Phonon 40m package ships, taken from the French package.
LICENSE_URL = ('https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/d10b30545a7488e023baf7e34833c26a431734d7/'
               'Gradium-Phonon-GGUF/40m-fr/LICENSE')
LICENSE_SHA256 = '41003d4a74749c0220e33dd415042164b5a1093ed401f36277234f772d22d3d0'
# Docs recipe: Q8_0 flow transformer linears, F32 Mimi, BF16 everything else.
RECIPE = [
    '--type', 'q8_0',
    '--exclude-prefix', 'flow_lm.flow.w_s_t',
    '--keep-type', 'mimi.*=f32',
    '--keep-type', 'flow_lm.flow_net.*=bf16',
    '--keep-type', 'flow_lm.condition_provider.*=bf16',
    '--keep-type', 'flow_lm.input_linear.*=bf16',
    '--keep-type', 'flow_lm.out_eos.*=bf16',
]

languages:dict = {
    'ar': dict(name="Arabic", revision="ca178996b704fe683460e475b7bdc4e409381382", text="مرحبا، هذا اختبار لتحويل النص إلى كلام."),
    'fi': dict(name="Finnish", revision="a824fb0974ccd069372022d154ce69c21835717c", text="Hei, tämä on puhesynteesin testi."),
    'fr': dict(name="French", revision="313e09abe39ebe470160d58b6e9adfd59a0f3e6a", text="Bonjour, ceci est un test de synthèse vocale."),
    'hi': dict(name="Hindi", revision="bca09534eb973fcacf087f67cab8e8400eba7451", text="नमस्ते, यह वाक् संश्लेषण का एक परीक्षण है।"),
    'it': dict(name="Italian", revision="8dee8696bdeb7e7df54792e656e9ae7c00ad1ea9", text="Ciao, questo è un test di sintesi vocale."),
    'ja': dict(name="Japanese", revision="3836dd92b398740fa098b4f1339adb057fa64a4a", text="こんにちは、これは音声合成のテストです。"),
    'ko': dict(name="Korean", revision="465cbb073b089036a411a2b4884be569ef59cc3d", text="안녕하세요, 이것은 음성 합성 테스트입니다."),
    'nl': dict(name="Dutch", revision="327dae12de9b8e6669f9a78ef0df08f13dc55b1d", text="Hallo, dit is een test van spraaksynthese."),
    'no': dict(name="Norwegian", revision="af20d77ddb926d808a064c09ad560b8dd493f4e5", text="Hei, dette er en test av talesyntese."),
    'pl': dict(name="Polish", revision="e8c97ceb00e15e1273849ed1e2114c0950409baf", text="Dzień dobry, to jest test syntezy mowy."),
    'sv': dict(name="Swedish", revision="0aa0272c5c36c98f82abe4c7019a76b5cd9296bd", text="Hej, det här är ett test av talsyntes."),
}

README_TEMPLATE = """---
license: cc-by-nc-4.0
base_model: {repo}
library_name: audio.cpp
pipeline_tag: text-to-speech
tags:
- gguf
- audio.cpp
---

# Gradium Phonon {name} 40M — audio.cpp GGUF

Audio.cpp-compatible conversion of [Gradium's phonon-40m-{lang}](https://huggingface.co/{repo}). Languages: {name}. Output: mono, 24 kHz. The default voice is copied unchanged from upstream.

## License — noncommercial use only

The model weights, embedded tokenizer and bundled default voice are licensed by Gradium under [Creative Commons Attribution-NonCommercial 4.0 International](https://creativecommons.org/licenses/by-nc/4.0/). See [LICENSE](LICENSE) for the complete terms and disclaimer, and [UPSTREAM.md](UPSTREAM.md) for the original model card.

Noncommercial redistribution and use are permitted subject to the license conditions. Commercial use requires separate permission from the relevant rights holder. Converting or quantizing these assets does not remove that restriction; audio.cpp's software license does not replace the assets' license. These are community conversions, without any claim of Gradium endorsement. Preserve the attribution, license notices and conversion notice when redistributing.

## Conversion and provenance

- Creator: Gradium. Source: https://huggingface.co/{repo}
- Source revision: `{revision}`.
- Converted using audio.cpp's existing Phonon Q8_0 recipe. Flow-transformer linear weights use Q8_0; Mimi stays F32, and flow-network, conditioner, input-projection and EOS weights stay BF16. The training-only `flow_lm.flow.w_s_t` prefix is excluded.
- `config.json` and `tokenizer.model` are embedded in `phonon-40m-{lang}-q8_0.gguf`, along with README and license notices. Keep `default-voice.safetensors` beside the GGUF.

## Usage

```bash
audiocpp_cli --family gradium_phonon --task tts \\
  --model models/Gradium-Phonon-GGUF/40m-{lang} --backend cuda \\
  --text "{text}" --out speech.wav --log
```

Select a backend supported by your build. Optional download or local import does not change the noncommercial restrictions.
"""


def hf_token()->Optional[str]:
    token = os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN')
    if token:
        return token.strip()
    cached = Path.home() / '.cache' / 'huggingface' / 'token'
    return cached.read_text(encoding='utf-8').strip() if cached.is_file() else None


def download(url:str, dest:Path, token:Optional[str])->None:
    if dest.is_file():
        return
    headers = {"User-Agent": "audio.cpp gradium_phonon_convert.py"}
    if token:
        headers['Authorization'] = f"Bearer {token}"
    partial = dest.with_name(dest.name + '.partial')
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers)) as response, partial.open('wb') as out:
            shutil.copyfileobj(response, out, 4 * 1024 * 1024)
    except urllib.error.HTTPError as error:
        partial.unlink(missing_ok=True)
        hint = " (accept the model's access conditions on Hugging Face and set HF_TOKEN)" if error.code in (401, 403) else ""
        raise SystemExit(f"download failed: {url}: HTTP {error.code}{hint}") from error
    partial.replace(dest)


def sha256(path:Path)->str:
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def build_package(lang:str, work:Path, output:Path, converter:Path, license_path:Path, token:Optional[str])->Path:
    entry = languages[lang]
    repo = f"gradium/phonon-40m-{lang}"
    # The GGUF embeds every small file of this folder; its name becomes general.name.
    source = work / f"phonon-40m-{lang}-source"
    # Downloads are reused, so a new pinned revision must not find the old files.
    upstream = work / f"phonon-40m-{lang}-{entry['revision'][:12]}"
    source.mkdir(parents=True, exist_ok=True)
    upstream.mkdir(parents=True, exist_ok=True)
    for name in SOURCE_FILES:
        target = upstream / name
        download(f"https://huggingface.co/{repo}/resolve/{entry['revision']}/{name}", target, token)
        if name != 'README.md':
            shutil.copyfile(target, source / name)
    readme = README_TEMPLATE.format(repo=repo, lang=lang, **entry)
    (source / 'README.md').write_text(readme, encoding='utf-8')
    shutil.copyfile(license_path, source / 'LICENSE')

    package = output / 'Gradium-Phonon-GGUF' / f"40m-{lang}"
    package.mkdir(parents=True, exist_ok=True)
    gguf = package / f"phonon-40m-{lang}-q8_0.gguf"
    command = [str(converter), '--input', str(source / 'model.safetensors'), '--root', str(source),
               '--family', 'gradium_phonon', '--output', str(gguf), *RECIPE, '--overwrite']
    subprocess.run(command, check=True)
    shutil.copyfile(source / 'default-voice.safetensors', package / 'default-voice.safetensors')
    shutil.copyfile(source / 'README.md', package / 'README.md')
    shutil.copyfile(source / 'LICENSE', package / 'LICENSE')
    shutil.copyfile(upstream / 'README.md', package / 'UPSTREAM.md')
    return package


def main()->int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--lang', nargs='+', required=True, choices=sorted(languages), help="checkpoint languages to build")
    parser.add_argument('--output', type=Path, default=REPO_ROOT / 'models', help="models root for Gradium-Phonon-GGUF/40m-<lang>")
    parser.add_argument('--work', type=Path, default=None, help="download and staging folder (default <output>/.gradium-phonon-work)")
    parser.add_argument('--converter', type=Path, default=REPO_ROOT / 'build' / 'debug' / 'bin' / 'audiocpp_gguf', help="audiocpp_gguf binary")
    args = parser.parse_args()
    if not args.converter.is_file():
        parser.error(f"audiocpp_gguf not found: {args.converter}")
    work = args.work or args.output / '.gradium-phonon-work'
    work.mkdir(parents=True, exist_ok=True)
    token = hf_token()

    license_path = work / 'LICENSE.cc-by-nc-4.0'
    download(LICENSE_URL, license_path, None)
    if sha256(license_path) != LICENSE_SHA256:
        license_path.unlink()
        raise SystemExit(f"unexpected LICENSE content from {LICENSE_URL}")

    for lang in args.lang:
        package = build_package(lang, work, args.output, args.converter, license_path, token)
        print(f"{lang}: {package}")
        for path in sorted(package.iterdir()):
            print(f"  {path.name} {path.stat().st_size} sha256={sha256(path)}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
