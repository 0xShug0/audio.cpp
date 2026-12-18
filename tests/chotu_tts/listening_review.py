"""Generate labeled Python/native listening samples and exact-input PCM checks.

Reuses the pinned Python reference and the registered native session probe.
Listening samples are not a perceptual score; human review is recorded separately.
"""
import argparse
import html
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from cpp_parity import export, file_hash


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model-dir", "gguf", "native-probe", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--texts", type=Path, default=Path(__file__).with_name("texts.json"))
    args = parser.parse_args()
    model = args.model_dir / "chotu_tts_v0_3_fp32.onnx"
    if file_hash(model) != "6b58e02fed437fca06aa0d98881608af10d6367e9b412aac77c6e65ff6009f4f":
        raise ValueError("requires the pinned Chotu v0.3 FP32 checkpoint")
    args.output.mkdir(parents=True, exist_ok=False)
    vocabulary = json.loads((args.model_dir / "vocab.json").read_text(encoding="utf-8"))
    symbols = {value:key for key,value in vocabulary.items()}
    selected = ("conversation", "raw_numbers", "long")
    cases, pairs = [], []
    for voice in ("af_heart", "bf_emma"):
        manifest_path = args.output / (voice + "_cases.json")
        export(SimpleNamespace(model_dir=args.model_dir, british=voice.startswith("b"),
            texts=args.texts, output=manifest_path))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["cases"] = [item for item in manifest["cases"] if item["id"] in selected]
        if {item["id"] for item in manifest["cases"]} != set(selected):
            raise ValueError("texts must contain conversation, raw_numbers and long")
        write_json(manifest_path, manifest)
        subprocess.run([sys.executable, str(Path(__file__).with_name("cpp_parity.py")), "run",
            "--model", str(model), "--voice", str(args.model_dir / "voices" / (voice + ".bin")),
            "--cases", str(manifest_path), "--output", str(args.output / voice), "--repeats", "1"], check=True)
        for item in manifest["cases"]:
            case_id = voice + "_" + item["id"]
            # Reconstruct the exact upstream filtered token sequence, including
            # its deliberate out-of-vocabulary filtering. The native API is strict.
            phones = "".join(symbols[value] for value in item["ids"][1:-1])
            cases.extend([
                {"id":case_id, "text":item["text"], "options":{"voice_id":voice}, "option_arrays":{"phonemes":[phones]}},
                {"id":case_id + "_text", "text":item["text"], "options":{"voice_id":voice}},
            ])
            pairs.append({"id":case_id,"voice":voice,"case":item["id"],"text":item["text"],
                "reference_phonemes":item["phonemes"],"filtered_phonemes":phones,"filtered_symbols":item["unmapped"]})
    native_cases = args.output / "native_cases.json"
    write_json(native_cases, {"cases":cases})
    subprocess.run([str(args.native_probe.resolve()), str(args.gguf.resolve()), str(native_cases),
        str(args.output / "native")], check=True)
    rows = []
    for pair in pairs:
        case_id = pair["id"]
        reference_path = Path(pair["voice"]) / (pair["case"] + ".wav")
        expected = np.fromfile(args.output / pair["voice"] / (pair["case"] + ".f32"), dtype="<f4")
        actual = np.fromfile(args.output / "native" / (case_id + ".f32"), dtype="<f4")
        text_audio = np.fromfile(args.output / "native" / (case_id + "_text.f32"), dtype="<f4")
        if actual.shape != expected.shape or not actual.size or not all(np.isfinite(a).all() for a in (actual,expected,text_audio)):
            raise ValueError("invalid or mismatched PCM: " + case_id)
        error = actual.astype(np.float64) - expected
        rms = float(np.sqrt(np.mean(error ** 2)))
        relative = float(np.linalg.norm(error) / max(np.linalg.norm(expected.astype(np.float64)), 1e-12))
        maximum = float(np.max(np.abs(error)))
        native_wav, text_wav, ab_wav = (case_id + suffix for suffix in ("_native.wav","_text.wav","_ab.wav"))
        sf.write(args.output / native_wav, actual, 24000, subtype="PCM_16")
        sf.write(args.output / text_wav, text_audio, 24000, subtype="PCM_16")
        sf.write(args.output / ab_wav, np.concatenate((expected,np.zeros(24000,dtype=np.float32),actual)), 24000, subtype="PCM_16")
        pair.update({"seconds":len(actual) / 24000,"native_text_seconds":len(text_audio) / 24000,
            "max_abs":maximum,"rms":rms,"relative_l2":relative,"snr_db":None if relative == 0 else float(-20*np.log10(relative)),
            "passed":maximum <= .01 and rms <= .001 and relative <= .01,
            "reference_wav":reference_path.as_posix(),"native_wav":native_wav,"native_text_wav":text_wav,"ab_wav":ab_wav})
        cells = "".join(f'<td><audio controls preload="none" src="{html.escape(str(path))}"></audio></td>'
            for path in (reference_path.as_posix(),native_wav,text_wav,ab_wav))
        rows.append(f'<tr><th>{html.escape(case_id)}</th>{cells}</tr><tr><td colspan="5">{html.escape(pair["text"])}</td></tr>')
    report = {"passed":all(pair["passed"] for pair in pairs),"perceptual_review":"not assessed by this script",
        "onnx_sha256":file_hash(model),"gguf_sha256":file_hash(args.gguf),"pairs":pairs}
    write_json(args.output / "report.json", report)
    page = '''<!doctype html><meta charset="utf-8"><title>Chotu listening comparison</title>
<style>body{font:16px system-ui;margin:2rem;color:#17233b}table{border-collapse:collapse}th,td{padding:12px;border:1px solid #ccd4df}audio{width:240px}p{max-width:1000px}</style>
<h1>Chotu: Python / native C++</h1>
<p>First compare Python with native using identical phonemes. The A/B track plays Python, one second of silence, then native. No normalization, trimming or alignment is applied. WAV previews use PCM16; numerical checks use the original float samples.</p>
<p>The native text column uses eSpeak fallback and the framework text chunker. It can differ in pronunciation, duration and prosody from full Misaki. This is a separate frontend comparison, not a same-input parity claim. Listen for missing words, artifacts, voice consistency and endings. These samples do not constitute a completed human listening evaluation.</p>
<table><tr><th>Case</th><th>Python / full Misaki</th><th>C++ / identical phonemes</th><th>C++ / text frontend</th><th>Python then C++</th></tr>'''
    (args.output / "index.html").write_text(page + "".join(rows) + "</table>", encoding="utf-8")
    print(json.dumps({"passed":report["passed"],"pairs":len(pairs),"page":str(args.output / "index.html")}, indent=2))
    if not report["passed"]: raise SystemExit(1)


if __name__ == "__main__":
    main()
