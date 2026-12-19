"""Exercise the offline verification step against independent speaker probe outputs."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import wave

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli", type=Path)
    parser.add_argument("probe", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    reference = root / "assets/resources/a.wav"
    other = root / "assets/resources/c.wav"
    vectors = np.loadtxt(subprocess.check_output(
        [args.probe, args.model, reference, other]).splitlines())[:, 1:]
    cosine = np.dot(*vectors) / np.prod(np.linalg.norm(vectors, axis=1))
    assert cosine < 0.99

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        inputs = folder / "inputs"
        inputs.mkdir()
        shutil.copy(reference, inputs / "reference.wav")
        shutil.copy(other, inputs / "other.wav")
        example = json.loads((root / "assets/pipeline/verified_voice_cloning.json").read_text())
        verify, publish = example["steps"][-2:]
        verify["family"] = "redimnet" if vectors.shape[1] == 192 else "wespeaker"
        workflow = folder / "verify.json"
        definition = {"steps": [
            {"id": "clone", "type": "batch_inputs", "audio_dir": "inputs"},
            verify, publish,
        ]}

        # Same 30-second prefix, different tails. The output must retain the full candidate.
        with wave.open(str(root / "assets/resources/speech.wav"), "rb") as speech:
            rate = speech.getframerate()
            assert speech.getnchannels() == 1 and speech.getsampwidth() == 2
            prefix = np.frombuffer(speech.readframes(30 * rate), dtype="<i2").repeat(2).tobytes()
            tail = np.frombuffer(speech.readframes(30 * rate), dtype="<i2").repeat(2).tobytes()
        long_ref = folder / "long_ref.wav"
        for path, data in [(long_ref, prefix + tail), (inputs / "exact.wav", prefix),
                           (inputs / "long.wav", prefix + prefix)]:
            with wave.open(str(path), "wb") as wav:
                wav.setparams((2, 2, rate, 0, "NONE", ""))
                wav.writeframes(data)

        for case, threshold, expected in [
            ("long", "1", {"exact", "long"}),
            ("all", "-1", {"other", "reference"}), ("only_reference", "1", {"reference"}),
            ("none", "1", set()), ("invalid", "1.1", None),
        ]:
            if case == "all":
                (inputs / "exact.wav").unlink()
                (inputs / "long.wav").unlink()
            if case == "none":
                (inputs / "reference.wav").unlink()
            workflow.write_text(json.dumps({**definition, "batch_size": 3 if case == "long" else 0}))
            out = folder / case
            result = subprocess.run([
                args.cli, "--log", "--pipeline", workflow, "--out-dir", out, "--backend", "cpu",
                "--threads", "4", "--workflow-input", f"voice_ref={long_ref if case == 'long' else reference}",
                "--workflow-input", f"speaker_model={args.model.resolve()}",
                "--workflow-input", f"threshold={threshold}",
            ], stderr=subprocess.STDOUT, stdout=subprocess.PIPE, text=True)
            print(result.stdout)
            if expected is None:
                assert result.returncode != 0 and "threshold" in result.stdout
                continue
            result.check_returncode()
            manifest = json.loads((out / "workflow_manifest.json").read_text())
            report = json.loads(Path(manifest["verify.report_path"]).read_text())
            scores = {row["id"]: row for row in report["items"]}
            assert set(scores) == {p.stem for p in inputs.glob("*.wav")}
            if case == "long":
                with wave.open(str(out / "accepted/long.wav"), "rb") as wav:
                    assert wav.getnframes() == 60 * wav.getframerate()
            else:
                assert abs(scores["other"]["similarity"] - cosine) < 1e-5
            assert {key for key, row in scores.items() if row["accepted"]} == expected
            assert manifest["verify.count"] == manifest["publish.count"] == str(len(expected))
            assert {p.stem for p in (out / "accepted").glob("*.wav")} == expected


if __name__ == "__main__":
    main()
