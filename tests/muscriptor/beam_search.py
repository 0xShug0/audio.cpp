"""Exercise MuScriptor Small F32 beam search on a non-silent piano recording."""

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli")
    parser.add_argument("model")
    parser.add_argument("audio")
    parser.add_argument("--backend", default="cpu")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        for beams in (2, 4):
            output = Path(tmp) / f"beam{beams}.json"
            log = Path(tmp) / f"beam{beams}.log"
            subprocess.run([
                args.cli, "--task", "midi", "--family", "muscriptor", "--model", args.model,
                "--backend", args.backend, "--audio", args.audio, "--num-beams", str(beams),
                "--request-option", "output_format=json", "--out", str(output),
                "--log-file", str(log),
            ], check=True)
            if not json.loads(output.read_text()):
                raise RuntimeError("expected notes from the piano recording")
            moves = re.search(r"muscriptor\.decode\.cache_reorder_changed_calls (\d+)", log.read_text())
            if not moves or int(moves[1]) == 0:
                raise RuntimeError(f"no beam changed cache rows at width {beams}")


if __name__ == "__main__":
    main()
