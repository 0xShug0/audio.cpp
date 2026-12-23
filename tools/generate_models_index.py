#!/usr/bin/env python3
"""Generate docs/models/index.md from model_specs/*.json.

Groups families by task type and lists every downloadable package with its
resolved Hugging Face link. Mirrors the download-merge logic of
tools/model_manager_v2.py (package_defaults.download + package.download).

Usage:
  python3 tools/generate_models_index.py           # write docs/models/index.md
  python3 tools/generate_models_index.py --check   # fail if the committed index is stale
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote

REPO_ROOT = Path(__file__).resolve().parents[1]
SPECS_DIR = REPO_ROOT / "model_specs"
OUTPUT = REPO_ROOT / "docs" / "models" / "index.md"

HF_ENDPOINT = "https://huggingface.co"
MAX_INLINE_FILES = 4  # packages with more files collapse to a folder link

TASK_LABELS = {
    "tts": "Text-to-speech",
    "clone": "Voice cloning",
    "asr": "Speech recognition (ASR)",
    "s2s": "Speech-to-speech",
    "music": "Music generation",
    "design": "Sound design",
    "sep": "Source separation",
    "sfx": "Sound effects",
    "vc": "Voice conversion",
    "edit": "Audio editing",
    "midi": "MIDI",
    "classify": "Audio classification",
    "align": "Forced alignment",
    "vad": "Voice activity detection (VAD)",
    "wake_word": "Wake word",
    "diar": "Diarization",
    "svc": "Singing voice conversion",
    "turn": "Turn detection",
    "speaker": "Speaker encoders",
}

TASK_ORDER = [
    "tts", "clone", "svc", "asr", "diar", "align", "vad", "wake_word", "turn",
    "s2s", "vc", "music", "sfx", "design", "sep", "edit", "midi", "classify",
    "speaker",
]

STATUS_ORDER = {"supported": 0, "community": 1, "testing": 2, "experimental": 3, "wip": 4}


def merged_download(spec: dict, package: dict) -> dict:
    download = dict(spec.get("package_defaults", {}).get("download", {}))
    download.update(package.get("download", {}))
    return download


def hf_url(repo: str, revision: str, path: str) -> str:
    revision = quote(revision, safe="") if revision else "main"
    return f"{HF_ENDPOINT}/{repo}/resolve/{revision}/{quote(path)}"


def hf_tree_url(repo: str, revision: str, directory: str) -> str:
    revision = quote(revision, safe="") if revision else "main"
    return f"{HF_ENDPOINT}/{repo}/tree/{revision}/{quote(directory)}"


def common_directory(files: list[str]) -> str:
    """Longest shared directory prefix of a file list ('' when files are top-level)."""
    parts = [f.rsplit("/", 1)[0] for f in files if "/" in f]
    if not parts or any("/" not in f for f in files):
        return ""
    common = parts[0].split("/")
    for part in parts[1:]:
        segments = part.split("/")
        common = common[: min(len(common), len(segments))]
        while common and common != segments[: len(common)]:
            common = common[:-1]
    return "/".join(common)


def package_links(spec: dict, package: dict) -> list[str]:
    """Markdown link bullets for one package, or a plain note when unresolvable."""
    download = merged_download(spec, package)
    kind = download.get("kind", "")
    repo = download.get("repo", "")
    files = package.get("files", [])
    if not repo:
        return ["(no published package; convert your own weights)"]
    if kind == "huggingface_snapshot":
        revision = download.get("revision", "main")
        gated = " **(gated: accept the repo license first)**" if download.get("gated") else ""
        if not files:
            return [f"[repo](https://huggingface.co/{repo}){gated}"]
        if len(files) > MAX_INLINE_FILES:
            directory = common_directory(files)
            if directory:
                label = f"[{directory}/]({hf_tree_url(repo, revision, directory)})"
            else:
                label = f"[repo root](https://huggingface.co/{repo}/tree/{quote(revision, safe='')})"
            return [f"{label}, {len(files)} files{gated}"]
        links = [f"[`{f}`]({hf_url(repo, revision, f)})" for f in files]
        return [", ".join(links) + gated]
    if kind == "modelscope_snapshot":
        return [f"[ModelScope repo](https://modelscope.cn/models/{repo})"]
    return [f"[repo](https://huggingface.co/{repo}) ({kind})"]


def family_entry(spec: dict) -> list[str]:
    family = spec.get("family", "?")
    name = spec.get("display_name", family)
    status = spec.get("status", "")
    badge = f" - {status}" if status else ""
    lines = [f"### {name} (`{family}`){badge}"]
    description = spec.get("description", "").strip()
    if description:
        lines.append("")
        lines.append(description)
    packages = spec.get("packages", [])
    if packages:
        package_lines = []
        for package in packages:
            default = " **(default)**" if package.get("default") else ""
            precision = package.get("precision", "")
            label = package.get("display_name") or package.get("id", "?")
            if precision and precision.lower() not in label.lower():
                label += f" ({precision})"
            package_lines.append(f"- **{label}**{default}: {', '.join(package_links(spec, package))}")
        lines.append("")
        plural = "package" if len(packages) == 1 else "packages"
        lines.append("<details>")
        lines.append(f"<summary>{len(packages)} {plural}</summary>")
        lines.append("")
        lines.extend(package_lines)
        lines.append("")
        lines.append("</details>")
    else:
        lines.append("")
        lines.append("No downloadable packages in the spec.")
    return lines


def render_index(specs: list[dict]) -> str:
    by_task: dict[str, list[dict]] = defaultdict(list)
    for spec in specs:
        for task in spec.get("tasks", []):
            by_task[task].append(spec)

    ordered_tasks = [t for t in TASK_ORDER if t in by_task]
    ordered_tasks += sorted(set(by_task) - set(TASK_ORDER))

    out = ["# Models", ""]
    out.append("Auto-generated from `model_specs/*.json`.")
    out.append("")
    out.append("## Contents")
    out.append("")
    for task in ordered_tasks:
        anchor = TASK_LABELS.get(task, task).lower().replace(" ", "-").replace("(", "").replace(")", "")
        out.append(f"- [{TASK_LABELS.get(task, task)}](#{anchor}) ({len(by_task[task])})")
    out.append("")
    for task in ordered_tasks:
        label = TASK_LABELS.get(task, task)
        out.append(f"## {label}")
        out.append("")
        families = sorted(
            by_task[task],
            key=lambda s: (STATUS_ORDER.get(s.get("status", ""), 9), s.get("family", "")),
        )
        for spec in families:
            out.append("")
            out.extend(family_entry(spec))
        out.append("")

    return "\n".join(out).rstrip() + "\n"


def load_specs(specs_dir: Path) -> list[dict]:
    specs = []
    for path in sorted(specs_dir.glob("*.json")):
        try:
            specs.append(json.loads(path.read_text(encoding="utf-8")))
        except json.JSONDecodeError as error:
            print(f"warning: skipping {path.name}: {error}", file=sys.stderr)
    return specs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="compare against the committed index instead of writing it; exit 1 when stale",
    )
    args = parser.parse_args()

    specs = load_specs(SPECS_DIR)
    text = render_index(specs)
    relative = OUTPUT.relative_to(REPO_ROOT)

    if args.check:
        current = OUTPUT.read_text(encoding="utf-8") if OUTPUT.exists() else None
        if current != text:
            print(
                f"{relative} is stale or missing; run: python3 tools/generate_models_index.py",
                file=sys.stderr,
            )
            return 1
        print(f"{relative} is up to date ({len(specs)} families)")
        return 0

    OUTPUT.write_text(text, encoding="utf-8")
    print(f"wrote {relative} ({len(specs)} families)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
