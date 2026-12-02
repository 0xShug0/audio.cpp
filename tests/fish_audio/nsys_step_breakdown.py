#!/usr/bin/env python3
"""Per-step GPU breakdown of a Fish Audio S2 run from an Nsight Systems sqlite export.

    python tests/fish_audio/nsys_step_breakdown.py REPORT.sqlite [--split exact_topk_kernel|dtoh] [--top N]

Splits the trace into decode steps at each launch of the device fast-AR
sampler kernel (exact_topk_kernel, the default; any kernel name works), or,
with --split dtoh, at each device-to-host copy of the most frequent size: the
host-sampling path reads the logits back once per step. Each step runs from the end of one split event
to the end of the next. A step with more than twice the median kernel count is
a slow (text-model) step; one with more than three times the median slow-step
kernel count or span is "other" (prefill and codec work between generate
calls) and is only counted. When the slow step samples on the host, as the
device sampler does for the semantic token, a slow step also holds its
frame's first fast-AR step. Prints, per fast and slow step, the span, kernel time, memcpy
time and idle gap, the kernel mix and the memcpys.

Standard library only. Exit 2 on unreadable input or fewer than three split
events.
"""
from __future__ import annotations

import argparse
import bisect
import collections
import sqlite3
import statistics
import sys
from pathlib import Path

COPY_KINDS = {1: "HtoD", 2: "DtoH", 8: "DtoD", 10: "PtoP"}


def load(path: Path):
    if not path.is_file():
        raise ValueError(f"{path}: no such file")
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        tables = {row[0] for row in db.execute("select name from sqlite_master where type = 'table'")}
        if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables or "StringIds" not in tables:
            raise ValueError(f"{path}: no CUDA kernel table; capture with nsys profile -t cuda --export sqlite")
        names = dict(db.execute("select id, value from StringIds"))
        kernels = [(start, end, names[name]) for start, end, name in db.execute(
            "select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start")]
        copies = []
        if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
            copies = db.execute("select start, end, bytes, copyKind from CUPTI_ACTIVITY_KIND_MEMCPY "
                                "order by start").fetchall()
    except sqlite3.DatabaseError as error:
        raise ValueError(f"{path}: {error}") from error
    finally:
        db.close()
    return kernels, copies


def busy_union(kernels, copies):
    events = sorted([(s, e) for s, e, _ in kernels] + [(s, e) for s, e, _, _ in copies])
    starts, ends, prefix = [], [], [0]
    for start, end in events:
        if ends and start <= ends[-1]:
            ends[-1] = max(ends[-1], end)
            prefix[-1] = prefix[-2] + ends[-1] - starts[-1]
        else:
            starts.append(start)
            ends.append(end)
            prefix.append(prefix[-1] + end - start)
    return starts, ends, prefix


def busy_between(union, a, b):
    starts, ends, prefix = union
    lo = bisect.bisect_right(ends, a)
    hi = bisect.bisect_left(starts, b)
    if lo >= hi:
        return 0
    total = prefix[hi] - prefix[lo]
    total -= max(0, a - starts[lo])
    total -= max(0, ends[hi - 1] - b)
    return total


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("report", type=Path, help="nsys sqlite export")
    parser.add_argument("--split", default="exact_topk_kernel",
                        help="kernel name that ends each step, or dtoh (default: exact_topk_kernel)")
    parser.add_argument("--top", type=int, default=12, help="kernels listed per step class (default: 12)")
    args = parser.parse_args()
    try:
        kernels, copies = load(args.report)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    split = args.split
    if split == "dtoh":
        sizes = collections.Counter(nbytes for _, _, nbytes, kind in copies if kind == 2)
        step_bytes = sizes.most_common(1)[0][0] if sizes else None
        markers = [(s, e) for s, e, nbytes, kind in copies if kind == 2 and nbytes == step_bytes]
        split = f"dtoh ({step_bytes} B)"
    else:
        markers = [(s, e) for s, e, name in kernels if name == args.split]
    if len(markers) < 3:
        print(f"error: {len(markers)} {args.split} events in {args.report}; need at least three. "
              "Without the device fast-AR sampler, try --split dtoh.", file=sys.stderr)
        return 2

    marker_ends = [e for _, e in markers]
    steps = len(markers) - 1

    def step_of(end):  # step i runs from the end of marker i to the end of marker i + 1
        index = bisect.bisect_left(marker_ends, end) - 1
        return index if 0 <= index < steps else None

    kernel_step = [step_of(e) for _, e, _ in kernels]
    copy_step = [step_of(e) for _, e, _, _ in copies]
    counts = [0] * steps
    for step in kernel_step:
        if step is not None:
            counts[step] += 1
    fast_limit = 2 * statistics.median(counts)
    spans = [marker_ends[i + 1] - marker_ends[i] for i in range(steps)]
    slow = [i for i in range(steps) if counts[i] > fast_limit]
    count_limit = 3 * statistics.median(counts[i] for i in slow) if slow else 0
    span_limit = 3 * statistics.median(spans[i] for i in slow) if slow else 0
    label = ["fast" if counts[i] <= fast_limit
             else "slow" if counts[i] <= count_limit and spans[i] <= span_limit else "other"
             for i in range(steps)]

    union = busy_union(kernels, copies)
    span = collections.Counter()
    busy = collections.Counter()
    n = collections.Counter(label)
    for step in range(steps):
        span[label[step]] += spans[step]
        busy[label[step]] += busy_between(union, marker_ends[step], marker_ends[step + 1])
    kcount, ktime, ctotal = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter), collections.Counter()
    for (s, e, name), step in zip(kernels, kernel_step):
        if step is not None:
            kcount[label[step]][name] += 1
            ktime[label[step]][name] += e - s
    mcount, mbytes, mtime = (collections.defaultdict(collections.Counter) for _ in range(3))
    for (s, e, nbytes, kind), step in zip(copies, copy_step):
        if step is not None:
            key = COPY_KINDS.get(kind, f"kind {kind}")
            mcount[label[step]][key] += 1
            mbytes[label[step]][key] += nbytes
            mtime[label[step]][key] += e - s

    window = sum(span.values())
    print(f"split {split}: {len(markers)} events, {steps} steps: fast {n['fast']}, slow {n['slow']}, "
          f"other {n['other']}; window {window / 1e6:.1f} ms")
    for cls in ("fast", "slow", "other"):
        if n[cls]:
            print(f"  {cls:5s} {span[cls] / 1e6:9.1f} ms ({100 * span[cls] / window:4.1f}% of the window)")
    for cls in ("fast", "slow"):
        if not n[cls]:
            continue
        steps_in = n[cls]
        kernel_us = sum(ktime[cls].values()) / steps_in / 1e3
        copy_us = sum(mtime[cls].values()) / steps_in / 1e3
        idle_us = (span[cls] - busy[cls]) / steps_in / 1e3
        print(f"\n{cls} step (mean of {steps_in}): span {span[cls] / steps_in / 1e3:.1f} us, "
              f"{sum(kcount[cls].values()) / steps_in:.1f} kernels, kernel time {kernel_us:.1f} us, "
              f"memcpy {copy_us:.1f} us, idle {idle_us:.1f} us")
        for name, t in ktime[cls].most_common(args.top):
            print(f"   {name:48s} n/step {kcount[cls][name] / steps_in:7.2f} {t / steps_in / 1e3:9.2f} us/step")
        for key, t in mtime[cls].most_common():
            print(f"   memcpy {key:41s} n/step {mcount[cls][key] / steps_in:7.2f} {t / steps_in / 1e3:9.2f} us/step "
                  f"{mbytes[cls][key] / mcount[cls][key]:.0f} B each")
    return 0


if __name__ == "__main__":
    sys.exit(main())
