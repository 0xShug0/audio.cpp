"""Measure one CUDA process at rest after each identical separation request."""
import argparse
import hashlib
from pathlib import Path
import statistics
import subprocess
import tempfile


QUERY = ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]


def samples(lines, pid):
    for line in lines:
        process, _, memory = line.partition(",")
        if process.strip() == str(pid):
            yield int(memory)


def retained(pid):
    rows = subprocess.check_output(QUERY, text=True).splitlines()
    value, = samples(rows, pid)
    return value


def run(args):
    with tempfile.TemporaryDirectory(dir=args.output) as directory, tempfile.TemporaryFile(mode="w+t") as log:
        command = [args.runner.resolve(), args.model, args.diarizer, "cuda", str(args.window), directory]
        times, memory = [], []
        with subprocess.Popen(command, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
            try:
                status = worker.stdout.readline().split()
                if len(status) != 2 or status[0] != "ready":
                    raise RuntimeError("session failed to load")
                print(f"load_s={status[1]} initial_mib={retained(worker.pid)}", flush=True)
                with subprocess.Popen(QUERY + ["--loop-ms=100"], stdout=log) as monitor:
                    try:
                        for index in range(args.repeats + 1):
                            print(args.audio.resolve(), file=worker.stdin, flush=True)
                            result = worker.stdout.readline().split()
                            if len(result) != 3 or result[0] != "tracks":
                                raise RuntimeError("inference failed")
                            count, elapsed = int(result[1]), float(result[2])
                            current = retained(worker.pid)
                            digests = []
                            for i in range(count):
                                path = Path(directory) / f"{i}.wav"
                                digests.append(hashlib.sha256(path.read_bytes()).digest())
                                path.unlink()
                            if index == 0:
                                expected = digests
                            else:
                                if digests != expected:
                                    raise RuntimeError("PCM changed on repeated input")
                                memory.append(current)
                                times.append(elapsed)
                            print(f"run={index} tracks={count} elapsed_s={elapsed:.4f} retained_mib={current}", flush=True)
                    finally:
                        monitor.terminate()
            finally:
                worker.stdin.close()
        if worker.returncode:
            raise RuntimeError("resident process exited abnormally")
        log.seek(0)
        peak = max(samples(log, worker.pid))
        drift = max(memory) - min(memory)
        print(f"median_s={statistics.median(times):.4f} sampled_peak_mib={peak} retained_range_mib={drift}")
        if drift > args.tolerance_mib:
            raise SystemExit("retained VRAM outside tolerance")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runner", "model", "diarizer", "audio", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--window", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=5, help="measured requests after one warm-up")
    parser.add_argument("--tolerance-mib", type=int, default=0)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("need at least two measured requests")
    args.output.mkdir(parents=True, exist_ok=True)
    run(args)
