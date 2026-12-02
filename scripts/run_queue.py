"""Run a list of training commands on all visible GPUs, one process per GPU.

Usage: python scripts/run_queue.py <jobfile> [--logs logs/queue]
Each non-comment line of <jobfile> is "name | command"; " --device cuda:<i>" is
appended to the command.  Finished runs are skipped by the trainer itself
(it exits if its artifact exists) and interrupted runs resume from their last
saved round, so the queue can simply be re-run after a crash or timeout.
"""
from __future__ import annotations

import argparse
import shlex
import subprocess
import time
from pathlib import Path


def gpu_count() -> int:
    try:
        import torch

        return max(1, torch.cuda.device_count())
    except Exception:
        return 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("jobfile")
    parser.add_argument("--logs", default="logs/queue")
    parser.add_argument("--gpus", type=int, default=0)
    args = parser.parse_args()
    jobs = []
    for line in Path(args.jobfile).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, cmd = (part.strip() for part in line.split("|", 1))
        jobs.append((name, cmd))
    logs = Path(args.logs)
    logs.mkdir(parents=True, exist_ok=True)
    ngpu = args.gpus or gpu_count()
    print(f"[queue] {len(jobs)} jobs on {ngpu} GPU(s)", flush=True)
    free = list(range(ngpu))
    running: dict[int, tuple[subprocess.Popen, str, float]] = {}
    failures = []
    while jobs or running:
        while jobs and free:
            gpu = free.pop(0)
            name, cmd = jobs.pop(0)
            log = open(logs / f"{name}.log", "a")
            proc = subprocess.Popen(shlex.split(cmd) + ["--device", f"cuda:{gpu}"], stdout=log, stderr=subprocess.STDOUT)
            running[gpu] = (proc, name, time.time())
            print(f"[queue] start {name} on cuda:{gpu} ({time.strftime('%H:%M:%S')})", flush=True)
        time.sleep(5)
        for gpu, (proc, name, t0) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            print(f"[queue] done  {name} rc={rc} {(time.time() - t0) / 60:.1f} min ({time.strftime('%H:%M:%S')})", flush=True)
            if rc != 0:
                failures.append(name)
            del running[gpu]
            free.append(gpu)
    print(f"[queue] finished; failures: {failures or 'none'}", flush=True)


if __name__ == "__main__":
    main()
