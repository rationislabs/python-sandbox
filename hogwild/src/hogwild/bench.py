"""Every variant and thread count over 5 seeds, GIL off here and GIL on in a PYTHON_GIL=1 child."""

import argparse
import csv
import json
import os
import platform
import statistics
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from hogwild.blas import check_blas
from hogwild.train import MAX_STEPS, TARGET, VARIANTS, Run, load_data, train_threads

THREADS = tuple(t for t in (1, 2, 4, 8) if t <= (os.process_cpu_count() or 1))
SEEDS = 5
MIN_REACHED = 3
COLUMNS = [
    "variant",
    "threads",
    "gil",
    "reached",
    "seconds",
    "steps",
    "steps_per_s",
    "best_val",
    "speedup",
    "runs",
    "max_steps",
    "target",
    "cpu",
    "cores",
    "load",
    "python",
    "numpy",
]


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def summarize(variant: str, threads: int, gil: str, runs: list[Run]) -> dict:
    hit = [r for r in runs if r.reached]
    return {
        "variant": variant,
        "threads": threads,
        "gil": gil,
        "reached": f"{len(hit)}/{len(runs)}",
        "seconds": round(statistics.median(r.seconds for r in hit), 3) if hit else None,
        "steps": round(statistics.median(r.steps for r in hit)) if hit else None,
        "steps_per_s": round(
            statistics.median(r.total_steps / r.train_seconds for r in runs), 1
        ),
        "best_val": round(statistics.median(r.best_val for r in runs), 3),
        "runs": len(runs),
    }


def _reached(row: dict) -> int:
    return int(row["reached"].split("/")[0])


def add_speedups(rows: list[dict]) -> None:
    """Against the 1-thread row of the same variant and GIL; blank unless both reached the target
    in at least MIN_REACHED runs."""
    base = {(r["variant"], r["gil"]): r for r in rows if r["threads"] == 1}
    for r in rows:
        b = base.get((r["variant"], r["gil"]))
        ok = b and _reached(b) >= MIN_REACHED and _reached(r) >= MIN_REACHED
        r["speedup"] = round(b["seconds"] / r["seconds"], 2) if ok else None


def run_half(
    corpus: Path, threads: Sequence[int], seeds: int, max_steps: int
) -> list[dict]:
    """One row per variant and thread count, in the current GIL mode only."""
    check_blas()
    data = load_data(corpus)
    load = round(os.getloadavg()[0], 2)
    runs: dict[tuple[str, int], list[Run]] = {
        (v, t): [] for v in VARIANTS for t in threads
    }
    gil_on: dict[tuple[str, int], bool] = dict.fromkeys(runs, False)
    for seed in range(seeds):
        for t in threads:
            # alternate which variant goes first, so load drift cannot favour one of them
            for variant in VARIANTS if seed % 2 == 0 else VARIANTS[::-1]:
                runs[variant, t].append(
                    train_threads(data, t, variant, seed, max_steps=max_steps)
                )
                gil_on[variant, t] |= sys._is_gil_enabled()
        print(f"seed {seed} done", file=sys.stderr, flush=True)
    rows = []
    for (variant, t), rs in runs.items():
        row = summarize(variant, t, "on" if gil_on[variant, t] else "off", rs)
        row |= {
            "max_steps": max_steps,
            "target": TARGET,
            "cpu": cpu_name(),
            "cores": os.process_cpu_count(),
            "load": load,
            "python": platform.python_version(),
            "numpy": np.__version__,
        }
        rows.append(row)
    return rows


def bench(
    corpus: Path,
    out: Path,
    threads: Sequence[int] = THREADS,
    seeds: int = SEEDS,
    max_steps: int = MAX_STEPS,
) -> list[dict]:
    """Both halves; `out` is written only when both are clean."""
    off = run_half(corpus, threads, seeds, max_steps)
    if any(r["gil"] == "on" for r in off):
        raise SystemExit(
            "GIL is on in the GIL-off half (an extension module turned it back on); "
            "no results written"
        )
    child = subprocess.run(
        [
            sys.executable,
            "-m",
            "hogwild.bench",
            "--corpus",
            str(corpus),
            "--threads",
            ",".join(map(str, threads)),
            "--seeds",
            str(seeds),
            "--max-steps",
            str(max_steps),
        ],
        env={**os.environ, "PYTHON_GIL": "1"},
        stdout=subprocess.PIPE,
        text=True,
        check=False,
    )
    if child.returncode != 0:
        raise SystemExit(
            f"GIL-on half failed (exit {child.returncode}); no results written"
        )
    on = json.loads(child.stdout)
    if any(r["gil"] == "off" for r in on):
        raise SystemExit("PYTHON_GIL=1 did not turn the GIL on; no results written")
    rows = off + on
    add_speedups(rows)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def _cell(v, fmt: str = "{}") -> str:
    return "–" if v is None else fmt.format(v)


def table(rows: list[dict]) -> str:
    lines = [
        (
            "| variant | threads | GIL | reached | seconds to target | global steps to target "
            "| steps/s | best val bpc | speedup vs 1 thread |"
        ),
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    lines += [
        f"| {r['variant']} | {r['threads']} | {r['gil']} | {r['reached']} "
        f"| {_cell(r['seconds'], '{:.2f}')} | {_cell(r['steps'])} | {r['steps_per_s']} "
        f"| {r['best_val']:.3f} | {_cell(r['speedup'], '{:.2f}')} |"
        for r in rows
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--threads", required=True)
    p.add_argument("--seeds", type=int, required=True)
    p.add_argument("--max-steps", type=int, required=True)
    a = p.parse_args()
    ts = [int(t) for t in a.threads.split(",")]
    print(json.dumps(run_half(a.corpus, ts, a.seeds, a.max_steps)))
