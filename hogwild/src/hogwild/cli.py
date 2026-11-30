"""`hogwild bench` and `hogwild check`."""

import argparse
import os
import platform
import sys
import tempfile
from pathlib import Path

import numpy as np

from hogwild import bench, blas, train

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT.parent / "char-model" / "data" / "corpus.txt"
CHECK_TEXT = "the quick brown fox jumps over a lazy dog. " * 40


def _positive(s: str) -> int:
    try:
        n = int(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {s}") from None
    if n <= 0:
        raise argparse.ArgumentTypeError(f"must be greater than 0, got {s}")
    return n


def check() -> list[str]:
    """Every variant with 1 and 2 threads trains on a tiny text; the GIL is off, BLAS 1 thread."""
    problems = []
    if sys._is_gil_enabled():
        problems.append("the GIL is on")
    if (n := blas.blas_threads()) != 1:
        problems.append(f"numpy's BLAS uses {n} threads")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "tiny.txt"
        path.write_text(CHECK_TEXT)
        data = train.load_data(path)
        for variant in train.VARIANTS:
            for t in (1, 2):
                run = train.train_threads(
                    data, t, variant, 0, target=0.0, max_steps=100
                )
                if run.total_steps != 100 or not np.isfinite(run.best_val):
                    problems.append(f"{variant} with {t} threads did not train")
    return problems


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="hogwild", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser(
        "bench", help="time to target, GIL off then on; writes results.csv"
    )
    b.add_argument(
        "--steps", type=_positive, default=train.MAX_STEPS, help="cap per run"
    )
    sub.add_parser(
        "check", help="every variant trains on a tiny text, GIL off, BLAS 1 thread"
    )
    args = p.parse_args(argv)
    if args.cmd == "check":
        if problems := check():
            raise SystemExit("check failed: " + "; ".join(problems))
        print("ok")
        return
    if not CORPUS.exists():
        raise SystemExit(f"no corpus at {CORPUS}: hogwild needs char-model next to it")
    print(
        f"{bench.cpu_name()}, {os.process_cpu_count()} CPUs, Python "
        f"{platform.python_version()}, numpy {np.__version__}, "
        f"load {os.getloadavg()[0]:.2f}",
        flush=True,
    )
    rows = bench.bench(
        CORPUS, ROOT / "results.csv", bench.THREADS, bench.SEEDS, args.steps
    )
    print(bench.table(rows))
