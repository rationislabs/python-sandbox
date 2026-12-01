import csv
import sys

import pytest

from hogwild import bench
from hogwild.train import Run

TEXT = "the quick brown fox jumps over a lazy dog. " * 40


@pytest.fixture
def corpus(tmp_path):
    p = tmp_path / "corpus.txt"
    p.write_text(TEXT)
    return p


def run(seconds=None, steps=None, total=100, train_seconds=1.0, best=4.0):
    return Run(seconds is not None, seconds, steps, total, train_seconds, best, {})


def test_summarize_medians_over_reached_only():
    runs = [run(2.0, 100), run(4.0, 200), run(6.0, 300), run(), run()]
    row = bench.summarize("hogwild", 2, "off", runs)
    assert row["reached"] == "3/5" and row["seconds"] == 4.0 and row["steps"] == 200
    assert row["steps_per_s"] == 100.0 and row["best_val"] == 4.0 and row["runs"] == 5


def test_summarize_nothing_reached():
    row = bench.summarize("locked", 1, "on", [run(), run()])
    assert row["reached"] == "0/2" and row["seconds"] is None and row["steps"] is None


def rows(base_reached, base_s, row_reached, row_s):
    return [
        {
            "variant": "hogwild",
            "threads": 1,
            "gil": "off",
            "reached": base_reached,
            "seconds": base_s,
        },
        {
            "variant": "hogwild",
            "threads": 4,
            "gil": "off",
            "reached": row_reached,
            "seconds": row_s,
        },
    ]


def test_speedup_from_one_thread_row():
    r = rows("5/5", 4.0, "4/5", 1.0)
    bench.add_speedups(r)
    assert r[0]["speedup"] == 1.0 and r[1]["speedup"] == 4.0


def test_speedup_blank_when_baseline_misses():
    r = rows("2/5", 4.0, "5/5", 1.0)
    bench.add_speedups(r)
    assert r[0]["speedup"] is None and r[1]["speedup"] is None


def test_speedup_blank_when_row_misses():
    r = rows("5/5", 4.0, "2/5", 1.0)
    bench.add_speedups(r)
    assert r[1]["speedup"] is None


def test_half_rows_cover_variants_and_threads(corpus):
    got = bench.run_half(corpus, (1, 2), 1, 50)
    assert [(r["variant"], r["threads"]) for r in got] == [
        ("hogwild", 1),
        ("hogwild", 2),
        ("locked", 1),
        ("locked", 2),
    ]
    assert {r["gil"] for r in got} == {"off"}
    assert all(r["reached"] in ("0/1", "1/1") for r in got)


def test_bench_writes_both_halves(corpus, tmp_path):
    got = bench.bench(
        corpus, tmp_path / "results.csv", threads=(1, 2), seeds=1, max_steps=50
    )
    assert len(got) == 8
    assert {r["gil"] for r in got[:4]} == {"off"} and {r["gil"] for r in got[4:]} == {
        "on"
    }
    with open(tmp_path / "results.csv", newline="") as f:
        assert next(csv.reader(f)) == bench.COLUMNS


def test_refuses_gil_off_label_when_gil_is_on(monkeypatch, corpus, tmp_path):
    monkeypatch.setattr(sys, "_is_gil_enabled", lambda: True)
    with pytest.raises(SystemExit, match="GIL"):
        bench.bench(corpus, tmp_path / "r.csv", threads=(1,), seeds=1, max_steps=50)
    assert not (tmp_path / "r.csv").exists()


def test_gil_on_half_failure_is_a_clean_exit(monkeypatch, corpus, tmp_path):
    monkeypatch.setattr(sys, "executable", "false")
    with pytest.raises(SystemExit, match="GIL-on half failed"):
        bench.bench(corpus, tmp_path / "r.csv", threads=(1,), seeds=1, max_steps=50)
    assert not (tmp_path / "r.csv").exists()


def test_table_header_and_dash_for_none():
    row = {
        "variant": "hogwild",
        "threads": 1,
        "gil": "off",
        "reached": "0/5",
        "seconds": None,
        "steps": None,
        "steps_per_s": 90.5,
        "best_val": 4.33,
        "speedup": None,
    }
    lines = bench.table([row]).splitlines()
    assert lines[0] == (
        "| variant | threads | GIL | reached | seconds to target | global steps to target "
        "| steps/s | best val bpc | speedup vs 1 thread |"
    )
    assert lines[2] == "| hogwild | 1 | off | 0/5 | – | – | 90.5 | 4.330 | – |"


def test_runs_are_interleaved(monkeypatch, corpus):
    """Each seed runs every thread count and both variants, alternating which variant goes first,
    so load drift cannot land on one variant or one thread count."""
    calls = []

    def fake(data, threads, variant, seed, **kw):
        calls.append((seed, threads, variant))
        return run(1.0, 50)

    monkeypatch.setattr(bench, "train_threads", fake)
    rows = bench.run_half(corpus, (1, 2), 2, 50)
    assert calls == [
        (0, 1, "hogwild"), (0, 1, "locked"), (0, 2, "hogwild"), (0, 2, "locked"),
        (1, 1, "locked"), (1, 1, "hogwild"), (1, 2, "locked"), (1, 2, "hogwild"),
    ]  # fmt: skip
    assert [(r["variant"], r["threads"], r["runs"]) for r in rows] == [
        ("hogwild", 1, 2), ("hogwild", 2, 2), ("locked", 1, 2), ("locked", 2, 2),
    ]  # fmt: skip
