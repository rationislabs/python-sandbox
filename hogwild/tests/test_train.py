import time

import numpy as np
import pytest
from char_model import mlp

from hogwild import train

TEXT = "the quick brown fox jumps over a lazy dog. " * 40
SMALL = {"embed": 8, "hidden": 32, "batch": 16}


@pytest.fixture
def data(tmp_path):
    p = tmp_path / "corpus.txt"
    p.write_text(TEXT)
    return train.load_data(p, context=8)


def plain_loop(data, seed, steps):
    """char-model's training with a constant learning rate: what 1 thread must reproduce."""
    params = mlp.init(data.vocab_size, 8, SMALL["embed"], SMALL["hidden"], seed)
    opt = mlp.Adam(params)
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        idx = rng.integers(0, len(data.Y_train), SMALL["batch"])
        _, grads = mlp.loss_and_grads(params, data.X_train[idx], data.Y_train[idx])
        opt.step(grads, train.LR)
    return params


def test_one_thread_matches_plain_loop(data):
    run = train.train_threads(
        data, 1, "hogwild", 3, target=0.0, max_steps=120, patience=10**9, **SMALL
    )
    ref = plain_loop(data, seed=3, steps=120)
    assert run.total_steps == 120
    assert all(np.array_equal(run.params[k], ref[k]) for k in ref)


def test_locked_one_thread_equals_hogwild(data):
    kw = {"target": 0.0, "max_steps": 120, "patience": 10**9, **SMALL}
    a = train.train_threads(data, 1, "hogwild", 5, **kw)
    b = train.train_threads(data, 1, "locked", 5, **kw)
    assert all(np.array_equal(a.params[k], b.params[k]) for k in a.params)


def test_round_quotas():
    assert train.round_quotas(8, 50) == [7, 7, 6, 6, 6, 6, 6, 6]
    assert train.round_quotas(8, 5) == [1, 1, 1, 1, 1, 0, 0, 0]
    assert sum(train.round_quotas(3, 50)) == 50


def test_clock_excludes_evaluation(data):
    def slow(params):
        time.sleep(0.2)
        return 9.0

    run = train.train_threads(
        data, 2, "hogwild", 0, target=0.0, max_steps=200, evaluate=slow, **SMALL
    )
    assert run.total_steps == 200
    assert run.train_seconds < 0.2 * 4  # 4 evaluations slept 0.8 s


def test_reached_reports_first_eval_at_target(data):
    scores = iter([5.0, 4.5, 4.1, 3.0])
    run = train.train_threads(
        data, 1, "hogwild", 0, evaluate=lambda p: next(scores), **SMALL
    )
    assert run.reached and run.steps == 150 and run.total_steps == 150
    assert run.best_val == 4.1 and run.seconds == run.train_seconds


def test_not_reached_stops_after_patience(data):
    run = train.train_threads(
        data, 1, "hogwild", 0, patience=3, evaluate=lambda p: 5.0, **SMALL
    )
    assert not run.reached and run.seconds is None and run.steps is None
    assert run.total_steps == 200 and run.best_val == 5.0


def test_cap_stops_a_run(data):
    run = train.train_threads(
        data, 1, "hogwild", 0, target=0.0, max_steps=75, patience=10**9, **SMALL
    )
    assert not run.reached and run.total_steps == 75


def test_threads_train_shared_weights(data):
    init = mlp.init(data.vocab_size, 8, SMALL["embed"], SMALL["hidden"], 0)
    before = train.val_bpc(init, data)
    run = train.train_threads(
        data, 4, "hogwild", 0, target=0.0, max_steps=300, patience=10**9, **SMALL
    )
    assert run.total_steps == 300 and run.best_val < before - 1.0


def test_unknown_variant(data):
    with pytest.raises(ValueError, match="variant"):
        train.train_threads(data, 1, "nolock", 0, **SMALL)
