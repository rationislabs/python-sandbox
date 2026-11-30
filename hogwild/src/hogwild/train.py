"""One training run: threads write into one shared set of weights, each with its own Adam."""

import math
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from char_model import mlp, text
from char_model.train import check_length

TARGET = 4.20
LR = 1e-3
EVAL_EVERY = 50
PATIENCE = 10
MAX_STEPS = 5_000
BATCH = 128
CONTEXT = 16
EMBED = 24
HIDDEN = 256
VARIANTS = ("hogwild", "locked")


@dataclass
class Data:
    X_train: np.ndarray
    Y_train: np.ndarray
    X_val: np.ndarray
    Y_val: np.ndarray
    vocab_size: int


@dataclass
class Run:
    reached: bool
    seconds: (
        float | None
    )  # training time up to the first evaluation at or below the target
    steps: int | None  # global steps at that evaluation
    total_steps: int
    train_seconds: float
    best_val: float
    params: dict[str, np.ndarray]


def load_data(path: Path, context: int = CONTEXT) -> Data:
    """char-model's vocabulary and 90/10 split of the text at `path`."""
    raw = path.read_text(encoding="utf-8")
    vocab = text.build_vocab(raw)
    ids = text.encode(raw, vocab)
    n = len(ids)
    check_length(n, context)
    k = text.split_point(n)
    Xt, Yt = text.windows(ids, context, k, context)
    Xv, Yv = text.windows(ids, k, n, context)
    return Data(Xt, Yt, Xv, Yv, len(vocab))


def val_bpc(params: mlp.Params, data: Data) -> float:
    p = mlp.probs(params, data.X_val)[np.arange(len(data.Y_val)), data.Y_val]
    return text.bits_per_char(p)


def round_quotas(threads: int, steps: int) -> list[int]:
    """`steps` split over `threads`, the first `steps % threads` taking one more."""
    q, r = divmod(steps, threads)
    return [q + (i < r) for i in range(threads)]


def train_threads(
    data: Data,
    threads: int,
    variant: str,
    seed: int,
    *,
    target: float = TARGET,
    max_steps: int = MAX_STEPS,
    eval_every: int = EVAL_EVERY,
    patience: int = PATIENCE,
    lr: float = LR,
    batch: int = BATCH,
    embed: int = EMBED,
    hidden: int = HIDDEN,
    evaluate: Callable[[dict], float] | None = None,
) -> Run:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
    evaluate = evaluate or (lambda p: val_bpc(p, data))
    context = data.X_train.shape[1]
    params = mlp.init(data.vocab_size, context, embed, hidden, seed)
    opts = [mlp.Adam(params) for _ in range(threads)]
    rngs = [
        np.random.default_rng(seed if i == 0 else [seed, i]) for i in range(threads)
    ]
    lock = threading.Lock() if variant == "locked" else None
    n = len(data.Y_train)

    def work(i: int, steps: int) -> None:
        opt, rng = opts[i], rngs[i]
        for _ in range(steps):
            idx = rng.integers(0, n, batch)
            _, grads = mlp.loss_and_grads(params, data.X_train[idx], data.Y_train[idx])
            if lock is None:
                opt.step(grads, lr)  # ponytail: the race on `params` is the experiment
            else:
                with lock:
                    opt.step(grads, lr)

    done, clock, best, stale = 0, 0.0, math.inf, 0
    with ThreadPoolExecutor(threads) as pool:
        while done < max_steps:
            quotas = round_quotas(threads, min(eval_every, max_steps - done))
            t0 = time.perf_counter()
            list(pool.map(work, range(threads), quotas))
            clock += time.perf_counter() - t0
            done += sum(quotas)
            score = evaluate(params)  # clock stopped
            if score < best:
                best, stale = score, 0
            else:
                stale += 1
            if score <= target:
                return Run(True, clock, done, done, clock, best, params)
            if stale >= patience:
                break
    return Run(False, None, None, done, clock, best, params)
