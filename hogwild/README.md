# hogwild

[char-model](../char-model/)'s network trained by several threads that all write into one set of
weights without a lock (Hogwild, Niu et al. 2011), on Python 3.15t with the GIL off and on. The
question: how much sooner does the model reach a good score, and what do the collisions cost?

## The setup

- **Model and data**: char-model unchanged (context 16, embedding 24, hidden 256, batch 128,
  Adam, its corpus and vocabulary), imported as a local dependency rather than copied.
- **Threads**: each thread samples its own batches, computes gradients from whatever the shared
  weights hold at that moment, and updates them in place through **its own Adam state**. With 1
  thread this is exactly char-model's training (a test checks the weights match bit for bit).
- **Variants**: `hogwild` takes no lock at all; `locked` holds one lock around the update only,
  so gradients still run in parallel. The pair shows what dropping the lock buys.
- **Score**: the time until validation reaches **4.20 bits per character** (bigram 4.34,
  char-model's best 4.04), at a constant learning rate of 1e-3. Validation runs every 50 steps
  (all threads' steps counted together) with the clock stopped. A run stops at the target, after
  10 checks without a new best, or at 5,000 steps.
- **Repeats**: 5 seeds per row. The 1-thread baseline itself misses the target with some seeds
  (it overfits before reaching 4.20), so misses are counted, not hidden: `reached` is how many
  of the 5 got there; seconds and steps are medians over those that did. A speedup is shown only
  when the row and its 1-thread row both reached the target at least 3 times.
- **numpy's BLAS** is pinned to one thread and checked at start, so the speedup comes from the
  training threads, not from BLAS threads.

## Results

AMD Ryzen 5 2500U (4 cores, 8 threads), Python 3.15.0 free-threaded, numpy 2.5.5. Load average
0.74 when the GIL-off half started and 2.07 when the GIL-on half started (mostly the bench's own
threads). Each seed runs both variants at every thread count back to back, alternating which
goes first, so background load cannot favour one of them. The whole bench took 10 minutes.

| variant | threads | GIL | reached | seconds to target | global steps to target | steps/s | best val bpc | speedup vs 1 thread |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| hogwild | 1 | off | 4/5 | 5.27 | 1150 | 219.8 | 4.193 | 1.00 |
| hogwild | 2 | off | 3/5 | 2.73 | 1050 | 367.1 | 4.193 | 1.93 |
| hogwild | 4 | off | 4/5 | 2.62 | 1375 | 550.8 | 4.188 | 2.01 |
| hogwild | 8 | off | 3/5 | 2.95 | 1450 | 494.9 | 4.198 | 1.79 |
| locked | 1 | off | 4/5 | 5.27 | 1150 | 218.5 | 4.193 | 1.00 |
| locked | 2 | off | 3/5 | 2.96 | 1000 | 358.3 | 4.197 | 1.78 |
| locked | 4 | off | 3/5 | 2.35 | 1250 | 513.0 | 4.191 | 2.24 |
| locked | 8 | off | 2/5 | 2.45 | 1375 | 535.7 | 4.202 | – |
| hogwild | 1 | on | 4/5 | 5.38 | 1150 | 219.4 | 4.193 | 1.00 |
| hogwild | 2 | on | 3/5 | 3.19 | 1000 | 327.0 | 4.195 | 1.69 |
| hogwild | 4 | on | 4/5 | 3.27 | 1375 | 402.6 | 4.186 | 1.64 |
| hogwild | 8 | on | 2/5 | 3.09 | 1375 | 464.8 | 4.206 | – |
| locked | 1 | on | 4/5 | 5.29 | 1150 | 220.8 | 4.193 | 1.00 |
| locked | 2 | on | 3/5 | 3.08 | 1000 | 330.4 | 4.195 | 1.72 |
| locked | 4 | on | 3/5 | 2.83 | 1250 | 432.8 | 4.193 | 1.87 |
| locked | 8 | on | 2/5 | 2.86 | 1375 | 476.9 | 4.216 | – |

What it shows:

- **Threads help, about 2× at best.** With the GIL off, 2 and 4 threads reach 4.20 in about half
  the time of one thread (1.8–2.2×). 8 threads add nothing over 4: the CPU has 4 cores, and each
  round of 50 steps splits 7,7,6,6,6,6,6,6 over 8 threads, so they wait on the slowest one.
- **More threads cost steps and misses, lock or no lock.** One thread needs a median 1,150 steps;
  4 and 8 threads need 1,250–1,450, and at 8 threads only 2 or 3 of 5 runs reach the target. The
  `locked` rows pay the same as the `hogwild` rows, so the cost does not come from two threads
  writing at once. It comes from every thread working from weights the others keep changing, and
  from 8 separate Adam states each taking full-size first steps (my reading).
- **The lock does not matter.** `hogwild` and `locked` run within about 7% of each other in steps
  per second (551 against 513 at 4 threads, GIL off) and reach the target about as fast. The
  update is a small share of a step (about 15%; the matrix work is most of it), so holding a lock
  around it costs little.
- **The GIL matters less than in kmeans-threads, but it matters.** numpy drops the GIL in its
  matrix work, so threads speed up even with the GIL on (1.6–1.9×). With the GIL off they do
  18–37% more steps per second at 4 threads (551 and 513 against 403 and 433), which is the
  Python glue between numpy calls running in parallel.
- **Medians come from the runs that reached the target.** A row where 2 of 5 runs got there keeps
  only its faster seeds, so read the `reached` column with the seconds.

## Run it

```sh
cd hogwild
uv run hogwild bench                # full table, GIL off then GIL on (re-runs itself with PYTHON_GIL=1)
uv run hogwild bench --steps 2000   # quick run with a lower cap
uv run hogwild check                # tiny text: every variant trains, GIL off, BLAS 1 thread
uv run pytest
```

`bench` writes `results.csv` with the machine, Python, numpy and load average in every row. It
needs char-model checked out next to it (it reads `../char-model/data/corpus.txt`).
