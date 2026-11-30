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

AMD Ryzen 5 2500U (4 cores, 8 threads), Python 3.15.0 free-threaded, numpy 2.5.5, load average
1.47 at the start. The whole bench took 11 minutes.

| variant | threads | GIL | reached | seconds to target | global steps to target | steps/s | best val bpc | speedup vs 1 thread |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| hogwild | 1 | off | 4/5 | 6.86 | 1150 | 171.6 | 4.193 | 1.00 |
| hogwild | 2 | off | 3/5 | 3.58 | 1050 | 282.2 | 4.197 | 1.92 |
| hogwild | 4 | off | 3/5 | 4.03 | 1250 | 309.6 | 4.193 | 1.70 |
| hogwild | 8 | off | 2/5 | 3.32 | 1375 | 430.7 | 4.209 | – |
| locked | 1 | off | 4/5 | 6.46 | 1150 | 192.1 | 4.193 | 1.00 |
| locked | 2 | off | 3/5 | 3.46 | 1000 | 316.0 | 4.200 | 1.87 |
| locked | 4 | off | 3/5 | 2.70 | 1250 | 462.8 | 4.186 | 2.40 |
| locked | 8 | off | 2/5 | 2.86 | 1400 | 501.3 | 4.215 | – |
| hogwild | 1 | on | 4/5 | 5.39 | 1150 | 216.3 | 4.193 | 1.00 |
| hogwild | 2 | on | 3/5 | 3.13 | 1000 | 322.1 | 4.198 | 1.72 |
| hogwild | 4 | on | 3/5 | 2.96 | 1250 | 421.8 | 4.193 | 1.82 |
| hogwild | 8 | on | 2/5 | 3.02 | 1375 | 453.9 | 4.207 | – |
| locked | 1 | on | 4/5 | 5.27 | 1150 | 217.1 | 4.193 | 1.00 |
| locked | 2 | on | 3/5 | 3.12 | 1000 | 320.6 | 4.196 | 1.69 |
| locked | 4 | on | 4/5 | 3.26 | 1375 | 424.1 | 4.190 | 1.62 |
| locked | 8 | on | 2/5 | 3.01 | 1400 | 466.3 | 4.222 | – |

What it shows:

- **Threads help, about 2× at best.** Two threads reach 4.20 in about half the time of one
  (1.7–1.9×), with any variant and GIL setting. Beyond that it flattens: 4 threads reach 1.6–2.4×,
  and 8 threads get the most steps per second but reach the target too rarely to count.
- **Collisions cost steps and misses.** One thread needs a median 1,150 steps; 8 threads need
  1,375–1,400, and only 2 of 5 runs reach the target at all, so the 8-thread speedup is blank.
  Each thread's Adam takes full-size first steps and works from weights the others are changing
  under it.
- **The lock was not the bottleneck.** `locked` is as fast as `hogwild` or faster (463 against
  310 steps per second at 4 threads, GIL off). The update is a small part of a step, and lock-free
  threads writing the same arrays at the same time probably pay in cache traffic what the lock
  would have cost (my reading, not measured).
- **The GIL barely matters here.** Almost all the time is in numpy's matrix work, which drops the
  GIL, so the GIL-on rows scale like the GIL-off rows. This is the opposite of kmeans-threads'
  pure-Python threads.
- **The noise is about 10%.** `hogwild` and `locked` with 1 thread do identical work (same steps,
  same score) yet differ by up to 11% in steps per second, and the 1-thread GIL-on rows ran faster
  than the GIL-off ones; the GIL-off half ran first, on a machine whose load was still falling.
  Read differences smaller than that as ties.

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
