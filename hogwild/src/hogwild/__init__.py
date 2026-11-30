"""Pin numpy's BLAS to one thread before anything loads numpy: the training threads, not BLAS
threads, are what the bench measures."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
