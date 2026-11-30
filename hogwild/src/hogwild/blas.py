"""How many threads numpy's bundled OpenBLAS uses, read from the library itself."""

import ctypes
import glob
import os

import numpy as np


def blas_threads() -> int:
    libs = glob.glob(os.path.join(os.path.dirname(np.__file__) + ".libs", "*openblas*"))
    if not libs:
        raise SystemExit("numpy's bundled OpenBLAS not found; cannot check its threads")
    return ctypes.CDLL(libs[0]).scipy_openblas_get_num_threads64_()


def check_blas() -> None:
    n = blas_threads()
    if n != 1:
        raise SystemExit(
            f"numpy's BLAS uses {n} threads; run through `hogwild` so it is pinned to 1"
        )
