import os

import pytest


def test_blas_pinned_to_one_thread():
    import hogwild  # noqa: F401
    from hogwild import blas

    assert os.environ["OPENBLAS_NUM_THREADS"] == "1"
    assert blas.blas_threads() == 1


def test_check_blas_refuses_more_than_one(monkeypatch):
    from hogwild import blas

    monkeypatch.setattr(blas, "blas_threads", lambda: 8)
    with pytest.raises(SystemExit, match="8 threads"):
        blas.check_blas()
