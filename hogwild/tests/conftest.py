# Loaded before any test module, so hogwild pins numpy's BLAS before numpy is first imported.
import hogwild  # noqa: F401
