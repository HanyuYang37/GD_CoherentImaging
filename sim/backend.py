"""Select the numerical backend once; set GD_DEVICE=gpu for CUDA jobs."""

import os

GPU = os.environ.get("GD_DEVICE", "cpu") == "gpu"

if GPU:
    import cupy as xp
    import cupyx
    from cupyx.scipy.linalg import solve_triangular

    cupyx.seterr(linalg="raise")
    to_numpy = xp.asnumpy
else:
    import numpy as xp
    from scipy.linalg import solve_triangular

    to_numpy = xp.asarray
