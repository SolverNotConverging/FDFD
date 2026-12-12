"""Translate public backend choices to the sparse solvers used by Yee kernels."""

from . import eigs
from .errors import BackendCapabilityError, ConfigurationError

DEVICES = {"scipy": "cpu", "cuda-hybrid": "hybrid", "cuda-resident": "cuda"}
BACKENDS = {device: backend for backend, device in DEVICES.items()}


def resolve_backend(backend, size, *, direct=False):
    """Keep small systems on CPU and check explicit requests before assembly."""
    if backend == "auto":
        # CUDA setup and host/device transfers dominate short Krylov solves.
        if size < (100_000 if direct else 50_000):
            return "cpu"
        try:
            return resolve_backend("cuda-hybrid", size, direct=direct)
        except BackendCapabilityError:
            return "cpu"
    if backend not in DEVICES:
        raise ConfigurationError(f"backend must be auto or one of {tuple(DEVICES)}.")
    check = eigs.check_device if direct else eigs.check_eigen_device
    return check(DEVICES[backend])
