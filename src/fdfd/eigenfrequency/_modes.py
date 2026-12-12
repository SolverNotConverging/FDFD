"""Solve the Maxwell pencil and check each mode against the physical equations."""

from dataclasses import dataclass

import numpy as np
from scipy import linalg
from scipy.sparse.linalg import norm as sparse_norm

from ..core import eigs
from ..core.constants import C0
from ..core.errors import SolverError
from ._assembly import Pencil, is_gamma


@dataclass
class Resonance:
    frequency: complex
    polarization: str
    fields: dict
    pml_fraction: float
    residual: float
    diagnostics: dict


def _eigenpairs(system, count, sigma, device, method, tol):
    a, b = system.matrices(device, sigma)
    if not a.shape[0]:
        raise SolverError("No free field unknowns. Refine the mesh.")
    if device == "cpu" and method == "arpack" and a.shape[0] <= min(count + 2, 32):
        # ARPACK needs two additional independent directions.
        values, vectors = linalg.eig(a.toarray(), b.toarray())
        return values, vectors, "dense"
    count = min(count, a.shape[0] - 2)
    if count < 1:
        raise SolverError("Too few independent field samples for a sparse solve. Refine the mesh.")
    # Translate zero modes away from the origin for the relative Ritz test.
    pairs = eigs.solve(a + b, b, k=count, sigma=sigma + 1, device=device, method=method, tol=tol)
    return pairs.values - 1, pairs.vectors, method


def solve_polarization(kernel, point, pol, *, count, target, device, method, tol, lossless):
    system = Pencil(kernel, pol, point)
    scale = C0 / (2 * np.pi * kernel.length)
    # Negative shift avoids static modes at Gamma. A small positive detuning
    # keeps the inverse defined if the target is exactly a previous eigenvalue.
    sigma = -0.1 if target is None else (target / scale) ** 2 * (1 + 1e-7)
    # Tighten the Ritz test at symmetric points. A loose stopping test can
    # terminate Arnoldi before all vectors of a repeated root have entered.
    ritz_tol = 0.0 if method == "arpack" and device == "cpu" and lossless else tol
    values, vectors, algorithm = _eigenpairs(system, count + 4, sigma, device, method, ritz_tol)
    vectors = vectors[: system.mass.shape[0]]
    gamma = is_gamma(point)
    static_count = 0
    modes, rejected, accepted = [], [], []
    gauss = system.gauss
    gauss_scale = sparse_norm(gauss) if gauss is not None else 0.0
    norm_k, norm_m = sparse_norm(system.stiffness), sparse_norm(system.mass)
    limit = max(1e-7, 30 * tol)
    for i in np.argsort(abs(values - sigma)):
        value, v = values[i], vectors[:, i].copy()
        if not np.isfinite(value) or np.linalg.norm(v) < 1e-10:
            continue
        v /= np.linalg.norm(v)
        if gamma and abs(value) < 1e-10:
            # The closed scalar Neumann nullspace is static. At the fully
            # periodic 3D origin retain two transverse branches.
            if not kernel.periodic or (len(kernel.periodic) == 3 and static_count == 2):
                continue
            value = 0j
        if lossless:
            # ARPACK's complex Arnoldi basis can mix degenerate eigenvectors.
            # Orthogonalize only inside repeated Hermitian eigenspaces.
            for previous, vector, weighted in accepted:
                if abs(value - previous) <= 1e-10 * max(1.0, abs(value)):
                    v -= np.vdot(weighted, v) * vector
            if np.linalg.norm(v) < 1e-8:
                continue
            v /= np.sqrt(np.vdot(v, system.mass @ v).real)
            if value != 0:
                # Squared curl avoids cancellation for acoustic branches near Gamma.
                curl = system.curl @ v
                value = complex(np.vdot(curl, system.inverse @ curl).real)
        v *= np.exp(-1j * np.angle(v[np.argmax(abs(v))]))
        kv, mv = system.stiffness @ v, system.mass @ v
        norm = np.linalg.norm(v)
        scale_k = (norm_k + abs(value) * norm_m) * norm
        error = np.linalg.norm(kv - value * mv)
        action = np.linalg.norm(kv) + abs(value) * np.linalg.norm(mv)
        residual = error / max(action, np.sqrt(np.finfo(float).eps) * scale_k, 1.0e-300)
        gauss_error = np.linalg.norm(gauss @ v) / (gauss_scale * norm) if gauss_scale else 0.0
        diagnostics = dict(
            residual=float(residual),
            backward_error=float(error / max(scale_k, 1.0e-300)),
            gauss_residual=float(gauss_error),
        )
        frequency = complex(scale * np.sqrt(value))
        if not np.isfinite(frequency) or not max(residual, gauss_error) <= limit:
            rejected.append(dict(frequency=frequency, polarization=pol, **diagnostics))
            continue
        if value == 0:
            static_count += 1
        if lossless:
            accepted.append((value, v, mv))
        fields, fraction = system.reconstruct(v, np.sqrt(value))
        modes.append(Resonance(frequency, pol, fields, fraction, diagnostics["backward_error"], diagnostics))
        if target is None and lossless and len(modes) >= count:
            break
    return modes, rejected, system.ndofs, algorithm
