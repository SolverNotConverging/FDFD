"""Compare resonances on two grids or under a change of PML stretch."""

from dataclasses import replace

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..core._modal_overlap import samples
from ..core.errors import SolverError


def _match(first, second):
    # Evaluate both cases on the coarser lattice in the physical domain.
    left = samples(first)[0]
    right = samples(second, first)[0]
    overlap = np.minimum(1.0, abs(left.conj().T @ right))
    delta = second.frequencies[None, :] - first.frequencies[:, None]
    scale = np.maximum(abs(first.frequencies), 1.0)[:, None]
    cost = abs(delta) / scale + 0.05 * (1 - overlap)
    same = np.equal.outer(first.polarizations, second.polarizations)
    rows, cols = linear_sum_assignment(np.where(same, cost, 1e30))
    scores = overlap[rows, cols]
    # An arbitrary rotation inside a repeated eigenspace is harmless. Measure
    # the least aligned direction of the two subspaces in that case.
    for i, row in enumerate(rows):
        pole = first.frequencies[row]
        group = np.flatnonzero(
            (abs(first.frequencies[rows] - pole) <= 1e-7 * max(abs(pole), 1.0))
            & (np.asarray(first.polarizations)[rows] == first.polarizations[row])
        )
        if len(group) > 1 and i == group[0]:
            a = np.linalg.qr(left[:, rows[group]])[0]
            b = np.linalg.qr(right[:, cols[group]])[0]
            scores[group] = np.linalg.svd(a.conj().T @ b, compute_uv=False).min()
    return rows, cols, np.where(same[rows, cols], scores, 0.0)


def mesh_comparison(coarse, fine, tolerance):
    rows, cols, overlap = _match(coarse, fine)
    changes = fine.frequencies[cols] - coarse.frequencies[rows]
    scale = np.maximum(abs(fine.frequencies[cols].real), 1.0)
    linewidth = np.maximum(abs(fine.frequencies[cols].imag), 1e-10 * scale)
    converged = (overlap >= 0.9) & (abs(changes.real) <= tolerance * scale)
    converged &= abs(changes.imag) <= tolerance * linewidth
    order = np.argsort(cols)
    return dict(
        mesh_frequency_changes=changes[order],
        mesh_field_overlaps=overlap[order],
        mesh_converged=bool(np.all(converged)),
    )


def stable_modes(case, other, count, tolerance):
    rows, cols, overlap = _match(case, other)
    change = other.frequencies[cols] - case.frequencies[rows]
    poles = case.frequencies[rows]
    scale = np.maximum(abs(poles), 1.0)
    stable = (abs(change) <= tolerance * scale) & (overlap >= 0.9)
    stable &= abs(change.imag) <= np.maximum(tolerance * abs(poles.imag), 1e-12 * scale)
    indices = rows[stable][:count]
    if len(indices) < count:
        raise SolverError(
            f"Only {len(indices)} of {count} requested resonances passed the PML stability check. "
            "Refine the PML or adjust target_frequency. Use check_pml=False to inspect raw poles."
        )
    extra = dict(case.info.extra)
    extra["mode_diagnostics"] = tuple(extra["mode_diagnostics"][i] for i in indices)
    extra["pml_checked"] = True
    return replace(
        case,
        info=replace(case.info, residuals=case.info.residuals[indices], extra=extra),
        frequencies=case.frequencies[indices],
        polarizations=tuple(case.polarizations[i] for i in indices),
        fields={name: field[..., indices] for name, field in case.fields.items()},
        pml_fractions=case.pml_fractions[indices],
        pml_frequency_changes=change[stable][:count],
    )
