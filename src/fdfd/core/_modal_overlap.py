"""Field overlaps on the native staggered Yee grids of two modal solves."""

import numpy as np

from .constants import ETA_0
from .errors import ConfigurationError


def real_inner(a, b):
    """Column-wise real Hermitian product without field-sized temporary arrays."""
    return np.einsum("ij,ij->j", a.real, b.real) + np.einsum("ij,ij->j", a.imag, b.imag)


def validate_reference(reference, case):
    if type(reference) is not type(case) or reference.family != case.family or not len(reference):
        raise ConfigurationError("reference must be a nonempty mode set from the same solver family.")
    a, b = reference.grid, case.grid
    if a.axes != b.axes or set(reference.fields) != set(case.fields):
        raise ConfigurationError("reference must have compatible axes and field components.")
    scale = np.ptp(b.bounds, axis=1)
    if np.any(np.abs(np.subtract(a.bounds, b.bounds)) > 1e-8 * scale[:, None]):
        raise ConfigurationError("reference and current mesh must cover the same physical domain.")
    if case.family == "eigenfrequency" and reference.periodic_axes != case.periodic_axes:
        raise ConfigurationError("reference and current mesh must use the same periodic axes.")


def _interior(case):
    bounds = np.array(case.grid.bounds, dtype=float)
    for spec in case.metadata.get("pml", ()):
        if spec["strength"] == 0:
            continue
        for face in spec["sides"]:
            index = case.grid.axes.index(face[0])
            lo, hi = case.grid.bounds[index]
            if face[1] == "-":
                bounds[index, 0] = max(bounds[index, 0], lo + spec["thickness"])
            else:
                bounds[index, 1] = min(bounds[index, 1], hi - spec["thickness"])
    return bounds


def _resample(values, source, target, periodic, interior):
    """Tensor-product linear interpolation. Wrap periodic envelopes across the seam."""
    for axis, (x, y) in enumerate(zip(source, target, strict=True)):
        lo, hi = interior[axis]
        if np.array_equal(x, y) and lo <= x[0] and hi >= x[-1]:
            continue
        t = (y - x[0]) / (x[1] - x[0])
        if axis not in periodic:
            # Avoid mixing an absorbing sample into an interior point of
            # the finer grid, even one that lies just inside the entrance.
            valid = np.flatnonzero((x >= lo) & (x <= hi))
            if not valid.size:
                raise ConfigurationError("No physical reference samples remain outside the PML.")
            t = np.clip(t, valid[0], valid[-1])
        i = np.floor(t).astype(int)
        shape = [1] * values.ndim
        shape[axis] = len(t)
        fraction = (t - i).reshape(shape)
        left = np.take(values, i % len(x), axis=axis)
        right = np.take(values, (i + 1) % len(x), axis=axis)
        values = left + (right - left) * fraction
    return values


def longitudinal_phase(case, name, beta):
    """exp(-i Re(beta) z), broadcast on the correct Yee component lattice."""
    z = case.field_coordinates[name][-1] - case.grid.bounds[-1][0]
    return np.exp(-1j * np.outer(z, np.real(beta)))


def _sample(source, target, name):
    coordinates = source.field_coordinates[name]
    lattice = target.field_coordinates[name]
    values = source.fields[name]
    periodic = []
    if source.family == "eigenfrequency":
        # Compare envelopes on k-paths, removing the imposed Bloch phase.
        for label, k in zip(source.periodic_axes, source.kpoint, strict=True):
            axis = source.grid.axes.index(label)
            periodic.append(axis)
            lo, hi = source.grid.bounds[axis]
            angle = (2 * np.pi * k / (hi - lo)) * (coordinates[axis] - lo)
            shape = [1] * values.ndim
            shape[axis] = angle.size
            values = values * np.exp(1j * angle).reshape(shape)
    elif source.family == "periodic":
        periodic.append(len(coordinates) - 1)
    if source is not target:
        values = _resample(values, coordinates, lattice, periodic, _interior(source))
    if source.family == "periodic":
        # On a frequency sweep it is the physical wave that is continuous
        # across a reciprocal-lattice shift. Omit the evanescent growth factor.
        values = values * longitudinal_phase(target, name, source.beta)
    return values


def samples(source, target=None):
    """Return normalized columns and raw norms using target-grid quadrature.

    Use E and impedance-scaled H for propagation. For a curl-curl pencil
    compare the primary field, which stays defined at zero frequency.
    Nonperiodic end nodes have a half dual cell. PML samples receive zero weight.
    """
    if target is None:
        target = source
    interior = _interior(target) if target.metadata.get("pml") else None
    names = tuple(target.fields)
    if target.family == "eigenfrequency":
        if len(target.grid.axes) == 2:
            names = ("Ey", "Hy")
        else:
            primary = "H" if target.metadata["boundary"] == "pmc" else "E"
            names = tuple(primary + axis for axis in "xyz")
    size = sum(np.prod(target.fields[name].shape[:-1]) for name in names)
    vectors = np.empty((size, len(source)), dtype=complex)
    offset = 0
    for name in names:
        shape = target.fields[name].shape[:-1]
        end = offset + int(np.prod(shape))
        block = vectors[offset:end].reshape(*shape, len(source))
        block[:] = _sample(source, target, name)
        if name.startswith("H"):
            block *= ETA_0
        for axis, x in enumerate(target.field_coordinates[name]):
            slab = np.moveaxis(block, axis, 0)
            if len(x) == target.grid.resolution[axis] + 1:
                slab[0] *= np.sqrt(0.5)
                slab[-1] *= np.sqrt(0.5)
            if interior is not None:
                lo, hi = interior[axis]
                slab[(x < lo) | (x > hi)] = 0
        offset = end
    norms = np.sqrt(real_inner(vectors, vectors))
    if not np.isfinite(norms).all():
        raise ConfigurationError("Tracking requires finite physical fields.")
    vectors /= np.where(norms > 0, norms, 1.0)
    return vectors, norms
