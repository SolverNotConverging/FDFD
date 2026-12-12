"""Two-dimensional Helmholtz near-to-far transformation on a Yee lattice."""

import numpy as np

from ..core.constants import C0
from ..core.errors import ConfigurationError


def unit_directions(directions):
    raw = np.asarray(directions)
    if raw.dtype.kind not in "iuf" or raw.ndim not in (1, 2) or raw.shape[-1] != 2 or not raw.size:
        raise ConfigurationError("Use nonzero real (x, y) directions.")
    vectors = np.atleast_2d(raw).astype(float)
    lengths = np.linalg.norm(vectors, axis=1)
    if not np.isfinite(lengths).all() or not lengths.all():
        raise ConfigurationError("Use finite nonzero (x, y) directions.")
    return vectors / lengths[:, None]


def scattering_width(case, directions):
    """Integrate a closed contour with midpoint samples and outward normal differences."""
    source = case.metadata["source"]
    if source["kind"] != "plane_wave":
        raise ConfigurationError("Scattering width requires plane-wave incidence.")
    directions = unit_directions(directions)
    component = "Ez" if case.polarization == "TM" else "Hz"
    x, y = case.field_coordinates[component]
    field = case.scattered_fields[component][..., 0]
    bounds = case.metadata["nf2ff"]
    limits = [
        (np.searchsorted(coords, lo), np.searchsorted(coords, hi, side="right"))
        for coords, (lo, hi) in zip((x, y), bounds, strict=True)
    ]
    k = 2 * np.pi * case.frequency / C0
    amplitude = np.zeros(len(directions), dtype=complex)
    for axis, (normal, tangent) in enumerate(((x, y), (y, x))):
        start, stop = limits[1 - axis]
        grid = field.T if axis else field
        for side, idx in zip((-1, 1), limits[axis], strict=True):
            if idx < 1 or idx >= len(normal) or stop - start < 2:
                raise ConfigurationError("Refine the grid to resolve the NF2FF contour.")
            left, right = grid[idx - 1 : idx + 1, start:stop]
            value = (left + right) / 2
            derivative = side * (right - left) / case.grid.spacing[axis]
            phase = (
                directions[:, axis, None] * (normal[idx] + normal[idx - 1]) / 2
                + directions[:, 1 - axis, None] * tangent[start:stop]
            )
            integrand = derivative - 1j * k * side * directions[:, axis, None] * value
            amplitude += (np.exp(1j * k * phase) * integrand).sum(axis=1) * case.grid.spacing[1 - axis]
    # 2*pi*r |u_s / u_i|^2, using the outgoing H_0^(2) Green function.
    return abs(amplitude / source["amplitude"]) ** 2 / (4 * k)
