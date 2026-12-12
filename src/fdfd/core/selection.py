"""Propagation direction, PML screening and Brillouin-zone conventions."""

from dataclasses import dataclass
from numbers import Real

import numpy as np

from .constants import ETA_0
from .errors import ConfigurationError, SolverError


@dataclass(frozen=True, kw_only=True)
class ModeSelection:
    """Physical filters applied before tracking. Use None to disable a PML test."""

    direction: str = "forward"
    propagating_only: bool = False
    max_pml_fraction: float | None = 0.5
    max_pml_growth: float | None = 1.1
    propagation_ratio_tolerance: float = 1e-3
    brillouin_zone: str = "first"

    def __post_init__(self):
        if self.direction not in ("forward", "backward", "all"):
            raise ConfigurationError("direction must be forward, backward or all.")
        if self.brillouin_zone not in ("first", "extended"):
            raise ConfigurationError("brillouin_zone must be first or extended.")
        if not isinstance(self.propagating_only, (bool, np.bool_)):
            raise ConfigurationError("propagating_only must be boolean.")
        for name in ("max_pml_fraction", "max_pml_growth", "propagation_ratio_tolerance"):
            value = getattr(self, name)
            if value is None and name != "propagation_ratio_tolerance":
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not np.isfinite(value)
                or value < 0
                or (value == 0 and name != "max_pml_fraction")
                or (name != "max_pml_growth" and value > 1)
            ):
                raise ConfigurationError(f"Invalid {name}.")


def _centres(case, name):
    values = case.fields[name]
    for axis, count in enumerate(case.grid.resolution):
        if values.shape[axis] == count + 1:
            sl = [slice(None)] * values.ndim
            sl[axis] = slice(None, -1)
            first = values[tuple(sl)]
            sl[axis] = slice(1, None)
            values = 0.5 * (first + values[tuple(sl)])
        elif case.family == "periodic" and axis == case.dimension - 1 and name in ("Ex", "Ey", "Hz"):
            values = 0.5 * (values + np.roll(values, -1, axis=axis))
    return values


def _pml(case):
    layers = {}
    interior = np.ones(case.grid.resolution, dtype=bool)
    for spec in case.metadata["pml"]:
        if not spec["strength"]:
            continue
        for face in spec["sides"]:
            axis = case.grid.axes.index(face[0])
            lo, hi = case.grid.bounds[axis]
            x = case.grid.coordinates[axis]
            distance = x - lo if face[1] == "-" else hi - x
            shape = [1] * case.dimension
            shape[axis] = -1
            depth = 1 - (distance / spec["thickness"]).reshape(shape)
            layers[face] = depth
            interior &= depth <= 0
    return interior, layers


def screen(case, selection, count, *, window=None):
    """Integrate complex longitudinal power, excluding PML cells, on one common lattice."""
    from dataclasses import replace

    interior, layers = _pml(case)
    if not interior.any():
        raise ConfigurationError("The PML leaves no physical cells.")
    ex, ey, hx, hy = (_centres(case, name) for name in ("Ex", "Ey", "Hx", "Hy"))
    flux = ex * hy.conj() - ey * hx.conj()
    spacing = case.grid.spacing
    transverse = spacing[:-1] if case.family == "periodic" else spacing
    power = 0.5 * np.prod(transverse) * flux[interior].sum(axis=0)
    if case.family == "periodic":
        power /= case.grid.resolution[-1]
    propagating = (abs(power) > np.finfo(float).tiny) & (
        abs(power.real) >= selection.propagation_ratio_tolerance * abs(power)
    )
    threshold = 1e-10 * np.maximum(1.0, abs(case.neff))
    codes = np.where(
        propagating,
        np.sign(power.real),
        np.where(case.neff.imag < -threshold, 2, np.where(case.neff.imag > threshold, -2, 0)),
    )
    labels = {1: "forward", -1: "backward", 2: "right-decaying", -2: "left-decaying", 0: "indeterminate"}
    valid = np.isfinite(power) & np.isfinite(case.neff)
    if window is not None:
        valid &= window
    if selection.direction != "all":
        valid &= codes > 0 if selection.direction == "forward" else codes < 0
    if selection.propagating_only:
        valid &= propagating
    fraction = np.zeros(len(case))
    growth = np.zeros(len(case))
    if layers:
        components = (ex, ey, _centres(case, "Ez"), hx, hy, _centres(case, "Hz"))
        density = [
            abs(e) ** 2 + abs(ETA_0 * h) ** 2 for e, h in zip(components[:3], components[3:], strict=True)
        ]
        total = sum(density)
        fraction = total[~interior].sum(axis=0) / np.maximum(total.reshape(-1, len(case)).sum(axis=0), 1e-300)
        for face, depth in layers.items():
            aperture = np.ones_like(interior)
            for side, other in layers.items():
                if side[0] != face[0]:
                    aperture &= other <= 0
            inner, outer = aperture & (depth > 0) & (depth < 0.2), aperture & (depth >= 0.8)
            if inner.any() and outer.any():
                tangential = sum(v for axis, v in zip("xyz", density, strict=True) if axis != face[0])
                floor = np.maximum(tangential.reshape(-1, len(case)).max(axis=0) * 1e-12, 1e-300)
                wall, entry = tangential[outer].mean(axis=0), tangential[inner].mean(axis=0)
                ratio = np.where(wall > floor, np.sqrt(wall / np.maximum(entry, floor)), 0)
                growth = np.maximum(growth, ratio)
        if selection.max_pml_fraction is not None:
            valid &= fraction <= selection.max_pml_fraction
        if selection.max_pml_growth is not None:
            valid &= growth <= selection.max_pml_growth
    keep = np.flatnonzero(valid)[:count]
    if not len(keep):
        raise SolverError("No physical modes passed selection. Adjust neff_guess or ModeSelection.")
    errors = case.info.field_residuals
    info = replace(
        case.info,
        residuals=case.info.residuals[keep],
        field_residuals=None if errors is None else errors[keep],
        extra={
            **case.info.extra,
            "power": power[keep],
            "pml_growth": growth[keep],
            "pml_fraction": fraction[keep],
            "rejected_candidates": int((~valid).sum()),
        },
    )
    polarizations = tuple(case.polarizations[i] for i in keep)
    return replace(
        case,
        neff=case.neff[keep],
        fields={k: v[..., keep] for k, v in case.fields.items()},
        info=info,
        polarizations=polarizations,
        directions=tuple(labels[codes[i]] for i in keep),
        metadata={**case.metadata, "polarizations": polarizations},
        pml_fractions=fraction[keep],
    )
