"""Shared, GUI-independent representation of fields on their physical Yee samples."""

from dataclasses import dataclass

import numpy as np

from .errors import ConfigurationError
from .results import QUANTITIES

VECTORS = ("E", "H")
CARTESIAN = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
_SCATTERING_FIELDS = {"Total": "total_fields", "Incident": "incident_fields", "Scattered": "scattered_fields"}


def components(case):
    names = [key for key in CARTESIAN if key in case.fields]
    vectors = [v for v in VECTORS if any(k.startswith(v) for k in names)]
    result = [*vectors, *names]
    if case.family == "scattering":
        result = [f"{group} {k}" for group in _SCATTERING_FIELDS for k in result if k not in ("Ez", "Hz")]
        if case.metadata.get("source", {}).get("kind") == "plane_wave":
            result.append("RCS")
    return result


def _component(case, component):
    if case.family != "scattering" or component is None:
        return "", component
    group, _, name = component.rpartition(" ")
    group = group or "Total"
    if group not in _SCATTERING_FIELDS:
        raise ConfigurationError(f"Available components: {tuple(components(case))}.")
    # The out-of-plane field in a 2D scattering problem is a scalar.
    if name in VECTORS and name + "z" in case.fields:
        name += "z"
    return group, name


def vector_component(case, component):
    return _component(case, component)[1] in VECTORS


def case_label(case, index):
    if case.family == "eigenfrequency":
        return "k = (" + ", ".join(f"{k:.6g}" for k in case.kpoint) + ")"
    return f"Case {index} · {case.frequency / 1e9:.6g} GHz"


def branch_id(case, index):
    """Map the rank to a transported field in a degenerate cluster, if present."""
    if case.family == "scattering":
        return None
    mode = case[index]
    if mode.mode_id is not None:
        return mode.mode_id
    if mode.tracking.status == "subspace":
        ids = mode.tracking.branch_ids
        rank = sum(case[j].tracking.branch_ids == ids for j in range(index))
        if rank < len(ids):
            return ids[rank]
    return None


def follow_mode(previous, case, index):
    """Retain the branch across rank swaps. Fall back to a legal rank if it was lost."""
    branch = branch_id(previous, index)
    if branch is not None:
        for rank in range(len(case)):
            if branch_id(case, rank) == branch:
                return rank
    return min(index, len(case) - 1)


def summary(case, index):
    info = case.solve_info
    parts = []
    if case.family != "eigenfrequency":
        parts.append(f"{case.frequency / 1e9:.6g} GHz")
    if case.family == "scattering":
        parts.append(case.polarization)
    else:
        mode = case[index]
        if mode.tracking.status == "subspace":
            parts.append(f"Transported branch {branch_id(case, index)}")
        else:
            if mode.mode_id is not None:
                parts.append(f"Branch {mode.mode_id}")
            elif mode.tracking.status != "untracked":
                parts.append(mode.tracking.status.replace("_", " ").capitalize())
            if case.family == "eigenfrequency":
                parts.extend((f"f = {mode.frequency / 1e9:.6g} GHz", f"Q = {mode.quality_factor:.5g}"))
            else:
                parts.append(f"neff = {mode.neff:.6g}")
            if mode.polarization:
                parts.append(mode.polarization)
    parts.extend(str(info[k]) for k in ("backend", "method") if k in info)
    return "   ·   ".join(parts)


def details(case, index):
    """Keep the solve history accessible without dumping field arrays."""
    rows = [summary(case, index), f"Grid {case.grid.resolution}", f"Cell spacing (m) {case.grid.spacing}"]
    if case.family != "scattering":
        mode = case[index]
        rows.extend(
            (
                f"Mode {index}  {mode.tracking}",
                f"Residual = {mode.residual:.6g}",
                f"PML fraction = {mode.pml_fraction:.6g}",
            )
        )
    for name, value in case.solve_info.items():
        if value is not None and name != "mode_tracking":
            rows.append(f"{name} = {value}")
    if "context" in case.metadata:
        rows.extend(("", "Materials", *material_labels(case)))
    return "\n".join(rows)


def material_labels(case):
    context = case.metadata["context"]

    def label(name, medium):
        if "epsilon" not in medium:
            return f"{name} ({medium['name']})"
        eps = np.asarray(medium["epsilon"], dtype=complex)
        if eps.ndim == 2 and np.array_equal(eps, np.diag(np.diag(eps))):
            eps = np.diag(eps)
        values = eps.real if np.all(eps.imag == 0) else eps
        text = (
            f"{values.item():.4g}"
            if values.ndim == 0
            else np.array2string(values, precision=4, separator=", ")
        )
        return f"{name} (εr={text})"

    return [
        label("background", context["background_material"]),
        *(label(obj["name"], obj["material"]) for obj in context["objects"]),
    ]


def _centred(case, name, field):
    """Average face/edge phasors to the Yee cell centres for vector glyphs only."""
    for i, (axis, n) in enumerate(zip(case.grid.axes, case.grid.resolution, strict=True)):
        if field.shape[i] == n + 1:
            nodes = np.moveaxis(field, i, 0)
            field = np.moveaxis((nodes[:-1] + nodes[1:]) * 0.5, 0, i)
        elif np.isclose(
            case.field_coordinates[name][i][0],
            case.grid.bounds[i][0],
            rtol=0,
            atol=case.grid.spacing[i] * 1e-6,
        ):
            # The positive face isn't stored on a periodic axis. Apply the Bloch
            # factor exactly once, for physical eigenfields but not envelopes.
            right = np.roll(field, -1, axis=i)
            if case.family == "eigenfrequency":
                k = case.kpoint[case.periodic_axes.index(axis)]
                np.moveaxis(right, i, 0)[-1] *= np.exp(-2j * np.pi * k)
            field = (field + right) / 2
    return field


@dataclass(frozen=True)
class Samples:
    """One scalar or collocated vector phasor field, optionally cut at a physical plane."""

    axes: tuple
    coordinates: tuple
    phasors: np.ndarray
    component: str
    quantity: str
    group: str = ""

    @property
    def vector(self):
        return self.component in VECTORS

    @property
    def label(self):
        unit = "rad" if self.quantity == "phase" else "V/m" if self.component.startswith("E") else "A/m"
        component = f"{self.group} {self.component}".strip()
        name = component if self.vector and self.quantity == "magnitude" else f"{self.quantity}({component})"
        return f"|{name}| ({unit})" if self.vector else f"{name} ({unit})"

    @property
    def palette(self):
        if self.vector or self.quantity == "magnitude":
            return "viridis"
        return "twilight" if self.quantity == "phase" else "RdBu_r"

    @property
    def limits(self):
        amplitude = np.linalg.norm(self.phasors, axis=-1) if self.vector else np.abs(self.phasors)
        peak = float(np.max(amplitude)) or 1.0
        if self.vector or self.quantity == "magnitude":
            return 0.0, peak
        return (-np.pi, np.pi) if self.quantity == "phase" else (-peak, peak)

    def vectors(self, phase=0.0):
        if self.quantity == "magnitude":
            pivot = self.phasors.flat[np.argmax(abs(self.phasors))]
            return (self.phasors * np.exp(-1j * np.angle(pivot))).real
        return self._transformed(phase)

    def _transformed(self, phase):
        if phase and self.quantity in ("real", "imag"):
            return QUANTITIES[self.quantity](self.phasors * np.exp(1j * np.deg2rad(phase)))
        return QUANTITIES[self.quantity](self.phasors)

    def values(self, phase=0.0):
        values = self._transformed(phase)
        return np.linalg.norm(values, axis=-1) if self.vector else values


def field_samples(case, mode, component, quantity, *, physical=False):
    """Select a tracked field on its native grid. Periodic modes store the envelope."""
    if (
        isinstance(mode, (bool, np.bool_))
        or not isinstance(mode, (int, np.integer))
        or not 0 <= mode < len(case)
    ):
        raise ConfigurationError(f"mode must be an integer from 0 to {len(case) - 1}.")
    if component is not None and not isinstance(component, str):
        raise ConfigurationError("Select a named field component.")
    group, component = _component(case, component)
    vector = component in VECTORS
    if quantity not in QUANTITIES or (vector and quantity == "phase"):
        raise ConfigurationError("Select real, imag, magnitude, or phase for a Cartesian component.")
    branch = branch_id(case, mode)
    if branch is not None:
        fields = case.branch_fields(branch)
    else:
        source = getattr(case, _SCATTERING_FIELDS[group]) if group else case.fields
        fields = {key: value[..., mode] for key, value in source.items()}
    if component is None:
        component = next((k for k in fields if np.any(fields[k])), next(iter(fields)))
    if vector and any(k.startswith(component) for k in fields):
        shape = (*case.grid.resolution, 3)
        phasors = np.zeros(shape, complex)
        for i, axis in enumerate("xyz"):
            name = component + axis
            if name in fields:
                phasors[..., i] = _centred(case, name, fields[name])
        coordinates = case.grid.coordinates
    elif component in fields:
        coordinates = case.field_coordinates[component]
        phasors = fields[component]
    else:
        raise ConfigurationError(f"Available components: {tuple(components(case))}.")
    if case.family == "periodic" and physical:
        z = coordinates[-1] - case.grid.bounds[-1][0]
        beta = case.beta[mode]
        if branch is not None:
            beta = fields.metadata.get("reference_beta", beta)
        factor = np.exp(-1j * beta * z)
        phasors = phasors * (factor[:, None] if vector else factor)
    return Samples(case.grid.axes, coordinates, phasors, component, quantity, group)


def cut_plane(case, samples, plane, position):
    """Slice a 3D component at its closest recorded coordinate, preserving Yee offsets."""
    from dataclasses import replace

    if plane not in ("xy", "xz", "yz") or len(samples.axes) != 3:
        raise ConfigurationError("Select xy, xz or yz for a three-dimensional result.")
    cut = next(i for i, axis in enumerate(samples.axes) if axis not in plane)
    lo, hi = case.grid.bounds[cut]
    if position is None:
        position = (lo + hi) / 2
    elif not np.isscalar(position) or not np.isreal(position) or not lo <= position <= hi:
        raise ConfigurationError(f"position must be within [{lo}, {hi}] m.")
    coordinates = samples.coordinates[cut]
    index = int(np.argmin(abs(coordinates - position)))
    return replace(
        samples,
        axes=tuple(plane),
        coordinates=tuple(c for i, c in enumerate(samples.coordinates) if i != cut),
        phasors=samples.phasors.take(index, axis=cut),
    ), float(coordinates[index])


def regions(case, axes, position=None):
    """Return mesh edges and an optional map of material IDs for the displayed plane."""
    grid = case.grid
    edges = tuple(
        np.linspace(*bounds, n + 1)
        for axis, bounds, n in zip(grid.axes, grid.bounds, grid.resolution, strict=True)
        if axis in axes
    )
    ids = case.metadata.get("material_ids")
    if ids is not None and len(grid.axes) > len(axes):
        cut = next(i for i, a in enumerate(grid.axes) if a not in axes)
        ids = ids.take(np.argmin(abs(grid.coordinates[cut] - position)), axis=cut)
    return edges, ids
