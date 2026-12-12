"""Shared case, mode and sweep interfaces. Mode indices are zero-based."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral
from pathlib import Path

import numpy as np

from .backend import BACKENDS
from .constants import C0
from .errors import ConfigurationError, PersistenceError

QUANTITIES = {"real": np.real, "imag": np.imag, "magnitude": np.abs, "phase": np.angle}


@dataclass(frozen=True, kw_only=True)
class SolveInfo:
    """Numerical diagnostics. Eigenpair residuals are normwise backward errors."""

    device: str
    method: str
    tol: float
    guess: complex | None
    residuals: np.ndarray
    field_residuals: np.ndarray | None = None
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.device in ("hybrid", "cuda") and self.method in ("arpack", "refined"):
            object.__setattr__(self, "method", BACKENDS[self.device] + "-refined")

    @property
    def backend(self):
        return BACKENDS[self.device]

    @property
    def converged(self):
        """Whether all returned solutions meet the backward-error threshold."""
        return bool(np.all(np.asarray(self.residuals) <= max(1e-8, 100 * self.tol)))

    def as_dict(self):
        return (
            dict(
                backend=self.backend,
                method=self.method,
                tolerance=self.tol,
                guess=self.guess,
                residuals=self.residuals,
                field_residuals=self.field_residuals,
                converged=self.converged,
            )
            | self.extra
        )


class Result:
    """Every solver returns a case or a sequence of cases with the same archive and viewer."""

    def save(self, path):
        """Atomically write an HDF5 archive for :func:`fdfd.load`."""
        from .persistence import atomic_h5, write_header, write_value

        with atomic_h5(path) as handle:
            write_header(handle, family=self.family, kind=self._kind)
            write_value(handle, "result", self)
        return Path(path)

    def show(self, *, block=True):
        """Inspect the fields, mesh and solve details in the optional desktop viewer."""
        from .viewer import show

        return show(self, block=block)


@dataclass(frozen=True, kw_only=True)
class FieldResult(Result):
    """Yee samples. The last array axis selects the solution."""

    family: str
    grid: object
    info: SolveInfo
    fields: dict
    field_coordinates: dict
    metadata: dict = field(default_factory=dict)
    _kind = "fields"

    def __len__(self):
        return next(iter(self.fields.values())).shape[-1]

    @property
    def mesh_data(self):
        return self.grid

    @property
    def dimension(self):
        return len(self.grid.axes)

    @property
    def solve_info(self):
        data = self.info.as_dict()
        data.setdefault("resolution", self.grid.resolution)
        if getattr(self, "tracking", ()):
            data["mode_tracking"] = self.tracking
            data["next_mode_id"] = self.metadata["next_mode_id"]
        return data

    def plot(
        self,
        *,
        mode=0,
        component=None,
        quantity="real",
        plane=None,
        position=None,
        mesh=False,
        material=False,
    ):
        """Return a static Matplotlib figure for a zero-based solution index."""
        from .plotting import plot_result

        return plot_result(
            self,
            mode=mode,
            component=component,
            quantity=quantity,
            plane=plane,
            position=position,
            mesh=mesh,
            material=material,
        )


@dataclass(frozen=True)
class FieldSamples(Mapping):
    """A single field with component-specific Yee coordinates in metres."""

    values: dict = field()
    coordinates: dict
    metadata: dict = field(default_factory=dict)

    def __getitem__(self, key):
        return self.values[key]

    def __iter__(self):
        return iter(self.values)

    def __len__(self):
        return len(self.values)

    def component(self, name, quantity=None):
        data = self.values[name]
        if quantity is None:
            return data
        if quantity not in QUANTITIES:
            raise ConfigurationError(f"quantity must be one of {tuple(QUANTITIES)}.")
        return QUANTITIES[quantity](data)


@dataclass(frozen=True)
class Mode:
    """A view of one eigenvector in the solver's native order."""

    _case: object
    index: int

    @property
    def rank(self):
        return self.index + 1

    @property
    def frequency(self):
        if self._case.family == "eigenfrequency":
            return self._case.frequencies[self.index]
        return self._case.frequency

    @property
    def polarization(self):
        return self._case.polarizations[self.index]

    @property
    def residual(self):
        return self._case.info.residuals[self.index]

    @property
    def fields(self):
        values = {key: v[..., self.index] for key, v in self._case.fields.items()}
        return FieldSamples(values, self._case.field_coordinates, self._case.metadata)

    @property
    def metadata(self):
        return self._case.tracking[self.index] if self._case.tracking else {}

    @property
    def mode_id(self):
        return self.metadata.get("mode_id")

    @property
    def tracking(self):
        from ._modal import ModeIdentity

        return ModeIdentity.from_metadata(self.metadata)

    @property
    def identity(self):
        return self.tracking

    @property
    def pml_fraction(self):
        return self._case.pml_fractions[self.index]

    def component(self, name, quantity=None):
        """Return a Cartesian field on its own staggered samples."""
        return self.fields.component(name, quantity)

    def plot(self, **kwargs):
        return self._case.plot(mode=self.index, **kwargs)


class PropagationMode(Mode):
    """One waveguide or Bloch mode, with SI propagation and attenuation constants."""

    @property
    def neff(self):
        return self._case.neff[self.index]

    @property
    def beta(self):
        return self.neff * self._case.k0

    @property
    def alpha(self):
        return -self.beta.imag

    @property
    def gamma(self):
        """Propagation constant in the exp(-gamma*z) representation."""
        return 1j * self.beta

    @property
    def power(self):
        return self._case.info.extra["power"][self.index]

    @property
    def direction(self):
        return self._case.directions[self.index]


class EigenfrequencyMode(Mode):
    """Complex resonance and its total quality factor."""

    @property
    def pml_frequency_change(self):
        changes = self._case.pml_frequency_changes
        return None if changes is None else changes[self.index]

    @property
    def quality_factor(self):
        f = self.frequency
        change = self.pml_frequency_change
        if f == 0 or (change is not None and abs(f.imag) <= max(abs(change.imag), 1e-12 * abs(f.real))):
            return np.nan
        return f.real / (2 * f.imag) if f.imag else np.inf


def _key(index):
    if isinstance(index, bool) or not isinstance(index, Integral) or index < 0:
        raise ConfigurationError("mode_id must be a nonnegative integer.")
    return int(index)


@dataclass(frozen=True, kw_only=True)
class ModalResult(FieldResult, Sequence):
    """A set of eigenvectors. Branch identity is separate from native order."""

    polarizations: tuple
    tracking: tuple = ()

    def __getitem__(self, index):
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(len(self))))
        if isinstance(index, bool) or not isinstance(index, Integral) or not -len(self) <= index < len(self):
            raise IndexError("Mode index out of range.")
        cls = EigenfrequencyMode if self.family == "eigenfrequency" else PropagationMode
        return cls(self, int(index) % len(self))

    @property
    def modes(self):
        return tuple(self)

    def mode(self, index=0):
        """Return a native eigenvector by zero-based index."""
        if isinstance(index, slice) or index < 0:
            raise IndexError("Mode index out of range.")
        return self[index]

    def by_polarization(self, polarization):
        """Return modes of a given polarization in their native order."""
        return tuple(mode for mode in self if mode.polarization == polarization)

    def by_id(self, mode_id):
        """Return a resolved branch or raise KeyError for missing and ambiguous modes."""
        key = _key(mode_id)
        for mode in self:
            if mode.mode_id == key:
                return mode
        raise KeyError(key)

    def branch_fields(self, mode_id):
        """Get phase-aligned samples, including transported vectors in a degenerate span."""
        from ._modal import branch_fields

        key = _key(mode_id)
        values = branch_fields(self, key)
        meta = dict(self.metadata, branch_id=key, transported=False)
        for mode in self:
            if key in mode.tracking.branch_ids and mode.tracking.status == "subspace":
                meta["transported"] = True
                if self.family == "periodic":
                    meta["reference_beta"] = mode.beta
                break
        return FieldSamples(values, self.field_coordinates, meta)


@dataclass(frozen=True, kw_only=True)
class ModeResult(ModalResult):
    """Waveguide or periodic modes at one frequency."""

    frequency: float
    neff: np.ndarray
    directions: tuple
    pml_fractions: np.ndarray

    @property
    def k0(self):
        return 2 * np.pi * self.frequency / C0

    @property
    def beta(self):
        return np.asarray(self.neff) * self.k0

    @property
    def gamma(self):
        return 1j * self.beta

    @property
    def attenuation_constant(self):
        return -self.beta.imag


@dataclass(frozen=True, kw_only=True)
class ScatteringResult(FieldResult):
    """Driven solution and bistatic scattering width for plane waves."""

    frequency: float
    polarization: str
    scattered_fields: dict

    @property
    def total_fields(self):
        return self.fields

    @property
    def incident_fields(self):
        return {key: values - self.scattered_fields[key] for key, values in self.fields.items()}

    def radar_cross_section(self, directions):
        """Return the 2D bistatic scattering width in metres for each (x, y) direction."""
        from ..scattering.farfield import scattering_width

        return scattering_width(self, directions)

    def rcs(self, angles):
        """Evaluate scattering width at azimuths in radians from +x towards +y."""
        angles = np.atleast_1d(angles)
        return self.radar_cross_section(np.column_stack((np.cos(angles), np.sin(angles))))


@dataclass(frozen=True, kw_only=True)
class Sweep(Result, Sequence):
    """An ordered sequence of solved cases, archived together."""

    cases: tuple
    _kind = "sweep"

    def __post_init__(self):
        if not self.cases or any(case.family != self.cases[0].family for case in self.cases):
            raise ConfigurationError("A sweep needs at least one case and one solver family.")

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, index):
        return self.cases[index]

    @property
    def family(self):
        return self.cases[0].family

    @property
    def frequencies(self):
        return np.array([case.frequency for case in self.cases])

    @property
    def solve_info(self):
        return tuple(case.solve_info for case in self.cases)

    def plot(self, *, case=None, show=False, connect=None, **field_options):
        """Plot the sweep chart, or select a zero-based case for a static field plot."""
        if case is not None:
            if show or connect is not None:
                raise ConfigurationError("show and connect apply to sweep charts only.")
            return self.cases[case].plot(**field_options)
        if field_options:
            raise ConfigurationError("Select a case to plot its fields.")
        from .plotting import plot_sweep

        return plot_sweep(self, show=show, connect=connect)


class ModalSweep(Sweep):
    """Branch access shared by frequency and wavevector sweeps."""

    def branch(self, mode_id):
        key = _key(mode_id)
        return tuple(next((m for m in case if m.mode_id == key), None) for case in self)

    def plot_dispersion(self, *, show=False, connect=None):
        return self.plot(show=show, connect=connect)


class ModeSweep(ModalSweep):
    """Guided or Bloch modes sampled in increasing frequency order."""

    @property
    def neff(self):
        """Native-order indices by sample, padded with NaNs for missing modes."""
        data = np.full((len(self), max(map(len, self))), np.nan + 0j)
        for i, case in enumerate(self):
            data[i, : len(case)] = case.neff
        return data


def _registry():
    from ..eigenfrequency.results import EigenfrequencyModes, EigenfrequencySweep
    from .grid import GridData

    types = (
        GridData,
        SolveInfo,
        ModeResult,
        ScatteringResult,
        Sweep,
        ModeSweep,
        EigenfrequencyModes,
        EigenfrequencySweep,
    )
    return {cls.__name__: cls for cls in types}


def load(path):
    """Load any FDFD case or sweep from a data-only HDF5 archive."""
    import h5py

    from .persistence import read_header, read_value

    try:
        with h5py.File(path, "r") as handle:
            family, kind = read_header(handle)
            result = read_value(handle["result"], _registry())
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise PersistenceError(f"Cannot load {path}: {exc}") from exc
    if not isinstance(result, Result) or result.family != family or result._kind != kind:
        raise PersistenceError(f"{path} does not contain a {family!r} {kind}.")
    return result
