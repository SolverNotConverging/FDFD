"""Complex Bloch propagation constants at fixed frequency."""

from dataclasses import replace

import numpy as np

from ..core import materials
from ..core.grid import PlaneGeometry, VolumeGeometry
from ..core.propagation import PropagationSolver
from ..core.selection import screen
from ..core.validation import check_polarization


def _fold(values, edge):
    real = np.real(values)
    return np.where((real >= -edge) & (real < edge), real, (real + edge) % (2 * edge) - edge) + 1j * np.imag(
        values
    )


class _PeriodicSolver(PropagationSolver):
    family = "periodic"
    _periodic_axes = ("z",)

    @property
    def period(self):
        return self.z_range[1] - self.z_range[0]

    def _make_kernel(self, resolution):
        from ._kernel_2d import PeriodicKernel2D
        from ._kernel_3d import PeriodicKernel3D

        cls = PeriodicKernel2D if len(resolution) == 2 else PeriodicKernel3D
        return cls(
            self.frequency, *(hi - lo for lo, hi in self._ranges), *resolution, boundary=self.boundary.kind
        )

    def _modes(self, count, guess, pol, selection, options):
        k0 = self._kernel.k0
        edge = np.pi / (self.period * k0)
        first = selection.brillouin_zone == "first"
        if first:
            guess = complex(_fold(guess, edge))
            if abs(abs(guess.real) - edge) <= 32 * np.finfo(float).eps * edge:
                guess = complex(edge, guess.imag)
        sigma = 1j * k0 * guess
        # At zero shift the reciprocal partners are equally distant.
        requested = count if selection.direction == "all" else max(2, count * 2)
        pool = []
        for label in ("TE", "TM") if pol == "both" else (pol,):
            settings = options if pol == "vector" else dict(options, polarization=label)
            gamma, fields, residuals = self._kernel.solve(requested, sigma, **settings)
            pool.extend((g, label, fields, residuals[i], i) for i, g in enumerate(gamma))
        pool.sort(key=lambda item: abs(item[0] - sigma))
        fields = {
            name: np.stack([entry[2][name][..., entry[4]] for entry in pool], axis=-1) for name in pool[0][2]
        }
        case = self._case(
            [-1j * c[0] / k0 for c in pool],
            fields,
            [c[3] for c in pool],
            [c[1] for c in pool],
            guess=guess,
            options=options,
        )
        case.info.extra.update(period=self.period, brillouin_zone=selection.brillouin_zone)
        offset = case.neff.real - guess.real
        case = screen(case, selection, count, window=(offset >= -edge) & (offset < edge) if first else None)
        if not first:
            return case
        folded = _fold(case.neff, edge)
        shift = (folded.real - case.neff.real) * k0
        if not shift.any():
            return case
        # Keep the physical field unchanged under beta -> beta + G.
        fields = {}
        for name, values in case.fields.items():
            z = case.field_coordinates[name][-1] - self.z_range[0]
            fields[name] = values * np.exp(1j * np.outer(z, shift))
        return replace(case, fields=fields, neff=folded, metadata={**case.metadata, "native_neff": case.neff})


class PeriodicModeSolver2D(PlaneGeometry, _PeriodicSolver):
    """TE (Ey) and TM (Hy) Bloch modes on an x-z unit cell."""

    _physical_axes = ("x", "z")

    def __init__(
        self,
        *,
        frequency,
        x_range,
        z_range,
        polarization="both",
        background_material=materials.vacuum,
        boundary=materials.PEC,
    ):
        self._init_grid(
            ranges=(x_range, z_range), background_material=background_material, frequency=frequency
        )
        self.polarization = check_polarization(polarization, ("TE", "TM", "both"))
        self.set_boundary(material=boundary)


class PeriodicModeSolver3D(VolumeGeometry, _PeriodicSolver):
    """Full-vector modes on an x-y-z cell periodic in z."""

    _physical_axes = ("x", "y", "z")

    def __init__(
        self,
        *,
        frequency,
        x_range,
        y_range,
        z_range,
        background_material=materials.vacuum,
        boundary=materials.PEC,
    ):
        self._init_grid(
            ranges=(x_range, y_range, z_range), background_material=background_material, frequency=frequency
        )
        self.set_boundary(material=boundary)
