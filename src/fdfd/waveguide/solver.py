"""Waveguide modes on a z-invariant Yee cross-section."""

import numpy as np

from ..core import materials, shapes
from ..core.constants import ETA_0
from ..core.grid import CrossSectionGeometry
from ..core.propagation import PropagationSolver
from ..core.selection import screen
from ..core.validation import check_polarization


class _WaveguideSolver(PropagationSolver):
    family = "waveguide"
    _supports_sibc = True

    def _make_kernel(self, resolution):
        from ._kernel_1d import WaveguideKernel1D
        from ._kernel_2d import WaveguideKernel2D

        cls = WaveguideKernel1D if len(resolution) == 1 else WaveguideKernel2D
        kernel = cls(self.frequency, *(hi - lo for lo, hi in self._ranges), *resolution)
        if self.boundary == materials.PEC:
            # The native difference operators give PMC. A PEC fixes tangential
            # E on the end nodes and the collocated normal H.
            for axis, label in enumerate(self._physical_axes):
                for c in "xyz":
                    mask = getattr(kernel, ("pmc_" if c == label else "pec_") + c * 2 + "_mask")
                    np.moveaxis(mask, axis, 0)[[0, -1]] = True
        return kernel

    def _modes(self, count, guess, pol, selection, options):
        settings = options.copy()
        if pol != "vector":
            settings["polarizations"] = ("TE", "TM") if pol == "both" else (pol,)
        solutions = self._kernel.solve(count, -(guess**2), **settings)
        signs = (
            (1, -1) if selection.direction == "all" else (-1,) if selection.direction == "backward" else (1,)
        )
        pool = [(s, i, sign) for s in solutions for i in range(count) for sign in signs]
        pool.sort(key=lambda e: (-e[0].neff[e[1]].real, abs(e[0].neff[e[1]].imag)))
        fields = {}
        for name in solutions[0].fields:
            # The kernels reconstruct -i eta0 H. Expose physical SI samples.
            scale = 1j / ETA_0 if name[0] == "H" else 1
            fields[name] = np.stack(
                [
                    s.fields[name][..., i] * (scale * sign if name in ("Hx", "Hy", "Ez") else scale)
                    for s, i, sign in pool
                ],
                axis=-1,
            )
        case = self._case(
            [sign * s.neff[i] for s, i, sign in pool],
            fields,
            [s.residuals[i] for s, i, _ in pool],
            [s.polarization for s, _, _ in pool],
            guess=guess,
            options=options,
            field_residuals=np.array([s.field_residuals[i] for s, i, _ in pool]),
        )
        return screen(case, selection, count)


class ModeSolver1D(_WaveguideSolver):
    """TE and TM modes of a slab layered along x. A scalar range denotes (0, width)."""

    _physical_axes = ("x",)

    def __init__(
        self,
        *,
        frequency,
        x_range,
        polarization="both",
        background_material=materials.vacuum,
        boundary=materials.PEC,
    ):
        self._init_grid(ranges=(x_range,), background_material=background_material, frequency=frequency)
        self.polarization = check_polarization(polarization, ("TE", "TM", "both"))
        self.set_boundary(material=boundary)

    def add_layer(self, *, x_range, material, name=None, clip=False):
        """Fill an interval with a bulk or conductor material."""
        return self.add_geometry(
            shape=shapes.Interval(bounds=x_range), material=material, name=name, clip=clip
        )


class ModeSolver2D(CrossSectionGeometry, _WaveguideSolver):
    """Full-vector guided modes of an x-y cross-section."""

    _physical_axes = ("x", "y")

    def __init__(
        self, *, frequency, x_range, y_range, background_material=materials.vacuum, boundary=materials.PEC
    ):
        self._init_grid(
            ranges=(x_range, y_range), background_material=background_material, frequency=frequency
        )
        self.set_boundary(material=boundary)
