"""2D plane-wave and line-source scattering in a vacuum background."""

from copy import copy

import numpy as np

from ..core.backend import resolve_backend
from ..core.constants import ETA_0
from ..core.errors import ConfigurationError
from ..core.grid import CrossSectionGeometry, GridSolver
from ..core.materials import vacuum
from ..core.results import ScatteringResult, SolveInfo, Sweep
from ..core.validation import check_polarization, frequency_points, positive_real, refinement_controls
from ._kernel import PRIMARY, ScatteringKernel
from .farfield import unit_directions


class ScatteringSolver2D(CrossSectionGeometry, GridSolver):
    """Plane waves travelling along direction, with TE (Hz) or TM (Ez) polarization.

    The domain includes the PML. Unless specified, the TF/SF interface
    and far-field contour are placed between the target and the absorber.
    """

    family = "scattering"
    _physical_axes = ("x", "y")
    _supports_pmc = False

    def __init__(
        self, *, frequency, x_range, y_range, polarization="TM", direction=(1, 0), pml_thickness=None
    ):
        self._init_grid(ranges=(x_range, y_range), background_material=vacuum, frequency=frequency)
        self.polarization = check_polarization(polarization, ("TE", "TM"))
        vector = unit_directions(direction)
        if len(vector) != 1:
            raise ConfigurationError("Specify a single incident direction.")
        self.set_source(angle=np.rad2deg(np.arctan2(*vector[0, ::-1])))
        self._nf_distance = "auto"
        self._auto_pml = pml_thickness is None
        if pml_thickness is not None and pml_thickness != 0:
            self.add_pml(thickness=pml_thickness)

    @property
    def direction(self):
        theta = np.deg2rad(self._source["angle"])
        return np.array((np.cos(theta), np.sin(theta)))

    def _make_kernel(self, resolution):
        return ScatteringKernel(self.frequency, *(b - a for a, b in self._ranges), *resolution)

    def add_pml(self, *, thickness="auto", direction="all", sigma_max=5.0, order=3):
        """Configure absorption inside the specified box, replacing any implicit PML."""
        previous = self._pmls
        if self._auto_pml:
            self._pmls = []
        try:
            spec = super().add_pml(thickness=thickness, direction=direction, sigma_max=sigma_max, order=order)
        except Exception:
            self._pmls = previous
            raise
        self._auto_pml = False
        return spec

    def mesh(self, preset=None, *, resolution=None, max_element_size=None, subpixels=8):
        if self._auto_pml and not self._pmls:
            super().add_pml()
        if preset is None and resolution is None and max_element_size is None:
            preset = "Normal"
        return super().mesh(
            preset, resolution=resolution, max_element_size=max_element_size, subpixels=subpixels
        )

    def add_nf2ff(self, distance="auto"):
        """Inset a closed vacuum monitor by distance in metres from the inner PML face."""
        self._nf_distance = "auto" if distance == "auto" else positive_real(distance, "distance")
        self._result = None

    def set_source(self, *, kind="plane_wave", angle=0.0, location=None, amplitude=1.0, inset=None):
        """Change illumination without rebuilding the sparse factorization.

        Angle is measured in degrees from +x. A point source has a physical
        (x, y) location. Amplitude refers to Ez for TM or Hz for TE.
        """
        if kind not in ("plane_wave", "point"):
            raise ConfigurationError("kind must be plane_wave or point.")
        if not np.isfinite(angle) or not np.isfinite(amplitude) or amplitude == 0:
            raise ConfigurationError("angle and amplitude must be finite with nonzero amplitude.")
        if kind == "point":
            if location is None or np.shape(location) != (2,) or not np.isfinite(location).all():
                raise ConfigurationError("A point source needs a finite (x, y) location in metres.")
            location = tuple(map(float, location))
        elif location is not None:
            raise ConfigurationError("location applies only to point sources.")
        self._source = dict(
            kind=kind,
            angle=float(angle),
            location=location,
            amplitude=complex(amplitude),
            inset=None if inset is None else positive_real(inset, "inset"),
        )
        self._result = None

    def _interfaces(self, source):
        box = np.asarray(self._ranges)
        pml = max((p["thickness"] for p in self._pmls), default=0.0)
        clearance = min((b - a) / 2 for a, b in box)
        for record in self._objects.values():
            extent = np.asarray(record.shape.bounds).reshape(2, 2)
            clearance = min(clearance, np.min((extent - box) * [1, -1]))
        if source["inset"] is None:
            source["inset"] = (pml + clearance) * 0.5
        if source["inset"] < pml - 1e-12 * clearance or source["inset"] >= clearance:
            raise ConfigurationError(
                "The total-field region must enclose every PEC and dielectric outside the PML."
            )
        distance = (clearance - pml) / 2 if self._nf_distance == "auto" else self._nf_distance
        if distance + pml >= clearance:
            raise ConfigurationError("The NF2FF contour must enclose the target in vacuum.")
        return box + np.array([1, -1]) * (pml + distance)

    def _plane_wave(self, kernel, polarization, amplitude):
        """Match the incident phase to Yee dispersion so an empty box does not scatter."""
        from scipy.optimize import brentq

        d = self.direction
        h = np.asarray(self.grid.spacing)

        def dispersion(k):
            return np.sum((2 * np.sin(k * d * h / 2) / h) ** 2) - kernel.k0**2

        limit = np.pi / np.max(abs(d * h))
        if dispersion(limit) <= 0:
            raise ConfigurationError("Refine the grid to resolve the incident plane wave.")
        k = brentq(dispersion, 0, limit)
        x, y = self._field_coordinates_for_incident(kernel, polarization)
        phase = k * (d[0] * x[:, None] + d[1] * y)
        return (amplitude * np.exp(-1j * phase)).ravel(order="F")

    def _field_coordinates_for_incident(self, kernel, polarization):
        return tuple(
            x + np.mean(bounds)
            for x, bounds in zip(kernel.coordinates[PRIMARY[polarization]], self._ranges, strict=True)
        )

    def _solve_once(self, polarization, backend):
        kernel = self._kernel
        device = resolve_backend(backend, int(np.prod(self.grid.resolution)), direct=True)
        source = dict(self._source)
        contour = self._interfaces(source)
        centre = np.mean(self._ranges, axis=1)
        location, amplitude = None, source["amplitude"]
        if source["kind"] == "point":
            location = np.asarray(source["location"]) - centre
            incident = kernel.incident(
                polarization, kind="point", angle=0, location=location, amplitude=amplitude
            )
        else:
            incident = self._plane_wave(kernel, polarization, amplitude)
        masks = kernel.total_field_masks(source["inset"])
        primary = PRIMARY[polarization]
        outside = masks[primary].diagonal() != 0
        if outside.all() or np.any(kernel.pec_field_masks()[primary].ravel(order="F") & outside):
            raise ConfigurationError("The total-field region must enclose every PEC object.")
        raw, residual = kernel.solve(polarization, incident, masks, device=device)
        # Reconstruct both representations everywhere. The raw TF/SF jump
        # belongs only to the numerical source and must not appear in a plot.
        dex, dey, dhx, dhy = kernel._derivatives(polarization)
        incoming = {primary: incident}
        if polarization == "TM":
            incoming.update(Hx=1j * (dey @ incident) / ETA_0, Hy=-1j * (dex @ incident) / ETA_0)
        else:
            incoming.update(Ex=-1j * ETA_0 * (dhy @ incident), Ey=1j * ETA_0 * (dhx @ incident))
        total, scattered = {}, {}
        for name, values in raw.items():
            outer = masks[name].diagonal().reshape(values.shape, order="F")
            wave = incoming[name].reshape(values.shape, order="F")
            total[name] = (values + outer * wave)[..., None]
            scattered[name] = (values - (1 - outer) * wave)[..., None]
        info = SolveInfo(device=device, method="direct", tol=0.0, guess=None, residuals=np.array([residual]))
        return ScatteringResult(
            family=self.family,
            grid=self.grid,
            info=info,
            frequency=self.frequency,
            fields=total,
            scattered_fields=scattered,
            field_coordinates=self._field_coordinates(total),
            polarization=polarization,
            metadata={
                **self._result_context(),
                "source": source,
                "nf2ff": contour,
                "material_background": self._material_background(),
                "field_representation": "total",
            },
        )

    def solve(
        self, *, frequency=None, polarization=None, backend="auto", max_refinements=0, adaptive_tolerance=0.02
    ):
        """Compute total and scattered fields. Optional uniform refinements compare angular widths."""
        refinement_controls(max_refinements, adaptive_tolerance)
        pol = self.polarization if polarization is None else check_polarization(polarization, ("TE", "TM"))
        if max_refinements and self._source["kind"] != "plane_wave":
            raise ConfigurationError("RCS refinement requires a plane wave.")
        case = copy(self)
        case._pmls = list(self._pmls)
        if frequency is not None and positive_real(frequency, "frequency") != self.frequency:
            case._frequency = float(frequency)
            case._invalidate()
        case._ensure_mesh()
        previous = change = None
        for step in range(max_refinements + 1):
            if step:
                case.mesh(
                    resolution=tuple(n * 2 for n in case.grid.resolution), subpixels=case.grid.subpixels
                )
            result = case._solve_once(pol, backend)
            if max_refinements:
                width = result.rcs(np.linspace(0, 2 * np.pi, 72, endpoint=False))
                if previous is not None:
                    change = float(np.linalg.norm(width - previous) / max(1e-15, np.linalg.norm(width)))
                    if change <= adaptive_tolerance:
                        break
                previous = width
        result.info.extra.update(
            refinements=step,
            rcs_relative_change=change,
            mesh_converged=change <= adaptive_tolerance if change is not None else None,
        )
        return self._publish(case, result)

    def sweep(self, *, frequencies, progress=False, **options):
        """Solve a strictly increasing sequence of frequencies in Hz."""
        if not isinstance(progress, bool):
            raise ConfigurationError("progress must be boolean.")
        points = frequency_points(frequencies)
        owner = copy(self)
        owner._pmls = list(self._pmls)
        owner._ensure_mesh()
        if progress:
            from tqdm.auto import tqdm

            points = tqdm(points, desc="Frequency sweep", unit="case")
        # Each case starts from the same mesh, even at the configured frequency.
        cases = tuple(copy(owner).solve(frequency=f, **options) for f in points)
        return self._publish(owner, Sweep(cases=cases))
