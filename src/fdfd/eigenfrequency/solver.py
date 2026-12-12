"""Solve Maxwell eigenfrequencies at one fixed Bloch phase or on a path."""

from copy import copy
from dataclasses import replace
from time import perf_counter

import numpy as np
from tqdm.auto import tqdm

from ..core import eigs, materials, pml
from ..core.backend import resolve_backend
from ..core.errors import ConfigurationError, SolverError
from ..core.grid import GridSolver, PlaneGeometry, VolumeGeometry
from ..core.results import SolveInfo
from ..core.validation import (
    check_polarization,
    check_tol,
    positive_integer,
    positive_real,
    refinement_controls,
)
from ._assembly import MaxwellGrid
from ._checks import mesh_comparison, stable_modes
from ._modes import solve_polarization
from .results import EigenfrequencyModes, EigenfrequencySweep


def _real_array(values, name):
    try:
        values = np.asarray(values)
    except (ValueError, TypeError) as exc:
        raise ConfigurationError(f"{name} must be a real array.") from exc
    if values.dtype.kind not in "fiu" or not np.isfinite(values).all():
        raise ConfigurationError(f"{name} must contain only finite real coordinates.")
    return values.astype(float)


class _EigenfrequencySolver(GridSolver):
    family = "eigenfrequency"

    def _initialize(self, ranges, periodic_axes, background_material, boundary):
        self._init_grid(ranges=ranges, background_material=background_material)
        self.set_boundary(material=boundary)
        try:
            axes = tuple(periodic_axes)
        except TypeError as exc:
            raise ConfigurationError("periodic_axes must be a sequence of axis names.") from exc
        if any(a not in self._physical_axes for a in axes) or len(set(axes)) != len(axes):
            raise ConfigurationError(f"periodic_axes must be distinct axes from {self._physical_axes}.")
        self._periodic_axes = axes

    @property
    def periodic_axes(self):
        """Axis order used by kpoint and kpoints."""
        return self._periodic_axes

    def set_boundary(self, *, material):
        """Set all unpaired exterior walls to PEC or PMC."""
        if material not in (materials.PEC, materials.PMC):
            raise ConfigurationError("boundary must be materials.PEC or materials.PMC.")
        self.boundary = material
        self._invalidate()

    def _make_kernel(self, resolution):
        return MaxwellGrid(self._mesh_settings, self.periodic_axes, self.boundary)

    def add_pml(self, *, thickness, direction="all", sigma_max=None, order=3):
        """Add an absorbing layer inside nonperiodic faces.

        Omitting sigma_max selects a fixed stretch based on target_frequency
        at solve time. An explicit dimensionless strength is also accepted.
        """
        automatic = sigma_max is None or sigma_max == "auto"
        super().add_pml(
            thickness=thickness,
            direction=direction,
            sigma_max=1.0 if automatic else positive_real(sigma_max, "sigma_max"),
            order=order,
        )
        spec = self._pmls[-1]
        spec["automatic"] = automatic
        return dict(spec, strength="auto" if automatic else spec["strength"])

    def _resolve_mesh(self, resolution, max_element_size, subpixels):
        grid = super()._resolve_mesh(resolution, max_element_size, subpixels)
        if resolution is None and self._pmls:
            # Resolve each layer in its normal direction. Avoid forcing the
            # same small step on very long tangential axes.
            counts = list(grid.resolution)
            for profile in self._pmls:
                for side in profile["sides"]:
                    axis = grid.axes.index(side[0])
                    lo, hi = grid.bounds[axis]
                    need = int(np.ceil(4 * (hi - lo) / profile["thickness"] - 1e-9))
                    counts[axis] = max(counts[axis], need)
            grid = replace(grid, resolution=tuple(counts))
        return grid

    def _apply_pml(self, kernel, grid):
        # Defer the stretch until the target is known. Both PML solves must
        # start with the identical, unstretched material distribution.
        for profile in self._pmls:
            for side in profile["sides"]:
                if profile["thickness"] <= grid.spacing[grid.axes.index(side[0])] / 2:
                    raise ConfigurationError("The mesh has no cell centre in the PML. Refine the mesh.")

    def _profiles(self, target):
        profiles = []
        for spec in self._pmls:
            strength = spec["strength"]
            if spec["automatic"]:
                if target is None:
                    raise ConfigurationError("Automatic PML strength requires target_frequency in Hz.")
                strength = pml.suggest_strength(
                    thickness=spec["thickness"], frequency=target, order=spec["order"], reflection=1e-6
                )
            profiles.append(dict(spec, strength=strength))
        return tuple(profiles)

    def _lossless(self):
        return not self._pmls and all(
            np.isreal(t).all() and np.min(t.real) > 0
            for tensor in self._kernel.cell_tensors()
            for t in tensor
        )

    def _case(
        self, kernel, point, count, *, target, tol, device, method, backend, metadata, lossless, check_pml
    ):
        limit = count + 4 if check_pml else count
        candidates, rejected, dofs, algorithms = [], [], [], []
        for pol in self._polarizations:
            modes, failures, size, algorithm = solve_polarization(
                kernel,
                point,
                pol,
                count=limit,
                target=target,
                device=device,
                method=method,
                tol=tol,
                lossless=lossless,
            )
            candidates.extend(modes)
            rejected.extend(failures)
            dofs.append(size)
            algorithms.append(algorithm)
        candidates.sort(key=lambda m: abs(m.frequency - (target or 0.0)))
        selected = candidates[:limit]
        if len(selected) < count:
            raise SolverError(
                f"Found {len(selected)} of {count} requested resonances. Refine the mesh or change target."
            )
        if lossless and any(
            abs(r["frequency"] - (target or 0.0)) < abs(selected[-1].frequency - (target or 0.0)) * (1 - 1e-8)
            for r in rejected
        ):
            raise SolverError("An unresolved resonance is nearer the target. Refine the mesh.")
        names = tuple(field + axis for field in "EH" for axis in "xyz")
        coordinates = {name: kernel.coordinates(name) for name in names}
        fields = {
            name: np.zeros((*map(len, axes), len(selected)), dtype=complex)
            for name, axes in coordinates.items()
        }
        for i, mode in enumerate(selected):
            for name, field in mode.fields.items():
                fields[name][..., i] = field
        extra = dict(
            requested_backend=backend,
            ndofs=max(dofs),
            target_frequency=target,
            periodic_axes=self.periodic_axes,
            kpoint=point,
            pml_checked=False,
            pml_profiles=metadata["pml"],
            mode_diagnostics=tuple(m.diagnostics for m in selected),
            rejected_candidates=tuple(rejected),
            mesh_settings=dict(resolution=self.grid.resolution, subpixels=self.grid.subpixels),
            effective_max_element_size=max(self.grid.spacing),
        )
        info = SolveInfo(
            device=device,
            method="+".join(dict.fromkeys(algorithms)),
            tol=tol,
            guess=target,
            residuals=np.asarray([m.residual for m in selected]),
            extra=extra,
        )
        return EigenfrequencyModes(
            family=self.family,
            grid=self.grid,
            info=info,
            metadata=metadata,
            fields=fields,
            field_coordinates=coordinates,
            polarizations=tuple(m.polarization for m in selected),
            frequencies=np.array([m.frequency for m in selected]),
            kpoint=point,
            periodic_axes=self.periodic_axes,
            pml_fractions=np.array([m.pml_fraction for m in selected]),
        )

    def _run(
        self,
        points,
        *,
        num_modes,
        target_frequency,
        backend,
        eigensolver,
        eigensolver_tolerance,
        check_pml,
        pml_tolerance,
        max_refinements,
        adaptive_tolerance,
        refinement_policy,
        progress,
    ):
        count = positive_integer(num_modes, "num_modes")
        target = None if target_frequency is None else positive_real(target_frequency, "target_frequency")
        tol = check_tol(eigensolver_tolerance)
        method = eigs.check_method("arpack" if eigensolver == "auto" else eigensolver)
        ptol = positive_real(pml_tolerance, "pml_tolerance")
        refinement_controls(max_refinements, adaptive_tolerance)
        if not isinstance(check_pml, bool) or not isinstance(progress, bool):
            raise ConfigurationError("check_pml and progress must be booleans.")
        profiles = self._profiles(target)
        self._ensure_mesh()
        self._result = None
        previous = ()
        first = refinement_policy == "first"
        budget = min(1, max_refinements) if first else max_refinements
        for step in range(budget + 1):
            if step:
                self.mesh(
                    resolution=tuple(2 * n for n in self.grid.resolution), subpixels=self.grid.subpixels
                )
            size = np.prod(self.grid.resolution) * (4 if len(self._physical_axes) == 3 else 1)
            kernel = self._kernel.stretched(profiles) if profiles else self._kernel
            alternate = None
            if profiles and check_pml:
                alternate = self._kernel.stretched([dict(p, strength=1.35 * p["strength"]) for p in profiles])
            options = dict(
                target=target,
                check_pml=alternate is not None,
                tol=tol,
                device=resolve_backend(backend, size),
                method=method,
                backend=backend,
                metadata=dict(
                    self._result_context(),
                    pml=profiles,
                    boundary=self.boundary.kind,
                    field_representation="physical",
                    field_normalization="eigenvector (SI E and H)",
                ),
                lossless=self._lossless(),
            )
            cases = []
            path = points[:1] if first and step < budget else points
            try:
                for i, row in enumerate(tqdm(path, desc="Bloch sweep", unit="kpt", disable=not progress)):
                    started = perf_counter()
                    point = tuple(map(float, row))
                    case = self._case(kernel, point, count, **options)
                    if alternate is not None:
                        other = self._case(alternate, point, count, **options)
                        case = stable_modes(case, other, count, ptol)
                    report = dict(mesh_converged=None)
                    if i < len(previous):
                        report = mesh_comparison(previous[i], case, adaptive_tolerance)
                    extra = dict(
                        case.info.extra,
                        **report,
                        refinements=step,
                        refinement_policy=refinement_policy,
                        max_refinements=budget,
                        solve_seconds=perf_counter() - started,
                        adaptive_tolerance=adaptive_tolerance,
                    )
                    cases.append(replace(case, info=replace(case.info, extra=extra)))
            except SolverError:
                if step == budget:
                    raise
                previous = ()
                continue
            if step == budget or all(case.info.extra["mesh_converged"] for case in cases):
                return tuple(cases)
            previous = cases

    def solve(
        self,
        *,
        num_modes=4,
        target_frequency=None,
        kpoint=None,
        phase_rad=None,
        backend="auto",
        eigensolver="auto",
        eigensolver_tolerance=1e-9,
        check_pml=True,
        pml_tolerance=0.05,
        max_refinements=0,
        adaptive_tolerance=0.02,
        tracking=False,
        reference=None,
    ):
        """Solve one cavity or Bloch cell in Hz.

        Set kpoint in reciprocal-lattice units or supply phase_rad keyed by
        each periodic axis. Omission selects Gamma. The lowest modes are
        returned unless target_frequency selects a nearby set of resonances.
        """
        from ..core._modal import track_case

        if phase_rad is not None:
            if (
                kpoint is not None
                or not isinstance(phase_rad, dict)
                or set(phase_rad) != set(self.periodic_axes)
            ):
                raise ConfigurationError("Use either kpoint or phase_rad keyed by every periodic axis.")
            kpoint = _real_array([phase_rad[a] for a in self.periodic_axes], "phase_rad") / (2 * np.pi)
        if kpoint is None:
            kpoint = np.zeros(len(self.periodic_axes))
        point = _real_array(kpoint, "kpoint")
        if point.shape != (len(self.periodic_axes),):
            raise ConfigurationError("Supply one reduced kpoint coordinate per periodic axis.")
        owner = copy(self)
        (case,) = owner._run(
            (point,),
            num_modes=num_modes,
            target_frequency=target_frequency,
            backend=backend,
            eigensolver=eigensolver,
            eigensolver_tolerance=eigensolver_tolerance,
            check_pml=check_pml,
            pml_tolerance=pml_tolerance,
            max_refinements=max_refinements,
            adaptive_tolerance=adaptive_tolerance,
            refinement_policy="single",
            progress=False,
        )
        return self._publish(owner, track_case(case, tracking=tracking, reference=reference))

    def sweep(
        self,
        *,
        kpoints,
        num_modes=4,
        target_frequency=None,
        backend="auto",
        eigensolver="auto",
        eigensolver_tolerance=1e-9,
        check_pml=True,
        pml_tolerance=0.05,
        max_refinements=0,
        adaptive_tolerance=0.02,
        refinement_policy="first",
        tracking=False,
        reference=None,
        progress=False,
    ):
        """Solve reduced wavevectors in order on one shared mesh.

        With refinement_policy="first" the first point is checked once on
        the refined grid when max_refinements is positive. Use "all" to
        check every point on every pass. Tracking follows the primary Bloch envelope.
        """
        from ..core._modal import track_cases

        points = _real_array(kpoints, "kpoints")
        if points.ndim != 2 or points.shape[1] != len(self.periodic_axes) or not len(points):
            raise ConfigurationError("kpoints must be a nonempty matrix with one column per periodic axis.")
        if refinement_policy not in ("first", "all"):
            raise ConfigurationError("refinement_policy must be 'first' or 'all'.")
        owner = copy(self)
        cases = owner._run(
            points,
            num_modes=num_modes,
            target_frequency=target_frequency,
            backend=backend,
            eigensolver=eigensolver,
            eigensolver_tolerance=eigensolver_tolerance,
            check_pml=check_pml,
            pml_tolerance=pml_tolerance,
            max_refinements=max_refinements,
            adaptive_tolerance=adaptive_tolerance,
            refinement_policy=refinement_policy,
            progress=progress,
        )
        result = EigenfrequencySweep(
            cases=track_cases(cases, tracking=tracking, reference=reference),
            lossless_bands=owner._lossless() and target_frequency is None,
        )
        return self._publish(owner, result)


class EigenfrequencySolver2D(_EigenfrequencySolver, PlaneGeometry):
    """Scalar Ey (TE) and Hy (TM) resonances in an x-z cell."""

    _physical_axes = ("x", "z")

    def __init__(
        self,
        *,
        x_range,
        z_range,
        periodic_axes=(),
        polarization="both",
        background_material=materials.vacuum,
        boundary=materials.PEC,
    ):
        self.polarization = check_polarization(polarization, ("TE", "TM", "both"))
        self._polarizations = ("TE", "TM") if self.polarization == "both" else (self.polarization,)
        self._initialize((x_range, z_range), periodic_axes, background_material, boundary)


class EigenfrequencySolver3D(_EigenfrequencySolver, VolumeGeometry):
    """Full-vector Maxwell resonances with a discrete Gauss constraint."""

    _physical_axes = ("x", "y", "z")
    _polarizations = ("vector",)

    def __init__(
        self,
        *,
        x_range,
        y_range,
        z_range,
        periodic_axes=(),
        background_material=materials.vacuum,
        boundary=materials.PEC,
    ):
        self._initialize((x_range, y_range, z_range), periodic_axes, background_material, boundary)
