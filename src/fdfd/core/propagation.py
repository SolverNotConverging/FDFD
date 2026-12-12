"""Common guided-wave and Bloch-mode solver workflow."""

from copy import copy

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import eigs, materials
from ._modal import ModeTracking, track_case, track_cases
from .backend import resolve_backend
from .errors import ConfigurationError, SolverError
from .grid import GridSolver
from .results import ModeResult, ModeSweep, SolveInfo
from .selection import ModeSelection
from .validation import (
    check_guess,
    check_polarization,
    check_tol,
    frequency_points,
    positive_integer,
    positive_real,
    refinement_controls,
)


def _change(old, new):
    if len(old) != len(new):
        return np.inf
    cost = abs(old.neff[:, None] - new.neff) / np.maximum(abs(new.neff), 1e-8)
    for i, mode in enumerate(old):
        for j, other in enumerate(new):
            if mode.polarization != other.polarization or mode.direction != other.direction:
                cost[i, j] = np.inf
    try:
        return float(cost[linear_sum_assignment(cost)].max())
    except ValueError:
        return np.inf


class PropagationSolver(GridSolver):
    """Search, physical selection, refinement and continuation on a common Yee mesh."""

    polarization = "vector"
    _mode_reference = None

    def _invalidate(self):
        self._mode_reference = None
        super()._invalidate()

    def set_boundary(self, *, material):
        """Apply PEC or PMC to all transverse faces without adding extra wall cells."""
        if material not in (materials.PEC, materials.PMC):
            raise ConfigurationError("boundary must be materials.PEC or materials.PMC.")
        self.boundary = material
        self._invalidate()

    def _search_guess(self, guess):
        if guess is not None:
            return guess
        media = [self.background_material]
        media += [r.material for r in self._objects.values() if isinstance(r.material, materials.Material)]
        return 1.01 * materials.max_index(media)

    def _at_frequency(self, frequency):
        """Share frequency-independent material samples and re-evaluate impedance walls."""
        case = copy(self)
        case._result = None
        frequency = positive_real(frequency, "frequency")
        if frequency != self.frequency:
            case._frequency = frequency
            if self.grid is None or any(
                isinstance(obj.material, (materials.GoodConductor, materials.SurfaceImpedance))
                for obj in self._objects.values()
            ):
                case._invalidate()
            else:
                case._kernel = copy(self._kernel)
                case._kernel.frequency = float(frequency)
                case._kernel.k0 = 2 * np.pi / case.wavelength
                if self.family == "periodic":
                    case._kernel.omega = 2 * np.pi * frequency
                else:
                    case._kernel.normalized_steps = tuple(case._kernel.k0 * d for d in self.grid.spacing)
        case._ensure_mesh()
        return case

    def _case(self, values, fields, residuals, polarizations, *, guess, options, field_residuals=None):
        info = SolveInfo(
            device=options["device"],
            method=options["method"],
            tol=options["tol"],
            guess=guess,
            residuals=np.asarray(residuals),
            field_residuals=field_residuals,
        )
        nodes = ("Ex", "Ey", "Hz") if self.family == "periodic" else ()
        return ModeResult(
            family=self.family,
            grid=self.grid,
            info=info,
            frequency=self.frequency,
            fields=fields,
            field_coordinates=self._field_coordinates(fields, periodic_nodes=nodes),
            neff=np.asarray(values),
            polarizations=tuple(polarizations),
            directions=(),
            pml_fractions=np.zeros(len(values)),
            metadata={
                **self._result_context(),
                "material_background": self._material_background(),
                "boundary": self.boundary.kind,
                "field_normalization": "eigenvector (SI E and H)",
                "field_representation": "periodic-envelope" if nodes else "physical",
            },
        )

    def solve(
        self,
        *,
        frequency=None,
        neff_guess=None,
        num_modes=4,
        direction="forward",
        polarization=None,
        backend="auto",
        eigensolver="auto",
        eigensolver_tolerance=1e-10,
        max_refinements=0,
        adaptive_tolerance=0.05,
        selection=None,
        tracking=False,
        reference=None,
        ncv=None,
        max_restarts=12,
        random_seed=0,
    ):
        """Solve at one frequency, optionally continuing a previous or archived mode set.

        A frequency override leaves the configured frequency unchanged. The default
        forward selection includes modes decaying towards +z. Tracking preserves
        native order. Use by_id() for resolved branches.
        """
        count = positive_integer(num_modes, "num_modes")
        tol = check_tol(eigensolver_tolerance)
        method = eigs.check_method("arpack" if eigensolver == "auto" else eigensolver)
        refinement_controls(max_refinements, adaptive_tolerance)
        if selection is None:
            selection = ModeSelection(direction=direction)
        elif not isinstance(selection, ModeSelection) or direction != "forward":
            raise ConfigurationError("Pass a ModeSelection and specify direction only in selection.")
        pol = self.polarization if polarization is None else polarization
        if self.polarization == "vector":
            pol = check_polarization(pol, ("vector",))
        else:
            pol = check_polarization(pol, ("TE", "TM", "both"))
        guess = complex(self._search_guess(check_guess(neff_guess, "neff_guess")))
        if neff_guess is None and selection.direction == "backward":
            guess = -guess
        case = self._at_frequency(self.frequency if frequency is None else frequency)
        previous = None
        history = []
        for step in range(max_refinements + 1):
            if step:
                case.mesh(
                    resolution=tuple(2 * n for n in case.grid.resolution), subpixels=case.grid.subpixels
                )
            size = int(np.prod(case.grid.resolution)) * (2 if pol == "vector" else 1)
            device = resolve_backend(backend, size * (2 if self.family == "periodic" else 1))
            options = dict(
                device=device,
                method=method,
                tol=tol,
                ncv=ncv,
                max_restarts=max_restarts,
                random_seed=random_seed,
            )
            result = case._modes(count, guess, pol, selection, options)
            if not result.info.converged:
                raise SolverError("Returned modes failed the backward-error check.")
            change = _change(previous, result) if previous is not None else None
            history.append(dict(resolution=case.grid.resolution, neff=result.neff, relative_change=change))
            if change is not None and change <= adaptive_tolerance:
                break
            previous = result
        result.info.extra.update(
            mesh_converged=None if change is None else change <= adaptive_tolerance,
            refinement_history=tuple(history),
            refinements=step,
        )
        # Preserve a full-vector guide's reference across remeshing. A frequency
        # override is an independent solve and cannot replace this reference.
        live = self.family == "waveguide" and pol == "vector" and case.frequency == self.frequency
        if live:
            symmetry = tracking.symmetry if isinstance(tracking, ModeTracking) else "auto"
            key = (symmetry, selection.direction)
            if reference is None and tracking and self._mode_reference is not None:
                previous_key, previous_modes = self._mode_reference
                if previous_key == key:
                    reference = previous_modes
        result = track_case(result, tracking, reference)
        if live:
            self._mode_reference = (key, result) if result.tracking else None
        return self._publish(case, result)

    def sweep(
        self,
        *,
        frequencies,
        tracking=False,
        reference=None,
        max_refinements=0,
        adaptive_tolerance=0.05,
        progress=False,
        **solve_options,
    ):
        """Refine at the highest frequency, then solve all samples on the same grid."""
        if not isinstance(progress, bool):
            raise ConfigurationError("progress must be boolean.")
        fs = frequency_points(frequencies)
        owner = self._at_frequency(fs[-1])
        last = owner.solve(
            max_refinements=max_refinements, adaptive_tolerance=adaptive_tolerance, **solve_options
        )
        points = fs[:-1]
        if progress:
            from tqdm.auto import tqdm

            points = tqdm(points, desc="Frequency sweep", unit="case")
        cases = [owner.solve(frequency=f, **solve_options) for f in points]
        cases.append(last)
        result = ModeSweep(cases=track_cases(cases, tracking, reference))
        base = owner._at_frequency(self.frequency)
        self._mode_reference = None
        return self._publish(base, result)
