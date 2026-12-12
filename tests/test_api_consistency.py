"""Shared workflows across all public solver classes."""

import inspect

import numpy as np
import pytest
from matplotlib.figure import Figure

import fdfd
from fdfd import materials
from fdfd.core.backend import resolve_backend

CASES = (
    (fdfd.ModeSolver1D, dict(x_range=0.02), (32,)),
    (fdfd.ModeSolver2D, dict(x_range=0.02, y_range=0.01), (12, 8)),
    (fdfd.PeriodicModeSolver2D, dict(x_range=0.02, z_range=0.006), (12, 6)),
    (fdfd.PeriodicModeSolver3D, dict(x_range=0.02, y_range=0.01, z_range=0.006), (5, 4, 4)),
    (fdfd.EigenfrequencySolver2D, dict(x_range=0.02, z_range=0.01), (12, 8)),
    (fdfd.EigenfrequencySolver3D, dict(x_range=0.02, y_range=0.01, z_range=0.015), (5, 4, 4)),
    (fdfd.ScatteringSolver2D, dict(x_range=0.2, y_range=0.2), (24, 24)),
)


@pytest.fixture(params=CASES, ids=[c[0].__name__ for c in CASES])
def solver(request):
    cls, kwargs, resolution = request.param
    if cls.family != "eigenfrequency":
        kwargs = dict(kwargs, frequency=10e9)
    obj = cls(**kwargs)
    obj.mesh(resolution=resolution)
    return obj


def test_consistent_public_workflow(solver, tmp_path):
    for function in (type(solver), solver.solve, solver.add_geometry):
        assert all(
            p.kind is inspect.Parameter.KEYWORD_ONLY for p in inspect.signature(function).parameters.values()
        )
    assert list(inspect.signature(solver.mesh).parameters) == [
        "preset",
        "resolution",
        "max_element_size",
        "subpixels",
    ]
    assert list(inspect.signature(solver.add_pml).parameters) == [
        "thickness",
        "direction",
        "sigma_max",
        "order",
    ]
    params = inspect.signature(solver.solve).parameters
    assert params["backend"].default == "auto"
    assert params["max_refinements"].default == 0
    assert not ({"guess", "tol", "method", "device"} & params.keys())
    kwargs = {}
    if solver.family != "scattering":
        assert params["num_modes"].default == 4
        assert params["tracking"].default is False and params["reference"].default is None
        kwargs.update(num_modes=2, tracking=True)
    case = solver.solve(**kwargs)
    assert solver.result is case and case.mesh_data is solver.mesh_data
    assert case.solve_info["backend"] == "scipy" and case.solve_info["converged"]
    assert np.isfinite(case.solve_info["residuals"]).all()
    assert isinstance(case.plot(), Figure)
    copy = fdfd.load(solver.save(tmp_path / "case.h5"))
    assert type(copy) is type(case) and copy.family == case.family
    for name, values in case.fields.items():
        np.testing.assert_array_equal(copy.fields[name], values)
    if kwargs:
        assert case.mode(0).rank == 1
        assert copy[0].mode_id == case[0].mode_id
        with pytest.raises(IndexError):
            case.mode(len(case))
        continued = solver.solve(num_modes=2, reference=copy)
        assert continued.tracking
    with pytest.raises(fdfd.ConfigurationError, match="backend"):
        solver.solve(backend="missing")


def test_geometry_invalidates_results_but_preserves_resolution(solver):
    original = solver.mesh_data
    solver.solve()
    shape = {1: fdfd.shapes.Interval, 2: fdfd.shapes.Rectangle, 3: fdfd.shapes.Box}[len(original.axes)]
    bounds = tuple((a + 0.4 * (b - a), a + 0.6 * (b - a)) for a, b in original.bounds)
    handle = solver.add_geometry(
        shape=shape(bounds=bounds[0] if len(bounds) == 1 else bounds), material=fdfd.Material(epsilon=2.25)
    )
    assert solver.result is solver.grid is None
    solver.remove(geometry=handle)
    assert solver.solve().grid == original


def test_preset_and_scalar_width(solver):
    with pytest.raises(fdfd.ConfigurationError):
        solver.mesh("Fine", resolution=solver.grid.resolution)
    grid = solver.mesh("Coarse")
    assert all(a == 0 and b > 0 for a, b in grid.bounds)


def test_auto_threshold_and_explicit_failures(monkeypatch):
    from fdfd.core import cuda

    calls = []

    def unavailable():
        calls.append(True)
        raise RuntimeError("unavailable")

    monkeypatch.setattr(cuda, "require_available", unavailable)
    assert resolve_backend("auto", 50) == "cpu"
    assert not calls
    assert resolve_backend("auto", 100_000) == "cpu"
    assert calls
    for backend in ("cuda-hybrid", "cuda-resident"):
        with pytest.raises(fdfd.BackendCapabilityError):
            resolve_backend(backend, 50)


def test_failed_sweep_and_override_keep_configured_solver():
    s = fdfd.ModeSolver2D(frequency=10e9, x_range=0.02286, y_range=0.01016, boundary=materials.PEC)
    s.mesh(resolution=(14, 8))
    prior = s.solve(num_modes=1)
    for invalid in ([], [0], [1, 1], [2, 1], [np.nan], [1j]):
        with pytest.raises(fdfd.ConfigurationError):
            s.sweep(frequencies=invalid)
    assert s.result is prior
    other = s.solve(frequency=11e9, num_modes=1, reference=prior)
    assert other[0].frequency == 11e9 and s.frequency == 10e9
    assert other.by_id(0).tracking.overlap > 0.9
    np.testing.assert_allclose(s.solve(num_modes=1).neff, prior.neff)
    sweep = s.sweep(frequencies=[9e9, 10e9, 11e9], tracking=True, num_modes=1, max_refinements=1)
    assert sweep[-1].solve_info["refinements"] == 1
    assert all(case.grid.resolution == (28, 16) for case in sweep)
    assert all(mode.mode_id == 0 for mode in sweep.branch(0))


def test_one_loader_and_one_version():
    assert fdfd.__version__ != "0+unknown"
    assert fdfd.TIME_CONVENTION == "exp(+i*omega*t)"


def test_pml_validation_across_individual_face_edits():
    solver = fdfd.ModeSolver2D(frequency=10e9, x_range=0.02, y_range=0.01)
    solver.add_pml(thickness=0.012, direction="x-")
    for side, width in (("x-", 0.001), ("x+", 0.009)):
        with pytest.raises(fdfd.ConfigurationError, match="overlap"):
            solver.add_pml(thickness=width, direction=side)
    for invalid in (dict(order=np.nan), dict(sigma_max=1j), dict(order=True), dict(thickness="bad")):
        with pytest.raises(fdfd.ConfigurationError):
            solver.add_pml(direction="x+", **invalid)
    solver.add_pml(thickness=0.005, direction="x+")


def test_scattering_refinement_restarts_from_common_mesh():
    solver = fdfd.ScatteringSolver2D(frequency=3e9, x_range=0.2, y_range=0.2)
    solver.add_circle(center=(0.1, 0.1), radius=0.018, material=fdfd.Material(epsilon=2))
    solver.mesh(resolution=(20, 20))
    sweep = solver.sweep(frequencies=[2.8e9, 3e9, 3.2e9], max_refinements=1)
    assert [case.grid.resolution for case in sweep] == [(40, 40)] * 3
    assert solver.grid.resolution == (20, 20)
    assert solver.frequency == 3e9 and solver.result is sweep
