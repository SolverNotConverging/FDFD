"""Opt-in CPU/GPU agreement for every solver (needs CuPy and cuDSS).

Run with ``FDFD_TEST_CUDA=1`` and, if cuDSS is not on the loader path,
``CUDSS_LIBRARY`` pointing to ``cudss64_0.dll`` / ``libcudss.so``.
"""

import os

import numpy as np
import pytest

import fdfd
from fdfd import Material
from fdfd.core.constants import C0

pytestmark = pytest.mark.skipif(
    os.environ.get("FDFD_TEST_CUDA") != "1", reason="set FDFD_TEST_CUDA=1 on a cuDSS host"
)
DIELECTRIC = Material(name="dielectric", epsilon=2.25)
BACKENDS = ("cuda-resident", "cuda-hybrid", "auto")


def _check_backend(result, backend):
    # Auto leaves the small test systems on SciPy, even on a CUDA host.
    assert result.solve_info["backend"] == ("scipy" if backend == "auto" else backend)
    assert result.solve_info["converged"]


@pytest.mark.parametrize("method", ["arpack", "refined"])
@pytest.mark.parametrize("dimension", [1, 2])
@pytest.mark.parametrize("backend", BACKENDS)
def test_waveguide(dimension, method, backend):
    if dimension == 1:
        solver = fdfd.ModeSolver1D(frequency=C0, x_range=(0.0, 1.0))
        solver.mesh(resolution=32)
    else:
        solver = fdfd.ModeSolver2D(frequency=C0, x_range=(0.0, 1.0), y_range=(0.0, 0.5))
        solver.mesh(resolution=(12, 8))
    options = dict(num_modes=1, neff_guess=0.85, eigensolver_tolerance=1e-10, eigensolver=method)
    cpu = solver.solve(backend="scipy", **options)
    gpu = solver.solve(backend=backend, **options)
    np.testing.assert_allclose(gpu.neff, cpu.neff, rtol=1e-7, atol=1e-8)
    _check_backend(gpu, backend)


@pytest.mark.parametrize("method", ["arpack", "refined"])
@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("backend", BACKENDS)
def test_periodic(dimension, method, backend):
    settings = dict(frequency=C0, x_range=(0.0, 1.0), z_range=(0.0, 0.25), background_material=DIELECTRIC)
    if dimension == 2:
        solver = fdfd.PeriodicModeSolver2D(**settings)
        solver.mesh(resolution=(6, 5))
        options = dict(polarization="TM")
    else:
        solver = fdfd.PeriodicModeSolver3D(y_range=(0.0, 0.5), **settings)
        solver.mesh(resolution=(4, 3, 5))
        options = {}
    options.update(num_modes=1, neff_guess=1.4, eigensolver=method, eigensolver_tolerance=1e-9, ncv=40)
    cpu = solver.solve(backend="scipy", **options)
    gpu = solver.solve(backend=backend, **options)
    np.testing.assert_allclose(gpu.neff, cpu.neff, rtol=1e-6, atol=1e-7)
    _check_backend(gpu, backend)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("polarization", ["TE", "TM"])
def test_eigenfrequency_bloch_path(backend, polarization):
    solver = fdfd.EigenfrequencySolver2D(
        x_range=1.0, z_range=1.0, periodic_axes=("x", "z"), polarization=polarization
    )
    solver.add_circle(center=(0.5, 0.5), radius=0.2, material=Material(name="rod", epsilon=4.0))
    solver.mesh(resolution=(8, 8))
    options = dict(kpoints=[(0.0, 0.0), (0.15, 0.03)], num_modes=2, tracking=True, progress=False)
    cpu = solver.sweep(backend="scipy", **options)
    gpu = solver.sweep(backend=backend, **options)
    np.testing.assert_allclose(gpu.frequencies, cpu.frequencies, rtol=1e-6, atol=1e-6)
    for case in gpu:
        _check_backend(case, backend)
        assert case.tracking


@pytest.mark.parametrize("backend", BACKENDS)
def test_eigenfrequency_vector_cavity(backend):
    solver = fdfd.EigenfrequencySolver3D(
        x_range=0.1, y_range=0.04, z_range=0.08, background_material=Material(epsilon=2.25 - 0.045j)
    )
    solver.mesh(resolution=(5, 3, 4))
    cpu = solver.solve(num_modes=2, backend="scipy")
    gpu = solver.solve(num_modes=2, backend=backend)
    np.testing.assert_allclose(gpu.frequencies, cpu.frequencies, rtol=1e-6)
    _check_backend(gpu, backend)
    for diagnostics in gpu.solve_info["mode_diagnostics"]:
        assert diagnostics["gauss_residual"] < 1e-7


@pytest.mark.parametrize("backend", ["cuda-hybrid", "cuda-resident"])
def test_eigenfrequency_bragg_stack_at_gamma_and_zone_edge(backend):
    solver = fdfd.EigenfrequencySolver3D(
        x_range=0.25, y_range=0.25, z_range=1.0, periodic_axes=("x", "y", "z")
    )
    solver.add_box(x_range=(0, 0.25), y_range=(0, 0.25), z_range=(0, 0.25), material=Material(epsilon=9))
    solver.mesh(resolution=(2, 2, 24), subpixels=1)
    options = dict(kpoints=[(0, 0, 0), (0, 0, 0.5)], num_modes=4, progress=False)
    cpu = solver.sweep(backend="scipy", **options)
    gpu = solver.sweep(backend=backend, **options)
    np.testing.assert_allclose(gpu.frequencies, cpu.frequencies, rtol=1e-6, atol=1e-6)
    assert gpu.sampled_gaps()[0].lower_band == 2
    for case in gpu:
        _check_backend(case, backend)


@pytest.mark.parametrize("polarization", ["TE", "TM"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_scattering_reuses_its_factorization(polarization, backend):
    solver = fdfd.ScatteringSolver2D(frequency=C0, x_range=(-1.0, 1.0), y_range=(-1.0, 1.0))
    solver.add_circle(center=(0.0, 0.0), radius=0.2, material=Material(name="cylinder", epsilon=2.0))
    solver.add_pml(thickness=0.3)
    solver.mesh(resolution=(20, 20))
    solver.set_source(angle=0.0, inset=0.4)
    cpu = solver.solve(polarization=polarization, backend="scipy")
    gpu = solver.solve(polarization=polarization, backend=backend)
    for name in cpu.fields:
        np.testing.assert_allclose(gpu.fields[name], cpu.fields[name], rtol=1e-7, atol=1e-8)
        np.testing.assert_allclose(
            gpu.scattered_fields[name], cpu.scattered_fields[name], rtol=1e-7, atol=1e-8
        )
    _check_backend(gpu, backend)
    assert gpu.info.residuals[0] < 1e-9
    key = (polarization, gpu.info.device)
    factor = solver._kernel._systems[key][3]
    solver.set_source(angle=30.0, inset=0.4)
    solver.solve(polarization=polarization, backend=backend)
    assert solver._kernel._systems[key][3] is factor
    solver._kernel.close()
    if backend != "auto":
        assert factor.factor is None


def test_singular_mass_pencil():
    from scipy import linalg
    from scipy.sparse import csr_matrix

    from fdfd.core import eigs

    rng = np.random.default_rng(7)
    A = csr_matrix(rng.normal(size=(12, 12)) + 1j * rng.normal(size=(12, 12)))
    B = csr_matrix(np.diag(np.r_[np.arange(1.0, 12.0), 0.0])) @ csr_matrix(rng.normal(size=(12, 12)))
    exact = linalg.eigvals(A.toarray(), B.toarray())
    pairs = eigs.solve(A, B, k=3, sigma=0.2j, tol=1e-10, ncv=12, device="cuda")
    for value in pairs.values:
        assert np.min(abs(exact - value)) < 1e-8
    assert np.max(pairs.residuals) < 1e-8


@pytest.mark.parametrize("dimension", [1, 2])
@pytest.mark.parametrize("backend", BACKENDS)
def test_mode_tracking(dimension, backend):
    width, height = 22.86e-3, 10.16e-3
    fc = C0 / (2 * width)
    if dimension == 1:
        solver = fdfd.ModeSolver1D(frequency=0.8 * fc, x_range=width, polarization="TM")
        solver.mesh(resolution=80, subpixels=1)
    else:
        solver = fdfd.ModeSolver2D(frequency=0.8 * fc, x_range=width, y_range=height)
        solver.mesh(resolution=(32, 16), subpixels=1)
    options = dict(frequencies=fc * np.array([0.8, 0.95, 1.05]), num_modes=2, tracking=True)
    cpu = solver.sweep(backend="scipy", **options)
    gpu = solver.sweep(backend=backend, **options)
    np.testing.assert_allclose(gpu.neff, cpu.neff, rtol=1e-6, atol=1e-7)
    for expected, actual in zip(cpu, gpu, strict=True):
        _check_backend(actual, backend)
        assert [m.mode_id for m in actual] == [m.mode_id for m in expected]
        assert any(m.mode_id is not None for m in actual)


def test_auto_selects_cuda_only_for_large_sparse_systems():
    from fdfd.core import cuda
    from fdfd.core.backend import resolve_backend

    assert cuda.available()
    solver = fdfd.ModeSolver1D(frequency=C0, x_range=(0.0, 1.0))
    solver.mesh(resolution=32)
    assert solver.solve(num_modes=1, neff_guess=0.85, backend="auto").solve_info["backend"] == "scipy"
    assert resolve_backend("auto", 100_000) == "hybrid"
