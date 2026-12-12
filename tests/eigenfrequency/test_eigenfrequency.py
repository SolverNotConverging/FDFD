"""Discrete Maxwell spectra, field phasing, mode identity and sampled gaps."""

import numpy as np
import pytest
from scipy.linalg import eigh

import fdfd
from fdfd import C0, ConfigurationError, Material, materials
from fdfd.core import yee
from fdfd.core.constants import ETA_0


def _dispersion(n, width, phase):
    return 2 * n / width * np.sin(phase / (2 * n))


@pytest.mark.parametrize("pol", ["TE", "TM"])
def test_bloch_phasor_and_six_staggered_component_lattices(pol):
    eps, mu = 2.25 - 0.09j, 1.3 - 0.02j
    solver = fdfd.EigenfrequencySolver2D(
        x_range=1.0,
        z_range=1.2,
        periodic_axes=("z", "x"),
        polarization=pol,
        background_material=Material(epsilon=eps, mu=mu),
    )
    solver.mesh(resolution=(6, 5))
    k = 0.23
    case = solver.solve(kpoint=(0, k), num_modes=1)
    equivalent = solver.solve(phase_rad={"x": 2 * np.pi * k, "z": 0}, num_modes=1)
    assert equivalent[0].frequency == pytest.approx(case[0].frequency, rel=1e-11)
    expected = C0 * _dispersion(6, 1.0, 2 * np.pi * k) / (2 * np.pi * np.sqrt(eps * mu))
    mode = case[0]
    assert mode.frequency == pytest.approx(expected, rel=1e-11)
    assert mode.frequency.imag > 0
    assert mode.residual < 1e-12
    assert mode.polarization == pol
    for name, (x, z) in mode.fields.coordinates.items():
        dx, dz = case.grid.spacing
        assert x[0] == pytest.approx(0 if name in ("Ey", "Ez", "Hx") else dx / 2)
        assert z[0] == pytest.approx(0 if name in ("Ex", "Ey", "Hz") else dz / 2)
    primary, other = ("Ey", "Hz") if pol == "TE" else ("Hy", "Ez")
    impedance = ETA_0 * np.sqrt(mu / eps)
    ratio = 1 / impedance if pol == "TE" else -impedance
    x0 = case.field_coordinates[primary][0][0]
    for name, factor in ((primary, 1.0), (other, ratio)):
        x = case.field_coordinates[name][0]
        wave = factor * mode.fields[primary][0, 0] * np.exp(-2j * np.pi * k * (x - x0))
        np.testing.assert_allclose(mode.fields[name][:, 0], wave, rtol=1e-11)


@pytest.mark.parametrize("wall", [materials.PEC, materials.PMC])
@pytest.mark.parametrize("method", ["arpack", "refined"])
def test_closed_cavity_boundary_duality_and_no_static_neumann_mode(wall, method):
    solver = fdfd.EigenfrequencySolver2D(x_range=0.1, z_range=0.06, boundary=wall)
    solver.mesh(resolution=(10, 8))
    modes = solver.solve(num_modes=2, eigensolver=method)
    expected = C0 / (2 * np.pi) * np.array([_dispersion(10, 0.1, np.pi), _dispersion(8, 0.06, np.pi)])
    np.testing.assert_allclose(modes.frequencies, expected, rtol=1e-9)
    assert modes.polarizations == (("TM",) * 2 if wall == materials.PEC else ("TE",) * 2)
    assert np.isinf(modes[0].quality_factor)
    assert solver.result is modes
    solver.set_boundary(material=materials.PMC if wall == materials.PEC else materials.PEC)
    assert solver.result is None
    assert solver.solve(num_modes=1)[0].polarization != modes[0].polarization
    assert solver.grid.resolution == (10, 8)


def test_internal_pmc_masks_and_half_cells():
    solver = fdfd.EigenfrequencySolver2D(x_range=1.0, z_range=0.6)
    solver.add_rectangle(x_range=(0, 0.5), z_range=(0, 0.6), material=materials.PMC)
    solver.mesh(resolution=(16, 16))
    modes = solver.solve(num_modes=3)
    kx = _dispersion(8, 0.5, np.pi / 2)
    kz = _dispersion(16, 0.6, np.pi)
    expected = [kx, np.hypot(kx, kz), np.hypot(kx, kz)]
    np.testing.assert_allclose(modes.frequencies * 2 * np.pi / C0, expected, rtol=1e-10)


def test_gamma_matches_dense_yee_pencil_and_target_recovers_a_higher_mode():
    a = 0.01
    solver = fdfd.EigenfrequencySolver2D(
        x_range=(-a / 2, a / 2), z_range=(-a / 2, a / 2), periodic_axes=("x", "z"), polarization="TE"
    )
    solver.add_circle(center=(0, 0), radius=0.2 * a, material=Material(epsilon=8.9))
    solver.mesh(resolution=(10, 10), subpixels=1)
    x, z = np.meshgrid(*solver.grid.coordinates, indexing="ij")
    rod = 1 + 7.9 * (x * x + z * z <= (0.2 * a) ** 2)
    mass = yee.diag(yee.staggered_average(rod, "y", ("x", "z"), "E", periodic=("x", "z")))
    dx, dz = (yee.bloch_difference((10, 10), i, a / 10, 0.0) for i in (0, 1))
    stiffness = dx.conj().T @ dx + dz.conj().T @ dz
    dense = eigh(stiffness.toarray(), mass.toarray(), eigvals_only=True)
    expected = C0 * np.sqrt(dense[1:4]) / (2 * np.pi)
    for _ in range(2):
        modes = solver.solve(num_modes=4)
        assert modes[0].frequency == 0.0
        assert np.isnan(modes[0].quality_factor)
        np.testing.assert_allclose(modes.frequencies[1:], expected, rtol=1e-10)
        assert not np.any(modes[0].fields["Hx"])
    high = solver.solve(num_modes=1, target_frequency=expected[-1])
    assert high[0].frequency == pytest.approx(expected[-1], rel=1e-10)
    assert high.solve_info["target_frequency"] == expected[-1]


def test_3d_lossy_pec_box_filters_gradients_and_recovers_q():
    index = 1.5 - 0.015j
    solver = fdfd.EigenfrequencySolver3D(
        x_range=0.10, y_range=0.04, z_range=0.08, background_material=Material(epsilon=index**2)
    )
    solver.mesh(resolution=(8, 3, 6))
    case = solver.solve(num_modes=1)
    k = np.hypot(_dispersion(8, 0.10, np.pi), _dispersion(6, 0.08, np.pi))
    assert case[0].frequency == pytest.approx(C0 * k / (2 * np.pi * index), rel=1e-10)
    assert case[0].quality_factor == pytest.approx(50.0)
    assert case.solve_info["mode_diagnostics"][0]["gauss_residual"] < 1e-9
    assert case[0].fields["Ey"].shape == (9, 3, 7)
    assert case[0].fields["Hz"].shape == (8, 3, 7)


def test_vector_bloch_modes_retain_transverse_pair_close_to_gamma():
    solver = fdfd.EigenfrequencySolver3D(x_range=1.0, y_range=1.0, z_range=1.0, periodic_axes=("x", "y", "z"))
    solver.mesh(resolution=(4, 4, 4))
    kpoint = np.array([1e-10, 2e-10, 1e-10])
    case = solver.solve(num_modes=2, kpoint=kpoint)
    np.testing.assert_allclose(case.frequencies, C0 * np.linalg.norm(kpoint), rtol=1e-5)
    assert all(m.frequency.real > 0 for m in case)


def test_3d_bragg_normal_incidence_has_two_transverse_branches_and_an_analytic_gap():
    period = 1e-6
    solver = fdfd.EigenfrequencySolver3D(
        x_range=period / 4, y_range=period / 4, z_range=period, periodic_axes=("x", "y", "z")
    )
    solver.add_box(
        x_range=(0, period / 4),
        y_range=(0, period / 4),
        z_range=(0, period / 4),
        material=Material(epsilon=9),
    )
    solver.mesh(resolution=(2, 2, 24), subpixels=1)
    sweep = solver.sweep(kpoints=[(0, 0, 0), (0, 0, 0.25), (0, 0, 0.5)], num_modes=4, progress=False)
    assert sweep.frequencies.shape == (3, 4)
    assert np.count_nonzero(sweep.frequencies[0] == 0) == 2
    (gap,) = sweep.sampled_gaps()
    assert gap.lower_band == 2
    assert gap.lower_frequency * period / C0 == pytest.approx(2 / 9, rel=0.01)
    assert gap.upper_frequency * period / C0 == pytest.approx(4 / 9, rel=0.01)
    assert gap.mesh_resolved is None


def test_bloch_envelope_tracking_sweep_and_archive_reference(tmp_path):
    solver = fdfd.EigenfrequencySolver2D(x_range=1.0, z_range=0.5, periodic_axes=("x",), polarization="TM")
    solver.mesh(resolution=(12, 6))
    points = [(k,) for k in (0.05, 0.15, 0.25)]
    sweep = solver.sweep(kpoints=points, num_modes=2, tracking=True, progress=False)
    assert sweep.kpoints == tuple(points)
    assert sweep[0][0].mode_id is not None
    assert all(c[0].mode_id == sweep[0][0].mode_id for c in sweep)
    loaded = fdfd.load(sweep.save(tmp_path / "modes.h5"))
    np.testing.assert_array_equal(loaded.frequencies, sweep.frequencies)
    assert loaded.sampled_gaps() == sweep.sampled_gaps()
    next_case = solver.solve(kpoint=(0.35,), num_modes=2, reference=loaded[-1])
    key = loaded[0][0].mode_id
    assert next_case.by_id(key).index == 0
    assert next_case.branch_fields(key)["Hy"].shape == (12, 6)
    assert loaded.plot_dispersion().axes[0].patches


@pytest.mark.parametrize("polarization", ["TE", "TM"])
def test_tracking_keeps_identity_through_the_static_gamma_point(polarization):
    solver = fdfd.EigenfrequencySolver2D(
        x_range=1.0,
        z_range=1.0,
        periodic_axes=("x", "z"),
        polarization=polarization,
        background_material=Material(epsilon=4.0),
    )
    solver.mesh(resolution=(10, 8))
    sweep = solver.sweep(kpoints=[(-0.05, 0), (0, 0), (0.05, 0)], num_modes=1, tracking=True)
    assert sweep[1][0].frequency == 0.0
    # The complementary field vanishes at Gamma. Only the primary envelope
    # can be compared continuously across the static mode.
    assert [case[0].mode_id for case in sweep] == [0, 0, 0]
    assert all(case[0].tracking.overlap == pytest.approx(1.0) for case in sweep[1:])


@pytest.mark.parametrize("policy", ["first", "all"])
def test_refinement_keeps_one_mesh_across_path(policy):
    solver = fdfd.EigenfrequencySolver2D(x_range=1.0, z_range=0.5, periodic_axes=("x",), polarization="TM")
    solver.mesh(resolution=(6, 6))
    sweep = solver.sweep(
        kpoints=[(0.1,), (0.2,)], num_modes=2, progress=False, max_refinements=1, refinement_policy=policy
    )
    assert all(case.grid.resolution == (12, 12) for case in sweep)
    assert sweep[0].solve_info["mesh_frequency_changes"].shape == (2,)
    assert ("mesh_frequency_changes" in sweep[-1].solve_info) == (policy == "all")
    assert (sweep.sampled_gaps()[0].mesh_uncertainty is not None) == (policy == "all")


def test_open_absorbing_slab_has_stable_complex_pole():
    solver = fdfd.EigenfrequencySolver2D(
        x_range=0.025, z_range=(-0.31, 0.31), periodic_axes=("x",), polarization="TE"
    )
    solver.add_rectangle(
        x_range=(0, 0.025), z_range=(-0.05, 0.05), material=Material(epsilon=(3 - 0.03j) ** 2)
    )
    solver.add_pml(direction="z", thickness=0.18)
    solver.mesh(resolution=(3, 62))
    with pytest.raises(ConfigurationError, match="target_frequency"):
        solver.solve(num_modes=1)
    case = solver.solve(target_frequency=500e6, num_modes=1)
    assert case.solve_info["pml_checked"]
    assert 0 < case[0].pml_fraction < 1
    assert abs(case[0].pml_frequency_change) < 0.01 * abs(case[0].frequency)
    assert case[0].frequency == pytest.approx((495 + 115j) * 1e6, rel=0.01)
    sweep = solver.sweep(kpoints=[(0,)], target_frequency=500e6, num_modes=1, progress=False)
    with pytest.raises(ConfigurationError, match="lossless"):
        sweep.sampled_gaps()


def test_kpoint_configuration_errors():
    with pytest.raises(ConfigurationError, match="periodic_axes"):
        fdfd.EigenfrequencySolver2D(x_range=1.0, z_range=1.0, periodic_axes=("x", "x"))
    solver = fdfd.EigenfrequencySolver2D(x_range=1.0, z_range=1.0, periodic_axes=("z",))
    for invalid in ((0, 0), (np.inf,), (1 + 2j,), (False,)):
        with pytest.raises(ConfigurationError, match="kpoint"):
            solver.solve(kpoint=invalid)
    with pytest.raises(ConfigurationError, match="phase_rad"):
        solver.solve(kpoint=(0.1,), phase_rad={"z": 0.1})
    with pytest.raises(ConfigurationError, match="kpoints"):
        solver.sweep(kpoints=[0.1, 0.2])
    with pytest.raises(ConfigurationError, match="refinement_policy"):
        solver.sweep(kpoints=[(0.1,)], refinement_policy="last")


def test_automatic_mesh_resolves_the_pml_only_along_its_normal():
    solver = fdfd.EigenfrequencySolver2D(x_range=1.0, z_range=0.5, periodic_axes=("x",))
    profile = solver.add_pml(thickness=0.05, direction="z")
    assert profile["strength"] == "auto"
    grid = solver.mesh(max_element_size=0.1)
    assert grid.resolution == (10, 40)
    with pytest.raises(ConfigurationError, match="overlap"):
        solver.add_pml(thickness=0.01, direction="z+")
    assert solver.grid is grid


def test_failed_reference_does_not_publish_a_partially_refined_result():
    solver = fdfd.EigenfrequencySolver2D(x_range=1.0, z_range=1.0, polarization="TE")
    solver.mesh(resolution=(3, 3))
    previous = solver.solve(num_modes=1)
    assert previous.solve_info["method"] == "dense"
    with pytest.raises(ConfigurationError, match="reference"):
        solver.solve(num_modes=1, max_refinements=1, reference=object())
    assert solver.result is previous
    assert solver.grid is previous.grid
