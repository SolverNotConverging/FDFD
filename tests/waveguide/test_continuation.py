"""Guided and periodic branches through cutoff, remeshing and reciprocal-cell seams."""

import numpy as np
import pytest

import fdfd


@pytest.mark.parametrize(
    ("factory", "geometry", "coarse", "fine"),
    [
        (fdfd.ModeSolver1D, {"polarization": "TE"}, 18, 32),
        (fdfd.ModeSolver2D, {"y_range": 0.55}, (14, 7), (20, 10)),
        (fdfd.PeriodicModeSolver2D, {"z_range": 0.2, "polarization": "TE"}, (16, 5), (24, 7)),
        (fdfd.PeriodicModeSolver3D, {"z_range": 0.2, "y_range": 0.7}, (7, 5, 3), (9, 6, 5)),
    ],
)
def test_cutoff_and_remesh_from_saved_reference(factory, geometry, coarse, fine, tmp_path):
    # The first TE mode of the empty PEC guide has cutoff c/(2*width).
    below, above = np.array([0.49, 0.51]) * fdfd.C0
    solver = factory(frequency=above, x_range=1, boundary=fdfd.materials.PEC, **geometry)
    solver.mesh(resolution=coarse)
    options = dict(num_modes=1, neff_guess=0.1 - 0.1j, backend="scipy")
    initial = solver.solve(frequency=below, tracking=True, **options)
    assert initial.by_id(0).direction == "right-decaying"
    assert initial.by_id(0).alpha > 0
    assert solver.frequency == above
    initial.save(tmp_path / "below.h5")
    solver.mesh(resolution=fine)
    continued = solver.solve(reference=fdfd.load(tmp_path / "below.h5"), **options)
    assert continued.by_id(0).direction == "forward"
    assert continued.by_id(0).tracking.overlap > 0.90
    sweep = solver.sweep(frequencies=[below, above], reference=continued, **options)
    assert [m.direction for m in sweep.branch(0)] == ["right-decaying", "forward"]
    assert sweep[0][0].tracking.overlap > 0.90
    assert all(m is None for m in sweep.branch(1234))


def test_periodic_continuation_through_zone_edge():
    solver = fdfd.PeriodicModeSolver2D(frequency=fdfd.C0, x_range=1, z_range=0.58, polarization="TE")
    solver.mesh(resolution=(10, 15))
    sweep = solver.sweep(
        frequencies=np.array([0.98, 1.02]) * fdfd.C0,
        num_modes=1,
        neff_guess=0.866,
        backend="scipy",
        tracking=True,
    )
    first, second = sweep.branch(0)
    assert first.direction == second.direction == "forward"
    assert first.neff.real > 0 > second.neff.real
    assert second.tracking.overlap > 0.99


def test_cartesian_symmetry_is_checked_against_yee_mesh_and_materials():
    solver = fdfd.ModeSolver2D(frequency=fdfd.C0, x_range=1, y_range=1)
    solver.mesh(resolution=(12, 12))
    options = dict(num_modes=2, neff_guess=0.9, backend="scipy", tracking=fdfd.ModeTracking(symmetry="C4v"))
    pair = solver.solve(**options)
    assert all(mode.tracking.symmetry_irrep == "C4v:E1" for mode in pair)
    assert all(mode.residual < 1e-8 for mode in pair)
    assert all(mode.tracking.cluster_size == 2 for mode in pair)
    solver.mesh(resolution=(12, 10))
    with pytest.raises(fdfd.ConfigurationError, match="C4v"):
        solver.solve(**options)
    solver.mesh(resolution=(12, 12))
    solver.add_rectangle(x_range=(0.05, 0.35), y_range=(0.3, 0.5), material=fdfd.Material(epsilon=1.2))
    with pytest.raises(fdfd.ConfigurationError, match="C4v"):
        solver.solve(**options)


def test_full_vector_remesh_retains_only_a_live_tracked_reference():
    solver = fdfd.ModeSolver2D(frequency=10e9, x_range=0.02286, y_range=0.01016)
    solver.mesh(resolution=(14, 8))
    options = dict(num_modes=1, tracking=True)
    assert solver.solve(**options)[0].tracking.status == "seed"
    assert solver.solve(frequency=11e9, **options)[0].tracking.status == "seed"
    solver.mesh(resolution=(28, 16))
    mode = solver.solve(**options)[0]
    assert mode.tracking.status == "matched" and mode.tracking.overlap > 0.99
    solver.solve(num_modes=1)
    assert solver.solve(**options)[0].tracking.status == "seed"
    solver.add_circle(center=(0.01, 0.005), radius=0.002, material=fdfd.Material(epsilon=1.1))
    assert solver.solve(**options)[0].tracking.status == "seed"
