"""Rebuild historical physical problems with explicit wall, PML and modal selection settings."""

import json
from pathlib import Path

import numpy as np
import pytest

import fdfd
from fdfd import Material, materials, shapes

REFERENCE = json.loads((Path(__file__).parent / "data" / "regression_reference.json").read_text())
RTOL = 1e-7  # 2.0 uses CODATA epsilon_0/mu_0 throughout (1.x mixed them).


def complex_array(pairs):
    return np.array([complex(re, im) for re, im in np.asarray(pairs).reshape(-1, 2)])


def canonical(values):
    """Sort a spectrum, folding +/-gamma Bloch pairs onto one representative."""
    values = np.asarray(values, dtype=complex)
    flip = (values.real < -1e-12) | ((abs(values.real) <= 1e-12) & (values.imag > 0))
    values = np.where(flip, -values, values)
    return values[np.lexsort((np.round(values.imag, 6), np.round(values.real, 6)))]


def assert_neff(actual, expected, *, rtol=RTOL, atol=1e-9):
    np.testing.assert_allclose(np.asarray(actual), complex_array(expected), rtol=rtol, atol=atol)


def test_waveguide_1d_grounded_slab():
    s = fdfd.ModeSolver1D(boundary=materials.PMC, frequency=30e9, x_range=(0.0, 10e-3))
    s.add_layer(x_range=(3e-3, 4.27e-3), material=Material(name="slab", epsilon=10.2))
    s.add_layer(x_range=(2.9e-3, 3e-3), material=materials.PEC)
    s.mesh(resolution=500, subpixels=8)
    result = s.solve(num_modes=4)
    reference = REFERENCE["wg1d_slab"]
    assert_neff(result.neff, reference["neff"])
    assert list(result.metadata["polarizations"]) == reference["pol"]


@pytest.mark.parametrize("polarization", ["TE", "TM", "both"])
def test_waveguide_1d_anisotropic_pmc(polarization):
    s = fdfd.ModeSolver1D(boundary=materials.PMC, frequency=100e9, x_range=(0.0, 8e-3))
    s.add_layer(x_range=(3e-3, 4.5e-3), material=Material(name="fill", epsilon=(4.0, 5.0, 6.0)))
    s.add_layer(x_range=(2.9e-3, 3e-3), material=materials.PMC)
    s.add_layer(x_range=(4.5e-3, 4.6e-3), material=materials.PMC)
    s.mesh(resolution=400, subpixels=8)
    assert_neff(
        s.solve(num_modes=3, polarization=polarization).neff, REFERENCE["wg1d_aniso_pmc"][polarization]
    )


def test_waveguide_1d_copper_walls():
    s = fdfd.ModeSolver1D(boundary=materials.PMC, frequency=20e9, x_range=(0.0, 6e-3))
    s.add_layer(x_range=(0.0, 0.5e-3), material=materials.copper)
    s.add_layer(x_range=(0.5e-3, 2.0e-3), material=Material(name="lossy", epsilon=3.0 - 0.01j))
    s.add_layer(x_range=(5.5e-3, 6e-3), material=materials.copper)
    s.mesh(resolution=240, subpixels=8)
    result = s.solve(num_modes=4)
    assert_neff(result.neff, REFERENCE["wg1d_copper"]["neff"], rtol=1e-6)
    assert list(result.metadata["polarizations"]) == REFERENCE["wg1d_copper"]["pol"]


def test_waveguide_2d_copper_rectangular_guide():
    s = fdfd.ModeSolver2D(boundary=materials.PMC, frequency=100e9, x_range=(0.0, 12e-3), y_range=(0.0, 10e-3))
    wall = shapes.Difference(
        shape=shapes.Rectangle(bounds=((1.9e-3, 10.1e-3), (1.9e-3, 8.1e-3))),
        tool=shapes.Rectangle(bounds=((2e-3, 10e-3), (2e-3, 8e-3))),
    )
    s.add_geometry(shape=wall, material=materials.copper)
    s.mesh(resolution=(60, 50), subpixels=8)
    assert_neff(s.solve(num_modes=4).neff, REFERENCE["wg2d_rect_copper"]["neff"], rtol=1e-6)


def test_waveguide_2d_lossy_microstrip():
    s = fdfd.ModeSolver2D(boundary=materials.PMC, frequency=50e9, x_range=(0.0, 12e-3), y_range=(0.0, 10e-3))
    s.add_rectangle(
        x_range=(2e-3, 10e-3), y_range=(4e-3, 5e-3), material=Material(name="sub", epsilon=4.0 - 1j)
    )
    s.add_rectangle(x_range=(5e-3, 7e-3), y_range=(5e-3, 5.1e-3), material=materials.copper, name="strip")
    s.add_rectangle(
        x_range=(500e-6, 11.5e-3), y_range=(3.9e-3, 4e-3), material=materials.copper, name="ground"
    )
    s.mesh(resolution=(120, 100), subpixels=8)
    assert_neff(s.solve(num_modes=2).neff, REFERENCE["wg2d_microstrip"]["neff"], rtol=1e-6)


def test_waveguide_2d_circular_fibre():
    s = fdfd.ModeSolver2D(boundary=materials.PMC, frequency=100e9, x_range=(0.0, 10e-3), y_range=(0.0, 10e-3))
    s.add_circle(center=(5e-3, 5e-3), radius=3e-3, material=Material(name="core", epsilon=6.0))
    s.mesh(resolution=(40, 40), subpixels=8)
    result = s.solve(num_modes=4)
    assert_neff(result.neff, REFERENCE["wg2d_circle"]["neff"])
    assert result.info.converged


def test_waveguide_2d_pml_does_not_move_guided_modes():
    # 2.0 replaced the S/m, whole-cell PML with a dimensionless continuous
    # stretch; these modes are guided, so only tiny changes are allowed.
    s = fdfd.ModeSolver2D(boundary=materials.PMC, frequency=50e9, x_range=(0.0, 24e-3), y_range=(0.0, 16e-3))
    s.add_rectangle(
        x_range=(0.0, 24e-3), y_range=(6e-3, 8e-3), material=Material(name="slab", epsilon=(3, 4, 5))
    )
    s.add_rectangle(
        x_range=(10e-3, 14e-3), y_range=(8e-3, 10e-3), material=Material(name="ridge", epsilon=6.0)
    )
    s.add_pml(thickness=3e-3, direction="x", sigma_max=0.36)
    s.mesh(resolution=(60, 40), subpixels=8)
    assert_neff(s.solve(num_modes=4).neff, REFERENCE["wg2d_ridge_pml"]["neff"], rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("polarization", ["TE", "TM"])
@pytest.mark.parametrize("method", ["arpack", "refined"])
def test_periodic_2d_leaky_cell(polarization, method):
    s = fdfd.PeriodicModeSolver2D(
        frequency=20e9, x_range=(0.0, 10e-3), z_range=(0.0, 8e-3), boundary=materials.PEC
    )
    s.add_rectangle(x_range=(0.0, 1.27e-3), z_range=(0.0, 8e-3), material=Material(name="sub", epsilon=10.2))
    s.add_rectangle(x_range=(1.27e-3, 1.37e-3), z_range=(1e-3, 2e-3), material=materials.PEC)
    s.add_pml(thickness=2.5e-3, direction="x+")
    s.mesh(resolution=(100, 80), subpixels=8)
    result = s.solve(
        selection=fdfd.ModeSelection(
            direction="all", max_pml_fraction=None, max_pml_growth=None, brillouin_zone="extended"
        ),
        num_modes=4,
        polarization=polarization,
        neff_guess=0.0,
        eigensolver_tolerance=1e-9,
        ncv=36,
        eigensolver=method,
    )
    old = "eigs" if method == "arpack" else "refined"
    expected = complex_array(REFERENCE["per2d"][f"{polarization}_{old}"])
    np.testing.assert_allclose(canonical(result.neff), canonical(expected), rtol=RTOL, atol=1e-9)
    assert set(result.metadata["polarizations"]) == {polarization}


def test_periodic_2d_pmc_boundary():
    s = fdfd.PeriodicModeSolver2D(
        frequency=20e9, x_range=(0.0, 10e-3), z_range=(0.0, 8e-3), boundary=materials.PMC
    )
    s.add_rectangle(x_range=(0.0, 2e-3), z_range=(0.0, 4e-3), material=Material(name="d", epsilon=6.0))
    s.mesh(resolution=(50, 40), subpixels=8)
    result = s.solve(
        selection=fdfd.ModeSelection(
            direction="all", max_pml_fraction=None, max_pml_growth=None, brillouin_zone="extended"
        ),
        num_modes=3,
        polarization="TE",
        neff_guess=1.5,
    )
    np.testing.assert_allclose(
        canonical(result.neff),
        canonical(complex_array(REFERENCE["per2d"]["pmc_TE_default"])),
        rtol=RTOL,
        atol=1e-9,
    )


@pytest.mark.parametrize("method", ["arpack", "refined"])
def test_periodic_3d_image_guide(method):
    s = fdfd.PeriodicModeSolver3D(
        boundary=materials.PMC, frequency=30e9, x_range=(0.0, 12e-3), y_range=(0.0, 8e-3), z_range=(0.0, 6e-3)
    )
    s.add_box(
        x_range=(4e-3, 8e-3),
        y_range=(1e-3, 4e-3),
        z_range=(0.0, 6e-3),
        material=Material(name="g", epsilon=4),
    )
    s.add_box(x_range=(0.0, 12e-3), y_range=(0.0, 1e-3), z_range=(0.0, 6e-3), material=materials.PEC)
    s.add_box(x_range=(4e-3, 8e-3), y_range=(4e-3, 5e-3), z_range=(2e-3, 4e-3), material=materials.PEC)
    s.add_pml(thickness=1.5e-3, direction="x+", sigma_max=1.0)
    s.mesh(resolution=(16, 12, 8), subpixels=8)
    result = s.solve(
        selection=fdfd.ModeSelection(
            direction="all", max_pml_fraction=None, max_pml_growth=None, brillouin_zone="extended"
        ),
        num_modes=3,
        neff_guess=0.0,
        eigensolver=method,
    )
    expected = complex_array(REFERENCE["per3d"]["eigs" if method == "arpack" else "refined"])
    np.testing.assert_allclose(canonical(result.neff), canonical(expected), rtol=1e-6, atol=1e-9)


SCATTERING_CASES = [
    ("TE_cyl_plane_wave", "TE", Material(name="cyl", epsilon=4.0), "plane_wave"),
    ("TM_PEC_plane_wave", "TM", materials.PEC, "plane_wave"),
    ("TE_cyl_point", "TE", Material(name="cyl", epsilon=4.0), "point"),
    ("TM_cyl_plane_wave", "TM", Material(name="cyl", epsilon=2.0 - 0.1j), "plane_wave"),
]


@pytest.mark.parametrize(
    ("key", "polarization", "material", "kind"), SCATTERING_CASES, ids=[c[0] for c in SCATTERING_CASES]
)
def test_scattering(key, polarization, material, kind):
    s = fdfd.ScatteringSolver2D(
        pml_thickness=0, frequency=3e9, x_range=(-150e-3, 150e-3), y_range=(-150e-3, 150e-3)
    )
    s.add_circle(center=(0.0, 0.0), radius=25e-3, material=material)
    if kind == "point":
        s.set_source(kind="point", location=(-60e-3, 10e-3), amplitude=2.0, inset=75e-3)
    else:
        s.set_source(kind="plane_wave", angle=30.0, amplitude=1.0, inset=75e-3)
    s.mesh(resolution=(60, 60), subpixels=1)
    # These probes used a continuum incident wave and mixed TF/SF values.
    # The public plane-wave solver now enforces discrete Yee dispersion.
    pol = "TM" if polarization == "TE" else "TE"
    source = s._source
    incident = s._kernel.incident(
        pol, kind=kind, angle=source["angle"], location=source["location"], amplitude=source["amplitude"]
    )
    fields, _ = s._kernel.solve(pol, incident, s._kernel.total_field_masks(source["inset"]))
    for name, expected in REFERENCE["scattering"][key].items():
        values = fields[name][..., None]
        np.testing.assert_allclose(np.sum(abs(values) ** 2), expected["sum_abs2"], rtol=1e-9)
        np.testing.assert_allclose(
            values[17, 23, 0], complex_array(expected["probe"])[0], rtol=1e-9, atol=1e-14
        )


def _compare_sweep(sweep, reference, *, rtol=1e-7):
    np.testing.assert_allclose(sweep.frequencies, reference["frequencies"], rtol=1e-7)
    for case, neff, tracks in zip(sweep, reference["neff"], reference["tracks"], strict=True):
        assert_neff(case.neff, neff, rtol=rtol, atol=1e-8)
        assert [case.by_id(i).index for i in range(len(tracks))] == tracks


def test_tracking_1d_anisotropic_crossing():
    width, cells = 22.86e-3, 60
    dx = width / cells
    fc = fdfd.core.constants.C0 / (2 * width)
    q = (4.0 - 2.25) / (1.0 - 2.25 / 9.0)
    frequencies = fc / np.sqrt(q) * np.array([0.9, 0.99, 1.01, 1.1])
    t = fdfd.ModeSolver1D(
        frequency=frequencies[0],
        x_range=(-dx, width + dx),
        background_material=Material(name="aniso", epsilon=(2.25, 4.0, 9.0)),
    )
    t.add_layer(x_range=(-dx, 0.0), material=materials.PEC)
    t.add_layer(x_range=(width, width + dx), material=materials.PEC)
    t.mesh(resolution=cells + 2, subpixels=1)
    # Include the intermediate frequencies recorded during the original crossing study.
    sweep = t.sweep(frequencies=REFERENCE["track1d"]["frequencies"], tracking=True, num_modes=4)
    _compare_sweep(sweep, REFERENCE["track1d"], rtol=1e-6)


def test_tracking_2d_rectangular_guide():
    a, b = 22.86e-3, 10.16e-3
    t = fdfd.ModeSolver2D(
        frequency=8e9,
        x_range=(0.0, a),
        y_range=(0.0, b),
    )
    frame = shapes.Difference(
        shape=shapes.Rectangle(bounds=((0.0, a), (0.0, b))),
        tool=shapes.Rectangle(bounds=((a / 24, a * 23 / 24), (b / 12, b * 11 / 12))),
    )
    t.add_geometry(shape=frame, material=materials.PEC)
    t.mesh(resolution=(24, 12), subpixels=1)
    sweep = t.sweep(frequencies=[8e9, 10e9, 12e9], num_modes=3, tracking=True)
    _compare_sweep(sweep, REFERENCE["track2d"])
