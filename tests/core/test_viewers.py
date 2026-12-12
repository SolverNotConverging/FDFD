"""Shared field rendering, branch continuity, probes and optional Qt controls."""

import sys
from dataclasses import replace
from importlib.util import find_spec

import numpy as np
import pytest

import fdfd
from fdfd.core._view_model import (
    case_label,
    components,
    cut_plane,
    details,
    field_samples,
    follow_mode,
    summary,
)
from fdfd.core._view_probe import Probe
from fdfd.core.grid import GridData
from fdfd.eigenfrequency import EigenfrequencySolver2D


def mode_case(axes="xy"):
    family = "periodic" if "z" in axes else "waveguide"
    shape = (3, 4, 5)[: len(axes)]
    bounds = tuple((i * 1e-2, i * 1e-2 + n * 1e-3) for i, n in enumerate(shape))
    grid = GridData(tuple(axes), bounds, shape)
    values = np.arange(1, 2 * np.prod(shape) + 1).reshape(*shape, 2).astype(complex)
    coordinates = grid.coordinates
    fields = {"Ex": values, "Ey": 2j * values}
    ids = np.zeros(shape, dtype=int)
    ids[1] = 1
    return fdfd.ModeResult(
        family=family,
        grid=grid,
        info=fdfd.SolveInfo(device="cpu", method="arpack", tol=0, guess=None, residuals=np.zeros(2)),
        frequency=30e9,
        neff=np.array([1.5 - 0.02j, 2.1 - 0.03j]),
        fields=fields,
        field_coordinates={name: coordinates for name in fields},
        polarizations=("TE", "TM"),
        directions=("forward", "forward"),
        pml_fractions=np.zeros(2),
        metadata=dict(
            material_ids=ids,
            context=dict(
                background_material=dict(epsilon=1),
                objects=[dict(name="core", material=dict(epsilon=4 - 0.1j))],
            ),
        ),
    )


def tracked(case, ids):
    metadata = dict(case.metadata, next_mode_id=8)
    return replace(
        case,
        metadata=metadata,
        tracking=tuple(
            dict(mode_id=i, tracking_status="matched", tracking_phase=-1j, branch_ids=(i,)) for i in ids
        ),
    )


def test_plot_zero_based_component_and_material_coordinates():
    case = mode_case("xz")
    figure = case.plot(mode=1, component="Ey", quantity="imag", mesh=True, material=True)
    axis = figure.axes[0]
    assert axis.get_xlabel() == "z (m)" and axis.get_ylabel() == "x (m)"
    img = axis.collections[0]
    np.testing.assert_array_equal(img.get_array(), case.fields["Ey"][..., 1].imag)
    np.testing.assert_allclose(img.get_coordinates()[0, :, 0], np.linspace(*case.grid.bounds[1], 5))
    np.testing.assert_allclose(
        img.get_coordinates()[:, 0, 1], np.linspace(*case.grid.bounds[0], 4), atol=1e-18
    )
    np.testing.assert_array_equal(axis.collections[-1].get_array(), case.metadata["material_ids"])
    assert "core" in axis.get_legend().get_texts()[1].get_text()
    assert "2.1-0.03j" in axis.get_title()
    assert len(figure.axes) == 2
    for index in (-1, 2, True, 1.2):
        with pytest.raises(fdfd.ConfigurationError):
            case.plot(mode=index)
    for settings in (
        dict(component="Eu"),
        dict(quantity="abs"),
        dict(component="E", quantity="phase"),
        dict(plane="yz"),
    ):
        with pytest.raises(fdfd.ConfigurationError):
            case.plot(**settings)


def test_vectors_average_yee_faces_without_moving_scalar_samples():
    case = mode_case("x")
    nodes = np.linspace(*case.grid.bounds[0], 4)
    case.field_coordinates["Ey"] = (nodes,)
    case.fields["Ey"] = np.arange(8).reshape(4, 2) * 1j
    scalar = field_samples(case, 0, "Ey", "imag")
    vector = field_samples(case, 0, "E", "magnitude")
    np.testing.assert_array_equal(scalar.coordinates[0], nodes)
    np.testing.assert_array_equal(vector.coordinates[0], case.grid.coordinates[0])
    np.testing.assert_array_equal(vector.phasors[:, 1], 1j * np.array([1, 3, 5]))
    np.testing.assert_allclose(vector.values(), np.sqrt(2) * np.array([1, 3, 5]))
    np.testing.assert_allclose(scalar.values(90), 0.0, atol=1e-12)
    fig = case.plot(component="Ey", quantity="imag", material=True, mesh=True)
    np.testing.assert_array_equal(fig.axes[0].lines[0].get_ydata(), scalar.values())
    np.testing.assert_allclose(
        fig.axes[0].get_ylim(), case.plot(component="Ey", quantity="imag").axes[0].get_ylim()
    )


def test_periodic_bloch_factor_and_staggered_slice():
    case = mode_case("xyz")
    z = case.grid.coordinates[-1] - case.grid.bounds[-1][0]
    physical = field_samples(case, 0, "Ex", "real", physical=True)
    np.testing.assert_allclose(physical.phasors, case.fields["Ex"][..., 0] * np.exp(-1j * case.beta[0] * z))
    samples, position = cut_plane(case, physical, "xz", case.grid.bounds[1][1])
    assert position == case.grid.coordinates[1][-1]
    np.testing.assert_allclose(samples.values(), physical.values()[:, -1, :])
    fig = case.plot(component="Ex", plane="xz", position=position, material=True)
    np.testing.assert_allclose(fig.axes[0].collections[0].get_array(), case.fields["Ex"][:, -1, :, 0].real)
    with pytest.raises(fdfd.ConfigurationError):
        cut_plane(case, physical, "xy", 99.0)


def test_probe_csv_records_query_coordinates_and_actual_sample(tmp_path):
    case = mode_case()
    samples = field_samples(case, 0, "Ex", "real")
    x, y = samples.coordinates
    probe = Probe(samples.axes, samples.coordinates, samples.values(), samples.label)
    point = probe.profile([x[0] + 0.0001, y[-1]])
    np.testing.assert_allclose(point[0, 3:], [x[0], y[-1], 0.0001, case.fields["Ex"][0, -1, 0].real])
    line = probe.profile([x[0], y[1]], [x[-1], y[1]], 3)
    np.testing.assert_array_equal(line[:, -1], case.fields["Ex"][:, 1, 0].real)
    path = tmp_path / "profile.csv"
    probe.save(path, line)
    assert path.read_text(encoding="utf8").splitlines()[0].split(",") == list(probe.headers)
    np.testing.assert_allclose(np.loadtxt(path, delimiter=",", skiprows=1), line)
    with pytest.raises(ValueError):
        probe.profile([0, np.nan])


def test_tracking_follows_id_and_subspace_after_archive_reload(tmp_path):
    a = tracked(mode_case(), (7, 2))
    b = replace(tracked(a, (2, 7)), frequency=31e9)
    rows = tuple(
        dict(mode_id=None, branch_ids=(2, 7), tracking_status="subspace", field_coefficients=column)
        for column in np.eye(2)[::-1]
    )
    mid = replace(a, tracking=rows, frequency=30.5e9)
    sweep = fdfd.ModeSweep(cases=(a, mid, b))
    sweep = fdfd.load(sweep.save(tmp_path / "sweep.h5"))
    a, mid, b = sweep
    assert follow_mode(a, mid, 0) == 1
    assert follow_mode(mid, b, 1) == 1
    assert "Transported branch 7" in summary(mid, 1)
    assert "Branch 7" in summary(b, 1)
    assert "residuals" in details(b, 1)
    assert "core" in details(b, 1)
    np.testing.assert_array_equal(field_samples(mid, 1, "Ex", "real").phasors, mid.fields["Ex"][..., 0])
    np.testing.assert_array_equal(field_samples(a, 0, "Ex", "real").phasors, -1j * a.fields["Ex"][..., 0])
    axis = sweep.plot().axes[0]
    assert axis.lines[1].get_label() == "Branch 7"
    np.testing.assert_allclose(axis.lines[1].get_ydata().filled(np.nan), [1.5, np.nan, 2.1])
    assert axis.collections[0].get_label() == "Unresolved"


def test_periodic_dispersion_at_a_zone_cut():
    solver = fdfd.PeriodicModeSolver2D(frequency=fdfd.C0, x_range=1, z_range=0.58, polarization="TE")
    solver.mesh(resolution=(10, 15))
    sweep = solver.sweep(
        frequencies=np.array([0.98, 1.02]) * fdfd.C0,
        num_modes=1,
        neff_guess=0.866,
        backend="scipy",
        tracking=True,
    )
    phase, loss = sweep.plot_dispersion().axes
    assert np.isnan(phase.lines[0].get_ydata()[1])
    np.testing.assert_allclose(phase.lines[0].get_ydata()[[0, 2]], sweep.neff[:, 0].real)
    assert len(loss.lines[0].get_ydata()) == 2


def eigen_sweep():
    solver = EigenfrequencySolver2D(x_range=1, z_range=0.8, periodic_axes=("z",), polarization="TE")
    solver.mesh(resolution=(8, 8))
    return solver.sweep(kpoints=[(0.1,), (0.2,)], num_modes=2, progress=False, backend="scipy")


def test_eigenfrequency_bands_and_sampled_gap():
    sweep = eigen_sweep()
    axis = sweep.plot_dispersion().axes[0]
    assert "kz" in axis.get_xlabel()
    assert "k = (0.1)" == case_label(sweep[0], 0)
    np.testing.assert_allclose(axis.lines[0].get_ydata(), sweep.frequencies[:, 0].real)
    assert len(axis.patches) == len(sweep.sampled_gaps())
    assert "GHz" in summary(sweep[0], 0)
    assert "Q =" in summary(sweep[0], 0)
    case = sweep[0]
    vector = field_samples(case, 0, "E", "magnitude")
    assert vector.phasors.shape == (*case.grid.resolution, 3)


def test_show_validates_without_importing_gui(monkeypatch):
    from fdfd.core import viewer

    monkeypatch.setattr(viewer, "find_spec", lambda package: None)
    case = mode_case()
    with pytest.raises(ImportError, match="viewer"):
        case.show()
    with pytest.raises(fdfd.ConfigurationError, match="block"):
        fdfd.show(case, block=1)
    with pytest.raises(TypeError):
        fdfd.show(np.ones(3))


def scattering_case(polarization="TM"):
    solver = fdfd.ScatteringSolver2D(
        frequency=1e9, x_range=(-0.3, 0.3), y_range=(-0.3, 0.3), polarization=polarization
    )
    solver.add_circle(center=(0.0, 0.0), radius=0.04, material=fdfd.materials.PEC)
    solver.mesh(resolution=(38, 38))
    return solver.solve(backend="scipy")


@pytest.mark.parametrize(("polarization", "symbol"), [("TM", "E"), ("TE", "H")])
def test_scattering_separates_incident_fields_and_rcs(polarization, symbol):
    case = scattering_case(polarization)
    assert "RCS" in components(case)
    total, inc, scat = (
        field_samples(case, 0, f"{group} {symbol}", "real") for group in ("Total", "Incident", "Scattered")
    )
    np.testing.assert_allclose(total.phasors, inc.phasors + scat.phasors, atol=1e-12)
    np.testing.assert_array_equal(total.phasors, case.fields[symbol + "z"][..., 0])
    assert not total.vector
    assert "Mode" not in summary(case, 0)
    axis = case.plot(component="RCS").axes[0]
    assert axis.name == "polar"
    np.testing.assert_allclose(axis.lines[0].get_ydata(), case.rcs(axis.lines[0].get_xdata()))


@pytest.fixture
def desktop(monkeypatch):
    if any(find_spec(name) is None for name in ("PySide6", "pyvista", "pyvistaqt")):
        pytest.skip("Requires the viewer extra")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("PYVISTA_OFF_SCREEN", "true")
    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda cls, exc, tb: errors.append(exc))
    yield
    assert not errors


def test_qt_tracking_controls_and_charts(desktop, tmp_path):
    a = tracked(mode_case("xyz"), (7, 2))
    b = replace(tracked(a, (2, 7)), frequency=32e9)
    sweep = fdfd.ModeSweep(cases=(a, b))
    viewer = fdfd.show(sweep.save(tmp_path / "sweep.h5"), block=False)
    try:
        viewer._case.setCurrentIndex(1)
        assert viewer._mode.value() == 1
        viewer._component.setCurrentText("Ex")
        viewer._quantity.setCurrentText("imag")
        viewer._plane.setCurrentText("xz")
        viewer._slice.setValue(100)
        assert viewer._samples.axes == ("x", "z")
        assert "y =" in viewer._position.text()
        viewer._colour_lock.setChecked(True)
        limits = viewer._limits["Ex", "imag"]
        viewer._mode.setValue(0)
        assert viewer._limits["Ex", "imag"] == limits
        viewer._material.setChecked(False)
        viewer._mesh.setChecked(False)
        assert "mesh" not in viewer._plotter.actors
        viewer._play.setChecked(True)
        assert viewer._physical.isChecked()
        viewer._phase.setValue(90)
        viewer._component.setCurrentText("Dispersion")
        assert not viewer._timer.isActive()
        assert not viewer._probe.isEnabled()
        assert viewer._canvas.figure.axes[0].get_title() == "Mode dispersion"
        viewer._component.setCurrentText("E")
        assert viewer._probe.isEnabled()
    finally:
        viewer.close()


def test_qt_bands_switch_to_field_and_mode(desktop):
    viewer = eigen_sweep().show(block=False)
    try:
        assert viewer._component.currentText() == "Band diagram"
        viewer._component.setCurrentText("Ey")
        viewer._mode.setValue(1)
        assert viewer._case.isEnabled() and viewer._details.isEnabled()
        assert "Q =" in viewer._info.text()
    finally:
        viewer.close()


def test_qt_scattering_field_and_pattern(desktop):
    viewer = scattering_case().show(block=False)
    try:
        assert not viewer._mode.isVisible()
        viewer._component.setCurrentText("Scattered E")
        assert viewer._samples.group == "Scattered" and not viewer._samples.vector
        viewer._component.setCurrentText("Incident H")
        assert viewer._samples.group == "Incident" and viewer._samples.vector
        viewer._component.setCurrentText("RCS")
        assert viewer._canvas.figure.axes[0].name == "polar"
        assert not viewer._probe.isEnabled()
    finally:
        viewer.close()
