"""Controlled eigenvectors isolate continuation from a backend's choice of basis."""

from dataclasses import replace

import numpy as np
import pytest

from fdfd.core._modal import ModeTracking, track_case, track_cases
from fdfd.core._modal_match import clusters
from fdfd.core.constants import C0
from fdfd.core.errors import ConfigurationError
from fdfd.core.grid import GridData
from fdfd.core.results import ModeResult, ModeSweep, SolveInfo, load


def case(vectors, *, neff=None, frequency=C0, polarization=None, direction=None):
    fields = np.asarray(vectors, dtype=complex)
    size, count = fields.shape
    grid = GridData(("x",), ((0.0, 1.0),), (size,))
    return ModeResult(
        family="waveguide",
        grid=grid,
        fields={"Ey": fields},
        field_coordinates={"Ey": grid.coordinates},
        frequency=frequency,
        info=SolveInfo(device="cpu", method="arpack", tol=0, guess=1, residuals=np.zeros(count)),
        polarizations=polarization or ("TE",) * count,
        neff=np.array(neff if neff is not None else np.arange(count, 0, -1), dtype=complex),
        directions=direction or ("forward",) * count,
        pml_fractions=np.zeros(count),
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"degeneracy_tolerance": 0.0},
        {"degeneracy_tolerance": "1e-4"},
        {"overlap_threshold": True},
        {"overlap_threshold": np.nan},
        {"overlap_threshold": 1.1},
        {"symmetry": "C3v"},
        {"symmetry": "C6v"},
        {"symmetry": "Cinfv"},
        {"symmetry": "C9v"},
        {"symmetry_tolerance": -1},
        {"phase_alignment": 1},
    ],
)
def test_invalid_controls(kwargs):
    with pytest.raises(ConfigurationError):
        ModeTracking(**kwargs)


def test_tracking_is_opt_in_and_validates_references():
    first = case(np.eye(2))
    assert track_case(first) is first
    assert first[0].tracking.status == "untracked"
    assert first[0].mode_id is None
    for bad in (0, None, {}, "yes"):
        with pytest.raises(ConfigurationError, match="tracking"):
            track_case(first, bad)
    for invalid in (first[0], ModeSweep(cases=(first,)), 1):
        with pytest.raises(ConfigurationError, match="reference"):
            track_case(first, reference=invalid)
    wrong_bounds = replace(first.grid, bounds=((0.0, 1.1),))
    with pytest.raises(ConfigurationError, match="domain"):
        track_case(first, reference=replace(first, grid=wrong_bounds))
    with pytest.raises(ConfigurationError, match="ModeSolver2D"):
        track_case(first, ModeTracking(symmetry="C4v"))
    with pytest.raises(ConfigurationError, match="mode_id"):
        first.branch_fields(True)
    with pytest.raises(KeyError):
        first.branch_fields(0)


def test_complete_link_separates_chains_and_physical_sectors():
    modes = case(np.eye(3), neff=(1, 1.00009, 1.00018))
    assert clusters(modes, 1e-4) == [[0, 1], [2]]
    modes = case(
        np.eye(3),
        neff=(1, 1, 1),
        polarization=("TE", "TM", "TE"),
        direction=("forward", "forward", "backward"),
    )
    assert clusters(modes, 1e-4) == [[0], [1], [2]]
    other = replace(modes, directions=("backward",) * 3)
    assert [m.mode_id for m in track_case(other, reference=modes)] == [3, 4, 2]


def test_assignment_through_phase_rotation_and_rank_swap():
    seed = case(np.eye(3))
    current = case(1j * np.eye(3)[:, ::-1])
    tracked = track_case(current, reference=seed)
    assert [m.mode_id for m in tracked] == [2, 1, 0]
    assert tracked.by_id(0).tracking.overlap == pytest.approx(1)
    np.testing.assert_array_equal(tracked.neff, current.neff)
    np.testing.assert_array_equal(tracked.fields["Ey"], current.fields["Ey"])
    np.testing.assert_allclose(tracked.branch_fields(0)["Ey"], seed[0].fields["Ey"], atol=1e-14)
    raw = track_case(current, ModeTracking(phase_alignment=False), seed)
    assert raw[0].tracking.phase == 1
    np.testing.assert_array_equal(raw.branch_fields(0)["Ey"], current[2].fields["Ey"])


def test_subspace_transport_archive_and_split(tmp_path):
    seed = case(np.eye(2))
    rotation = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
    mixed = case(rotation, neff=(1.5, 1.5), frequency=C0 * 1.01)
    split = case(1j * np.eye(2)[:, ::-1], frequency=C0 * 1.02)
    sweep = ModeSweep(cases=track_cases([seed, mixed, split], tracking=True))
    assert [m.mode_id if m else None for m in sweep.branch(0)] == [0, None, 0]
    assert [m.mode_id for m in sweep[-1]] == [1, 0]
    assert all(m.tracking.status == "subspace" for m in sweep[1])
    assert all(m.tracking.subspace_overlap > 0.999999 for m in sweep[1])
    assert all(m.tracking.branch_ids == (0, 1) for m in sweep[1])
    with pytest.raises(KeyError):
        sweep[1].by_id(1)
    path = sweep.save(tmp_path / "modes.h5")
    middle = load(path)[1]
    np.testing.assert_array_equal(middle.fields["Ey"], rotation)
    continued = track_case(split, reference=middle)
    for key in range(2):
        aligned = middle.branch_fields(key)
        assert aligned.metadata["transported"]
        np.testing.assert_allclose(aligned["Ey"], seed[key].fields["Ey"], atol=1e-14)
        np.testing.assert_allclose(continued.branch_fields(key)["Ey"], seed[key].fields["Ey"], atol=1e-14)
        assert continued.by_id(key).tracking.phase == pytest.approx(-1j)


def test_rank_loss_gaps_and_non_reused_ids():
    seed = case(np.eye(2))
    collapsed = case(np.eye(2)[:, [0, 0]], neff=(1, 1))
    broken = track_case(collapsed, reference=seed)
    assert all(m.mode_id is None and m.tracking.status == "rank_deficient" for m in broken)
    missing = case(np.eye(2)[:, :1])
    restored = track_case(seed, reference=track_case(missing, reference=seed))
    assert [m.mode_id for m in restored] == [0, 2]
    assert restored[1].tracking.status == "new"


def test_independent_directions_stay_resolved_inside_a_larger_merge():
    seed = case(np.eye(4))
    vectors = np.eye(4, dtype=complex)
    vectors[1:3, 1:3] = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
    merged = case(vectors[:, ::-1], neff=np.ones(4))
    tracked = track_case(merged, reference=seed)
    assert [m.mode_id for m in tracked] == [3, None, None, 0]
    assert tracked[1].tracking.branch_ids == (1, 2)
    for i in range(4):
        np.testing.assert_allclose(tracked.branch_fields(i)["Ey"], seed.fields["Ey"][:, i], atol=1e-14)


def test_sampling_excludes_pml_and_transfers_staggered_fields():
    reference = case(np.array([[1000], [1], [1], [1]]))
    current = case(np.array([[1j * 1000], [0], [1], [1], [1], [1], [1], [1]]))
    spec = dict(thickness=0.25, sides=("x-",), strength=5, order=3)
    current = replace(current, metadata={"pml": (spec,)})
    reference = replace(reference, metadata=current.metadata)
    matched = track_case(current, reference=reference)
    assert matched[0].tracking.overlap > 0.999999


def test_bloch_phase_and_cluster_distance_across_zone_cut():
    grid = GridData(("x", "z"), ((-1.0, 1.0), (0.1, 0.6)), (2, 8))
    z = grid.coordinates[-1] - 0.1
    envelope = np.ones((*grid.resolution, 1), dtype=complex)
    reference = replace(
        case(np.ones((2, 1)), neff=(1.0,)),
        family="periodic",
        grid=grid,
        fields={"Ey": envelope},
        field_coordinates={"Ey": grid.coordinates},
    )
    wrapped = replace(
        reference, neff=np.array([-1.0]), fields={"Ey": envelope * np.exp(-4j * np.pi * z[:, None])}
    )
    result = track_case(wrapped, reference=reference)
    assert result.by_id(0).tracking.overlap > 0.999999
    pair = replace(case(np.eye(2), neff=(1.0, -0.99999)), grid=grid, family="periodic")
    assert clusters(pair, 1e-4) == [[0, 1]]
    extended = replace(pair, info=replace(pair.info, extra={"brillouin_zone": "extended"}))
    assert clusters(extended, 1e-4) == [[0], [1]]


def doublet():
    grid = GridData(("x", "y"), ((0, 1), (0, 1)), (4, 4))
    x, y = grid.coordinates
    nodes = np.linspace(0, 1, 5)
    # The first field is even across x and odd across y, the second its
    # diagonal reflection. Polar components change sign on their own mirror.
    ex = np.zeros((4, 5, 2), complex)
    ey = np.zeros((5, 4, 2), complex)
    ex[:, :, 1] = np.sin(np.pi * nodes[None, :])
    ey[:, :, 0] = ex[:, :, 1].T
    return replace(
        case(np.eye(2), neff=(1, 1)),
        grid=grid,
        fields={"Ex": ex, "Ey": ey},
        field_coordinates={"Ex": (x, nodes), "Ey": (nodes, y)},
        polarizations=("vector", "vector"),
        metadata={
            "material_background": {
                "epsilon": np.ones((3, 4, 4)),
                "mu": np.ones((3, 4, 4)),
                "conductor": np.zeros((4, 4), bool),
            }
        },
    )


def test_square_doublet_and_rectangular_symmetry():
    square = doublet()
    tracked = track_case(square, True)
    assert all(m.tracking.symmetry_irrep == "C4v:E1" for m in tracked)
    assert [m.tracking.symmetry_partner for m in tracked] == [1, -1]
    assert all(m.tracking.symmetry_resolved for m in tracked)
    off = track_case(square, ModeTracking(symmetry=None))
    assert all(m.tracking.symmetry_irrep is None for m in off)

    rectangle = replace(square, grid=replace(square.grid, bounds=((0, 1), (0, 2))))
    assert [m.tracking.symmetry_irrep for m in track_case(rectangle, True)] == ["C2v:B2", "C2v:B1"]
    with pytest.raises(ConfigurationError, match="C4v"):
        track_case(rectangle, ModeTracking(symmetry="C4v"))


def test_detected_symmetry_respects_discrete_material_tensors():
    square = doublet()
    eps = square.metadata["material_background"]["epsilon"]
    eps[1] = 3
    with pytest.raises(ConfigurationError, match="C4v"):
        track_case(square, ModeTracking(symmetry="C4v"))
    eps[1, 0, :] = 4
    assert all(m.tracking.symmetry_irrep.startswith("C1v:") for m in track_case(square, True))
    eps[1, 0, 0] = 5
    assert all(m.tracking.symmetry_irrep is None for m in track_case(square, True))
    with pytest.raises(ConfigurationError, match="C1v"):
        track_case(square, ModeTracking(symmetry="C1v"))


def test_mixed_square_doublet_has_a_mirror_aligned_frame_without_changing_eigenvectors():
    square = doublet()
    rotation = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
    mixed = replace(square, fields={k: data @ rotation for k, data in square.fields.items()})
    first = track_case(mixed, True)
    assert all(m.tracking.status == "subspace" for m in first)
    second = track_case(square, reference=first)
    for i in (0, 1):
        assert second.by_id(i).tracking.overlap == pytest.approx(1)
        for name, field in square[i].fields.items():
            np.testing.assert_array_equal(first[i].fields[name], mixed[i].fields[name])
            np.testing.assert_allclose(first.branch_fields(i)[name], field, atol=1e-14)
    split = replace(mixed, neff=np.array([1, 1 + 1e-7]))
    assert all(m.tracking.status == "seed" for m in track_case(split, True))
