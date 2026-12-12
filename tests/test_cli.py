"""Command-line entry points work with or without optional desktop and CUDA packages."""

import pytest

import fdfd
from fdfd.__main__ import main
from fdfd.core import cuda, viewer


def test_info_handles_missing_accelerator(monkeypatch, capsys):
    def unavailable():
        raise RuntimeError("no GPU installed")

    monkeypatch.setattr(cuda, "require_available", unavailable)
    monkeypatch.setattr(viewer, "missing_viewer_dependencies", lambda: ["PySide6"])
    assert main(["info"]) == 0
    output = capsys.readouterr().out
    for item in (fdfd.__version__, "scipy", "no GPU installed", "cuda-resident", "cuda-hybrid", "PySide6"):
        assert item in output


@pytest.mark.parametrize("sweep", [False, True])
def test_inspect_archive_without_loading_fields(tmp_path, sweep, monkeypatch, capsys):
    from fdfd.core import persistence

    solver = fdfd.ModeSolver1D(frequency=1e9, x_range=0.3)
    solver.mesh(resolution=16)
    result = solver.sweep(frequencies=[1e9, 1.1e9], num_modes=1) if sweep else solver.solve(num_modes=1)
    path = result.save(tmp_path / "waveguide case.h5")
    monkeypatch.setattr(
        persistence, "read_value", lambda *args: pytest.fail("Deserialised data during inspect")
    )
    assert main(["inspect", str(path)]) == 0
    output = capsys.readouterr().out
    assert "solver_family=waveguide" in output
    assert f"case_count={2 if sweep else 1}" in output


def test_view_dispatch_and_missing_extra(tmp_path, monkeypatch, capsys):
    path = tmp_path / "mode.h5"
    calls = []

    def open_archive(archive):
        calls.append(archive)
        raise ImportError("Install the viewer extra")

    monkeypatch.setattr(viewer, "show", open_archive)
    with pytest.raises(SystemExit, match="2"):
        main(["view", str(path)])
    assert calls == [path.resolve()]
    assert "viewer extra" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["inspect", "view"])
def test_bad_archives_return_a_concise_error(tmp_path, capsys, command):
    path = tmp_path / "broken.h5"
    path.write_bytes(b"Not an archive")
    with pytest.raises(SystemExit, match="2"):
        main([command, str(path)])
    error = capsys.readouterr().err
    assert "fdfd: error:" in error and "Traceback" not in error
