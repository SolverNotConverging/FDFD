# FDFD

Frequency-domain electromagnetic solvers on staggered Cartesian Yee grids.
Build a scene in SI units, choose a mesh, then solve a case or sweep a parameter.
Each solver returns fields and diagnostics that can be plotted or saved to HDF5.

| Solver | What varies | Guide | Examples |
|---|---|---|---|
| `ModeSolver1D`, `ModeSolver2D` | Propagation constant in a slab or cross-section | [Waveguides](docs/solvers/waveguide.rst) | [Scripts](examples/waveguide) |
| `PeriodicModeSolver2D`, `PeriodicModeSolver3D` | Complex Bloch propagation constant at a given frequency | [Periodic cells](docs/solvers/periodic.rst) | [Scripts](examples/periodic) |
| `EigenfrequencySolver2D`, `EigenfrequencySolver3D` | Resonant frequency at a given Bloch phase or in a cavity | [Eigenfrequencies](docs/solvers/eigenfrequency.rst) | [Scripts](examples/eigenfrequency) |
| `ScatteringSolver2D` | Driven TE or TM fields and bistatic scattering width | [Scattering](docs/solvers/scattering.rst) | [Scripts](examples/scattering) |

## Install

Use Python 3.10 or newer from this checkout. The base package includes the
SciPy solvers and Matplotlib plots. Install the viewer extra for interactive use.

```sh
python -m pip install -e ".[viewer]"
python -m fdfd info
```

For a batch installation use `python -m pip install -e .`. For CUDA choose
either `.[cuda12]` or `.[cuda13]` to match the installed NVIDIA runtime.
The [acceleration guide](docs/acceleration.rst) explains backend selection.

## Follow a waveguide mode

```python
import fdfd

solver = fdfd.ModeSolver2D(
    frequency=10e9,
    x_range=22.86e-3,
    y_range=10.16e-3,
    boundary=fdfd.materials.PEC,
)
solver.mesh("Fine")
modes = solver.solve(num_modes=1, backend="auto")
print(modes[0].neff, modes[0].alpha, modes.solve_info["backend"])

sweep = solver.sweep(
    frequencies=[9e9, 10e9, 11e9],
    num_modes=2,
    tracking=True,
    reference=modes,
)
sweep.save("guide.h5")
sweep.plot_dispersion().savefig("dispersion.png")
sweep.show()
```

The first mode has `neff` near 0.755 at 10 GHz. Use `sweep.branch(0)` for
its resolved eigenvectors and `sweep[i].branch_fields(0)` for a continuous
field through a degenerate subspace. [Tracking](docs/mode_identity.rst)
uses the symmetries of the sampled cross-section, up to **C4v** on a square
Yee grid. A circular boundary alone cannot establish continuous rotational symmetry.

## Sweep a Bloch wavevector

```python
import fdfd

cell = fdfd.EigenfrequencySolver2D(
    x_range=0.01,
    z_range=0.01,
    periodic_axes=("x", "z"),
    polarization="TE",
)
cell.add_circle(center=(0.005, 0.005), radius=0.002, material=fdfd.Material(name="rod", epsilon=8.9))
cell.mesh(resolution=(32, 32))
bands = cell.sweep(kpoints=[(0, 0), (0.25, 0), (0.5, 0)], num_modes=4, tracking=True)
print(bands.frequencies)  # Hz, indexed by wavevector and native mode
bands.plot_dispersion().savefig("bands.png")
```

Use a denser path or a grid in the zone to study sampled gaps. Omit
`periodic_axes` for a closed cavity and call `solve(num_modes=4)`.

## Inspect results

Open `fdfd.load("guide.h5")` in Python, run `fdfd inspect guide.h5` to read
the header, or `fdfd view guide.h5` to inspect fields. The
[viewer](docs/viewer.rst) provides a case and mode selector, field components,
mesh and material overlays, dispersion, probes, and numerical diagnostics.

![Magnitude of Ey in a dielectric waveguide on a Yee grid](docs/_static/waveguide_viewer.png)

## Develop

```sh
uv sync --group docs
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run --group docs sphinx-build -W docs docs/_build/html
```

Set `FDFD_RUN_EXAMPLES=all` to exercise every solver script and
`FDFD_TEST_CUDA=1` on a CUDA host with cuDSS. Examples save results in
their own `outputs` directories. Pass `--show` to open the viewer.
See [conventions](docs/conventions.rst), [benchmarks](benchmarks/README.md)
and the [changelog](CHANGELOG.md) for the 3.0 API and archive changes.

## License

FDFD is licensed under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE).
