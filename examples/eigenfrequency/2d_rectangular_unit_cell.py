"""Estimate a directional gap and its mesh drift in a rectangular cell."""

import sys
from pathlib import Path

import numpy as np

import fdfd

output = Path(__file__).parent / "outputs" / Path(__file__).stem
a, b = 10e-3, 7e-3
solver = fdfd.EigenfrequencySolver2D(
    x_range=(-a / 2, a / 2), z_range=(-b / 2, b / 2), periodic_axes=("x", "z"), polarization="TE"
)
solver.add_circle(center=(0, 0), radius=0.2 * b, material=fdfd.Material(name="rod", epsilon=8.9))
solver.mesh(resolution=(16, 12))
points = [(kx, 0) for kx in np.linspace(0, 0.5, 9)]
sweep = solver.sweep(kpoints=points, num_modes=3, refinement_policy="all", max_refinements=1)
for gap in sweep.sampled_gaps():
    print(
        f"Band {gap.lower_band}, width {gap.relative_width:.1%}, "
        f"edge drift {gap.mesh_uncertainty / 1e6:.1f} MHz, mesh resolved {gap.mesh_resolved}"
    )
sweep.save(output / "sweep.h5")
sweep.plot_dispersion().savefig(output / "dispersion.png", dpi=160)
if "--show" in sys.argv:
    sweep.show()
