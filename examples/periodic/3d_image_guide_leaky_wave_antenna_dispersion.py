"""Frequency sweep of the 3D image-guide cell."""

import sys
from pathlib import Path

import numpy as np

import fdfd
from fdfd import materials

OUTPUT = Path(__file__).parent / "outputs" / Path(__file__).stem

dielectric = fdfd.Material(name="guide dielectric", epsilon=4.0)
frequencies = np.linspace(25e9, 35e9, 3)
solver = fdfd.PeriodicModeSolver3D(
    boundary=materials.PMC,
    frequency=frequencies[-1],
    x_range=(0.0, 12e-3),
    y_range=(0.0, 8e-3),
    z_range=(0.0, 6e-3),
)
solver.add_box(
    x_range=(4e-3, 8e-3),
    y_range=(1e-3, 4e-3),
    z_range=(0.0, 6e-3),
    material=dielectric,
    name="image guide",
)
solver.add_box(
    x_range=(0.0, 12e-3), y_range=(0.0, 1e-3), z_range=(0.0, 6e-3), material=materials.PEC, name="ground"
)
solver.add_box(
    x_range=(4e-3, 8e-3),
    y_range=(4e-3, 5e-3),
    z_range=(2e-3, 4e-3),
    material=materials.PEC,
    name="loading tooth",
)
solver.add_pml(thickness=1.5e-3, direction="x+", sigma_max=1.0)
solver.mesh(resolution=(16, 12, 8))
sweep = solver.sweep(
    frequencies=frequencies, tracking=True, progress=True, backend="auto", num_modes=4, neff_guess=0.0
)
sweep.save(OUTPUT / "sweep.h5")
sweep.plot_dispersion().savefig(OUTPUT / "dispersion.png", dpi=150)
if "--show" in sys.argv:
    sweep.show()
