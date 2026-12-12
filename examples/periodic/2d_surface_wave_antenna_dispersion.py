"""Frequency sweep of the leaky-wave cell of 2d_surface_wave_antenna.py.

Plot the saved sweep later with examples/postprocessing/plot_saved_dispersion.py.
"""

import sys
from pathlib import Path

import numpy as np

import fdfd
from fdfd import materials

OUTPUT = Path(__file__).parent / "outputs" / Path(__file__).stem

substrate = fdfd.Material(name="antenna substrate", epsilon=10.2)
frequencies = np.linspace(18e9, 22e9, 11)
solver = fdfd.PeriodicModeSolver2D(frequency=frequencies[-1], x_range=(0.0, 10e-3), z_range=(0.0, 8e-3))
solver.add_rectangle(x_range=(0.0, 1.27e-3), z_range=(0.0, 8e-3), material=substrate, name="grounded slab")
solver.add_rectangle(
    x_range=(1.27e-3, 1.37e-3), z_range=(1e-3, 2e-3), material=materials.PEC, name="PEC patch"
)
solver.add_pml(thickness=2.5e-3, direction="x+")
solver.mesh(resolution=(100, 80))
sweep = solver.sweep(
    frequencies=frequencies,
    tracking=True,
    progress=True,
    backend="auto",
    num_modes=4,
    polarization="TM",
    neff_guess=0.0,
    eigensolver_tolerance=1e-9,
    ncv=36,
)
sweep.save(OUTPUT / "sweep.h5")
sweep.plot_dispersion().savefig(OUTPUT / "dispersion.png", dpi=150)
if "--show" in sys.argv:
    sweep.show()
