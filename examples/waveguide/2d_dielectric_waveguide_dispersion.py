"""Frequency sweep of a circular dielectric rod; tracking across frequencies."""

import sys
from pathlib import Path

import numpy as np

import fdfd

OUTPUT = Path(__file__).parent / "outputs" / Path(__file__).stem

core = fdfd.Material(name="dielectric core", epsilon=4.0)
frequencies = np.linspace(20e9, 60e9, 5)
solver = fdfd.ModeSolver2D(frequency=frequencies[-1], x_range=(0.0, 10e-3), y_range=(0.0, 10e-3))
solver.add_circle(center=(5e-3, 5e-3), radius=2e-3, material=core)
solver.mesh(resolution=(40, 40))
sweep = solver.sweep(frequencies=frequencies, tracking=True, progress=True, backend="auto", num_modes=3)
sweep.save(OUTPUT / "sweep.h5")
sweep.plot_dispersion().savefig(OUTPUT / "dispersion.png", dpi=150)
if "--show" in sys.argv:
    sweep.show()
