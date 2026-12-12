"""Frequency sweep of a dielectric slab guide; tracking across frequencies.

Plot the saved sweep later with ``examples/postprocessing/plot_saved_dispersion.py``.
"""

import sys
from pathlib import Path

import numpy as np

import fdfd

OUTPUT = Path(__file__).parent / "outputs" / Path(__file__).stem

core = fdfd.Material(name="dielectric core", epsilon=4.0)
frequencies = np.linspace(20e9, 60e9, 11)
solver = fdfd.ModeSolver1D(frequency=frequencies[-1], x_range=(0.0, 10e-3))
solver.add_layer(x_range=(3e-3, 7e-3), material=core)
solver.mesh(resolution=200)
sweep = solver.sweep(frequencies=frequencies, tracking=True, progress=True, backend="auto", num_modes=3)
sweep.save(OUTPUT / "sweep.h5")
sweep.plot_dispersion().savefig(OUTPUT / "dispersion.png", dpi=150)
if "--show" in sys.argv:
    sweep.show()
