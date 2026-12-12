"""Follow the degenerate TE10/TE01 span of a square PEC waveguide."""

import sys
from pathlib import Path

import numpy as np

import fdfd

output = Path(__file__).parent / "outputs" / Path(__file__).stem
width = 20e-3
solver = fdfd.ModeSolver2D(
    frequency=12e9, x_range=(0, width), y_range=(0, width), boundary=fdfd.materials.PEC
)
solver.mesh(resolution=(24, 24))
sweep = solver.sweep(
    frequencies=np.linspace(9e9, 15e9, 7),
    num_modes=2,
    tracking=fdfd.ModeTracking(symmetry="C4v"),
)
for case in sweep:
    # An arbitrary mixture can leave both native vectors without individual
    # IDs. The tracked span still provides the fields for each branch.
    fields = case.branch_fields(0)
    print(
        f"{case.frequency / 1e9:.1f} GHz   {case[0].tracking.symmetry_irrep}   "
        f"transported = {fields.metadata['transported']}"
    )
sweep.save(output / "sweep.h5")
if "--show" in sys.argv:
    sweep.show()
