"""Follow TE1 and TM1 when their effective indices cross in a PEC guide."""

import sys
from pathlib import Path

import numpy as np

import fdfd

output = Path(__file__).parent / "outputs" / Path(__file__).stem
width = 22.86e-3
epsilon = (2.25, 4.0, 9.0)
# For q = (c / (2 w f))**2, the two branches have squared effective
# indices eps_y - q and eps_x - (eps_x / eps_z) * q.
q_crossing = (epsilon[1] - epsilon[0]) / (1.0 - epsilon[0] / epsilon[2])
crossing = fdfd.C0 / (2 * width * np.sqrt(q_crossing))
solver = fdfd.ModeSolver1D(
    frequency=crossing,
    x_range=(0, width),
    boundary=fdfd.materials.PEC,
    background_material=fdfd.Material(name="anisotropic dielectric", epsilon=epsilon),
)
solver.mesh(resolution=120)
sweep = solver.sweep(
    frequencies=crossing * np.array([0.90, 0.96, 0.99, 1.00, 1.01, 1.04, 1.10]),
    num_modes=3,
    tracking=True,
)
print(f"Analytical crossing at {crossing / 1e9:.4f} GHz")
for case in sweep:
    print(f"{case.frequency / 1e9:.4f} GHz   TM1 rank {case.by_id(1).rank}   TE1 rank {case.by_id(2).rank}")
sweep.save(output / "sweep.h5")
sweep.plot_dispersion().savefig(output / "dispersion.png", dpi=160)
if "--show" in sys.argv:
    sweep.show()
