"""Track TE1 through cutoff, export the propagation constant and continue from disk."""

import sys
from pathlib import Path

import numpy as np

import fdfd

output = Path(__file__).parent / "outputs" / Path(__file__).stem
width = 22.86e-3
cutoff = fdfd.C0 / (2 * width)
solver = fdfd.ModeSolver1D(
    frequency=cutoff, x_range=(0, width), boundary=fdfd.materials.PEC, polarization="TE"
)
solver.mesh(resolution=128)
sweep = solver.sweep(
    frequencies=cutoff * np.array([0.75, 0.85, 0.95, 0.99, 1.01, 1.05, 1.15, 1.25]),
    num_modes=1,
    neff_guess=0.2 - 0.2j,
    tracking=True,
)
archive = sweep.save(output / "sweep.h5")
rows = []
for mode in sweep.branch(0):
    rows.append((mode.frequency, mode.beta.real, mode.beta.imag, mode.alpha))
    print(f"{mode.frequency / 1e9:.3f} GHz   {mode.direction}   neff = {mode.neff:.5g}")
np.savetxt(
    output / "te1.csv",
    rows,
    delimiter=",",
    comments="",
    header="frequency_hz,beta_real_rad_per_m,beta_imag_per_m,alpha_np_per_m",
)

# A loaded case can seed a finer mesh. Supplying a reference enables tracking.
solver.mesh(resolution=192)
continued = solver.solve(frequency=1.3 * cutoff, num_modes=1, reference=fdfd.load(archive)[-1])
print(f"Final overlap after remeshing {continued.by_id(0).tracking.overlap:.6f}")
if "--show" in sys.argv:
    sweep.show()
