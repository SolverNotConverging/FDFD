"""A normally incident radiating slab with dielectric absorption."""

import sys
from pathlib import Path

import fdfd

output = Path(__file__).parent / "outputs" / Path(__file__).stem
solver = fdfd.EigenfrequencySolver2D(
    x_range=0.025, z_range=(-0.31, 0.31), periodic_axes=("x",), polarization="TE"
)
dielectric = fdfd.Material(name="absorbing slab", epsilon=(3 - 0.03j) ** 2)
solver.add_rectangle(x_range=(0, 0.025), z_range=(-0.05, 0.05), material=dielectric)
solver.add_pml(direction="z", thickness=0.18)
solver.mesh(resolution=(4, 124))
modes = solver.solve(num_modes=1, target_frequency=500e6)
print(f"Resonance {modes[0].frequency / 1e6:.4f} MHz, total Q {modes[0].quality_factor:.4f}")
print(f"Under a stronger PML the pole shifts by {modes[0].pml_frequency_change / 1e6:.4f} MHz.")
modes.save(output / "modes.h5")
modes.plot(component="Ey", quantity="magnitude", material=True).savefig(output / "field.png", dpi=160)
if "--show" in sys.argv:
    modes.show()
