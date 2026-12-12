"""TE101 resonance of a lossy dielectric-filled PEC cavity."""

import sys
from pathlib import Path

import numpy as np

import fdfd

output = Path(__file__).parent / "outputs" / Path(__file__).stem
width, height, length = 0.10, 0.04, 0.08
index = 1.5 - 0.015j
solver = fdfd.EigenfrequencySolver3D(
    x_range=width,
    y_range=height,
    z_range=length,
    background_material=fdfd.Material(name="dielectric", epsilon=index**2),
)
solver.mesh(max_element_size=0.01)
modes = solver.solve(num_modes=1)
exact = fdfd.C0 / (2 * index) * np.hypot(1 / width, 1 / length)
print(f"TE101 frequency in GHz   FDFD {modes[0].frequency / 1e9:.5f}   analytic {exact / 1e9:.5f}")
print(f"Dielectric Q   FDFD {modes[0].quality_factor:.4f}   analytic 50")
modes.save(output / "modes.h5")
modes.plot(component="Ey", plane="xz").savefig(output / "field.png", dpi=160)
if "--show" in sys.argv:
    modes.show()
