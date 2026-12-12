"""Track two coplanar-waveguide modes on a finite substrate surrounded by air.

An outer PML truncates the air region. Check sensitivity to mesh size, air
clearance and PML strength before interpreting small attenuation constants.
"""

import sys
from pathlib import Path

import numpy as np

import fdfd

output = Path(__file__).parent / "outputs" / Path(__file__).stem
air = 4e-3
half_width = 6e-3
height = 1.2e-3
strip_width, gap, thickness = 1.2e-3, 0.6e-3, 0.2e-3
solver = fdfd.ModeSolver2D(
    frequency=18e9,
    x_range=(-half_width - air, half_width + air),
    y_range=(-air, height + thickness + air),
)
solver.add_rectangle(
    x_range=(-half_width, half_width),
    y_range=(0, height),
    material=fdfd.Material(name="substrate", epsilon=4.0),
    name="substrate",
)
for name, x_range in (
    ("signal", (-strip_width / 2, strip_width / 2)),
    ("left ground", (-half_width, -strip_width / 2 - gap)),
    ("right ground", (strip_width / 2 + gap, half_width)),
):
    solver.add_rectangle(
        x_range=x_range, y_range=(height, height + thickness), material=fdfd.materials.PEC, name=name
    )
solver.add_pml(thickness=2e-3)
solver.mesh(max_element_size=0.2e-3, subpixels=1)
sweep = solver.sweep(frequencies=np.linspace(6e9, 18e9, 7), neff_guess=1.5, num_modes=2, tracking=True)
for mode in sweep.branch(0):
    print(f"{mode.frequency / 1e9:.1f} GHz   neff = {mode.neff:.5g}   PML fraction = {mode.pml_fraction:.3g}")
sweep.save(output / "sweep.h5")
sweep.plot_dispersion().savefig(output / "dispersion.png", dpi=160)
if "--show" in sys.argv:
    sweep.show()
