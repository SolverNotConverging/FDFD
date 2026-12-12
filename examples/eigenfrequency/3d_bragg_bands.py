"""Normal-incidence vector bands of a dielectric quarter-wave stack."""

import sys
from pathlib import Path

import numpy as np

import fdfd

output = Path(__file__).parent / "outputs" / Path(__file__).stem
period = 1e-6
width = period / 4
solver = fdfd.EigenfrequencySolver3D(
    x_range=width, y_range=width, z_range=period, periodic_axes=("x", "y", "z")
)
# Both layers have optical thickness 3*period/4.
solver.add_box(
    x_range=(0, width),
    y_range=(0, width),
    z_range=(0, period / 4),
    material=fdfd.Material(name="high-index layer", epsilon=9),
)
solver.mesh(resolution=(2, 2, 24), subpixels=1)
points = [(0, 0, kz) for kz in np.linspace(0, 0.5, 9)]
sweep = solver.sweep(kpoints=points, num_modes=4)
for gap in sweep.sampled_gaps():
    print(
        f"Sampled stop band in f*a/c spans {gap.lower_frequency * period / fdfd.C0:.5f}"
        f" to {gap.upper_frequency * period / fdfd.C0:.5f}."
    )
print("The analytic first stop band spans 2/9 to 4/9.")
sweep.save(output / "sweep.h5")
sweep.plot_dispersion().savefig(output / "dispersion.png", dpi=160)
if "--show" in sys.argv:
    sweep.show()
