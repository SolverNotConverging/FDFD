"""Track a square rod lattice along Gamma-X-M-Gamma."""

import sys
from itertools import pairwise
from pathlib import Path

import numpy as np

import fdfd

output = Path(__file__).parent / "outputs" / Path(__file__).stem
a = 10e-3
solver = fdfd.EigenfrequencySolver2D(
    x_range=(-a / 2, a / 2), z_range=(-a / 2, a / 2), periodic_axes=("x", "z"), polarization="TE"
)
solver.add_circle(center=(0, 0), radius=0.2 * a, material=fdfd.Material(name="rod", epsilon=8.9))
solver.mesh(resolution=(20, 20))

# Each vertex occurs once at a join. Coordinates are in reciprocal-lattice units.
vertices = [(0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.0)]
segments = [np.linspace(start, end, 10, endpoint=False) for start, end in pairwise(vertices)]
points = np.vstack([*segments, vertices[-1]])
sweep = solver.sweep(kpoints=points, num_modes=4, tracking=True)
for gap in sweep.sampled_gaps():
    print(
        f"Gap above band {gap.lower_band} spans {gap.lower_frequency / 1e9:.3f}"
        f" to {gap.upper_frequency / 1e9:.3f} GHz along this path."
    )
sweep.save(output / "sweep.h5")
sweep.plot_dispersion().savefig(output / "dispersion.png", dpi=160)
if "--show" in sys.argv:
    sweep.show()
