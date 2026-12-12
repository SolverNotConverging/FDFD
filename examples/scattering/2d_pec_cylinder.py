"""TM plane-wave scattering by a perfectly conducting cylinder."""

import sys
from pathlib import Path

import fdfd
from fdfd import materials

OUTPUT = Path(__file__).parent / "outputs" / Path(__file__).stem

solver = fdfd.ScatteringSolver2D(
    polarization="TM", direction=(1, 0), frequency=3e9, x_range=(-150e-3, 150e-3), y_range=(-150e-3, 150e-3)
)
solver.add_circle(center=(0.0, 0.0), radius=25e-3, material=materials.PEC)
solver.add_pml(thickness=50e-3)
solver.add_nf2ff(distance="auto")
solver.mesh(resolution=(240, 240))
result = solver.solve(backend="auto")
print("Backward and forward scattering widths (m)", result.radar_cross_section([[-1, 0], [1, 0]]))

OUTPUT.mkdir(parents=True, exist_ok=True)
result.save(OUTPUT / "scattering.h5")
if "--show" in sys.argv:
    result.show()
