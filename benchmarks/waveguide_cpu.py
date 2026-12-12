"""Wall-clock time for a warm four-mode solve on two dielectric guide grids."""

from statistics import median
from time import perf_counter

import numpy as np

import fdfd


def measure(cells, repeats=5):
    solver = fdfd.ModeSolver2D(frequency=25e9, x_range=0.012, y_range=0.01, boundary=fdfd.materials.PMC)
    solver.add_circle(center=(0.006, 0.005), radius=0.002, material=fdfd.Material(epsilon=4))
    solver.mesh(resolution=(cells, cells))
    options = dict(num_modes=4, backend="scipy", eigensolver_tolerance=1e-10)
    reference = solver.solve(**options)
    times = []
    errors = []
    for _ in range(repeats):
        start = perf_counter()
        modes = solver.solve(**options)
        times.append(perf_counter() - start)
        errors.append(max(modes.solve_info["residuals"]))
        np.testing.assert_allclose(modes.neff, reference.neff, atol=1e-9, rtol=1e-8)
    print(f"{cells} x {cells}   {median(times) * 1e3:.1f} ms median   max residual {max(errors):.3g}")
    print("neff", reference.neff)


if __name__ == "__main__":
    for size in (36, 64):
        measure(size)
