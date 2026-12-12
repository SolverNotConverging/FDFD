# Benchmarks

Use these scripts for accuracy and performance checks outside the test suite. Saved results go under `outputs/` next to the script.

## CPU waveguide timing

Run `python benchmarks/waveguide_cpu.py` to measure a four-mode SciPy
solve on 36 by 36 and 64 by 64 grids. One warm-up precedes each series.
Geometry and meshing are excluded. The script reports times, effective
indices and maximum backward error.

On an Intel Core i9-13900H running Windows and Python 3.14, the median
of five timed solves after warm-up was as follows. Both runs used the
same dielectric circle, PMC walls, 25 GHz and a tolerance of 1e-10.

| Grid | 2.1.2 (432878e) | 3.0.0 |
|---|---:|---:|
| 36 × 36 | 96.0 ms | 25.2 ms |
| 64 × 64 | 654.4 ms | 105.6 ms |

The four effective indices agreed to eight decimal places on both grids.
These timings apply to this real-valued problem and depend on BLAS, thread
settings and hardware. Loss and PML require complex arithmetic.

## CUDA versus SciPy modal solvers

The historical [RTX 4070 Laptop / i9 CUDA versus SciPy benchmark](../docs/benchmarks/cuda_vs_scipy.rst)
contains project-specific results, plots, timing boundaries and downloadable data.

The joint harness and reproduction commands are documented on that page.
The library itself has no FEM runtime dependency.

## Accuracy

Rectangular PEC waveguide, TE10 against the analytical propagation constant:

```sh
python benchmarks/analytical/rectangular_waveguide_modes.py --check
```

Periodic leaky-wave cell against stored first-order FEM results at 18, 20 and
22 GHz (no FEM installation needed):

```sh
python benchmarks/periodic/leaky_wave_fem_reference.py --check
python benchmarks/periodic/leaky_wave_fem_reference.py --case slab --frequencies 20e9 --check
python benchmarks/periodic/leaky_wave_fem_reference.py --frequencies 20e9 --grids 1000x320 2000x640 --check
```

The default grid resolves the 50 µm PEC patch; the finer grid takes longer.
The FEM mesh sizes and the remaining discretization differences are described
in the periodic solver documentation (`docs/solvers/periodic.rst`).

## Refined Arnoldi kernels

Compare the compiled Cython kernels with the Python ones (build them with
`FDFD_BUILD_CYTHON=1`, see `docs/acceleration.rst`):

```sh
python benchmarks/periodic_eigensolver/benchmark_mgs.py
python benchmarks/periodic_eigensolver/benchmark_end_to_end.py
```
