CPU and CUDA backends
=====================

All solver families accept ``backend`` in ``solve`` and ``sweep``.
Inspect ``case.solve_info["backend"]`` and ``case.solve_info["method"]``
to see which implementation ran.

.. list-table::
   :header-rows: 1

   * - Backend
     - Solver path
   * - ``auto``
     - SciPy on small problems. At an estimated 50,000 modal unknowns or
       100,000 scattering cells, probe the hybrid backend and use it if available.
   * - ``scipy``
     - CPU SuperLU with ARPACK or refined Arnoldi for eigenproblems.
   * - ``cuda-hybrid``
     - cuDSS factors and GPU Arnoldi with small dense Ritz solves on the CPU.
   * - ``cuda-resident``
     - cuDSS and GPU Arnoldi with resident Ritz eigenvalue and singular value calculations.

Both CUDA options use cuDSS for driven problems. Unavailable explicit
backends raise ``BackendCapabilityError``. Automatic selection checks
runtime availability. Memory requirements depend on sparse fill. Reduce
the mesh size or select ``backend="scipy"`` if a factorization exceeds GPU
memory. These estimates are heuristics, so benchmark representative grids.

CPU and assembly
----------------

The SciPy path uses real factorization and real Arnoldi when the shifted
matrix and mass matrix are real. Lossy and Bloch problems retain complex
arithmetic when required. The sparse solve temporarily limits BLAS to one
thread to reduce overhead in short vector operations. The previous setting
is restored on return.

Material sampling separates midpoint counts along the axes of rectangular
objects. Propagation sweeps reuse the common grid and frequency-independent
material tensors. Impedance walls are evaluated at each frequency.
Scattering reuses factors across source changes on the same mesh,
polarization and backend.

Use ``eigensolver="refined"`` for clustered or poorly conditioned spectra.
On CPU, ``eigensolver="auto"`` uses ARPACK. The CUDA paths always use refined
Arnoldi. Check residuals on the original equations and repeat at a finer
resolution to assess discretization error.

Optional software
-----------------

Install one CUDA extra matching your NVIDIA runtime. The base package
requires neither CUDA nor a compiler.

.. code-block:: console

   python -m pip install -e ".[cuda13]"
   python -m fdfd info

Use ``.[cuda12]`` for CUDA 12. If discovery fails, point ``CUDSS_LIBRARY``
at the cuDSS shared library. Set ``FDFD_TEST_CUDA=1`` to include real-device
checks in pytest. CuPy compiles kernels on first use and needs a writable
cache directory.

A Cython build can accelerate CPU Gram-Schmidt and residual kernels in
the refined solver. Install Cython and setuptools, set
``FDFD_BUILD_CYTHON=1``, then run
``python -m pip install -e . --no-build-isolation``. The Python fallback
uses the same numerical algorithm.

See :doc:`benchmarks/cuda_vs_scipy` for historical GPU measurements.
Use ``python benchmarks/waveguide_cpu.py`` to time the current SciPy path.
