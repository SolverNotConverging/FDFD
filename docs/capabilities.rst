Solver capabilities
===================

.. list-table::
   :header-rows: 1
   :widths: 28 18 30 24

   * - Solver
     - Grid
     - Unknown
     - Sweep
   * - ModeSolver1D
     - x
     - TE and TM effective indices
     - Frequency
   * - ModeSolver2D
     - x, y
     - Vector effective indices
     - Frequency
   * - PeriodicModeSolver2D
     - x, z
     - TE and TM Bloch indices
     - Frequency
   * - PeriodicModeSolver3D
     - x, y, z
     - Vector Bloch indices
     - Frequency
   * - EigenfrequencySolver2D
     - x, z
     - TE and TM frequencies
     - Reduced wavevector
   * - EigenfrequencySolver3D
     - x, y, z
     - Vector frequencies
     - Reduced wavevector
   * - ScatteringSolver2D
     - x, y
     - Driven TE or TM fields
     - Frequency

All families support scalar and diagonal complex relative permittivity and
permeability, PEC objects and absorbing layers. The modal families also
support PMC. Surface impedance and good conductors are available in the
waveguide solvers. Scattering assumes a vacuum exterior. Eigenfrequency
problems require frequency-independent material tensors.

Propagation solvers work along z. Periodic propagation repeats the entire
z span. Eigenfrequency cells can pair any subset of the physical axes.
Absorbers apply only to unpaired faces.

Every solver supports the same :doc:`acceleration` choices and HDF5 loader.
Grid refinement is global. Doubling each axis multiplies the cell count by
four in 2D and eight in 3D. Sparse factors may grow much faster than the
cell count.
