FDFD on Yee grids
=================

FDFD solves Maxwell problems on uniform, staggered grids. Choose a waveguide
or periodic solver for propagation at fixed frequency, an eigenfrequency
solver for resonances at fixed phase, or the scattering solver for a driven
plane wave or line source.

.. toctree::
   :maxdepth: 2
   :caption: Guide

   getting_started
   conventions
   capabilities
   mode_identity
   viewer
   acceleration
   benchmarks/cuda_vs_scipy

.. toctree::
   :maxdepth: 2
   :caption: Solvers

   solvers/waveguide
   solvers/periodic
   solvers/eigenfrequency
   solvers/scattering

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api
   changelog
