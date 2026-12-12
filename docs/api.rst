API reference
=============

Everything users need is importable from :mod:`fdfd`. Modules whose names
start with an underscore are internal.

Solvers
-------

.. autoclass:: fdfd.ModeSolver1D
   :inherited-members:
   :exclude-members: cell_tensors

.. autoclass:: fdfd.ModeSolver2D
   :inherited-members:

.. autoclass:: fdfd.PeriodicModeSolver2D
   :inherited-members:

.. autoclass:: fdfd.PeriodicModeSolver3D
   :inherited-members:

.. autoclass:: fdfd.EigenfrequencySolver2D
   :inherited-members:

.. autoclass:: fdfd.EigenfrequencySolver3D
   :inherited-members:

.. autoclass:: fdfd.ScatteringSolver2D
   :inherited-members:

Results
-------

.. autoclass:: fdfd.SolveInfo

.. autoclass:: fdfd.Result

.. autoclass:: fdfd.FieldResult

.. autoclass:: fdfd.FieldSamples

.. autoclass:: fdfd.ModalResult

.. autoclass:: fdfd.Mode

.. autoclass:: fdfd.PropagationMode

.. autoclass:: fdfd.EigenfrequencyMode

.. autoclass:: fdfd.ModeResult

.. autoclass:: fdfd.EigenfrequencyModes

.. autoclass:: fdfd.ScatteringResult

.. autoclass:: fdfd.Sweep

.. autoclass:: fdfd.ModeSweep
   :inherited-members:

.. autoclass:: fdfd.EigenfrequencySweep
   :inherited-members:

.. autofunction:: fdfd.load

.. autofunction:: fdfd.show

.. autoclass:: fdfd.core.grid.GridData

Selection and tracking
----------------------

.. autoclass:: fdfd.ModeSelection

.. autoclass:: fdfd.ModeTracking

.. autoclass:: fdfd.ModeIdentity

Materials
---------

.. autoclass:: fdfd.Material

.. autoclass:: fdfd.GoodConductor

.. autoclass:: fdfd.SurfaceImpedance

.. automodule:: fdfd.core.materials
   :members: PEC, PMC, vacuum, air, copper, aluminium, gold, silver, molybdenum, palladium, tungsten, zinc, RESISTIVITIES
   :no-index:

Shapes
------

.. automodule:: fdfd.core.shapes
   :members:
   :exclude-members: Shape

Utilities
---------

.. autofunction:: fdfd.plot_dispersion

.. autofunction:: fdfd.suggest_resolution

.. autofunction:: fdfd.suggest_pml_strength

Errors
------

.. automodule:: fdfd.core.errors
   :members:
