Getting started
===============

Install from a checkout with ``python -m pip install -e .`` or
``python -m pip install -e ".[viewer]"`` for interactive viewing.
Run ``python -m fdfd info`` to inspect the environment.

A first mode
------------

.. code-block:: python

   import fdfd

   solver = fdfd.ModeSolver2D(frequency=10e9, x_range=22.86e-3, y_range=10.16e-3)
   solver.mesh(resolution=(48, 24))
   modes = solver.solve(num_modes=1)
   print(modes[0].neff, modes[0].residual)
   modes.plot(component="Ey", quantity="magnitude").savefig("mode.png")
   modes.save("guide.h5")

The default PEC box supports the fundamental rectangular-guide mode.
``modes[0].neff.real`` should be close to 0.755. Every field component
has its own coordinates. For example, ``modes[0].fields["Ey"]`` has
49 by 24 samples at these settings.

Geometry and resolution
-----------------------

A scalar domain length covers zero to that value in metres.
Use a pair to translate the domain. Add geometry with the solver's
convenience methods or pass a shape from ``fdfd.shapes`` to
``add_geometry``. Geometry edits invalidate solved data.

.. code-block:: python

   insert = solver.add_rectangle(
       name="insert", x_range=(9e-3, 14e-3), y_range=(0, 10.16e-3),
       material=fdfd.Material(name="glass", epsilon=2.25 - 0.01j),
   )
   solver.mesh("Fine")
   loaded = solver.solve(num_modes=2)
   solver.remove(geometry=insert)

Select one sizing method. ``resolution`` sets the exact cell counts,
``max_element_size`` bounds all cell widths, and a named preset such as
``"Normal"`` or ``"Fine"`` estimates a uniform grid. Presets span
``"Extremely coarse"`` through ``"Extremely fine"``. At a prescribed
frequency they use the largest material index and a minimum cell count.
An eigenfrequency problem has no prescribed wavelength, so its presets
use the minimum count alone. Use explicit counts when thin features need
more cells. Check convergence with at least two grids.

Continuation and archives
-------------------------

.. code-block:: python

   sweep = solver.sweep(frequencies=[9e9, 10e9, 11e9], num_modes=1, tracking=True)
   sweep.save("sweep.h5")
   same = fdfd.load("sweep.h5")
   same.plot_dispersion().savefig("dispersion.png")
   same.plot(case=1, mode=0, component="Ey").savefig("middle.png")
   next_case = solver.solve(frequency=11.5e9, num_modes=1, reference=same[-1])

Modal sweeps use ``frequencies`` for propagation problems and ``kpoints``
for resonances. See :doc:`mode_identity` for tracking through crossings.
The configured frequency stays fixed when using an override. Inspect the
latest result with ``solver.result`` or call ``solver.save(path)``.
``fdfd inspect sweep.h5`` reads the archive header and case count.
``fdfd view sweep.h5`` opens the :doc:`viewer`.
