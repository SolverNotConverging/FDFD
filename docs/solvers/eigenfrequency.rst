Cavities and Bloch eigenfrequencies
===================================

Use :class:`~fdfd.EigenfrequencySolver2D` or
:class:`~fdfd.EigenfrequencySolver3D` to find complex frequencies at a
specified Bloch phase. For a prescribed frequency and an unknown propagation
constant, see :doc:`periodic`.

Closed cavities
---------------

The exterior wall defaults to PEC. Choose ``boundary=fdfd.materials.PMC``
for a magnetic wall. Both solvers accept scalar or diagonal complex bulk
materials and internal PEC or PMC objects. The material tensors must be
frequency independent for this linear eigenproblem.

.. code-block:: python

   import fdfd

   cavity = fdfd.EigenfrequencySolver3D(
       x_range=0.10, y_range=0.04, z_range=0.08,
       background_material=fdfd.Material(name="dielectric", epsilon=(1.5-0.015j)**2),
   )
   cavity.mesh(max_element_size=0.01)
   modes = cavity.solve(num_modes=1, backend="auto")
   print(modes[0].frequency, modes[0].quality_factor)
   print(modes.solve_info["mode_diagnostics"])
   modes.save("cavity.h5")
   modes.plot(mode=0, component="Ey", plane="xz").savefig("Ey.png")

For this dielectric the total Q is 50. The positive imaginary part of the
frequency gives decay under the time convention :math:`e^{+i\omega t}`.
Frequencies are in hertz. An untargeted solve selects the lowest modes.
To focus on a higher resonance, pass ``target_frequency`` in hertz.

In 2D the plane is x-z and the scalar unknown is Ey for ``polarization="TE"``
or Hy for ``"TM"``. The default ``"both"`` combines the two spectra before
selecting ``num_modes`` entries. Check ``modes[i].polarization`` to tell
them apart. The 3D vector system uses a nodal potential to impose the
discrete Gauss constraint and suppress curl-free gradient modes. The solver
checks the physical curl-curl residual and, in 3D, the Gauss residual.
The residual reported by ``mode.residual`` is the normwise backward error.

Electric and magnetic components occupy staggered Yee locations. Use
``mode.fields["Ey"]`` with ``mode.fields.coordinates["Ey"]`` for a single
mode. Each component of ``modes.fields`` has a final mode axis. The fields
have arbitrary normalization. At a static Bloch mode only the primary field
is defined, so the complementary field is zero and Q is undefined.

Bloch bands
-----------

Pair the faces of any axis through ``periodic_axes`` at construction. A
reduced coordinate of 0.5 gives a phase advance of :math:`\pi` across one
period. Coordinate order follows ``periodic_axes``. For example,
``kpoint=(0.5, 0)`` below is equivalent to
``phase_rad={"x": np.pi, "z": 0}``. A phase advance :math:`\phi` multiplies
the physical field at the positive face by :math:`e^{-i\phi}`. Periodic
axes omit the duplicate positive endpoint. An omitted k-point selects Gamma.

.. code-block:: python

   import numpy as np
   import fdfd

   a = 10e-3
   solver = fdfd.EigenfrequencySolver2D(
       x_range=(-a/2, a/2), z_range=(-a/2, a/2),
       periodic_axes=("x", "z"), polarization="TE",
   )
   solver.add_circle(center=(0, 0), radius=0.2*a,
                     material=fdfd.Material(name="rod", epsilon=8.9))
   solver.mesh(resolution=(20, 20))
   points = [(k, 0) for k in np.linspace(0, 0.5, 11)]
   sweep = solver.sweep(kpoints=points, num_modes=4, tracking=True)
   sweep.plot_dispersion().savefig("bands.png")
   sweep.save("sweep.h5")
   for gap in sweep.sampled_gaps():
       print(gap.lower_band, gap.lower_frequency, gap.upper_frequency)

With tracking enabled, each step compares the periodic envelopes of the
primary fields. These remain defined through the static mode at Gamma.
Use ``sweep[i].by_id(key)`` for a resolved branch and
``sweep[i].branch_fields(key)`` for the transported field in a degenerate
subspace. For a sequence of individual solves, pass a previous case as
``reference=``. Saved cases also work, for example
``reference=fdfd.load("sweep.h5")[-1]``.

The viewer and dispersion plot follow branch IDs. The array
``sweep.frequencies`` has shape (points, modes) in the native solver order.
``sampled_gaps()`` uses frequency order and requires an untargeted, lossless
sweep. Gap band numbers start at one. A gap along a path can close between
samples, at another wavevector, or in the other polarization. For a full
2D gap study sample the interior of the Brillouin zone and both polarizations.

Mesh and PML checks
-------------------

Use ``max_refinements`` to compare frequencies and physical field overlaps
while doubling the resolution along each axis. The default budget is zero.
A sweep with ``refinement_policy="first"`` and a positive budget checks the
first point once and shares that refined grid across the path. Use
``refinement_policy="all"`` to compare all points on successive meshes.
Inspect ``case.solve_info["mesh_converged"]`` and, when available,
``mesh_frequency_changes`` and ``mesh_field_overlaps``. When all points
have estimates, each gap records the sum of the two bands' largest absolute
edge shifts in ``mesh_uncertainty``. A gap is mesh resolved if its width
exceeds this estimate and all points converged.

For radiation loss, add a PML on unpaired faces before meshing. For
example, ``solver.add_pml(direction="z", thickness=0.18)`` places layers
inside both z faces of a cell with nonperiodic z. Continue the exterior
medium through the PML. Default and maximum-size meshes provide at least
four cells along the normal of each absorbing layer. Check this resolution
yourself when specifying a preset or explicit cell counts.
Automatic stretch strength uses a real ``target_frequency`` and a nominal
vacuum round-trip reflection of :math:`10^{-6}`. An explicit positive
``sigma_max`` fixes the dimensionless stretch.

By default the solver repeats the calculation with a 35% stronger stretch.
It matches the physical fields outside the PML and screens both complex
frequency and linewidth changes using ``pml_tolerance``. Each accepted mode
reports ``pml_fraction``, the fraction of the squared primary field samples
in the PML, and ``pml_frequency_change`` in hertz. If the change obscures
the linewidth, Q is NaN. Use ``check_pml=False`` to inspect unfiltered poles.

Run the scripts in ``examples/eigenfrequency/`` for a square rod lattice,
a rectangular cell refinement study, a radiating slab, a lossy PEC cavity
and a 3D Bragg stack. Add ``--show`` for the interactive viewer.
