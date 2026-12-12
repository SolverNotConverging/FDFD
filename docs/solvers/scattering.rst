Plane-wave and line-source scattering
=====================================

:class:`~fdfd.ScatteringSolver2D` models a target invariant in z in a vacuum
background. TE has longitudinal Hz and transverse Ex, Ey. TM has longitudinal
Ez and transverse Hx, Hy. The default plane wave travels along +x with unit
amplitude of the longitudinal field at the coordinate origin.

.. code-block:: python

   import fdfd

   solver = fdfd.ScatteringSolver2D(
       frequency=3e9, x_range=(-0.15, 0.15), y_range=(-0.15, 0.15),
       polarization="TE", direction=(1, 0),
   )
   solver.add_circle(
       center=(0, 0), radius=0.02, name="rod",
       material=fdfd.Material(name="dielectric", epsilon=2.25),
   )
   solver.add_pml(thickness="auto")
   solver.add_nf2ff(distance="auto")
   solver.mesh("Fine")
   case = solver.solve(backend="auto")
   print(case.radar_cross_section([[-1, 0], [1, 0]]))
   case.plot(component="RCS").savefig("width.png")
   case.save("cylinder.h5")

Use a PEC object for a perfect conductor. A dielectric can have scalar or
diagonal complex tensors. Place all targets strictly within the vacuum box
and leave room for the source and the absorbing layer. Geometry lengths
are in metres. The x and y extents include the absorber.

Fields and sources
------------------

The kernel solves the scalar Yee equation with a total-field/scattered-field
interface. For plane waves, it chooses a wavenumber on the discrete
dispersion curve in the requested direction. This avoids a spurious
scattered field even for oblique incidence on an empty lattice.

``case.fields`` and ``case.total_fields`` give total fields throughout the
grid. ``case.scattered_fields`` and ``case.incident_fields`` give the
individual contributions. Use ``case.field_coordinates["Hz"]`` for the
two axes of ``case.fields["Hz"][..., 0]`` in TE. The PML and outer-wall
samples are computational values. Interpret fields in the physical region.

Change a source on the same mesh to reuse the factorization. A plane wave
takes an angle in degrees from +x. A line source takes a position in metres
and uses the outgoing Hankel function of the second kind. The optional
``inset`` places the total-field boundary that many metres inside every
outer face.

.. code-block:: python

   solver.set_source(angle=45, amplitude=2)
   oblique = solver.solve()
   solver.set_source(kind="point", location=(-0.06, 0.01), inset=0.05)
   line = solver.solve()
   line.plot(component="Scattered H", quantity="magnitude").savefig("line.png")

Scattering width
----------------

For plane waves, ``radar_cross_section(directions)`` returns the 2D bistatic
scattering width in metres. It accepts nonzero x-y direction vectors.
``case.rcs(angles)`` takes observation angles in radians. Both use an
outward normal difference and midpoint quadrature on a closed rectangular
vacuum contour. The width is the far-field limit of
``2 pi r |u_scattered / u_incident|²`` for the longitudinal field.
The near-to-far transformation requires vacuum clearance around the target.

By default the absorber occupies one third of a vacuum wavelength, capped
at one fifth of the shortest domain span. The automatic contour and
total-field interface lie halfway between that layer and the nearest
target extent. A numeric ``add_nf2ff(distance=...)`` sets the inset from
the absorber's inner face for a uniform PML. Allow several cells on both
sides and compare different contour positions when checking accuracy.

Use ``solver.sweep(frequencies=[2.8e9, 3e9, 3.2e9])`` for a frequency scan.
With plane-wave incidence, ``max_refinements`` enables uniform refinement
until the relative change of the width at 72 azimuths meets
``adaptive_tolerance`` or the budget runs out. Inspect
``case.solve_info["rcs_relative_change"]``. For curved conductors the
staircase approximation can dominate this error. Repeat the calculation
with a finer grid and a larger vacuum region.
