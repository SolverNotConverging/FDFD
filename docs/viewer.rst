Viewing fields and sweeps
=========================

Install the optional desktop viewer from the repository root with
``python -m pip install -e ".[viewer]"``. The same Qt and PyVista window opens
a freshly solved case, a sweep or a saved HDF5 archive. Static plots only
need the base installation.

.. code-block:: python

   import fdfd

   solver = fdfd.ModeSolver2D(
       frequency=65e9, x_range=(-6e-3, 6e-3), y_range=(-4e-3, 4e-3)
   )
   solver.add_rectangle(
       name="core", x_range=(-2e-3, 2e-3), y_range=(-1e-3, 1e-3),
       material=fdfd.Material(name="ceramic", epsilon=4)
   )
   solver.mesh(resolution=(72, 48))
   modes = solver.solve(num_modes=3)
   modes.save("guide.h5")
   modes.show()                    # equivalently, fdfd.show("guide.h5")

Select **Mode** 1, **Component** Ey and **Quantity** magnitude. The
second mode of this guide has an effective index of approximately 1.655.
The image below shows the viewer's field layer with **Mesh** and
**Material** enabled.

.. image:: _static/waveguide_viewer.png
   :alt: Electric field magnitude in the dielectric core at 65 GHz, with the Yee mesh visible.

Inspecting a field
------------------

* **Case** selects a frequency or a reduced wavevector in a sweep.
  **Mode** uses the same zero-based index as ``modes[i]``.
* **Component** offers full E and H vectors and individual Cartesian
  components. Vectors are averaged to cell centres to align the staggered
  samples. Cartesian components retain their own Yee coordinates.
  In a 3D cell, choose **Volume** to rotate the field, or select **xy**,
  **xz** or **yz** and move the slider to the nearest sample plane.
* **Quantity** includes real, imaginary and magnitude views. A Cartesian
  component also has a phase map in radians. For real or imaginary fields,
  use **Phase** in degrees or **Animate phase** to follow a cycle.
  For periodic modes, **Physical Bloch field** includes the propagation
  factor measured from the start of the cell. Clear it to inspect the
  envelope. Animation enables the physical field.
* **Mesh** shows the Yee cell edges. **Material** marks regions using the
  material at each cell centre. The overlay shows the geometry and does
  not encode subpixel averages or the PML stretch.
* **Lock colour scale** holds the range for each component and quantity
  while switching modes or cases. **Reset view** fits the current geometry.
  **Solve details** reports the backend, residuals and any refinement or
  branch diagnostics.
* **Probe / line cut** takes a snapshot of the displayed quantity and phase.
  Enter coordinates in metres. **Probe start** returns the nearest sample
  and **Plot line** evaluates a straight segment. **Save CSV** records the
  distance, requested and sampled coordinates, offset and value. A slice
  uses its two in-plane coordinates. Select **Volume** to probe in 3D.

Following a branch
------------------

.. code-block:: python

   sweep = solver.sweep(frequencies=[64e9, 65e9, 66e9], num_modes=3, tracking=True)
   sweep.plot_dispersion().savefig("dispersion.png", dpi=160)
   sweep.show()

With tracking enabled, changing **Case** follows the selected branch ID
when available. The mode number can change. The viewer displays
phase-aligned fields and identifies a transported field inside an unresolved
subspace. Use ``case[i].fields`` to inspect the native eigenvector and
``case.branch_fields(branch_id)`` to retrieve the continuous field.

Select **Dispersion** to compare the real and imaginary effective indices.
A cross marks an unresolved sample. The real-index line breaks at a
first-zone wrap. Untracked propagation sweeps default to unconnected
samples. For eigenfrequency sweeps, **Band diagram** plots the real
frequencies in wavevector order and shades gaps between sampled lossless
bands. A gap on the sampled path can close at unsampled wavevectors.

For scattering, choose **Total**, **Incident** or **Scattered** E or H.
The longitudinal scalar is Ez for TM and Hz for TE. **RCS** displays
the bistatic scattering width in metres for plane waves.
**Frequency sweep** compares these angular patterns, or shows linear
solve residuals for a line-source sweep.

Static figures
--------------

Use a detached Matplotlib figure for batch processing without a desktop.
For 3D fields, ``plane`` defaults to ``"xy"`` and ``position`` to the centre of
the perpendicular axis in metres.

.. code-block:: python

   case = fdfd.load("guide.h5")
   figure = case.plot(mode=1, component="Ey", quantity="magnitude", mesh=True, material=True)
   figure.savefig("ey.png", dpi=180)
