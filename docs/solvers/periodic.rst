Periodic (Bloch) modes
======================

Use :class:`~fdfd.PeriodicModeSolver2D` for an x-z cell invariant in y
or :class:`~fdfd.PeriodicModeSolver3D` for a full x-y-z cell. Both find the
complex propagation constant along z at a specified frequency. The z range
spans one period. To prescribe the Bloch phase and solve for frequency,
see :doc:`eigenfrequency`.

Periodically loaded slab
------------------------

.. code-block:: python

   import fdfd

   solver = fdfd.PeriodicModeSolver2D(
       frequency=20e9, x_range=10e-3, z_range=8e-3,
       polarization="TM", boundary=fdfd.materials.PEC,
   )
   solver.add_rectangle(
       x_range=(0, 1.27e-3), z_range=(0, 8e-3),
       material=fdfd.Material(name="substrate", epsilon=10.2),
   )
   solver.add_rectangle(
       x_range=(1.27e-3, 1.37e-3), z_range=(1e-3, 2e-3),
       material=fdfd.materials.PEC, name="patch",
   )
   solver.add_pml(thickness=2.5e-3, direction="x+")
   solver.mesh(resolution=(100, 80))
   options = dict(num_modes=4, neff_guess=0, eigensolver_tolerance=1e-9, ncv=36)
   modes = solver.solve(tracking=True, **options)
   for mode in modes:
       print(mode.neff, mode.direction, mode.alpha, mode.pml_fraction)
   modes.save("slab.h5")

The example uses a 100 µm thick PEC patch. A conductor must cover at least
one cell centre. Refine the grid to resolve thinner conductors. Both solvers
accept PEC or PMC transverse walls through ``boundary=``. The PML can
occupy either end of x, and also y in 3D. The z faces remain periodic.

The 2D TE unknowns are Hx and Ey, with Hz reconstructed. TM uses Ex and
Hy, with Ez reconstructed. The default ``polarization="both"`` searches
both spectra. The 3D solver uses all four transverse components.

Selecting and tracking Bloch modes
-----------------------------------

The search returns up to ``num_modes`` candidates nearest ``neff_guess``
after physical screening. The default target uses 1.01 times the largest
bulk material index. A target near zero is useful for a leaky branch near
broadside. For difficult 3D cells, try ``eigensolver="refined"`` and see
:doc:`../acceleration`.

With period :math:`a`, the default first-zone representation places
:math:`\operatorname{Re}\beta` in :math:`[-\pi/a,\pi/a)`. The sign of
the folded index alone cannot identify the propagation direction. The
default ``direction="forward"`` selects positive longitudinal power and
modes decaying towards positive z. Use ``"backward"`` for the reverse
solutions or ``"all"`` to include both members of a reciprocal pair.
To target another spatial harmonic, pass
``selection=fdfd.ModeSelection(brillouin_zone="extended")``.

.. code-block:: python

   sweep = solver.sweep(
       frequencies=[19.8e9, 20e9, 20.2e9],
       reference=fdfd.load("slab.h5"), **options,
   )
   for mode in sweep.branch(0):
       if mode is not None:
           print(mode.frequency, mode.neff, mode.tracking.overlap)
   sweep.plot_dispersion().savefig("slab.png")

The reference starts tracking at the closest sampled frequency. To seed
a sweep directly, set ``tracking=True``. The overlap includes the propagation
phase so that a branch can wrap through the zone boundary. See
:doc:`../mode_identity` for degenerate spans and remeshing, and :doc:`../viewer`
for switching between the envelope and physical Bloch field.

Inspect ``modes.solve_info["pml_fraction"]`` and
``modes.solve_info["pml_growth"]``. By default, candidates with a PML field
fraction above 0.5 or an outer-to-inner tangential RMS ratio above 1.1 are
excluded. Use ``ModeSelection`` to adjust these thresholds. Check the
attenuation against PML thickness, clearance and grid spacing. A
small eigenpair backward error measures accuracy for the discrete system.
The solver raises :class:`~fdfd.SolverError` when that error exceeds
``max(1e-8, 100 * eigensolver_tolerance)``.

Formulation
-----------

Fields are written as :math:`\mathbf F(\mathbf r) e^{-\gamma(z-z_0)}`
with periodic envelope :math:`\mathbf F`, :math:`\gamma=i\beta` and
:math:`z_0` the lower z bound. The stored samples are SI field envelopes.
When the solver folds :math:`\beta` by a reciprocal vector :math:`G`, it
multiplies the envelope by :math:`e^{iG(z-z_0)}` at each component's Yee
coordinates to preserve the physical wave.

The longitudinal Maxwell equations eliminate Ez and Hz. For example,
:math:`E_z = \frac{-i}{\omega\varepsilon_0}\varepsilon_{zz}^{-1}(D_x H_y - D_y H_x)`.
On the periodic z lattice the transverse curl equations become the pencil

.. math::

   A\,v = \gamma\,B\,v,

where :math:`A` contains the periodic z differences and the transverse terms,
and :math:`B` averages in z to place the :math:`\gamma` term on
the same half-cell as the difference. This averaging operator can be
singular for an even number of cells. The solver applies
Arnoldi to :math:`(A-\sigma B)^{-1}B` with :math:`\sigma = i k_0 n_{\rm target}`
and maps each Ritz value :math:`\theta` back with
:math:`\gamma = \sigma + 1/\theta`. Equation rows are
ordered like the unknowns so the same mask removes constrained rows and
columns. Finally :math:`n_{\rm eff} = -i\gamma/k_0`.

Ex, Ey and Hz lie on z nodes :math:`z_0 + j\,\Delta z`. Ez, Hx and Hy lie
on z centres. Materials, conductor footprints and ``field_coordinates`` follow
these locations, including the periodic seam.

Comparison with FEM
-------------------

The 2D benchmark in ``benchmarks/periodic/leaky_wave_fem_reference.py``
uses the slab above with a **50 µm** PEC patch from 1.27 to 1.32 mm in x
and 1 to 2 mm in z. The PML has order 3 and strength 5. The following
recorded comparisons use first-order FEM reference meshes. The four
roots nearest :math:`n_{\rm eff}=0` were matched by minimum total complex
distance, including both propagation directions.

.. list-table::
   :header-rows: 1

   * - Geometry
     - Frequency (GHz)
     - FDFD cells (x, z)
     - FEM max. edge (µm)
     - Max. complex-neff difference
   * - Antenna
     - 18
     - 1000, 320
     - 100
     - 2.19%
   * - Antenna
     - 20
     - 1000, 320
     - 50
     - 2.05%
   * - Antenna
     - 20
     - 2000, 640
     - 50
     - 1.39%
   * - Antenna
     - 22
     - 1000, 320
     - 100
     - 1.12%
   * - Slab without patch
     - 20
     - 1000, 320
     - 100
     - 0.88%

At 20 GHz the nearest reciprocal pair is :math:`\pm(0.0145459 + 0.0932326i)`
in FEM and :math:`\pm(0.0149422 + 0.0944872i)` on the finer FDFD grid. Both
meshes still affect these values. Refining the FEM edge from 350 to 50 µm
moves its root from :math:`0.013886 + 0.090630i` to
:math:`0.014546 + 0.093233i`. The more distant pair carries appreciable PML
energy. To compare the discrete spectra, the benchmark uses the extended
zone, requests both directions and disables PML screening.

Run these checks from the repository root using the stored reference
values. The second command removes the patch. All three run without an
FEM installation.

.. code-block:: shell

   python benchmarks/periodic/leaky_wave_fem_reference.py --check
   python benchmarks/periodic/leaky_wave_fem_reference.py --case slab --frequencies 20e9 --check
   python benchmarks/periodic/leaky_wave_fem_reference.py --frequencies 20e9 --grids 1000x320 2000x640 --check
