Following a mode
================

Use ``tracking=True`` in a waveguide, periodic or eigenfrequency solve or
sweep. The case keeps its native order, so adjacent eigenvalues and sampled
band gaps retain their usual meaning. A mode's ``rank`` starts at one within
that case. Its ``mode_id`` starts at zero and follows the field when the rank
changes. Driven scattering solutions have no branch identity.

Continuing through cutoff
-------------------------

This example follows the lowest TE mode of an empty 10 mm parallel-plate
guide. Its cutoff is close to 15 GHz. The forward solution decays towards
positive z below cutoff and carries power above cutoff.

.. code-block:: python

   import fdfd

   solver = fdfd.ModeSolver1D(
       frequency=16e9, x_range=(0, 10e-3), polarization="TE",
       boundary=fdfd.materials.PEC,
   )
   solver.mesh(resolution=64)
   sweep = solver.sweep(
       frequencies=[14e9, 15.5e9, 16e9], num_modes=1,
       neff_guess=0.2 - 0.2j, tracking=True,
   )
   for case, mode in zip(sweep, sweep.branch(0)):
       if mode is not None:
           print(case.frequency, mode.direction, mode.neff, mode.tracking.overlap)
   sweep.save("cutoff.h5")

For a full-vector ``ModeSolver2D`` guide, repeating ``solve(tracking=True)``
at the configured frequency also follows the modes after ``mesh()``. The
direction and symmetry settings must match. Geometry and boundary changes,
a sweep or an untracked solve at that frequency clear this reference.

A single saved or in-memory case can seed another solve. The reference
enables tracking automatically. For an untracked reference, IDs follow its
zero-based native indices. The solver family, axes and physical bounds must
match. A different mesh resolution is allowed.

.. code-block:: python

   previous = fdfd.load("cutoff.h5")[-1]
   solver.mesh(resolution=96)
   following = solver.solve(frequency=16.5e9, num_modes=1, reference=previous)
   print(following.by_id(0).tracking)
   ey = following.branch_fields(0)["Ey"]

On an eigenfrequency path, use the same controls with
``solver.sweep(kpoints=..., tracking=True)`` or
``solver.solve(kpoint=..., reference=case)``. The reference seeds the
nearest frequency or reduced wavevector. Without a reference, a sweep
starts at a well-separated spectrum and proceeds in both directions.

Reading the result
------------------

* ``case[i]`` returns native eigenvector i, indexed from zero.
* ``case.by_id(i)`` returns the resolved native eigenvector for branch i.
  Missing and ambiguous IDs raise ``KeyError``.
* ``sweep.branch(i)`` returns one mode per sample, with ``None`` at missing or
  ambiguous samples. An unmatched mode receives a fresh ID. Use smaller
  frequency or wavevector steps and request more modes if a branch vanishes
  at the edge of the search window.
* ``case.branch_fields(i)`` returns phase-aligned fields, including transported
  vectors through a degenerate span. Inspect ``fields.metadata["transported"]``
  before interpreting the samples as a single eigenvector. A linear
  combination of nearby roots need not solve the equations at one frequency.
* ``mode.tracking.status`` is ``untracked``, ``seed``, ``matched``, ``new``,
  ``subspace`` or ``rank_deficient``. Only the span has an identity in the
  ``subspace`` case. Its ``branch_ids`` name the transported fields. A
  rank-deficient span has no reliable continuation.

How the fields are compared
---------------------------

Propagation sweeps compare the original staggered samples of E and
free-space impedance times H. For periodic guides the overlap includes the
longitudinal propagation phase to follow a wave across a Brillouin-zone
boundary. Eigenfrequency sweeps compare the periodic envelope of the
primary field, which remains defined at zero frequency. In 2D this is Ey
for TE and Hy for TM. In 3D it is E for PEC and H for PMC. Nonperiodic
boundary nodes receive half the interior quadrature weight. The comparison
excludes PML samples and interpolates each component separately when
the grid changes.

.. code-block:: python

   controls = fdfd.ModeTracking(
       overlap_threshold=0.5,
       degeneracy_tolerance="auto",
       phase_alignment=True,
   )
   modes = solver.solve(num_modes=2, tracking=controls)

The solver maximizes the total squared overlap with a one-to-one assignment
within each polarization and propagation side. The default minimum squared
overlap is 0.5. Candidates form a cluster only if every pair lies within the
relative degeneracy window (automatically ``1e-4`` times the larger absolute
eigenvalue, with a scale floor of one). For unresolved mixtures, the minimum
squared principal cosine measures overlap of the spans. Unitary Procrustes
alignment transports the frame. Archives retain the coefficients needed to
resume from such a case. The native eigenvalues, fields and residuals remain
available unchanged.

Symmetry on a Yee grid
----------------------

``ModeSolver2D`` supports centred, Cartesian mirror symmetries up to
:math:`C_{4v}`. The automatic check uses the **discretized** material
tensors, conductor footprints and grid spacing. A circular profile on a
square Yee mesh can have at most fourfold rotational symmetry. Continuous
rotation and sixfold symmetry are unavailable on this lattice.

* ``symmetry="auto"`` checks for ``C4v``, ``C2v`` and ``C1v``. A rectangular
  mesh can support both coordinate mirrors (``C2v``), a single mirror
  (``C1v``), or neither. Fourfold symmetry requires a square mesh with equal
  spacing and a material distribution invariant under diagonal reflection,
  including the exchange of transverse tensor entries.
* ``fdfd.ModeTracking(symmetry="C4v")`` requires the symmetry and raises
  ``ConfigurationError`` if the grid or material layout breaks it.
  ``symmetry=None`` disables symmetry diagnostics.
* Inspect ``mode.tracking.symmetry_irrep``, ``symmetry_partner`` and
  ``symmetry_resolved``. A ``C4v:E1`` doublet requires a complete span
  invariant under the reflections. A mixed native basis can have a
  definite doublet label and indefinite mirror parity. If this happens at
  the start of an exactly degenerate pair, ``branch_fields`` uses the even
  and odd x-mirror combinations to seed the two branches. The default
  ``symmetry_tolerance=0.25`` bounds the normalized field mismatch.

Run the examples in ``examples/waveguide/`` with ``--show`` to inspect
``1d_anisotropic_pec_mode_crossing.py``, ``1d_parallel_plate_cutoff.py``,
``2d_degenerate_square_waveguide.py`` and ``2d_coplanar_waveguide.py``.
