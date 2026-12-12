Waveguide modes
===============

Use :class:`~fdfd.ModeSolver1D` for a slab layered along x and
:class:`~fdfd.ModeSolver2D` for full-vector modes on an x-y cross-section.
Both solve for propagation along z at a specified frequency in hertz.
The default outer boundary is PEC. Choose ``boundary=fdfd.materials.PMC``
for a magnetic wall or add a PML to truncate an open region.

Solving a rectangular guide
---------------------------

.. code-block:: python

   import fdfd

   solver = fdfd.ModeSolver2D(
       frequency=10e9, x_range=22.86e-3, y_range=10.16e-3,
       boundary=fdfd.materials.PEC,
   )
   solver.mesh(resolution=(46, 20))
   modes = solver.solve(num_modes=1, neff_guess=0.75, tracking=True)
   te10 = modes[0]
   print(te10.neff, te10.beta, te10.alpha)
   print(modes.solve_info["residuals"])
   modes.save("wr90.h5")
   modes.plot(mode=0, component="Ey", quantity="magnitude").savefig("wr90.png")

The lowest mode of this air-filled guide has an effective index near 0.755.
Its propagation constant is :math:`\beta = k_0 n_{\rm eff}` in rad/m.
With :math:`\exp(+i\omega t-i\beta z)`, the forward field attenuation
:math:`\alpha = -\operatorname{Im}\beta` is in Np/m. Multiply by 8.686
for dB/m.

For a slab, set ``polarization="TE"`` (Ey, Hx, Hz) or ``"TM"`` (Hy, Ex, Ez)
on ``ModeSolver1D``. The default ``"both"`` searches both polarizations and
returns up to ``num_modes`` in total. Add layers with ``solver.add_layer``.
For a 2D cross-section, use ``add_rectangle``, ``add_circle``, ``add_polygon``
or ``add_geometry`` for a Boolean shape.

.. figure:: ../_static/waveguide_viewer.png
   :alt: Magnitude of Ey in a rectangular dielectric core with material and Yee mesh overlays.

   A rectangular dielectric guide at 65 GHz. See :doc:`../viewer` for the
   geometry and interactive field controls.

Selecting modes and following a branch
---------------------------------------

With ``neff_guess=None``, the default forward search starts just above the
largest bulk material index, :math:`1.01\max_{i,j}|\sqrt{\varepsilon_i\mu_j}|`.
Use a complex target such as ``neff_guess=-0.5j`` to find evanescent modes.
The forward candidates are ordered by decreasing real effective index.
Use ``direction="backward"`` for the reverse solutions or ``"all"`` for
both directions. ``fdfd.ModeSelection(propagating_only=True)`` excludes
evanescent modes when passed as ``selection=``.

To sweep on a common mesh, specify increasing frequencies. A previous
mode set supplied as ``reference`` activates tracking. Start without a
reference by passing ``tracking=True``.

.. code-block:: python

   sweep = solver.sweep(
       frequencies=[9e9, 10e9, 11e9], num_modes=1,
       neff_guess=0.75, reference=fdfd.load("wr90.h5"),
   )
   for mode in sweep.branch(0):
       if mode is not None:
           print(mode.frequency, mode.neff, mode.tracking.overlap)
   sweep.plot_dispersion().savefig("dispersion.png")

Use ``case.by_id(i)`` to find a resolved native mode and
``case.branch_fields(i)`` for the continuous field through a degenerate
span. A square Yee grid supports mirror labels up to ``C4v``. The symmetry
check includes the discretized material tensors. See :doc:`../mode_identity`
and ``examples/waveguide/2d_degenerate_square_waveguide.py``.

To model open sides, call ``solver.add_pml(thickness=..., direction="x+")``
before meshing. Leave physical air between a dielectric guide and the PML.
Inspect ``mode.pml_fraction`` and ``modes.solve_info["pml_growth"]`` and check
that the propagation constants remain stable when the air region and layer
thickness change. See ``examples/waveguide/2d_coplanar_waveguide.py``.

Formulation
-----------

The kernel normalizes lengths by :math:`k_0` and uses the auxiliary magnetic
field :math:`\tilde H = -i\eta_0 H`. The public result contains physical E
and H components in SI units with an arbitrary overall amplitude. Write
:math:`n=n_{\rm eff}`. With :math:`\partial_z \to -i\beta`, the reduced
transverse operator has eigenvalue :math:`\lambda = -n^2`.

**1D.** The difference operator :math:`D_{eh}` maps node samples to cell
samples. In the bulk, :math:`D_{he} = -D_{eh}^H` maps back to the nodes.
The material matrices are diagonal and sampled at each field component.
The TE and TM operators act on :math:`E_y` and :math:`\tilde H_y`, respectively.

.. math::

   \begin{aligned}
   A_{\rm TE} &= -\mu_{xx}\left(D_{he}\,\mu_{zz}^{-1} D_{eh} + \varepsilon_{yy}\right),\\
   A_{\rm TM} &= -\varepsilon_{xx}\left(D_{eh}\,\varepsilon_{zz}^{-1} D_{he} + \mu_{yy}\right).
   \end{aligned}

The other components follow from

.. math::

   \begin{aligned}
   \tilde H_x &= i n\,\mu_{xx}^{-1}E_y, &\tilde H_z &= \mu_{zz}^{-1}D_{eh}E_y,\\
   E_x &= i n\,\varepsilon_{xx}^{-1}\tilde H_y, &E_z &= \varepsilon_{zz}^{-1}D_{he}\tilde H_y .
   \end{aligned}

**2D.** Eliminating :math:`E_z` and :math:`H_z` gives blocks with
:math:`P\,\tilde h_t = i n\,e_t` and :math:`Q\,e_t = i n\,\tilde h_t`, so
:math:`PQ\,e_t = -n^2 e_t` for :math:`e_t = (E_x, E_y)`. Then
:math:`\tilde h_t = Q e_t/(in)`,
:math:`E_z = \varepsilon_{zz}^{-1}(D_{H_y\to E_z}\tilde H_y - D_{H_x\to E_z}\tilde H_x)` and
:math:`\tilde H_z = \mu_{zz}^{-1}(D_{E_y\to H_z}E_y - D_{E_x\to H_z}E_x)`.
Reconstructing the transverse magnetic field becomes singular at cutoff.
The solver screens out candidates with nonfinite fields. Sample both sides
of cutoff to follow the transition to a decaying solution.

**Conductors.** PEC removes the tangential-E samples on and inside the
conductor footprint and the collocated normal H. PMC is the dual. Inverses
of :math:`\varepsilon_{zz}`, :math:`\mu_{zz}` are taken only on free samples,
and constrained rows and columns are removed before the eigensolve.

**Surface impedance.** Metals (:class:`~fdfd.GoodConductor`, e.g.
``materials.copper``) and :class:`~fdfd.SurfaceImpedance` exclude the
conductor interior and impose :math:`\mathbf E_t = Z_s\,\hat n\times\mathbf H`
on its exposed faces. Each Ampère row touching a face is replaced by its
integral over the retained part of the dual cell. The surface current adds
:math:`L/(i\omega\varepsilon_0 A Z_s)` to the row's permittivity, where
:math:`L` is the exposed face length inside the dual cell of retained area
:math:`A`. Corner rows sum the contributions of each face. The interface-normal
permeability is sampled from the retained cell only. The result does not
depend on the opaque wall thickness. Keep impedance faces clear of PEC/PMC
constraints and PMLs. See ``examples/waveguide/2d_rectangular_waveguide.py``
for a copper frame.

**Fields and checks.** Constrained samples are zero. Each component has its
own Yee lattice. Pair ``te10.fields["Ey"]`` with ``te10.fields.coordinates["Ey"]``.
The arrays in ``modes.fields`` have an additional final mode axis.
``modes.solve_info["residuals"]`` reports eigenpair backward errors and
``modes.solve_info["field_residuals"]`` checks the reconstructed field equations.

Accuracy
--------

The default ``max_refinements=0`` uses one fixed mesh. A positive budget
doubles the cell counts at each refinement and compares the effective
indices against ``adaptive_tolerance``. Inspect ``solve_info["refinement_history"]``
and ``solve_info["mesh_converged"]``. A sweep refines at the highest
frequency and uses that mesh for all cases.

Run the analytical TE10 benchmark to compare the computed effective index
with :math:`\sqrt{1-(\pi/(k_0 w))^2}` for a PEC guide of width :math:`w`.

.. code-block:: shell

   python benchmarks/analytical/rectangular_waveguide_modes.py --check
