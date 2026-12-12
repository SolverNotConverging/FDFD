Conventions and diagnostics
===========================

Units and phasors
-----------------

Lengths are in metres, frequencies in hertz and propagation constants in
radians per metre. Field samples use SI electric and magnetic units.
The phasor convention is ``exp(+i omega t)``. A passive dielectric has
negative imaginary relative permittivity. A resonance with positive
imaginary frequency decays in time.

A propagating field varies as ``exp(-i beta z)`` with ``beta = k0 neff``.
The attenuation constant ``alpha = -Im(beta)`` is in Np/m. Periodic
propagation stores the periodic envelope. In the first Brillouin zone,
group direction and phase advance can have different signs. The solver
uses longitudinal power and decay to select directions.

For eigenfrequency problems, ``kpoint`` is in reciprocal-lattice units in
the order of ``periodic_axes``. Advancing by one period multiplies the
physical field by ``exp(-2 pi i kpoint)`` along that axis. These cases store
physical fields. Tracking removes the corresponding Bloch phase when
comparing wavevectors.

Staggering and materials
------------------------

Electric component Ec uses cell centres along axis c and nodes along the
other axes. Magnetic component Hc uses the dual lattice. An axis with N
cells has N+1 nodes unless the two ends are paired. A periodic grid stores
only one copy of each paired sample.

``case.fields[name]`` holds the full array with a final solution axis.
``case[i].fields[name]`` selects one mode. Use ``case.field_coordinates[name]``
for the corresponding coordinate vectors. Transverse components can have
different shapes. Interpolate to common points before combining them.
Modal eigenvectors have arbitrary overall amplitude and phase. Only
relative field amplitudes within one mode are physically meaningful
without normalization.

The mesh samples dielectric fractions with midpoint quadrature controlled
by ``subpixels``. Later dielectric objects take precedence where they overlap.
Conductors constrain whole cells selected by their centre and override
dielectric values there. A conductor that covers no cell centre raises a
geometry error. Refine the grid to preserve thin walls.

Modes and accuracy
------------------

Index modes, plot selections and sweep cases from zero. ``mode.rank``
starts at one. ``mode.mode_id`` denotes identity across solves when
tracking is enabled. See :doc:`mode_identity`.

``case.solve_info`` records the backend, numerical method and residuals.
Propagation uses the normwise backward error of the eigenpair. Resonances
also check the Maxwell equations and 3D Gauss constraint. Scattering uses
the relative linear-system residual. A small residual measures the accuracy
of a discrete solve. Check grid resolution, material interfaces and PML
sensitivity separately. ``mesh_converged`` is unknown when no comparison
was made.
