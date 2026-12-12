"""Finite-difference frequency-domain electromagnetic solvers.

Every solver follows the same workflow::

    import fdfd

    solver = fdfd.ModeSolver2D(frequency=100e9, x_range=(0, 10e-3), y_range=(0, 10e-3))
    solver.add_circle(center=(5e-3, 5e-3), radius=3e-3, material=fdfd.Material(name="core", epsilon=6))
    solver.mesh(resolution=(50, 50))
    result = solver.solve(num_modes=4)
    result.plot(mode=0)
    result.save("modes.h5")
    same = fdfd.load("modes.h5")

Units are SI and phasors use ``exp(+i*omega*t)``; see the conventions page of
the documentation.
"""

from .core import materials, shapes
from .core._modal import ModeIdentity, ModeTracking
from .core.constants import C0, EPSILON_0, MU_0, TIME_CONVENTION
from .core.errors import (
    BackendCapabilityError,
    ConfigurationError,
    FDFDError,
    GeometryError,
    NoResultError,
    PersistenceError,
    SolverError,
)
from .core.materials import GoodConductor, Material, SurfaceImpedance
from .core.plotting import plot_dispersion
from .core.pml import suggest_strength as suggest_pml_strength
from .core.resolution import suggest_resolution
from .core.results import (
    EigenfrequencyMode,
    FieldResult,
    FieldSamples,
    ModalResult,
    Mode,
    ModeResult,
    ModeSweep,
    PropagationMode,
    Result,
    ScatteringResult,
    SolveInfo,
    Sweep,
    load,
)
from .core.selection import ModeSelection
from .eigenfrequency import (
    EigenfrequencyModes,
    EigenfrequencySolver2D,
    EigenfrequencySolver3D,
    EigenfrequencySweep,
)
from .periodic import PeriodicModeSolver2D, PeriodicModeSolver3D
from .scattering import ScatteringSolver2D
from .waveguide import ModeSolver1D, ModeSolver2D

__version__ = "3.0.0"


def show(result, *, block=True):
    """Open a saved archive or a result object in the desktop viewer."""
    from .core.viewer import show as open_viewer

    return open_viewer(result, block=block)


__all__ = [
    "C0",
    "EPSILON_0",
    "MU_0",
    "TIME_CONVENTION",
    "BackendCapabilityError",
    "ConfigurationError",
    "EigenfrequencyMode",
    "EigenfrequencyModes",
    "EigenfrequencySolver2D",
    "EigenfrequencySolver3D",
    "EigenfrequencySweep",
    "FDFDError",
    "FieldResult",
    "FieldSamples",
    "GeometryError",
    "GoodConductor",
    "Material",
    "ModalResult",
    "Mode",
    "ModeIdentity",
    "ModeResult",
    "ModeSelection",
    "ModeSolver1D",
    "ModeSolver2D",
    "ModeSweep",
    "ModeTracking",
    "NoResultError",
    "PeriodicModeSolver2D",
    "PeriodicModeSolver3D",
    "PersistenceError",
    "PropagationMode",
    "Result",
    "ScatteringResult",
    "ScatteringSolver2D",
    "SolveInfo",
    "SolverError",
    "SurfaceImpedance",
    "Sweep",
    "load",
    "materials",
    "plot_dispersion",
    "shapes",
    "show",
    "suggest_pml_strength",
    "suggest_resolution",
]
