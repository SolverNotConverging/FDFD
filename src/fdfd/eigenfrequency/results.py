"""Complex resonances, k-point sweeps and sampled frequency gaps."""

from dataclasses import dataclass

import numpy as np

from ..core.errors import ConfigurationError
from ..core.results import ModalResult, ModalSweep


@dataclass(frozen=True, kw_only=True)
class EigenfrequencyModes(ModalResult):
    """Modes at a fixed Bloch phase. Frequencies are in Hz, kpoints in reciprocal units."""

    frequencies: np.ndarray
    kpoint: tuple
    periodic_axes: tuple
    pml_fractions: np.ndarray
    pml_frequency_changes: np.ndarray | None = None

    def __len__(self):
        return len(self.frequencies)


@dataclass(frozen=True)
class SampledGap:
    """A positive interval between two adjacent bands at the sampled wavevectors."""

    lower_frequency: float
    upper_frequency: float
    lower_kpoint: tuple
    upper_kpoint: tuple
    lower_band: int
    mesh_uncertainty: float | None = None
    mesh_resolved: bool | None = None

    @property
    def relative_width(self):
        """Gap width divided by the midpoint frequency."""
        return (
            2 * (self.upper_frequency - self.lower_frequency) / (self.upper_frequency + self.lower_frequency)
        )


@dataclass(frozen=True, kw_only=True)
class EigenfrequencySweep(ModalSweep):
    """Eigenfrequency cases in k-point order on a common Yee mesh."""

    lossless_bands: bool

    @property
    def frequencies(self):
        """Complex frequencies in Hz, shaped (points, modes) in native solver order."""
        return np.stack([case.frequencies for case in self.cases])

    @property
    def kpoints(self):
        """Reduced wavevectors in the order supplied to the sweep."""
        return tuple(case.kpoint for case in self.cases)

    def sampled_gaps(self):
        """Find adjacent band edges using frequency order, independent of tracked IDs.

        Gaps between unsampled wavevectors are not certified. Lower band numbers
        start at one. A refinement study at every point adds an estimate of
        the combined displacement of the two band edges.
        """
        if not self.lossless_bands:
            raise ConfigurationError("Sampled gaps require an untargeted sweep of a lossless cell.")
        bands = self.frequencies.real
        changes = [case.solve_info.get("mesh_frequency_changes") for case in self.cases]
        drift = None
        if all(change is not None for change in changes):
            drift = np.max(abs(np.asarray(changes).real), axis=0)
        converged = all(case.solve_info.get("mesh_converged") for case in self.cases)
        gaps = []
        for i in range(bands.shape[1] - 1):
            left, right = np.argmax(bands[:, i]), np.argmin(bands[:, i + 1])
            lo, hi = bands[left, i], bands[right, i + 1]
            if hi - lo <= 1e-12 * hi:
                continue
            uncertainty = None if drift is None else float(drift[i] + drift[i + 1])
            resolved = None if uncertainty is None else bool(converged and hi - lo > uncertainty)
            gaps.append(
                SampledGap(lo, hi, self[left].kpoint, self[right].kpoint, i + 1, uncertainty, resolved)
            )
        return tuple(gaps)
