"""Solver-integrated branch identity for guided, Bloch and resonant modes."""

from dataclasses import dataclass, replace
from numbers import Integral
from typing import Literal

import numpy as np

from ._modal_match import advance, clusters, sectors
from ._modal_overlap import longitudinal_phase, samples, validate_reference
from .errors import ConfigurationError
from .validation import positive_real


@dataclass(frozen=True, slots=True, kw_only=True)
class ModeTracking:
    """Settings for tracking modes between adjacent samples.

    ``overlap_threshold`` is the minimum squared overlap. The relative
    ``degeneracy_tolerance`` controls which eigenvalues may form a subspace.
    Cartesian mirror symmetry diagnostics apply to 2D waveguides.
    ``phase_alignment`` affects the fields returned by ``branch_fields``.
    """

    overlap_threshold: float = 0.5
    degeneracy_tolerance: float | Literal["auto"] = "auto"
    symmetry: Literal["auto", "C1v", "C2v", "C4v"] | None = "auto"
    symmetry_tolerance: float = 0.25
    phase_alignment: bool = True

    def __post_init__(self):
        positive_real(self.overlap_threshold, "overlap_threshold")
        if self.overlap_threshold > 1:
            raise ConfigurationError("overlap_threshold must be in (0, 1].")
        if not (isinstance(self.degeneracy_tolerance, str) and self.degeneracy_tolerance == "auto"):
            positive_real(self.degeneracy_tolerance, "degeneracy_tolerance")
        if self.symmetry is not None and not (
            isinstance(self.symmetry, str) and self.symmetry in ("auto", "C1v", "C2v", "C4v")
        ):
            raise ConfigurationError("symmetry must be 'auto', None, 'C1v', 'C2v' or 'C4v'.")
        positive_real(self.symmetry_tolerance, "symmetry_tolerance")
        if not isinstance(self.phase_alignment, (bool, np.bool_)):
            raise ConfigurationError("phase_alignment must be boolean.")

    @property
    def gap(self):
        return 1e-4 if self.degeneracy_tolerance == "auto" else float(self.degeneracy_tolerance)


@dataclass(frozen=True, slots=True)
class ModeIdentity:
    """Read-only diagnostics of a native eigenvector's assignment to a branch."""

    status: str
    overlap: float | None
    subspace_overlap: float | None
    cluster_id: int | None
    cluster_size: int
    branch_ids: tuple[int, ...]
    phase: complex
    symmetry_irrep: str | None
    symmetry_partner: int | None
    symmetry_resolved: bool

    @classmethod
    def from_metadata(cls, meta):
        return cls(
            meta.get("tracking_status", "untracked"),
            meta.get("tracking_overlap"),
            meta.get("subspace_overlap"),
            meta.get("tracking_cluster"),
            meta.get("tracking_cluster_size", 1),
            tuple(meta.get("branch_ids", ())),
            meta.get("tracking_phase", 1 + 0j),
            meta.get("symmetry_irrep"),
            meta.get("symmetry_partner"),
            meta.get("symmetry_resolved", False),
        )


def _subspace(rows, keys):
    group = [i for i, row in enumerate(rows) if row["branch_ids"] == keys]
    if len(group) != len(keys) or any("field_coefficients" not in rows[i] for i in group):
        raise ConfigurationError("A transported field requires the complete subspace.")
    return group


def branch_fields(case, mode_id):
    """Return one aligned field, retaining a common envelope gauge across a zone cut."""
    if isinstance(mode_id, bool) or not isinstance(mode_id, Integral) or mode_id < 0:
        raise ConfigurationError("mode_id must be a nonnegative integer.")
    for i, row in enumerate(case.tracking):
        if row["mode_id"] == mode_id:
            return {name: values[..., i] * row["tracking_phase"] for name, values in case.fields.items()}
        keys = row["branch_ids"]
        if row["tracking_status"] == "subspace" and mode_id in keys:
            group = _subspace(case.tracking, keys)
            column = case.tracking[group[keys.index(mode_id)]]["field_coefficients"]
            fields = {}
            for name, values in case.fields.items():
                block = values[..., group]
                if case.family == "periodic":
                    block *= longitudinal_phase(case, name, case.beta[group] - case.beta[group[0]])
                fields[name] = block @ column
            return fields
    raise KeyError(mode_id)


def _restore(case, vectors, norms, config):
    """Reconstruct a tracked frame from an archive or the preceding sweep case."""
    ids = list(range(len(case)))
    pending = set()
    for i, row in enumerate(case.tracking):
        ids[i] = row["mode_id"]
        if row["tracking_status"] == "subspace":
            pending.add(row["branch_ids"])
        elif config.phase_alignment:
            vectors[:, i] *= row["tracking_phase"]
    for keys in pending:
        group = _subspace(case.tracking, keys)
        transform = np.column_stack([case.tracking[j]["field_coefficients"] for j in group])
        basis = (vectors[:, group] * norms[group]) @ transform
        lengths = np.linalg.norm(basis, axis=0)
        if np.any(lengths == 0):
            raise ConfigurationError("The reference subspace has lost rank.")
        vectors[:, group] = basis / lengths
        for j, key in zip(group, keys, strict=True):
            ids[j] = key
    present = [i for i in ids if i is not None]
    if len(set(present)) != len(present):
        raise ConfigurationError("reference has duplicate mode IDs.")
    next_id = max(case.metadata.get("next_mode_id", 0), max(present, default=-1) + 1)
    return (vectors, ids, sectors(case)), next_id


def _seed(cases, partitions, reference):
    if reference is None:
        # Minimize the number of tied pairs. Prefer a complete spectrum if
        # some frequencies lost modes during physical screening.
        return min(
            range(len(cases)),
            key=lambda i: (sum(len(g) * (len(g) - 1) for g in partitions[i]), -len(cases[i])),
        )
    validate_reference(reference, cases[0])
    if reference.family == "eigenfrequency":
        return min(
            range(len(cases)), key=lambda i: np.linalg.norm(np.subtract(cases[i].kpoint, reference.kpoint))
        )
    return min(range(len(cases)), key=lambda i: abs(cases[i].frequency - reference.frequency))


def track_cases(cases, tracking=False, reference=None):
    """Identify modes outwards from a resolved spectrum or the closest reference point."""
    cases = tuple(cases)
    if isinstance(tracking, ModeTracking):
        config = tracking
    elif isinstance(tracking, (bool, np.bool_)):
        if not tracking and reference is None:
            return cases
        config = ModeTracking()
    else:
        raise ConfigurationError("tracking must be a boolean or ModeTracking.")
    if not cases or any(not len(case) for case in cases):
        raise ConfigurationError("Tracking requires a nonempty mode set at each sample.")
    waveguide = cases[0].family == "waveguide" and len(cases[0].grid.axes) == 2
    if not waveguide and config.symmetry not in ("auto", None):
        raise ConfigurationError("Explicit symmetry groups require ModeSolver2D.")
    groups = [clusters(case, config.gap) for case in cases]
    seed = _seed(cases, groups, reference)
    results = list(cases)
    next_id = 0

    def step(index, state, ref_index, next_id):
        case = cases[index]
        prior = reference if ref_index is None else results[ref_index]
        if prior is not None and (state is None or prior.grid != case.grid):
            validate_reference(prior, case)
            state, counter = _restore(prior, *samples(prior, case), config)
            next_id = max(next_id, counter)
        vectors, norms = samples(case)
        rows, next_id = advance(state, case, vectors, norms, groups[index], config, next_id, ref_index)
        result = replace(case, tracking=rows)
        results[index] = result
        return _restore(result, vectors, norms, config)[0], next_id

    start, next_id = step(seed, None, None, next_id)
    for path in (range(seed + 1, len(cases)), range(seed - 1, -1, -1)):
        state, ref_index = start, seed
        for index in path:
            state, next_id = step(index, state, ref_index, next_id)
            ref_index = index
    return tuple(
        replace(
            result, metadata={**result.metadata, "next_mode_id": next_id, "degeneracy_tolerance": config.gap}
        )
        for result in results
    )


def track_case(case, tracking=False, reference=None):
    """Continue an individual solve from an optional solved or loaded mode set."""
    return track_cases((case,), tracking, reference)[0]
