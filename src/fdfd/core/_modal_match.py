"""One-to-one continuation and unitary transport of unresolved eigenspaces."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def sectors(case):
    """Separate polarizations and propagation sides while allowing cutoff."""
    if case.family == "eigenfrequency":
        return case.polarizations
    side = {"right-decaying": "forward", "left-decaying": "backward"}
    return tuple(
        (pol, side.get(direction, direction))
        for pol, direction in zip(case.polarizations, case.directions, strict=True)
    )


def clusters(case, tolerance):
    """Complete-link clusters prevent a chain of small gaps merging distinct roots."""
    values = case.frequencies if case.family == "eigenfrequency" else case.neff
    period = None
    if case.family == "periodic" and case.solve_info.get("brillouin_zone", "first") == "first":
        lo, hi = case.grid.bounds[-1]
        period = 2 * np.pi / (case.k0 * (hi - lo))

    def close(a, b):
        delta = a - b
        if period is not None:
            delta -= period * np.rint(delta.real / period)
        return abs(delta) <= tolerance * max(1.0, abs(a), abs(b))

    labels = sectors(case)
    groups = []
    for i, value in enumerate(values):
        for group in groups:
            if labels[i] == labels[group[0]] and all(close(value, values[j]) for j in group):
                group.append(i)
                break
        else:
            groups.append([i])
    return groups


def _frame(vectors):
    """Thin polar factor and change of coordinates, only for full-rank spans."""
    u, s, vh = np.linalg.svd(vectors, full_matrices=False)
    if len(s) < vectors.shape[1] or s[-1] <= 1e-8 * s[0]:
        return None
    return u @ vh, (vh.conj().T / s) @ vh


def _proposal(previous, eligible, frame):
    """Choose an unambiguous old span by projection, then compare principal angles."""
    basis, transform = frame
    count = basis.shape[1]
    indices = np.flatnonzero(eligible)
    if len(indices) < count:
        return None
    if len(indices) > count:
        projection = previous[:, indices].conj().T @ basis
        power = np.sum(abs(projection) ** 2, axis=1)
        order = np.argsort(-power, kind="stable")
        if power[order[count - 1]] - power[order[count]] < 1e-6:
            return None
        indices = np.sort(indices[order[:count]])
    old = _frame(previous[:, indices])
    if old is None:
        return None
    u, s, vh = np.linalg.svd(basis.conj().T @ old[0])
    return min(1.0, float(s[-1] ** 2)), indices, transform @ u @ vh


def _assign(scores, threshold):
    # A rejected edge must not prevent a different branch taking a valid match.
    weights = np.where(scores >= threshold, scores, 0.0)
    rows, cols = linear_sum_assignment(-weights)
    return {j: i for i, j in zip(rows, cols, strict=True) if weights[i, j] > 0}


def _resolved(scores, matches):
    """Near equal mixtures have no unique vector even if one overlap barely wins."""
    if len(scores) == 1:
        return bool(matches)
    return len(matches) == len(scores) and all(
        scores[i, j] > max(np.max(np.delete(scores[:, j], i)), np.max(np.delete(scores[i], j))) + 0.05
        for j, i in matches.items()
    )


def _subspans(scores, transform):
    """Separate independent overlap blocks inside a larger coincident spectrum."""
    count = len(scores)
    all_indices = np.arange(count)
    if count <= 2:
        return [(all_indices, all_indices)]
    # Keep every appreciable coupling. Only numerical zeros may separate
    # the components, since the frame transport must be block diagonal.
    edges = (scores > 1e-12) | (abs(transform.T) > 1e-10)
    remaining = np.ones(count, dtype=bool)
    blocks = []
    while remaining.any():
        left = np.array([remaining.argmax()])
        while True:
            right = np.flatnonzero(edges[left].any(axis=0))
            connected = np.flatnonzero(edges[:, right].any(axis=1))
            if not right.size or (connected.size == left.size and right.size != left.size):
                return [(all_indices, all_indices)]
            if connected.size == left.size:
                break
            left = connected
        blocks.append((left, right))
        remaining[left] = False
    return blocks


def _transport(rows, group, keys, transform, norms):
    # Convert unitary transport from quadrature-normalized vectors back to
    # the original field amplitudes. Only small coefficients need archiving.
    coefficients = transform / norms[group, None]
    coefficients /= np.linalg.norm(coefficients, axis=0)
    for j, column in zip(group, coefficients.T, strict=True):
        rows[j].update(mode_id=None, tracking_status="subspace", branch_ids=keys, field_coefficients=column)


def advance(previous, case, vectors, norms, groups, config, next_id, reference_index):
    """Attach branch identities without changing the native eigenpairs or spectral rank."""
    rows = [dict() for _ in range(len(case))]
    frames = {}
    for number, group in enumerate(groups):
        if len(group) > 1:
            frames[number] = _frame(vectors[:, group])
        for j in group:
            rows[j].update(
                tracking_cluster=number,
                tracking_cluster_size=len(group),
                tracking_phase=1 + 0j,
                tracking_overlap=None,
                subspace_overlap=None,
                reference_case=reference_index,
            )
            if norms[j] == 0 or (len(group) > 1 and frames[number] is None):
                rows[j].update(mode_id=None, tracking_status="rank_deficient")
    rotations = {}
    if case.family == "waveguide" and len(case.grid.axes) == 2 and config.symmetry is not None:
        from ._modal_symmetry import label_mirrors

        rotations = label_mirrors(case, rows, vectors, groups, frames, config)
    if previous is not None:
        old, ids, labels = previous
        inner = old.conj().T @ vectors
        current = sectors(case)
        allowed = np.array(
            [
                [key is not None and left == right for right in current]
                for left, key in zip(labels, ids, strict=True)
            ]
        )
        scores = np.where(allowed, np.minimum(1.0, abs(inner) ** 2), 0.0)
        scores[:, norms == 0] = 0
        proposals = []
        for number, frame in frames.items():
            group = groups[number]
            if frame is None:
                scores[:, group] = 0
                continue
            match = _proposal(old, allowed[:, group[0]], frame)
            if match is not None and match[0] >= config.overlap_threshold:
                proposals.append((*match, group))
        reserved = set()
        links = {}
        for score, indices, transform, group in sorted(proposals, key=lambda p: -p[0]):
            if reserved.intersection(indices):
                continue
            reserved.update(indices)
            local = scores[np.ix_(indices, group)]
            for left, right in _subspans(local, transform):
                block = local[np.ix_(left, right)]
                matches = _assign(block, config.overlap_threshold)
                if rows[group[0]]["tracking_cluster"] not in rotations and _resolved(block, matches):
                    links.update({group[right[j]]: indices[left[i]] for j, i in matches.items()})
                else:
                    active = [group[j] for j in right]
                    keys = tuple(ids[indices[i]] for i in left)
                    _transport(rows, active, keys, transform[np.ix_(right, left)], norms)
            for j in group:
                rows[j]["subspace_overlap"] = score
            scores[indices, :] = 0
            scores[:, group] = 0
        links.update(_assign(scores, config.overlap_threshold))
        for j, i in links.items():
            rows[j].update(
                mode_id=ids[i],
                tracking_status="matched",
                tracking_overlap=min(1.0, float(abs(inner[i, j]) ** 2)),
            )
            if config.phase_alignment:
                rows[j]["tracking_phase"] = complex(np.exp(-1j * np.angle(inner[i, j])))
    for row in rows:
        if "mode_id" not in row:
            row.update(mode_id=next_id, tracking_status="seed" if previous is None else "new")
            next_id += 1
    for number, group in enumerate(groups):
        keys = tuple(rows[j]["mode_id"] for j in group if rows[j]["mode_id"] is not None)
        if number in rotations and all(rows[j]["tracking_status"] in ("seed", "new") for j in group):
            _transport(rows, group, keys, rotations[number], norms)
        for j in group:
            rows[j].setdefault("branch_ids", keys)
    return tuple(rows), next_id
