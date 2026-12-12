"""Mirror labels on full-vector 2D waveguide modes, evaluated on the Yee lattice."""

import numpy as np

from ._modal_overlap import real_inner
from .errors import ConfigurationError


def _mirrors(case, requested):
    material = case.metadata.get("material_background")
    tensors = []
    if material is not None:
        tensors.extend((material["epsilon"], material["mu"], material["conductor"][None]))
        # Symmetric conductor footprints can still be different boundaries
        # (for example, PEC on the left and PMC on the right).
        objects = case.metadata.get("context", {}).get("objects", ())
        ids = case.metadata.get("material_ids")
        if objects and ids is not None and material["conductor"].any():
            kinds = {}
            labels = np.zeros(len(objects) + 1, dtype=int)
            for i, record in enumerate(objects, 1):
                medium = record["material"]
                if medium["type"] != "Material":
                    key = tuple(sorted((k, value) for k, value in medium.items() if k != "name"))
                    labels[i] = kinds.setdefault(key, len(kinds) + 1)
            tensors.append(labels[ids][None])
    else:
        # When no tensor samples are retained, use region IDs conservatively.
        ids = case.metadata.get("material_ids")
        if ids is not None:
            tensors.append(ids[None])

    def invariant(axis):
        return all(np.allclose(a, np.flip(a, axis=axis + 1), atol=1e-12, rtol=1e-10) for a in tensors)

    axes = [axis for axis in (0, 1) if invariant(axis)]
    square = case.grid.resolution[0] == case.grid.resolution[1] and np.isclose(
        *case.grid.spacing, rtol=1e-10, atol=0
    )
    diagonal = square and all(
        np.allclose(a, (a[[1, 0, 2]] if len(a) == 3 else a).swapaxes(1, 2), atol=1e-12, rtol=1e-10)
        for a in tensors
    )
    supported = {0: (), 1: ("C1v",), 2: ("C1v", "C2v", "C4v") if diagonal else ("C1v", "C2v")}[len(axes)]
    if requested == "auto":
        requested = supported[-1] if supported else None
    elif requested not in supported:
        raise ConfigurationError(f"The Yee grid and material tensors do not support symmetry={requested!r}.")
    return requested, axes


def _reflect(case, vectors, axis):
    """E transforms as a polar vector and H as an axial vector under reflection."""
    fields = {}
    offset = 0
    for name, field in case.fields.items():
        end = offset + int(np.prod(field.shape[:-1]))
        fields[name] = vectors[offset:end].reshape(field.shape)
        offset = end
    reflected = np.empty_like(vectors)
    offset = 0
    for name, field in fields.items():
        sign = -1 if name.startswith("H") else 1
        if axis == "diagonal":
            component = {"x": "y", "y": "x", "z": "z"}[name[1]]
            mirror = fields[name[0] + component].swapaxes(0, 1)
        else:
            if name[1] == "xy"[axis]:
                sign *= -1
            mirror = np.flip(field, axis=axis)
        end = offset + field.size // len(case)
        np.multiply(mirror, sign, out=reflected[offset:end].reshape(field.shape))
        offset = end
    return reflected


def _parity(vectors, reflected, tolerance):
    overlap = real_inner(vectors, reflected)
    return np.where(2 * (1 - abs(overlap)) <= tolerance**2, np.sign(overlap), 0).astype(int)


def _mirror_basis(q, transform, reflection):
    """Diagonalize the x mirror within an exact doublet, even partner first."""
    mirror = q.conj().T @ reflection @ transform
    parity, rotation = np.linalg.eigh((mirror + mirror.conj().T) / 2)
    if not np.allclose(parity, [-1, 1], rtol=1e-8):
        return None
    change = transform @ rotation[:, ::-1]
    for j, field in enumerate((q @ rotation[:, ::-1]).T):
        # Pick a stable pivot when several staggered samples share the peak.
        amplitude = abs(field)
        pivot = np.argmax(amplitude >= (1 - 1e-10) * amplitude.max())
        change[:, j] *= np.exp(-1j * np.angle(field[pivot]))
    return change


def label_mirrors(case, rows, vectors, groups, frames, config):
    """Label definite sectors without replacing a split eigenpair by a rotated combination."""
    group, axes = _mirrors(case, config.symmetry)
    rotations = {}
    if group is None:
        return rotations
    tol = config.symmetry_tolerance
    x = _reflect(case, vectors, axes[0])
    px = _parity(vectors, x, tol)
    if group != "C1v":
        y = _reflect(case, vectors, axes[1])
        py = _parity(vectors, y, tol)
    if group == "C4v":
        diagonal = _reflect(case, vectors, "diagonal")
        pd = _parity(vectors, diagonal, tol)
        odd = _parity(x, y, tol) == -1
        for number, partners in enumerate(groups):
            if len(partners) != 2 or not all(odd[partners]) or frames[number] is None:
                continue
            # A C4v doublet must retain both partners under both generators.
            q, transform = frames[number]
            block = np.column_stack((x[:, partners], diagonal[:, partners]))
            error = np.linalg.norm(block - q @ (q.conj().T @ block), axis=0)
            if max(error) <= tol:
                for j in partners:
                    rows[j].update(
                        symmetry_irrep="C4v:E1",
                        symmetry_partner=int(px[j]) or None,
                        symmetry_resolved=bool(px[j]),
                    )
                left, right = case.neff[partners]
                exact = abs(left - right) <= 64 * np.finfo(float).eps * max(1, abs(left), abs(right))
                if exact and not all(px[partners]):
                    change = _mirror_basis(q, transform, x[:, partners])
                    if change is not None:
                        rotations[number] = change
    for j, row in enumerate(rows):
        if not px[j] or row.get("tracking_status") == "rank_deficient":
            continue
        if group == "C1v":
            label = "A'" if px[j] > 0 else "A''"
        elif group == "C2v" and py[j]:
            label = {(1, 1): "A1", (-1, -1): "A2", (-1, 1): "B1", (1, -1): "B2"}[px[j], py[j]]
        elif group == "C4v" and px[j] == py[j] and pd[j]:
            label = {(1, 1): "A1", (-1, -1): "A2", (1, -1): "B1", (-1, 1): "B2"}[px[j], pd[j]]
        else:
            continue
        row.update(symmetry_irrep=f"{group}:{label}", symmetry_resolved=True)
    return rotations
