"""Dimensionless Maxwell pencils on the primal and dual Yee lattices.

PEC walls place E on primal edges, PMC walls exchange E and H. Periodic
directions identify the end nodes in the discrete gradient and curl, never
in the physical field samples. Lengths are scaled by the longest box side.
"""

import numpy as np
from scipy import sparse

from ..core import materials, pml, yee
from ..core.constants import ETA_0
from ..core.errors import ConfigurationError
from ..core.grid import CellMaterials


class MaxwellGrid(CellMaterials):
    """Sample the material tensors on each component's own staggered grid."""

    def __init__(self, grid, periodic_axes, boundary):
        self.grid = grid
        self.axes = grid.axes
        self.periodic = periodic_axes
        self.length = max(hi - lo for lo, hi in grid.bounds)
        self.primary = "E" if boundary == materials.PEC else "H"
        self.dual = "H" if self.primary == "E" else "E"
        self._init_materials(grid.resolution)
        self.pec = np.zeros(grid.resolution, dtype=bool)
        self.pmc = np.zeros(grid.resolution, dtype=bool)
        self._differences = {}
        self._samples = {}
        self._coordinates = {}

    def add_pec(self, mask):
        self.pec |= mask

    def add_pmc(self, mask):
        self.pmc |= mask

    def update_component_materials(self):
        self._samples.clear()

    def stretched(self, profiles):
        """Apply a fixed stretch to a fresh copy of the original material grid."""
        result = MaxwellGrid(
            self.grid, self.periodic, materials.PEC if self.primary == "E" else materials.PMC
        )
        result.pec, result.pmc = self.pec, self.pmc
        stretch, mask = pml.stretches(
            profiles, axes=self.axes, ranges=self.grid.bounds, resolution=self.grid.resolution
        )
        factors = pml.tensor_factors(stretch, self.grid.resolution)
        for src, dst in zip(self.cell_tensors(), result.cell_tensors(), strict=True):
            for old, new, factor in zip(src, dst, factors, strict=True):
                np.multiply(old, factor, out=new)
        result.set_pml_cells(mask)
        return result

    def nodes(self, name):
        if name == "potential":
            return self.axes
        return tuple(a for a in self.axes if (a != name[1]) == (name[0] == self.primary))

    def coordinates(self, name):
        if name in self._coordinates:
            return self._coordinates[name]
        nodes = self.nodes(name)
        coordinates = tuple(
            lo + (np.arange(n + int(a in nodes and a not in self.periodic)) + (0 if a in nodes else 0.5)) * h
            for a, (lo, _), n, h in zip(
                self.axes, self.grid.bounds, self.grid.resolution, self.grid.spacing, strict=True
            )
        )
        for axis in coordinates:
            axis.setflags(write=False)
        self._coordinates[name] = coordinates
        return coordinates

    def _sample(self, name):
        """Material, PEC/PMC constraints and PML mask in Fortran order."""
        primal = name[0] == self.primary or name == "potential"
        wall, natural = (self.pec, self.pmc) if self.primary == "E" else (self.pmc, self.pec)
        if name == "potential":
            value = np.ones(self.grid.resolution)
        else:
            value = self.cell_tensors()[int(name[0] == "H")]["xyz".index(name[1])]
        # Only dielectric cells contribute to an edge mass at a natural
        # boundary. A single adjacent cell gives half the interior mass.
        value = np.where(natural, 0.0, value)
        occupied = wall
        layer = self._pml_cell_mask
        fraction = (~natural).astype(float)
        for axis in self.nodes(name):
            i, periodic = self.axes.index(axis), axis in self.periodic
            value = yee.node_average(value, i, periodic=periodic)
            occupied = yee.occupied_nodes(occupied, i, periodic=periodic)
            layer = yee.occupied_nodes(layer, i, periodic=periodic)
            fraction = yee.node_average(fraction, i, periodic=periodic)
            if not periodic and primal:
                np.moveaxis(occupied, i, 0)[[0, -1]] = True
        # The dual constitutive tensor is inverted in the stiffness. A
        # half-volume face contributes half of its physical inverse mass.
        weight = np.ones_like(value, dtype=float) if primal else fraction
        if not primal:
            np.divide(value, weight**2, out=value, where=weight > 0)
        return tuple(a.ravel(order="F") for a in (value, occupied | (fraction == 0), layer, weight))

    def sample(self, name):
        if name not in self._samples:
            self._samples[name] = self._sample(name)
        return self._samples[name]

    def tensors(self, names):
        tensors = [self.sample(name) for name in names]
        return tuple(np.concatenate(column) for column in zip(*tensors, strict=True))

    def difference(self, name, axis, point):
        i = self.axes.index(axis)
        shape = tuple(len(x) for x in self.coordinates(name))
        step = self.grid.spacing[i] / self.length
        key = (shape, i)
        reduced = point[self.periodic.index(axis)] if axis in self.periodic else None
        # Keep one stencil per lattice/axis, including repeated phases on a k-path.
        if key in self._differences and self._differences[key][0] == reduced:
            return self._differences[key][1]
        if reduced is not None:
            operator = yee.bloch_difference(shape, i, step, 2 * np.pi * reduced / (shape[i] * step))
        else:
            out = list(shape)
            out[i] -= 1
            operator = yee.difference(shape, tuple(out), i, step)
        self._differences[key] = (reduced, operator)
        return operator

    def curl(self, pol, point):
        """Return the curl mapping the chosen field to its complement."""
        p, q = self.primary, self.dual

        def d(component, axis):
            return self.difference(p + component, axis, point)

        if pol == "vector":
            curl = sparse.bmat(
                [
                    [None, -d("y", "z"), d("z", "y")],
                    [d("x", "z"), None, -d("z", "x")],
                    [-d("x", "y"), d("y", "x"), None],
                ],
                format="csr",
            )
            return tuple(p + a for a in "xyz"), tuple(q + a for a in "xyz"), curl
        if (pol == "TE") == (p == "E"):
            return (p + "y",), (q + "x", q + "z"), sparse.vstack([-d("y", "z"), d("y", "x")])
        curl = sparse.hstack([d("x", "z"), -d("z", "x")], format="csr")
        return (q + "y",), (p + "x", p + "z"), curl.conj().T.tocsr()

    def gradient(self, point, keep):
        """Use potentials vanishing on essential walls, fixing one gauge at Gamma."""
        grad = sparse.vstack([self.difference("potential", a, point) for a in "xyz"], format="csr")
        free = ~self.sample("potential")[1]
        grad = grad[keep][:, free]
        if len(self.periodic) == 3 and not (self.pec if self.primary == "E" else self.pmc).any():
            if is_gamma(point):
                return grad[:, 1:]
            if max(abs(k - round(k)) for k in point) < 1e-3:
                # A constant potential is nearly null close to Gamma. Replace
                # one column by its normalized gradient before factorization.
                constant = np.asarray(grad.sum(axis=1))
                norm = np.linalg.norm(constant)
                if norm:
                    return sparse.hstack([constant / norm, grad[:, 1:]], format="csr")
        return grad


def is_gamma(point):
    return all(abs(k - round(k)) < 1e-14 for k in point)


class Pencil:
    """Curl-curl system with the weak Gauss constraint for vector fields."""

    def __init__(self, kernel, pol, point):
        self.kernel = kernel
        self.names, self.other, curl = kernel.curl(pol, point)
        material, constrained, self.pml, _ = kernel.tensors(self.names)
        complement, masked, _, self.weight = kernel.tensors(self.other)
        self.keep = ~constrained
        if np.any(material[self.keep] == 0) or np.any(complement[~masked] == 0):
            raise ConfigurationError("Zero permittivity or permeability at an unconstrained Yee sample.")
        self.curl = curl[:, self.keep]
        self.inverse = yee.inverse_diag(complement, masked)
        self.mass = yee.diag(material[self.keep])
        self.stiffness = self.curl.conj().T @ self.inverse @ self.curl
        self.gauss = None
        self.gradient = None
        self.ndofs = self.mass.shape[0]
        if pol == "vector":
            gradient = kernel.gradient(point, self.keep)
            if gradient.shape[1]:
                self.gradient = gradient
                self.gauss = gradient.conj().T @ self.mass
                self.ndofs += gradient.shape[1]

    def matrices(self, device, sigma):
        """Build the pencil, giving cuDSS nonzero potential pivots by a row operation.

        The saddle-point pencil has a zero multiplier block. Add the gradient
        adjoint times the first block row to the second in both matrices.
        Since curl(grad)=0, the only new entries are a scalar Laplacian in A
        and a scaled Gauss constraint in B. Physical residuals are always
        evaluated against the unmodified stiffness and mass.
        """
        if self.gauss is None:
            return self.stiffness, self.mass
        laplacian = coupling = None
        if device in ("cuda", "hybrid"):
            scale = 1 / max(10.0, abs(sigma))
            coupling = scale * self.gauss
            laplacian = coupling @ self.gradient
        a = sparse.bmat(
            [
                [self.stiffness, self.mass @ self.gradient],
                [self.gauss, laplacian],
            ],
            format="csc",
        )
        b = sparse.bmat(
            [
                [self.mass, None],
                [coupling, sparse.csr_matrix((self.gauss.shape[0],) * 2)],
            ],
            format="csc",
        )
        return a, b

    def reconstruct(self, vector, wavenumber):
        """Recover the other physical field from Maxwell's first-order curl."""
        primary = np.zeros(self.keep.size, dtype=complex)
        primary[self.keep] = vector
        fraction = float(np.linalg.norm(primary[self.pml]) ** 2 / np.linalg.norm(primary) ** 2)
        factor = 1j / ETA_0 if self.names[0][0] == "E" else -1j * ETA_0
        secondary = self.inverse @ (self.curl @ vector)
        np.divide(secondary, self.weight, out=secondary, where=self.weight > 0)
        secondary *= factor / wavenumber if wavenumber else 0.0
        fields = {}
        for values, names in ((primary, self.names), (secondary, self.other)):
            start = 0
            for name in names:
                shape = tuple(len(x) for x in self.kernel.coordinates(name))
                end = start + int(np.prod(shape))
                fields[name] = values[start:end].reshape(shape, order="F")
                start = end
        return fields, fraction
