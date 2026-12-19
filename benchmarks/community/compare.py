"""Small-sector shot simulation. Each draw is a signed importance-sampled Hadamard test."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.linalg import expm
from scipy.sparse import csr_matrix, vstack

from clifford_qc.backends import SectorStatevectorBackend
from clifford_qc.selection import canonical_argmax
from clifford_qc.subspace.fermionic_generators import determinant_excitations
from clifford_qc.subspace.spin_packets import spin_squared_operator


@dataclass
class Space:
    sector: SectorStatevectorBackend
    csfs: np.ndarray
    gradients: csr_matrix
    rotations: list


@lru_cache(maxsize=6)
def spin_space(n, electrons, spin):
    """Lexicographic spin-projected determinants, with the reference first."""
    sector = SectorStatevectorBackend(n, electrons, spin)
    s2 = sector.operator(spin_squared_operator(n)).to_csr().toarray().real
    vals, vecs = np.linalg.eigh(s2)
    target = vecs[:, abs(vals - spin * (spin + 1)) < 1e-9]
    proj = target @ target.T
    occ = [q for q in range(n) if q // 2 < electrons // 2 + (1 - 2 * (q % 2)) * spin]
    index = sector.index_of("".join("1" if q in occ else "0" for q in range(n)))
    cols = []
    for j in [index, *range(sector.dimension)]:
        v = proj[:, j].copy()
        for _ in range(2):
            for col in cols:
                v -= (col @ v) * col
        if np.linalg.norm(v) > 1e-9:
            cols.append(v / np.linalg.norm(v))
    c = np.column_stack(cols)
    if not np.allclose(c @ c.T, proj, atol=1e-9) or abs(c[index, 0] - 1) > 1e-9:
        raise ValueError("incomplete spin basis or impure reference")
    matrices, rotations = [], []
    for g in determinant_excitations(n, occ):
        a = c.T @ (sector.operator(g.mv).to_csr().real @ c)
        a[abs(a) < 1e-12] = 0
        if not np.any(a[:, 0]):
            continue
        if not np.allclose(a, -a.T, atol=1e-10):
            raise ValueError("non-skew generator")
        matrices.append(csr_matrix(a))
        support = np.flatnonzero(np.any(a, axis=0))
        rotations.append((support, expm(np.pi / 4 * a[np.ix_(support, support)])))
    return Space(sector, c, vstack(matrices, format="csr"), rotations)


def prepare(instance):
    op = instance.operator
    space = spin_space(op.n, instance.electrons, instance.spin)
    matrix = space.sector.operator(op).to_csr().toarray()
    if np.max(abs(matrix.imag)) > 1e-10 or not np.allclose(matrix, matrix.T, atol=1e-10, rtol=0):
        raise ValueError("expected a real symmetric Hamiltonian")
    shift = op.terms.get(0, 0j).real
    matrix = matrix.real - shift * np.eye(len(matrix))
    c = space.csfs
    h = c.T @ matrix @ c
    ref = instance.reference - shift
    spin_min = float(np.linalg.eigvalsh(h)[0])
    ms_levels, ms_states = np.linalg.eigh(matrix)
    ms_min = float(ms_levels[0])
    s2 = space.sector.operator(spin_squared_operator(op.n)).to_csr().real
    ms_s2 = float(ms_states[:, 0] @ (s2 @ ms_states[:, 0]))
    # Some FeS CASCI values are the septet, the only other spin in M_S=2.
    expected = ms_min if instance.spin == 2 else spin_min
    if np.max(abs(matrix @ c - c @ h)) > 1e-8 or abs(expected - ref) > 1e-8:
        raise ValueError(f"{instance.name}: spin or CASCI mismatch")
    norm = sum(abs(v) for k, v in op.terms.items() if k)
    return (
        space,
        h,
        spin_min,
        norm,
        dict(
            ms_ground_s2=ms_s2,
            target_ha=spin_min + shift,
            ms_min_ha=ms_min + shift,
            target_minus_source_mha=1000 * (spin_min - ref),
            ms_minus_target_mha=1000 * (ms_min - spin_min),
        ),
    )


class Draws:
    """One fixed-budget stage. Quotient/remainder allocation spends every shot."""

    def __init__(self, count, budget, rng):
        self.left = count
        self.rng = rng
        self.rate, self.extra = divmod(budget, count) if rng is not None else (0, 0)
        if rng is not None and not self.rate:
            raise ValueError("not enough shots for stage")

    def __call__(self, exact, scale):
        self.left -= len(exact)
        if self.left < 0:
            raise ValueError("stage overspent")
        if self.rng is None:
            return exact
        shots = self.rate + (np.arange(len(exact)) < self.extra)
        self.extra = max(0, self.extra - len(exact))
        p = 0.5 + exact / (2 * scale)
        if np.any((p < -1e-10) | (p > 1 + 1e-10)):
            raise ValueError("invalid sampling bound")
        return scale * (2 * self.rng.binomial(shots, np.clip(p, 0, 1)) / shots - 1)


def acase_count(d, m):
    # All diagonals, then one new column against live candidates per addition.
    return d + (m - 1) * (2 * d - m) // 2


def acase(h, m, norm, draw, *, sci=False):
    """Orthogonal A-CASE two-by-two lowering or classical Epstein–Nesbet SCI."""
    d = len(h)
    cache = np.diag(draw(np.diag(h), norm))
    chosen = [0]
    live = np.ones(d, bool)
    live[0] = False
    for _ in range(1, m):
        j = chosen[-1]
        cache[j, live] = cache[live, j] = draw(h[j, live], norm)
        e, v = np.linalg.eigh(cache[np.ix_(chosen, chosen)])
        gap = np.diag(cache) - e[0]
        coupling = cache[:, chosen] @ v[:, 0]
        if sci:
            score = coupling**2 / np.maximum(abs(gap), 1e-10)
        else:
            score = np.hypot(gap / 2, coupling) - gap / 2
        k = canonical_argmax(np.flatnonzero(live), score.__getitem__)
        chosen.append(int(k))
        live[k] = False
    return chosen


def gcim(space, h, m, norm, draw):
    """ADAPT-GCIM with unused spin-projected SD generators and fixed pi/4 angle."""
    d = len(h)
    ref = np.eye(1, d)[0]
    cols = [ref]
    current = ref
    unused = list(range(len(space.rotations)))
    for step in range(m // 2):
        action = (space.gradients @ current).reshape(-1, d)
        gradient = 2 * (action[unused] @ (h @ current))
        # A is a contraction (a fermion excitation minus its adjoint).
        # <psi|H A|psi> can use a unitary dilation of A, or a signed
        # Pauli draw from the unprojected SD generator (one-norm one).
        sampled = draw(gradient, 2 * norm)
        picked = unused.pop(canonical_argmax(range(len(unused)), lambda i: abs(sampled[i])))
        support, rotation = space.rotations[picked]
        pair = np.column_stack((ref, current))
        pair[support] = rotation @ pair[support]
        current = pair[:, 1]
        if step:
            cols.append(pair[:, 0])
        cols.append(current)
    return np.column_stack(cols)


def final_energy(basis, h, norm, draw, *, orthogonal):
    m = basis.shape[1]
    i, j = np.triu_indices(m)
    reduced = basis.T @ h @ basis
    reduced[i, j] = reduced[j, i] = draw(reduced[i, j], norm)
    if orthogonal:
        return np.linalg.eigvalsh(reduced)[0]
    i, j = np.triu_indices(m, 1)
    overlap = basis.T @ basis
    overlap[i, j] = overlap[j, i] = draw(overlap[i, j], 1.0)
    np.fill_diagonal(overlap, 1.0)
    s, u = np.linalg.eigh(overlap)
    # Suppress overlap modes below a fixed shot-dependent noise floor.
    floor = 1e-9 if draw.rng is None else max(1e-9, 3 * np.sqrt(m / draw.rate))
    keep = s > floor
    if not keep.any():
        raise ValueError("no resolved overlap mode")
    w = u[:, keep] / np.sqrt(s[keep])
    return np.linalg.eigvalsh(w.T @ reduced @ w)[0]


def costs(space, m, arm):
    if arm == "acase":
        return acase_count(space.csfs.shape[1], m), m * (m + 1) // 2
    if arm != "gcim" or m % 2 or m // 2 > len(space.rotations):
        raise ValueError("invalid arm or GCIM size")
    k = m // 2
    return k * len(space.rotations) - k * (k - 1) // 2, m * m


def trial(space, h, m, norm, arm, budget=0, seed=None):
    rng = None if seed is None else np.random.default_rng(seed)
    counts = costs(space, m, arm)
    selection = Draws(counts[0], budget // 2, rng)
    final = Draws(counts[1], budget - budget // 2, rng)
    if arm == "acase":
        indices = acase(h, m, norm, selection)
        basis = np.eye(len(h))[:, indices]
    else:
        basis = gcim(space, h, m, norm, selection)
    energy = final_energy(basis, h, norm, final, orthogonal=arm == "acase")
    if selection.left or final.left:
        raise ValueError("unspent settings")
    return float(energy), int(np.any(abs(space.csfs @ basis) > 1e-10, axis=1).sum())
