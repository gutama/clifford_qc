"""Spin-constrained pilot estimates and matched molecular graph banks."""
from __future__ import annotations

import hashlib
import json

import numpy as np
from scipy.sparse.linalg import spsolve

from benchmarks.check_h2o_naive_baseline import exact_bank, pauli_operator
from benchmarks.h2o_gate_transfer import solve_words
from benchmarks.h2o_pooled_design import Bank, DECL, ROOT, old, setup
from benchmarks.h2o_sector_split import restrictions, sector_basis

SYSTEMS = ("water", "h4", "lih")
PILOTS = ("assigned", "pooled", "projected")
ARMS = ("assigned", "projected", "adjacent")


def blocks(n):
    """Main block followed by alpha loss/gain and beta loss/gain."""
    if n not in (8, 10):
        raise ValueError("unsupported bank")
    m = n//2-2
    return [sector_basis(n, m+a, m+b) for a, b in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))]


def lih():
    path = ROOT/"benchmarks/configs/phase19_banks/lih.json"
    src = json.loads(path.read_bytes())
    assert (src["n_qubits"], src["n_electrons"], src["mapping"], src["ms2"]) == (8, 4, "jw", 0)
    occ = src["reference_occupied_spin_orbitals"]
    hf = sum(1 << (7-q) for q in occ)
    terms = [(int(w), float.fromhex(c)) for w, c in src["coefficients_hex"]]
    h = pauli_operator(8, terms)
    basis = blocks(8)[0]
    others = sorted((int(b) for b in basis if b != hf), key=lambda b: (-abs(h[b, hf]), b))
    indices = [hf]+others[:6]
    assert abs(h[indices[-1], hf]) > 1e-12
    small = h[np.ix_(indices, indices)]
    root = float(np.linalg.eigvalsh(small)[0])
    ground = float(np.linalg.eigvalsh(h[np.ix_(basis, basis)])[0])
    packets = [dict(masks=[i], real_coefficients=[1.]) for i in indices[1:]]
    data = dict(n_qubits=8, reference_occupied=occ, spin_ordering="interleaved",
                hamiltonian_terms=[[w, c, 0.] for w, c in terms], packets=packets,
                basis_sha256=hashlib.sha256(json.dumps(indices).encode()).hexdigest())
    return data, (np.eye(7), small, root, ground, hf)


def prepare(name, dest):
    if name == "water":
        return setup(dest)[0]
    if name not in SYSTEMS:
        raise ValueError(name)
    sys_id = "h4_stretched" if name == "h4" else "lih"
    d = dict(DECL, system=dict(DECL["system"], id=sys_id))
    if name == "lih":
        declared, exact = lih()
    else:
        declared = json.loads((ROOT/d["system"]["source"]).read_bytes())["systems"][sys_id]
        exact = exact_bank(d)
    bank = Bank.__new__(Bank)
    bank.initialize(old.compile_bank(d, declared, exact))
    return bank


def designs(bank):
    bases = blocks(bank.n)
    return [restrictions(bank.words, bank.n, group) for group in (bases[:1], bases)]


def project(a, counts, totals):
    """Weighted projection onto range(A.T), with independent flip-mask blocks."""
    if np.any(counts <= 0):
        raise ValueError("missing pilot word")
    lhs = (a.multiply(counts) @ a.T).tocsc()
    q = a.T @ spsolve(lhs, a @ totals)
    if not np.isfinite(q).all() or np.max(np.abs(a @ (counts*q-totals))) > 1e-6:
        raise ArithmeticError("invalid pilot projection")
    return q


def directions(bank, h, cal, a):
    means = cal.means(h)
    assigned = means[bank.group, bank.mask]*bank.sgn
    g = np.repeat(np.arange(len(bank.idx)), bank.sizes)
    index = np.concatenate(bank.idx)
    y = means[g, np.concatenate(bank.masks)]*np.concatenate(bank.sign)
    n = h.sum(axis=1)[g]
    counts = np.bincount(index, weights=n)
    totals = np.bincount(index, weights=n*y)
    projected = project(a, counts, totals)
    return [solve_words(bank, q)[1:] for q in (assigned, totals/counts, projected)]
