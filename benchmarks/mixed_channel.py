"""Mixed-input register calibration, learned components and randomized ZZ noise."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from benchmarks.h2o_pooled_design import walsh
from benchmarks.noisy_readout_product import _propagate

DEVICE = Path(__file__).with_name("configs")/"guadalupe_marginals.json"
ANGLE = .08


def bits(n):
    return (np.arange(1 << n)[:, None] >> np.arange(n-1, -1, -1)) & 1


def device(n):
    src = json.loads(DEVICE.read_bytes())
    return tuple(np.array(src[f"prob_meas{x}_prep{1-x}"][:n]) for x in (1, 0))


def channel(a, b, correlated):
    """Output-by-input matrix on one ordered connected component."""
    n = len(a)
    x = bits(n)
    flips = x[:, None, :] ^ x[None, :, :]
    p = np.where(x, b, a)
    factors = np.where(flips, p, 1-p)
    mat = factors.prod(2)
    if correlated:
        for k in range(n-1):
            strength = np.array([.0004, .0012, .0016, .002])[2*x[:, k]+x[:, k+1]]
            sign = 1-2*(flips[:, :, k] ^ flips[:, :, k+1])
            other = np.delete(factors, [k, k+1], axis=2).prod(2)
            mat += strength*sign*other
    assert mat.min() >= 0 and np.allclose(mat.sum(0), 1.)
    return mat


def apply(rows, blocks, *, inverse=False):
    """Tensor product channel on distributions, or inverse dual on scores."""
    n = rows.shape[1].bit_length()-1
    for sites, mat in blocks:
        order = [0]+[1+q for q in range(n) if q not in sites]+[1+q for q in sites]
        shape = (len(rows),)+(2,)*n
        u = rows.reshape(shape).transpose(order).reshape(-1, len(mat))
        v = u @ (np.linalg.inv(mat) if inverse else mat.T)
        rows = v.reshape(shape).transpose(np.argsort(order)).reshape(rows.shape)
    return rows


def register(blocks, n, loss, rng):
    """Rows are intended inputs. At most one occupied site is lost."""
    x = bits(n)
    states = np.diag(1-loss*x.sum(1))
    i, q = np.nonzero(x)
    states[i, i ^ (1 << (n-1-q))] = loss
    law = apply(states, blocks)
    counts, rem = divmod(320000, len(x))
    hist = np.array([rng.multinomial(counts+int(k < rem), row) for k, row in enumerate(law)])
    assert hist.sum() == 320000
    return hist


def xor_law(conditional):
    """Distribution of measurement error after uniformly random pre-readout X."""
    x = np.arange(len(conditional))
    return conditional[x[:, None], x[:, None] ^ x].mean(0)


def discover(p):
    """All pairs compete without layout information. Use flip indicators."""
    x = bits(len(p).bit_length()-1)
    n = x.shape[1]
    flip = xor_law(p)
    mu = flip @ x
    cov = (x.T*flip) @ x-np.outer(mu, mu)
    groups = [{q} for q in range(n)]
    edges = []
    candidates = sorted(combinations(range(n), 2), key=lambda ij: -cov[ij])
    for i, j in candidates:
        if cov[i, j] <= .00052:
            break
        g, h = [next(v for v in groups if q in v) for q in (i, j)]
        if g != h and len(g | h) <= 3:
            groups.remove(h)
            g.update(h)
            edges.append([i, j])
    return [sorted(g) for g in groups], edges, cov[np.triu_indices(n, 1)]


def columns(p, groups):
    n = len(p).bit_length()-1
    x = bits(n)
    result = []
    for g in groups:
        i = x[:, g] @ (1 << np.arange(len(g)-1, -1, -1))
        select = np.eye(1 << len(g))[i]
        mat = (select.T @ (p @ select)).T
        mat /= mat.sum(0)
        result.append((g, mat))
    return result


def calibration(hist):
    p = hist/hist.sum(1, keepdims=True)
    n = len(p).bit_length()-1
    sites = columns(p, [[j] for j in range(n)])
    groups, edges, cov = discover(p)
    return sites, columns(p, groups), edges, cov, walsh(xor_law(p)[None])[0]


def zz_masks(gates, n):
    """A random sign on exp(-i theta ZZ/2) gives a Pauli flip with sin²(theta/2)."""
    masks = []
    for i, (name, qs) in enumerate(gates):
        if name == "CZ":
            a, b = sorted(qs)
            assert a % 2 == 0 and a+1 == b
            x = _propagate([], [a, (b+1) % n], gates[i+1:])
            masks.append(sum(1 << (n-1-j) for j in x))
    return masks


def twirl_zz(probs, masks):
    out = probs.copy()
    for row, flips in zip(out, masks, strict=True):
        for m in flips:
            if m:
                row += np.sin(ANGLE/2)**2*(row[np.arange(len(row)) ^ m]-row)
    return out
