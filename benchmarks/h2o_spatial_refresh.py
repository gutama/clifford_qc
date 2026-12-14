"""Location-specific gate attenuation with shared assignment calibration."""
from __future__ import annotations

import numpy as np

from benchmarks.h2o_contrast_trials import proportional
from benchmarks.h2o_gate_scores import GateFit, SHOTS
from benchmarks.h2o_gate_transfer import rate
from benchmarks.h2o_pooled_design import ALPHA, BETA, N, draw

SITES = [(q,) for q in range(N)]
EDGES = [(q, q+1) for q in range(0, N, 2)]
LOCATIONS = SITES + EDGES
PROBES = np.array([loc[0] for loc in LOCATIONS])
LENGTH = np.array([128]*N + [64]*len(EDGES))
ARMS = ("single_early", "single_refresh", "spatial_early", "spatial_refresh")
ENDPOINT = (7760000, 7680000, 7240000, 7160000)


def seed(i, stream):
    return int(np.random.SeedSequence([2026121322, i, stream]).generate_state(1, np.uint64)[0])


def locations(n):
    return [(q,) for q in range(n)] + [(q, q+1) for q in range(0, n, 2)]


def location_hits(gates, masks, n=N):
    """Count post-gate Pauli support by physical location, in big-endian order."""
    z = np.array(masks, dtype=np.int64)
    x = np.zeros_like(z)
    sites = locations(n)
    out = np.zeros((len(z), len(sites)), dtype=np.int64)
    for name, qs in reversed(gates):
        loc = sites.index(tuple(sorted(qs)))
        a = 1 << (n-1-qs[0])
        if name == "CZ" and len(qs) == 2:
            b = 1 << (n-1-qs[1])
            out[:, loc] += ((x | z) & (a | b)) != 0
            z ^= ((x & a) != 0)*b ^ ((x & b) != 0)*a
        elif name in ("H", "S", "SDG") and len(qs) == 1:
            out[:, loc] += ((x | z) & a) != 0
            if name == "H":
                swap = (x ^ z) & a
                x ^= swap
                z ^= swap
            else:
                z ^= x & a
        else:
            raise ValueError(f"unsupported gate {name} on {qs}")
    return out


def true_logs(drift):
    """Simulator-only attenuation per native instruction, including routing."""
    return -np.log([1-4*rate(q)*drift/3 if len(q) == 1 else (1-16*rate(q)*drift/15)**2
                    for q in LOCATIONS])


def calibrations(i, epoch, drift, original=None):
    # A repeated identity circuit attenuates the measured Z contrast by decay**length.
    flip = (1-np.exp(-LENGTH*true_logs(drift)))/2
    errors = np.empty((len(LOCATIONS), 2), dtype=np.int64)
    for k, q in enumerate(PROBES):
        if original is not None and k in (0, N):
            errors[k] = original[int(k == N)]
            continue
        for bit, p in enumerate((ALPHA[q], BETA[q])):
            rng = np.random.default_rng(seed(i, 100*epoch+2*k+bit))
            errors[k, bit] = rng.binomial(SHOTS, p + flip[k]*(1-ALPHA[q]-BETA[q]))
    return errors


def spatial_fit(readout, errors):
    n = readout.n
    probes = np.array([loc[0] for loc in locations(n)])
    length = np.array([128]*n+[64]*(n//2))
    e = np.asarray(errors)
    if (e.shape != (len(probes), 2) or e.dtype.kind not in "iu"
            or np.any((e < 0) | (e > SHOTS))):
        raise ValueError("invalid spatial calibration counts")
    p = e/SHOTS
    contrast = 1-p.sum(axis=1)
    det = readout.determinants[probes]
    if np.any(det <= 0) or np.any(contrast <= 0):
        raise ArithmeticError("nonpositive calibration contrast")
    inv = np.log(det/contrast)/length
    var = np.r_[readout.parameter_variance, (p*(1-p)/SHOTS).ravel()]
    jac = np.zeros((len(probes), len(var)))
    for k, q in enumerate(probes):
        jac[k, [q, q+n]] = -1/(length[k]*det[k])
        jac[k, 2*n+2*k:2*n+2*k+2] = 1/(length[k]*contrast[k])
    return GateFit(inv, jac, var)


def omit(logs, pair):
    """Remove both site measurements and the connecting edge as one block."""
    if pair not in range(len(EDGES)):
        raise ValueError("invalid pair")
    out = logs.copy()
    out[list(EDGES[pair])] = np.delete(logs[:N], EDGES[pair]).mean()
    out[N+pair] = np.delete(logs[N:], pair).mean()
    return out


def allocations(base):
    counts = [np.asarray(base, dtype=np.int64)]
    for budget in ENDPOINT[1:]:
        counts.append(2 + proportional(counts[-1]-2, budget - 2*len(base)))
    assert all(c.sum() == b and c.min() >= 2 for c, b in zip(counts, ENDPOINT, strict=True))
    assert np.all(np.diff(counts, axis=0) <= 0)
    return counts


def nested(probs, counts, i, epoch):
    h = np.zeros_like(probs, dtype=np.int64)
    prev = np.zeros(len(probs), dtype=np.int64)
    for k, c in enumerate(reversed(counts)):
        h = h + draw(probs, c-prev, seed(i, 100*epoch+40+k))
        yield h
        prev = c
