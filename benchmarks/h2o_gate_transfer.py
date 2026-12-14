"""Spatially varying forward noise and paired two-stage acquisition for stretched water."""
from __future__ import annotations

import numpy as np

from benchmarks.h2o_contrast_trials import assigned, uniform
from benchmarks.h2o_pooled_design import ALPHA, BETA, DECL, N, digest, draw, old
from benchmarks.noisy_readout_product import _propagate, assignment_probabilities

DRIFT = (1., .8, 1.2)
BUDGETS = (4000000, 16000000)
POLICIES = ("endpoint", "full")


def seed(budget, family, stream):
    return int(np.random.SeedSequence([2026121321, budget, family, stream])
               .generate_state(1, np.uint64)[0])


def rate(qs):
    nominal = .001 if len(qs) == 1 else .003
    if tuple(sorted(qs)) in ((0,), (0, 1)):
        return nominal
    return nominal * (1.3 if sum(qs) % 2 else .7)


def spatial(ideal, gates, n, drift=DRIFT, *, rate_fn=rate):
    """Forward Pauli convolution. Average the full Pauli group via its X,Z generators.

    For k sites the channel is a mixture of identity and uniform twirling
    with twirl probability 4**k * p / (4**k - 1). Propagate each generator
    through the remaining Clifford circuit to get its output XOR mask.
    """
    out = np.tile(ideal, (len(drift), 1))
    indices = np.arange(1 << n)
    for i, (_, qs) in enumerate(gates):
        p = rate_fn(qs)*np.asarray(drift)
        decay = 1-4*p/3 if len(qs) == 1 else (1-16*p/15)**2
        average = out
        for q in qs:
            for x, z in (([q], []), ([], [q])):
                flip = sum(1 << (n-1-j) for j in _propagate(x, z, gates[i+1:]))
                if flip:
                    average = .5*(average + average[:, indices ^ flip])
        out = decay[:, None]*out + (1-decay[:, None])*average
    return out


def channels(bank):
    """Called on a new, ideal Bank before assignment is attached."""
    result = []
    for ideal, setting in zip(bank.probs, bank.b["settings"], strict=True):
        probs = spatial(ideal, setting.clifford.gates, N)
        result.append([assignment_probabilities(p, ALPHA, BETA) for p in probs])
    return np.array(result).transpose(1, 0, 2).copy()


def paired(probs, counts, seeds):
    common = np.minimum(*counts)
    shared = draw(probs, common, seeds[0])
    return [shared + draw(probs, c-common, s) for c, s in zip(counts, seeds[1:], strict=True)]


def pilot_root(bank, means, factors):
    words = means[bank.group, bank.mask] * bank.sgn * factors
    return solve_words(bank, words)


def solve_words(bank, words):
    entries = bank.b["constants"] + bank.b["transform"] @ words
    point = old.pilot.solve(entries, bank.b["record"]["labels"], DECL["solver"])
    if point is None:
        raise ArithmeticError("unresolved pilot")
    v = point.ritz_vector()
    norm = (v.conj() @ bank.layout.matrix(entries[:len(v)**2]) @ v).real
    if not np.isfinite(norm) or norm <= 0:
        raise ArithmeticError("invalid pilot denominator")
    return point, v / np.sqrt(norm), float(point.ground_energy)


def pilots(bank, probs, cal, fit, hits, budget, seeds):
    length = budget*49//400
    pooled = [np.zeros_like(probs, dtype=np.int64) for _ in POLICIES]
    factors = [np.exp(k @ fit.log_inverse) for k in hits]
    owned = [f[o] for f, o in zip(factors, bank.owner, strict=True)]
    ordered = np.array([factors[g][j] for g, j in bank.pos])
    halves = []
    for start in (10, 20):
        first = draw(probs, uniform(length), seeds[start])
        means = cal.means(first)
        cov, _, widths, _ = cal.moments(bank, first, owned=True)
        counts = []
        for i, scale in enumerate((1., ordered)):
            point, _, _ = pilot_root(bank, means, scale)
            if point.effective_rank < 2:
                counts.append(uniform(length))
                continue
            coords, scales = old.pilot.allocation_targets(point, bank.layout, "direction", .05)
            if i:
                cov = [c*np.outer(f, f) for c, f in zip(cov, owned, strict=True)]
                widths = [w*f for w, f in zip(widths, owned, strict=True)]
            counts.append(assigned(bank, (coords @ bank.b["transform"]).T,
                                   length, scales, cov, widths))
        second = paired(probs, counts, [seeds[k] for k in range(start+1, start+4)])
        for h, draw2 in zip(pooled, second, strict=True):
            h += first + draw2
        halves.append(dict(first=digest(first), second=list(map(digest, second)),
                           counts=[c.tolist() for c in counts]))
    return pooled, halves, ordered
