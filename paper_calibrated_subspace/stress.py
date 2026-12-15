"""BeH2 endpoint stress tests. Keep the original pilot, weights, allocation and refresh."""

import argparse
import csv
from pathlib import Path

import numpy as np

from benchmarks import run_mixed_channel as t
from benchmarks.mixed_channel import apply, bits, channel, device, twirl_zz, xor_law
from benchmarks.h2o_pooled_design import draw
from paper_calibrated_subspace.covariance import Analysis
from paper_calibrated_subspace.oracle import law
from paper_calibrated_subspace.replay import records

CASES = (
    "base",
    "weak25",
    "weak50",
    "strong",
    "four",
    "five",
    "bridge",
    "conditional",
    "drift",
    "40k",
    "80k",
    "160k",
)


def masked(matrix, failure):
    """Average physical X with stochastic omission before readout, ideal classical reversal."""
    idx = np.arange(len(matrix))
    for q in range(len(idx).bit_length() - 1):
        flip = idx ^ (1 << q)
        matrix = 0.5 * (matrix + (1 - failure) * matrix[flip][:, flip] + failure * matrix[:, flip])
    return matrix


def blocks(a, b, groups, scale):
    out = []
    for g in groups:
        prod = channel(a[g], b[g], False)
        if len(g) <= 3:
            mat = prod + scale * (channel(a[g], b[g], True) - prod)
        else:
            # A convex mixture of even and odd matchings preserves edge marginals.
            mat = 0.0
            for parity in (0, 1):
                joint = np.ones((1, 1))
                q = 0
                while q < len(g):
                    pair = q % 2 == parity and q + 1 < len(g)
                    sites = g[q : q + 1 + int(pair)]
                    sub = channel(a[sites], b[sites], False)
                    if pair:
                        sub = 2 * channel(a[sites], b[sites], True) - sub
                    assert sub.min() >= 0
                    joint = np.kron(joint, sub)
                    q += len(sites)
                mat = mat + 0.5 * joint
        assert mat.min() >= 0 and np.allclose(mat.sum(0), 1)
        out.append((g, mat))
    return out


def cases(state, row, data):
    bank, _, gates, _, masks, prepared, loss = state
    i = row["family"]
    a, b = device(8)
    pre = twirl_zz(law(prepared, gates, t.pattern(40000 + i, 8), 8, row["drift"]), masks)
    perm = sum(row["groups"], [])
    x = bits(8)
    prep = np.diag(1 - loss * x.sum(1))
    s, q = np.nonzero(x)
    prep[s, s ^ (1 << (7 - q))] = loss
    counts = data["observed_16"].sum(1)
    for j, case in enumerate(CASES):
        rng = np.random.default_rng([2026121503, i, j])
        groups = row["groups"]
        if case in ("four", "five", "bridge"):
            k = {"four": 4, "five": 5, "bridge": 6}[case]
            groups = [perm[:k], perm[k:]]
        scale = {"weak25": 0.25, "weak50": 0.5, "strong": 1.5}.get(case, 1.0)
        matrix = apply(np.eye(256), blocks(a, b, groups, scale))
        if case == "conditional":
            # Off-block input controls an extra output error on the first site.
            target = np.arange(256) ^ (1 << (7 - perm[0]))
            matrix += 0.004 * x[:, perm[3], None] * (matrix[:, target] - matrix)
        size = {"40k": 40000, "80k": 80000, "160k": 160000}.get(case, 320000)
        m, rem = divmod(size, 256)
        hist = np.array([rng.multinomial(m + int(k < rem), p) for k, p in enumerate(prep @ matrix)])
        assert hist.sum() == size
        if case == "drift":
            matrix = apply(np.eye(256), blocks(1.2 * a, 1.2 * b, groups, 1.0))
        est = Analysis(dict(data, hist=hist))
        true = {tuple(sorted([s, t0])) for g in groups for s, t0 in zip(g, g[1:])}
        if case == "conditional":
            true.add(tuple(sorted([perm[0], perm[3]])))
        found = set(map(tuple, est.edges))
        match = {frozenset(g) for g, _ in est.learned} == {frozenset(g) for g in groups}
        if case == "conditional":
            match = False
        common = dict(
            family=i,
            stress=case,
            shots=size,
            true=len(true),
            found=len(found),
            correct=len(found & true),
            clusters=int(match),
            condition=max(np.linalg.cond(m) for _, m in est.learned),
        )
        h = draw(pre @ matrix, counts, rng)
        for arm in ("learned", "product", "trex", "mask_error"):
            if arm == "mask_error" and case != "base":
                continue
            est.arm("trex" if arm == "mask_error" else arm)
            if est.masked:
                op = masked(matrix, 0.001 if arm == "mask_error" else 0.0)
                if arm == "trex":
                    np.testing.assert_allclose(op[0], xor_law(matrix), atol=1e-13)
                sample = draw(pre @ op, counts, rng)
            else:
                sample=h
            value, d, v = est.interval(sample)
            err = 1000 * (data["shift"] + value - bank.root)
            yield dict(**common, arm=arm, error_mHa=err, denominator=d, se_mHa=np.sqrt(v.sum()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    state = t.setup("beh2", args.cache)
    with args.dest.open("w") as f:
        writer = None
        for r in records("beh2"):
            with np.load(args.cache / f"beh2_{r['family']}.npz") as src:
                for item in cases(state, r, dict(src)):
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(item), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(item)
