"""Rebuild training or held-out sufficient statistics. Do not change the registered producer."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from benchmarks import run_mixed_channel as trial
from benchmarks.h2o_pooled_design import DATA, digest, draw
from benchmarks.mixed_channel import apply, calibration, channel, device, register, twirl_zz, xor_law


def records(name, training=False):
    rows = json.loads(gzip.decompress((DATA/f"mixed_channel_{name}.json.gz").read_bytes()))["rows"]
    return rows[:39] if training else rows[39:]


def replay(state, row, *, numerical=False):
    """Check all terminal histogram hashes before saving any analysis inputs."""
    bank, sector, gates, loc, masks, prepared, loss = state
    name, i, n = row["system"], row["family"], bank.n
    a, b = device(n)
    key = i+10000*(1+trial.SYSTEMS.index(name))
    rng = np.random.default_rng([20261214, key])
    # Consume this draw even when Python removes assertions.
    permutation = rng.permutation(n).tolist()
    if permutation != sum(row["groups"], []):
        raise ValueError(f"{name} {i}: permutation mismatch")
    drift = float(rng.choice([.8, 1., 1.2]))
    assert drift == row["drift"]
    truth = [(g, channel(a[g], b[g], True)) for g in row["groups"]]
    rates = trial.pattern(key, n)
    lookup = dict(zip(trial.locations(n), rates, strict=True))
    raw = np.array([trial.spatial(p, g, n, drift=(1., drift), rate_fn=lambda qs: lookup[tuple(sorted(qs))])
                    for p, g in zip(prepared, gates, strict=True)])
    hist = register(truth, n, loss, rng)
    assert digest(hist) == row["register"]
    sites, _, found, _, _ = calibration(hist)
    assert found == row["fitted"]
    cal = trial.assignment(*np.array([[m[1, 0], m[0, 1]] for _, m in sites]).T)
    e = trial.probe(a, b, rates, loss, rng, True)
    assert e.tolist() == row["early"]
    early = trial.fit_decay(cal.cal, e)
    p = apply(twirl_zz(raw[:, 0], masks), truth)
    (h,), halves = trial.pilot_data(bank, p, cal, key, 10, (trial.PILOT,))
    assert halves == row["pilot"]
    v, shift = trial.directions(bank, h, cal, sector)[-1]
    inputs = trial.forward(bank, cal, early)*h.sum(1)[:, None]
    (w, c), const, _, cert = trial.plan(bank, loc, sector, inputs, cal, early, trial.PILOT, v, shift)
    if numerical:
        assert 0<=cert["matrix"]<1e-8
        for step, (got,ref) in enumerate(zip(cert["steps"],row["plan"]["steps"],strict=True)):
            if got[0]!=ref[0] or got[3:]!=ref[3:]:
                raise AssertionError(f"{name} {i} step {step}: discrete allocation changed")
            assert 0<=got[2]<1e-8
            if got[1]!=ref[1]:
                print(name,i,step,"weight digest changed, checking observables")
        np.testing.assert_allclose(1000*(bank.exact(v)-bank.root),row["selection"],rtol=0,atol=1e-7)
    else:
        assert cert == row["plan"]
    refresh = trial.probe(a, b, rates*drift, loss, rng)
    assert refresh.tolist() == row["refresh"]
    pre = twirl_zz(raw[:, 1], masks)
    observed = apply(pre, truth)
    flip = xor_law(apply(np.eye(1 << n), truth))
    masked = trial.walsh(trial.walsh(pre)*trial.walsh(flip[None]))/(1 << n)
    masked = np.maximum(masked, 0.)
    masked /= masked.sum(1)[:, None]
    data = dict(hist=hist, refresh=refresh, w=np.vstack(w), loc=np.vstack(loc), const=const,
                shift=shift, sizes=bank.sizes, masks=np.concatenate(bank.masks), sign=np.concatenate(bank.sign))
    if numerical:
        from paper_calibrated_subspace.covariance import Analysis
        check=Analysis(data)
    for obs in row["results"]:
        counts = 2+trial.proportional(c-2, obs["shots"]-2*len(c))
        assert digest(counts) == obs["counts"]
        for arm, probs in (("observed", observed), ("masked", masked)):
            h = draw(probs, counts, rng)
            assert digest(h) == obs[arm]
            data[f"{arm}_{obs['budget']}"] = h.astype(np.uint32)
        if numerical:
            assert counts.min()>=2 and counts.sum()+trial.PILOT+400000+60000*n==obs["budget"]*1000000
            for method in trial.ARMS:
                check.arm(method)
                kind="masked" if method=="trex" else "observed"
                values=trial.measure(data[f"{kind}_{obs['budget']}"].astype(int),check.tables,const,shift,bank.root)
                np.testing.assert_allclose(values,obs[method],rtol=0,atol=1e-7)
        if obs["budget"] == 16:
            # Consume the two separate diagnostic streams in the original order.
            draw(apply(raw[:, 1], truth), counts, rng)
            independent = [([q], channel(a[[q]], b[[q]], False)) for q in range(n)]
            register(independent, n, loss, rng)
            draw(apply(raw[:, 1], independent), counts, rng)
    return data


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Checks require assertions. Remove -O/-OO and unset PYTHONOPTIMIZE.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--numerical",action="store_true",help="Check all arm estimates, SEs and denominators in place of exact floating-point plan digests")
    parser.add_argument("--training", action="store_true")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.part < args.parts:
        parser.error("require 0 <= part < parts")
    args.dest.mkdir(exist_ok=True, parents=True)
    for name in trial.SYSTEMS:
        state = trial.setup(name, args.dest)
        for row in records(name, args.training)[args.part::args.parts]:
            out = args.dest/f"{name}_{row['family']}.npz"
            if args.numerical:
                replay(state,row,numerical=True)
            elif not out.exists():
                np.savez(out.with_suffix(".tmp.npz"), **replay(state, row))
                out.with_suffix(".tmp.npz").replace(out)
            print(out.name, flush=True)
        del state
