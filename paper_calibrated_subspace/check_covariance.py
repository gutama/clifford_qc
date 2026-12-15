"""Audit retrospective variance components; assemble or check the supplementary record."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from benchmarks.h2o_pooled_design import DATA
from benchmarks.mixed_channel import apply, calibration, channel, device
from benchmarks.run_mixed_channel import ARMS, BUDGETS, SYSTEMS
from paper_calibrated_subspace.covariance import Analysis, register_variance

HERE = Path(__file__).resolve().parent


def derivative_check(shots=20000):
    """Finite differences of the entire ratio with unequal register stratum sizes."""
    rng = np.random.default_rng(229)
    a, b = device(4)
    model = [(g, channel(a[g], b[g], True)) for g in ([0, 3, 1], [2])]
    p = apply(np.eye(16), model)
    n = 19000+np.arange(16)*100
    refresh = rng.integers(500, 2500, size=(6, 2))
    data = dict(w=rng.normal(size=(10, 2))*.04, loc=rng.integers(0, 6, (10, 6)),
                masks=np.array([1, 3, 4, 9, 15, 8, 3, 7, 9, 10]), sign=rng.choice([-1, 1], 10),
                sizes=[5, 5], const=np.array([.25, 1.3]))
    h = rng.integers(1, 30, (2, 16))
    h[:, 0] += 500

    from paper_calibrated_subspace.diagnostics import diagnostics
    def value(prob, rates, arm, dense=False):
        # Independent dense reference, including marginal dependence of all gate fits.
        single, learned, edges, _, eig = calibration(prob)
        assert {tuple(e) for e in edges} == {(0, 3), (1, 3)}
        det = np.array([np.linalg.det(m) for _, m in single])[[0, 1, 2, 3, 0, 2]]
        decay = (det/(1-rates.sum(1)))**(1/np.array([128]*4+[64]*2))
        factors = (decay**data["loc"]).prod(1) if arm != "no_gate" else np.ones(10)
        f = np.zeros((2, 16, 2))
        f[np.arange(2).repeat(5), data["masks"]] = data["w"]*(data["sign"]*factors)[:, None]
        hadamard = np.array([[(-1)**((i & j).bit_count()) for j in range(16)] for i in range(16)])
        if arm == "trex":
            scores = (hadamard/eig) @ f
        else:
            op = apply(np.eye(16), single if arm == "product" else learned)
            scores = np.linalg.inv(op) @ hadamard @ f
        r, d = data["const"]+np.einsum("ij,ijk->k", h/h.sum(1)[:, None], scores)
        return (np.array([r,d]),scores) if dense else r/d

    obj = Analysis(dict(data, hist=n[:, None]*p, refresh=refresh,refresh_shots=shots))
    rates = refresh/shots
    for arm in ARMS:
        obj.arm(arm)
        ratio, _, _, grad, de = obj.gradients(h)
        np.testing.assert_allclose(ratio, value(p, rates, arm), atol=1e-13)
        for _ in range(8):
            dp = rng.normal(size=p.shape)*p
            dp -= dp.sum(1)[:, None]*p
            dr = rng.normal(size=rates.shape)*.01
            eps = 1e-5
            numeric = (value(p+eps*dp, rates+eps*dr, arm)-value(p-eps*dp, rates-eps*dr, arm))/(2*eps)
            np.testing.assert_allclose(numeric, np.sum(dp*grad)+dr.ravel() @ de, rtol=1e-6, atol=2e-11)
        dense = sum(z @ (np.diag(q)-np.outer(q, q)) @ z/m for q, z, m in zip(p, grad, n, strict=True))
        np.testing.assert_allclose(dense, register_variance(obj.hist, grad), atol=1e-16)

        mu,scores=value(p,rates,arm,True)
        r,d=mu
        _,_,_,gd,ed=obj.gradients(h,denominator=True)
        eps=1e-5
        C=np.zeros((2,2))
        # independent endpoint sample contribution
        for k in range(len(h)):
            z=h[k]/h[k].sum()
            C+=scores[k].T@(np.diag(z)-np.outer(z,z))@scores[k]/(h[k].sum()-1)
        largest=0.
        for i in range(16):
            for j in range(16):
                dp=np.zeros_like(p)
                dp[i]=np.eye(16)[j]-p[i]
                # algebraic extension in tangent space
                deriv=(value(p+eps*dp,rates,arm,True)[0]-value(p-eps*dp,rates,arm,True)[0])/(2*eps)
                largest=max(largest,abs(deriv[1]-np.sum(dp*gd)))
                C+=np.outer(deriv,deriv)*p[i,j]/n[i]
        for j,x in enumerate(rates.ravel()):
            dr=np.eye(rates.size)[j].reshape(rates.shape)
            deriv=(value(p,rates+eps*dr,arm,True)[0]-value(p,rates-eps*dr,arm,True)[0])/(2*eps)
            largest=max(largest,abs(deriv[1]-ed[j]))
            C+=np.outer(deriv,deriv)*x*(1-x)/shots
        _,_,z=diagnostics(obj,h,True)
        ratio_bias=1000*(r*C[1,1]/d**3-C[0,1]/d**2)
        np.testing.assert_allclose([ratio_bias,np.sqrt(C[1,1])/d],[z['ratio_bias'],z['relative_se']],rtol=2e-6,atol=1e-9)
        assert largest<1e-8


def summarize(rows):
    totals = {}
    for name in SYSTEMS:
        path = DATA/f"mixed_channel_{name}.json.gz"
        src = json.loads(gzip.decompress(path.read_bytes()))
        hold = src["rows"][39:]
        selected = [r for r in rows if r["system"] == name]
        assert [r["family"] for r in hold] == [r["family"] for r in selected] == list(range(343, 383))
        assert all(set(r["components"]) == set(ARMS) for r in selected)
        for arm in ARMS:
            comp = np.array([r["components"][arm] for r in selected])
            assert comp.shape == (40, 7, 3) and np.all(np.isfinite(comp)) and comp.min() >= 0
            if arm == "no_gate":
                assert not comp[:, :, 2].any()
            for j, b in enumerate(BUDGETS):
                err, se, _ = np.array([r["results"][j][arm] for r in hold]).T
                old = src["summary"]["curves"][arm][j]
                assert old["budget"] == b and old["plugin"]["count"] == (np.abs(err) <= 1.96*se).sum()
                np.testing.assert_allclose(comp[:, j, 0], se**2, rtol=1e-9)
                radius = 1.96*np.sqrt(comp[:, j].sum(1))
                cover = int((np.abs(err) <= radius).sum())
                assert cover >= old["plugin"]["count"]
                lo, hi = binomtest(cover, len(err)).proportion_ci()
                totals[name, arm, b] = [
                    name, arm, b, old["plugin"]["count"], old["plugin"]["width"],
                    cover, float(2*radius.mean()), lo, hi, old["conformal"]["count"],
                    old["conformal"]["width"], *np.sqrt(comp[:, j].mean(0))]
    return totals


def check(assemble=None):
    assert __debug__
    derivative_check()
    derivative_check(7232)
    path = HERE/"heldout_covariance.json.gz"
    dest = HERE/"intervals.csv"
    if assemble:
        rows = [json.loads((assemble/f"{s}_{i}.json").read_bytes()) for s in SYSTEMS for i in range(343, 383)]
    else:
        doc = json.loads(gzip.decompress(path.read_bytes()))
        rows = doc["rows"]
    assert len(rows) == 160
    data = dict(components=["endpoint", "mixed_register", "gate_refresh"], units="mHa^2",
                sources={s: hashlib.sha256((DATA/f"mixed_channel_{s}.json.gz").read_bytes()).hexdigest()
                         for s in SYSTEMS}, rows=rows)
    stats = summarize(rows)
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["bank", "arm", "budget_M", "shot_hits", "shot_width", "cov_hits", "cov_width",
                "cov_lower", "cov_upper", "split_hits", "split_width", "shot_rms_se",
                "register_rms_se", "refresh_rms_se"])
    for row in stats.values():
        w.writerow([f"{x:.7f}" if isinstance(x, float) else x for x in row])
    if assemble:
        path.write_bytes(gzip.compress(json.dumps(data, allow_nan=False, separators=(",", ":")).encode(), mtime=0))
        dest.write_text(f.getvalue())
    else:
        assert data == doc and dest.read_text() == f.getvalue()
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assemble", type=Path)
    result = check(ap.parse_args().assemble)
    for name in SYSTEMS:
        print(result[name, "learned", 16])
