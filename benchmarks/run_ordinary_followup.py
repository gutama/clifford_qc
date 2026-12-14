"""Independent estimator, readout-identification and precision screens."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.h2o_basis_constraints import evaluate
from benchmarks.h2o_contrast_trials import Calibration, proportional
from benchmarks.h2o_endpoint_variance import channels, pattern, prefixes, refresh, seed
from benchmarks.h2o_gate_scores import fit_decay
from benchmarks.h2o_gate_transfer import DRIFT, spatial
from benchmarks.h2o_pooled_design import ALPHA, BETA, digest, old
from benchmarks.h2o_spatial_refresh import spatial_fit
from benchmarks.noisy_readout_product import assignment_probabilities
from benchmarks.run_diagonal_budget import preparation, setup, site
from benchmarks.run_h2o_gate_transfer import calibrate
from benchmarks.run_ordinary_confirmation import (
    compact, decision, parser, pilot_data, plan, registered, run,
)
from benchmarks.sector_pilot import SYSTEMS, directions

CONFIRM = "96cbd94bbe6f5659ea071bae4cda1e8661563197"
CENSUS = 320000
N = 160000
RELAX = .002
ORIGINAL = "1e6d1494babc783e3b814000132c6d4d8f33c654"
EARLY_PROBE = 5  # 400 and 401 are already reserved for the calibration pairs.


def transfer(design):
    weights, c = design
    budget = int(c.sum())-CENSUS
    shrunk = 2+proportional(c-2, budget-2*len(c))
    assert shrunk.sum() == budget and np.all(shrunk <= c)
    return weights, shrunk


def corrected(mean, shift, diag, fractions):
    # The common remaining HF probability cancels from the quotient.
    r, d = np.asarray(mean)-np.asarray(fractions) @ diag[1:]
    if not np.isfinite([r, d]).all() or d <= .05:
        raise ArithmeticError("unresolved correction")
    return float(shift+r/d), np.array([1/d, -r/d**2])


def mixture(diag, shift, fractions):
    r, d = diag[0]+fractions @ (diag[1:]-diag[0])
    if d <= .05:
        raise ArithmeticError("unresolved mixture")
    return float(shift+r/d)


def prepare_losses(bank, prob):
    # Mutually exclusive X failures on intended ones.
    out = preparation(bank, 0, 0.)
    out.probs *= 1-prob.sum()
    for q in np.flatnonzero(prob):
        out.probs += prob[q]*preparation(bank, q, 1.).probs
    return out


def paired_calibration(n, occupied, rate, rng):
    """Draw actual categorical preparation failures, then conditionally independent reads."""
    alpha, beta = ALPHA[:n], BETA[:n]
    zero = rng.binomial(N, alpha)
    failed = rng.multinomial(N, [rate]*n+[1-n*rate])[:n]
    # Sufficient counts for (first reports zero, second reports zero).
    def reads(counts, p):
        return np.array([rng.multinomial(int(c), [v*v, v*(1-v), (1-v)*v, (1-v)**2])
                         for c, v in zip(counts, p, strict=True)])

    lost = reads(failed, 1-alpha)
    ok = reads(N-failed, beta)
    pair = lost+ok
    # A fresh post-first-read relaxation affects only surviving ones.
    stress = pair.copy()
    for j in (0, 2):
        moved = rng.binomial(ok[:, j+1], RELAX*(1-alpha-beta)/(1-beta))
        stress[:, j] += moved
        stress[:, j+1] -= moved
    # Both methods share the first 160k noisy HF census shots.
    def census():
        fail = rng.multinomial(N, [rate]*occupied+[1-rate*occupied])[:occupied]
        return rng.binomial(fail, 1-alpha[:occupied])+rng.binomial(N-fail, beta[:occupied])

    return dict(zero=zero.tolist(), pair=pair.tolist(), relaxed=stress.tolist(),
                hf1=census().tolist(), hf2=census().tolist())


def identify(counts, stress=False):
    """Estimate per-site loss without using true rates or flagged sites."""
    alpha = np.array(counts["zero"])/N
    pair = np.array(counts["relaxed" if stress else "pair"])/N
    first = pair[:, 0]+pair[:, 1]
    mean = (first+pair[:, 0]+pair[:, 2])/2
    a = 1-alpha
    if np.any(a-mean <= .05):
        raise ArithmeticError("unidentified repeated-read calibration")
    beta = (a*mean-pair[:, 0])/(a-mean)
    if np.any(beta < 0) or np.any(a-beta <= .05):
        raise ArithmeticError("invalid repeated-read fit")
    hf = np.array(counts["hf1"])/N
    m = len(hf)
    # Signed estimates avoid selecting spurious positive rates at zero.
    naive = ((hf+np.array(counts["hf2"])/N)/2-first[:m])/(a-first)[:m]
    pooled = (2*mean[:m]+hf)/3
    separate = (pooled-beta[:m])/(a-beta)[:m]
    return alpha, first, beta, np.pad(naive, (0, len(a)-m)), np.pad(separate, (0, len(a)-m))


def assignment(alpha, beta):
    v = np.r_[alpha*(1-alpha), beta*(1-beta)]/N
    return Calibration(SimpleNamespace(n=len(alpha), alpha=alpha, beta=beta,
                                       determinants=1-alpha-beta, parameter_variance=v))


def probes(i, j, rates, p):
    n = len(rates)*2//3
    decay = np.r_[(1-4*rates[:n]/3)**128, (1-16*rates[n:]/15)**128]
    sites = list(range(n))+list(range(0, n, 2))
    errors = []
    for k, q in enumerate(sites):
        # p is per intended one. The Z contrast is reduced by 1-p.
        flip = (1-decay[k])/2
        det = 1-ALPHA[q]-BETA[q]
        means = (ALPHA[q]+flip*det, BETA[q]+(flip+p*decay[k])*det)
        errors.append([int(np.random.default_rng(seed(i, 100*j+2*k+b)).binomial(20000, v))
                       for b, v in enumerate(means)])
    return np.array(errors)


def forward(bank, cal, early):
    """Planning distribution conditional on the intended determinant and early fit."""
    log = np.maximum(early.log_inverse, 0.)
    rates = (.75*(1-np.exp(-log[0])), 15/16*(1-np.exp(-log[1]/2)))
    def rate(qs):
        return rates[len(qs)-1]

    rows = []
    for p, setting in zip(bank.probs, bank.b["settings"], strict=True):
        y = spatial(p, setting.clifford.gates, bank.n, drift=(1.,), rate_fn=rate)[0]
        rows.append(assignment_probabilities(y, cal.cal.alpha, cal.cal.beta))
    return np.array(rows)


def summarize_fit(design, diag, cert):
    return dict(diag=diag.tolist(), cert=cert, counts=digest(design[1]),
                total=int(design[1].sum()), observations=[])


def family(bank, loc, matrices, stage, i, q, level, budget):
    n = bank.n
    hf = bank.b["record"]["hf_index"]
    m = hf.bit_count()
    assert hf == ((1 << m)-1) << (n-m)
    f = ((0., .001) if stage == 4 else (.001, .01))[level]
    rates = pattern(i, n)
    stream = 10*(1+level)
    rng = np.random.default_rng(seed(i, 400+level))
    fractions = np.zeros(n)
    census = {}
    if stage == 3:
        fractions[:m] = f/m
        probs = channels(prepare_losses(bank, fractions), rates)
        census = paired_calibration(n, m, f/m, rng)
        alpha, first, beta, naive, separate = identify(census)
        _, _, beta_stress, _, stress = identify(census, True)
        cal = assignment(alpha, first)
        # Use common conventional calibration for pilot and gate contrasts.
        # Its contrast already absorbs the preparation factor on the probe.
        early = fit_decay(cal.cal, probes(i, EARLY_PROBE, rates, f/m)[[0, n]])
        corrections = dict(raw=(cal, np.zeros(n)), conventional=(cal, naive),
                           repeated=(assignment(alpha, beta), separate),
                           relaxed=(assignment(alpha, beta_stress), stress))
    else:
        fractions[q] = f
        probs = channels(preparation(bank, q, f), rates)
        cal, early, _ = calibrate(bank, 16000000, {k: seed(i, k+1) for k in range(5)})
        if stage == 2:
            sample = rng.multinomial(CENSUS, np.r_[fractions, 1-f])[:-1]
            census = dict(toggles=sample.tolist())
    (h,), halves = pilot_data(bank, probs[0], cal, i, stream, (budget,))
    v, shift = directions(bank, h, cal, matrices[0])[-1]
    hist = {"ordinary": h}
    if stage == 2:
        hist["guard"] = h
    if stage == 4:
        model = forward(bank, cal, early)*h.sum(1)[:, None]
        hist.update(blend=(h+model)*.5, model=model)
    plans, records = {}, {}
    for label, counts in hist.items():
        design, const, diag, cert = plan(bank, loc, matrices[int(label == "guard")],
                                         counts, cal, early, budget, v, shift)
        if stage == 2:
            for suffix, current in (("", design), ("_census", transfer(design))):
                plans[label+suffix] = current, const, diag, cal, sample/CENSUS if suffix else np.zeros(n)
                records[label+suffix] = summarize_fit(current, diag, cert)
        elif stage == 3:
            reduced = transfer(design)
            for arm, (reader, correction) in corrections.items():
                current = design if arm == "raw" else reduced
                plans[arm] = current, const, diag, reader, correction
                records[arm] = summarize_fit(current, diag, cert)
        else:
            plans[label] = design, const, diag, cal, np.zeros(n)
            records[label] = summarize_fit(design, diag, cert)
    for j, (p, drift) in enumerate(zip(probs, DRIFT, strict=True), 1):
        e = probes(i, j, rates*drift, f/m) if stage == 3 else refresh(i, j, rates*drift)
        fit = spatial_fit(cal.cal, e)
        draws = prefixes(p, [x[0][1] for x in plans.values()], i, stream+3+j)
        for (arm, (d, const, diag, reader, correction)), draw in zip(plans.items(), draws, strict=True):
            effective = mixture(diag, shift, fractions)
            obs = evaluate(bank, p, reader, fit, loc, d, draw, const, shift, effective, rates*drift)
            out = compact(obs)
            out["corrected"], g = corrected(obs["mean"], shift, diag, correction)
            if stage == 2:
                # Independent multinomial contribution, with HF score zero.
                scores = diag[1:] @ g
                extra = (correction @ (scores**2)-(correction @ scores)**2)/CENSUS
                out["total_variance"] = float(g @ (np.array(obs["shot_cov"])+obs["shared_cov"]) @ g+extra)
            if stage == 3:
                # An absorbed contrast and two-read estimates are correlated.
                # Score realized finite endpoints only, no independence-based SE.
                del out["cal"]
            records[arm]["observations"].append(out)
    return dict(arms=records, shift=shift, vector=old.baseline.encode(v), ideal=bank.exact(v),
                halves=halves, pooled=digest(h), census=census)


def chosen(dest, name):
    groups = [[json.loads((dest/f"confirm_{name}_{k}_{level}.json").read_bytes())
               for k in range(32)] for level in range(2)]
    for rows in groups:
        assert all(r["info"]["commit"] == CONFIRM and r["info"]["name"] == name for r in rows)
    return decision(groups)["pilot"]


if __name__ == "__main__":
    ap = parser(__doc__, 8)
    ap.add_argument("--stage", type=int, choices=(3,), required=True)
    args = ap.parse_args()
    sha = registered(ap, args, ORIGINAL)
    budget = chosen(args.dest, args.system)
    bank, loc, matrices, _ = setup(args.system, args.dest)
    for k in args.families:
        i = {2: 152, 3: 176, 4: 200}[args.stage]+8*SYSTEMS.index(args.system)+k
        q = site(bank.n, k)
        for level in range(2):
            info = dict(name=args.system, stage=args.stage, family=i, level=level, pilot=budget,
                        root=bank.root, commit=sha)
            run(args.dest/f"stage{args.stage}_{args.system}_{k}_{level}.json", info, family,
                bank, loc, matrices, args.stage, i, q, level, budget)
