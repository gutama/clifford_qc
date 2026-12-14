"""Prospective complete pilot and endpoint trials for the mixed channel study."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.check_h2o_naive_baseline import pauli_operator
from benchmarks.h2o_contrast_trials import proportional
from benchmarks.h2o_endpoint_variance import pattern
from benchmarks.h2o_gate_scores import fit_decay, rescale
from benchmarks.h2o_gate_transfer import spatial
from benchmarks.h2o_pooled_design import Bank, DECL, digest, draw, estimate, old, walsh
from benchmarks.h2o_sector_split import restrictions
from benchmarks.h2o_spatial_refresh import location_hits, locations, spatial_fit
from benchmarks.mixed_channel import (
    DEVICE, apply, bits, calibration, channel, device, register, twirl_zz, xor_law, zz_masks,
)
from benchmarks.run_ordinary_confirmation import pilot_data, plan, registered
from benchmarks.run_ordinary_followup import assignment, forward, prepare_losses
from benchmarks.sector_pilot import blocks, directions, prepare

PROTOCOL = "d5a6f9e2f1d9d9f6c856f4eed7d12b7ce3635974"
SYSTEMS = ("water", "h4", "lih", "beh2")
BUDGETS = (6, 8, 12, 16, 24, 32, 64)
PILOT = 3920000
ARMS = ("learned", "product", "no_gate", "trex")


def beryllium():
    src = json.loads((ROOT/"benchmarks/configs/phase19_banks/beh2.json").read_bytes())
    terms = [(int(w), float.fromhex(c)) for w, c in src["coefficients_hex"]]
    hf = 240
    assert src["reference_occupied_spin_orbitals"] == list(range(4))
    h = pauli_operator(8, terms)
    basis = blocks(8)[0]
    idx = [hf]+sorted(int(j) for j in basis if j != hf and abs(h[j, hf]) > 1e-12)
    assert len(idx) == 5
    small = h[np.ix_(idx, idx)]
    exact = (np.eye(len(idx)), small, float(np.linalg.eigvalsh(small)[0]),
             float(np.linalg.eigvalsh(h[np.ix_(basis, basis)])[0]), hf)
    data = dict(n_qubits=8, reference_occupied=list(range(4)), spin_ordering="interleaved",
                hamiltonian_terms=[[w, c, 0.] for w, c in terms],
                packets=[dict(masks=[j], real_coefficients=[1.]) for j in idx[1:]],
                basis_sha256=hashlib.sha256(json.dumps(idx).encode()).hexdigest())
    bank = Bank.__new__(Bank)
    bank.initialize(old.compile_bank(dict(DECL, system=dict(DECL["system"], id="beh2")), data, exact))
    return bank


def setup(name, dest):
    bank = beryllium() if name == "beh2" else prepare(name, dest)
    n = bank.n
    gates = [s.clifford.gates for s in bank.b["settings"]]
    loc = [location_hits(g, m, n) for g, m in zip(gates, bank.masks, strict=True)]
    sector = restrictions(bank.words, n, blocks(n)[:1])
    occ = bits(n)[bank.b["record"]["hf_index"]]
    loss = .001/occ.sum()
    prepared = prepare_losses(bank, occ*loss).probs
    return bank, sector, gates, loc, [zz_masks(g, n) for g in gates], prepared, loss


def probe(a, b, rates, loss, rng, early=False):
    n = len(a)
    sites = np.r_[0:n, 0:n:2]
    decay = np.r_[(1-4*rates[:n]/3)**128, (1-16*rates[n:]/15)**128]
    if early:
        sites, decay = sites[[0, n]], decay[[0, n]]
    flip = (1-decay)/2
    det = (1-a-b)[sites]
    return rng.binomial(20000, np.column_stack((a[sites]+flip*det, b[sites]+(flip+loss*decay)*det)))


def measure(hist, tables, const, shift, root):
    (r, d), cov = estimate(hist, tables, const)
    if d <= .05 or not np.isfinite([r, d]).all():
        raise ArithmeticError("unresolved quotient")
    g = np.array([1/d, -r/d**2])
    return [float(1000*(shift+r/d-root)), float(1000*np.sqrt(g @ cov.sum(2) @ g)), float(d)]


def trial(state, name, i):
    bank, sector, gates, loc, masks, prepared, loss = state
    n = bank.n
    a, b = device(n)
    key = i+10000*(1+SYSTEMS.index(name))
    rng = np.random.default_rng([20261214, key])
    perm = rng.permutation(n).tolist()
    groups = [perm[:3], perm[3:6]]+[perm[q:q+2] for q in range(6, n, 2)]
    truth = [(g, channel(a[g], b[g], True)) for g in groups]
    independent = [([q], channel(a[[q]], b[[q]], False)) for q in range(n)]
    rates = pattern(key, n)
    drift = float(rng.choice([.8, 1., 1.2]))
    lookup = dict(zip(locations(n), rates, strict=True))
    raw = np.array([spatial(p, g, n, drift=(1., drift),
                            rate_fn=lambda qs: lookup[tuple(sorted(qs))])
                    for p, g in zip(prepared, gates, strict=True)])
    p = apply(twirl_zz(raw[:, 0], masks), truth)
    hist = register(truth, n, loss, rng)
    sites, learned, found, cov, attenuation = calibration(hist)
    cal = assignment(*np.array([[m[1, 0], m[0, 1]] for _, m in sites]).T)
    e = probe(a, b, rates, loss, rng, True)
    early = fit_decay(cal.cal, e)
    (h,), halves = pilot_data(bank, p, cal, key, 10, (PILOT,))
    v, shift = directions(bank, h, cal, sector)[-1]
    inputs = forward(bank, cal, early)*h.sum(1)[:, None]
    (w, c), const, _, cert = plan(bank, loc, sector, inputs, cal, early, PILOT, v, shift)
    del h, inputs, p
    refresh = probe(a, b, rates*drift, loss, rng)
    fit = spatial_fit(cal.cal, refresh)
    scaled = rescale(w, loc, fit.log_inverse)
    base = bank.score_tables(scaled)
    tables = {k: [apply(t, model, inverse=True) for t in tb] for k, model, tb in (
        ("learned", learned, base), ("product", sites, base), ("no_gate", learned, bank.score_tables(w)))}
    assert attenuation.min() > 0
    tables["trex"] = bank.score_tables(scaled, lambda x: walsh(x/attenuation))
    del base
    pre = twirl_zz(raw[:, 1], masks)
    observed = apply(pre, truth)
    flip = xor_law(apply(np.eye(1 << n), truth))
    masked = walsh(walsh(pre)*walsh(flip[None]))/(1 << n)
    assert masked.min() > -1e-12
    masked = np.maximum(masked, 0.)
    masked /= masked.sum(1)[:, None]
    fixed = PILOT+hist.sum()+20000*(e.size+refresh.size)
    assert fixed == PILOT+400000+60000*n and fixed+c.sum() == 16000000
    results = []
    for budget in BUDGETS:
        counts = 2+proportional(c-2, budget*1000000-fixed-2*len(c))
        assert fixed+counts.sum() == budget*1000000 and counts.min() >= 2
        if budget == 16:
            np.testing.assert_array_equal(counts, c)
        def sample(law):
            return draw(law, counts, rng)

        counts_hist = sample(observed)
        masked_hist = sample(masked)
        row = dict(budget=budget, shots=int(counts.sum()), counts=digest(counts),
                   observed=digest(counts_hist), masked=digest(masked_hist))
        for arm in ARMS:
            data = masked_hist if arm == "trex" else counts_hist
            row[arm] = measure(data, tables[arm], const, shift, bank.root)
        if budget == 16:
            row["no_zz"] = measure(sample(apply(raw[:, 1], truth)), tables["learned"], const, shift, bank.root)
            dev = register(independent, n, loss, rng)
            singles, model, edges, _, _ = calibration(dev)
            cal2 = assignment(*np.array([[m[1, 0], m[0, 1]] for _, m in singles]).T)
            fit2 = spatial_fit(cal2.cal, refresh)
            tb = bank.score_tables(rescale(w, loc, fit2.log_inverse))
            row["device"] = measure(sample(apply(raw[:, 1], independent)),
                                    [apply(t, model, inverse=True) for t in tb], const, shift, bank.root)
            row["device_edges"] = edges
        results.append(row)
    return dict(system=name, family=i, n=n, words=len(bank.words), settings=len(c),
                root=bank.root, ground=bank.b["record"]["exact_ground"],
                selection=1000*(bank.exact(v)-bank.root), drift=drift, groups=groups,
                fitted=found, correlations=cov.tolist(), register=digest(hist), early=e.tolist(),
                refresh=refresh.tolist(), pilot=halves, plan=cert, results=results)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registered-commit", required=True)
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--system", choices=SYSTEMS, required=True)
    ap.add_argument("--families", type=int, nargs="+", default=range(304, 383), choices=range(304, 383))
    args = ap.parse_args()
    sha = registered(ap, args, PROTOCOL)
    assert not subprocess.check_output(["git", "diff", "HEAD", "--", str(DEVICE)])
    state = setup(args.system, args.dest)
    for i in args.families:
        out = args.dest/f"{args.system}_{i}.json"
        if out.exists():
            assert json.loads(out.read_bytes())["producer"] == sha
            continue
        start = time.monotonic()
        row = trial(state, args.system, i)
        out.with_suffix(".tmp").write_text(json.dumps(dict(row, producer=sha), allow_nan=False))
        out.with_suffix(".tmp").replace(out)
        print(out.name, round(time.monotonic()-start, 2), flush=True)
