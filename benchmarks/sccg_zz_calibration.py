"""Exploratory: calibrate spectator ZZ noise with one X-basis probe per CZ edge.

The mixed-input study follows every logical CZ on (a, a+1) with a sign-averaged ZZ rotation of
angle theta between a and the next pair. A reader's parity shrinks by cos(theta) for every CZ after
which its Heisenberg-propagated Pauli anticommutes with that ZZ. The archived refresh probes track
Z, which commutes with ZZ, so the fitted attenuation omits it.

Here each edge gets a second probe: |+> and |-> on qubit a, DEPTH logical CZs, then X readout.
Dividing by the edge's Z-probe attenuation isolates -log cos(theta). Its uncertainty, including the
covariance with the shared readout register and Z probes, enters both the weight solve and the
interval. The 20,000 shots per branch are removed from the endpoint budget of the `probe` arms.

Arms are <constraint>/<correction>: constraints as in sccg_state_loss; corrections are
  none     the archived attenuation model
  probe    the added probes
  oracle   exact angles on the pair they act on, no added shots (simulation diagnostic)

Conditions: `native` (0.08 rad everywhere), `varied` (each edge uniform in 0.04-0.12 rad, scaled by
0.8, 1 or 1.2 at the endpoint and probes relative to the pilot), `late` (as varied, but that scale
reaches only the endpoint, after the probes) and `wrong_pair` (the ZZ acts from a+1, not a).
Nothing here is preregistered.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix, vstack

from benchmarks import run_mixed_channel as t
from benchmarks import sccg_rp07_rp09 as rp09
from benchmarks.h2o_pooled_design import draw, ridge
from benchmarks.h2o_spatial_refresh import GateFit
from benchmarks.mixed_channel import ANGLE, apply, register
from benchmarks.noisy_readout_product import _propagate
from benchmarks.sccg_core import (
    ambient_rhs,
    build_ambient_word_matrix,
    build_expanded_bank,
    build_reader_aggregation,
    device_profile,
    evaluate_general,
    loss_diagonal_matrix,
    moments_for_readers,
    pad_target,
)
from benchmarks.sccg_pricing import build_qp_state
from benchmarks.sccg_rp01_rp02 import select_pool_readers
from benchmarks.sccg_state_loss import CASES, EPS, fit_populations, loss_transfer
from benchmarks.sector_pilot import blocks
from paper_calibrated_subspace.cancellation import features
from paper_calibrated_subspace.covariance import Analysis
from paper_calibrated_subspace.oracle import law

DEPTH = 128
SHOTS = 20000
CONDITIONS = ("native", "varied", "late", "wrong_pair")
CONSTRAINTS = ("sector", "hf1", "site")
CORRECTIONS = ("none", "probe", "oracle")
RECORD = Path(__file__).with_name("sccg_state_loss.json")


def zz_hits(gates: Any, masks: np.ndarray, n: int, *, wrong_pair: bool = False) -> np.ndarray:
    """Per reader and CZ edge, count CZs after which its Pauli anticommutes with the ZZ.

    The ZZ joins a to a+2, or a+1 to a+2 for the `wrong_pair` condition.
    """
    z = np.array(masks, dtype=np.int64)
    x = np.zeros_like(z)
    out = np.zeros((len(z), n // 2), dtype=np.int64)
    for name, qs in reversed(gates):
        a = 1 << (n - 1 - qs[0])
        if name == "CZ":
            even = min(qs)
            out[:, even // 2] += (x >> (n - 1 - even - wrong_pair) ^ x >> (n - 1 - (even + 2) % n)) & 1
            b = 1 << (n - 1 - qs[1])
            z ^= ((x & a) != 0) * b ^ ((x & b) != 0) * a
        elif name == "H":
            swap = (x ^ z) & a
            x ^= swap
            z ^= swap
        else:  # S and SDG
            z ^= x & a
    return out


def zz_flips(gates: Any, n: int, *, wrong_pair: bool = False) -> list[tuple[int, int]]:
    """(edge, output flip mask) for the ZZ error after each CZ, as in mixed_channel.zz_masks."""
    out = []
    for i, (name, qs) in enumerate(gates):
        if name == "CZ":
            even = min(qs)
            x = _propagate([], [even + wrong_pair, (even + 2) % n], gates[i + 1:])
            out.append((even // 2, sum(1 << (n - 1 - q) for q in x)))
    return out


def twirl(probs: np.ndarray, flips: list[list[tuple[int, int]]], angles: np.ndarray) -> np.ndarray:
    out = probs.copy()
    index = np.arange(out.shape[1])
    for row, events in zip(out, flips, strict=True):
        for edge, mask in events:
            if mask:
                row += np.sin(angles[edge] / 2) ** 2 * (row[index ^ mask] - row)
    return out


def x_probe(a: np.ndarray, b: np.ndarray, rates: np.ndarray, angles: np.ndarray, loss: float,
            rng: np.random.Generator) -> np.ndarray:
    """Error counts for |+>/|-> on each even qubit: two H gates and DEPTH logical CZs."""
    n = len(a)
    sites = np.arange(0, n, 2)
    decay = (1 - 4 * rates[sites] / 3) ** 2 * (1 - 16 * rates[n:] / 15) ** (2 * DEPTH) * np.cos(angles) ** DEPTH
    flip = (1 - decay) / 2
    det = (1 - a - b)[sites]
    return rng.binomial(SHOTS, np.column_stack((a[sites] + flip * det, b[sites] + (flip + loss * decay) * det)))


def with_probe(est: Analysis, errors: np.ndarray, rate_variance: np.ndarray | None = None) -> Analysis:
    """Append one -log cos(theta) location per edge, with derivatives on every raw calibration rate.

    rate_variance optionally replaces the binomial variance of each branch rate, for example by a
    between-frame estimate. The gradient is rescaled because downstream code assumes binomial counts.
    """
    n, m = est.n, est.n // 2
    old = est.fit
    p = errors / SHOTS
    contrast = 1 - p.sum(1)
    det = np.array([1 - est.sites[q][1][1, 0] - est.sites[q][1][0, 1] for q in range(0, n, 2)])
    if np.any(contrast <= 0):
        raise ArithmeticError("nonpositive ZZ probe contrast")
    k_old = old.gradient.shape[1]
    even = np.arange(0, n, 2)
    value = (np.log(det / contrast) - 2 * old.log_inverse[even]) / DEPTH - old.log_inverse[n:]
    grad = np.zeros((m, k_old + 2 * m))
    grad[:, :k_old] = -2 * old.gradient[even] / DEPTH - old.gradient[n:]
    for e in range(m):
        grad[e, [2 * e, 2 * e + n]] -= 1 / (DEPTH * det[e])
        grad[e, k_old + 2 * e:k_old + 2 * e + 2] = 1 / (DEPTH * contrast[e])
    if rate_variance is not None:
        grad[:, k_old:] *= np.sqrt(rate_variance / (p * (1 - p) / SHOTS)).ravel()
    out = copy.copy(est)
    out.fit = GateFit(np.r_[old.log_inverse, value],
                      np.vstack([np.hstack([old.gradient, np.zeros((n + m, 2 * m))]), grad]),
                      np.r_[old.variances, (p * (1 - p) / SHOTS).ravel()])
    out.refresh = np.vstack([est.refresh, errors])
    assert est.refresh_shots == SHOTS
    return out


def with_oracle(est: Analysis, angles: np.ndarray) -> Analysis:
    old, m = est.fit, est.n // 2
    out = copy.copy(est)
    out.fit = GateFit(np.r_[old.log_inverse, -np.log(np.cos(angles))],
                      np.vstack([old.gradient, np.zeros((m, old.gradient.shape[1]))]), old.variances)
    return out


def thin(hist: np.ndarray, counts: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Remove shots uniformly without replacement: distributed as a smaller multinomial draw."""
    return np.array([rng.multivariate_hypergeometric(h, c) for h, c in zip(hist, counts, strict=True)])


def run_case(label: str, families: list[int], condition: str, profile: str) -> dict[str, Any]:
    start = time.monotonic()
    bank, terms, psi, exact = CASES[label]()
    eb = build_expanded_bank(label, bank)
    n, words = bank.n, eb.all_words
    gates = [s.clifford.gates for s in bank.b["settings"]]
    flips = [zz_flips(g, n, wrong_pair=condition == "wrong_pair") for g in gates]
    clean_raw, prep_raw = rp09._state_probabilities(bank, psi, EPS)
    lost = np.concatenate([blocks(n)[1], blocks(n)[3]])
    transfer = loss_transfer(n, eb.basis, lost)
    sector, n_sec, _ = build_ambient_word_matrix(n, eb.basis, eb.hf, words, single_loss=False)
    hf1, _, n1 = build_ambient_word_matrix(n, eb.basis, eb.hf, words)
    lost_rows = loss_diagonal_matrix(n, lost, words)
    idx, masks, signs, loc, _ = select_pool_readers(eb, "pure_z")
    loc_zz = [np.hstack([a, zz_hits(g, m, n)]) for a, g, m in zip(loc, gates, masks, strict=True)]
    # The oracle knows both the angle and the pair it acts on. The probe always assumes (a, a+2).
    loc_true = [np.hstack([a, zz_hits(g, m, n, wrong_pair=condition == "wrong_pair")])
                for a, g, m in zip(loc, gates, masks, strict=True)]
    wheres = {"none": loc, "probe": loc_zz, "oracle": loc_true}
    agg = build_reader_aggregation(idx, len(words))
    bases: dict[str, np.ndarray] = {}
    rows: dict[str, list[dict[str, float]]] = {}
    pulls = []

    with device_profile(profile):
        a0, b0 = t.device(n)
        n_g = len(bank.idx)

        def spread(total: int) -> np.ndarray:
            return total // n_g + (np.arange(n_g) < total % n_g).astype(np.int64)

        counts_pilot = spread(t.PILOT)
        total = 16_000_000 - t.PILOT - 400_000 - 60_000 * n
        counts_end = {"none": spread(total), "oracle": spread(total), "probe": spread(total - n * SHOTS)}
        for fam in families:
            # Same seed path and draw order as sccg_state_loss.run_case; additions use their own stream.
            key = fam + 80000
            rng, extra_rng = np.random.default_rng([20261222, key]), np.random.default_rng([20261225, key])
            perm = rng.permutation(n).tolist()
            groups = [perm[:3], perm[3:6]] + [perm[q:q + 2] for q in range(6, n, 2)]
            truth = [(g, t.channel(a0[g], b0[g], True)) for g in groups]
            rates = t.pattern(key, n)
            drift = float(rng.choice([0.8, 1.0, 1.2]))
            early = np.full(n // 2, ANGLE)
            scale = 1.0
            if condition in ("varied", "late"):
                early = extra_rng.uniform(0.04, 0.12, n // 2)
                scale = float(extra_rng.choice([0.8, 1.0, 1.2]))
            final = early * scale
            seen = early if condition == "late" else final

            def dist(src: np.ndarray, factor: float, angles: np.ndarray) -> np.ndarray:
                return apply(twirl(law(src, gates, rates, n, factor), flips, angles), truth)

            pilot_law = dist(prep_raw, 1.0, early)
            dirty, clean = dist(prep_raw, drift, final), dist(clean_raw, drift, final)
            hist = register(truth, n, EPS / 4, rng)
            refresh = t.probe(a0, b0, rates * drift, EPS / 4, rng)
            pilot = draw(pilot_law, counts_pilot, rng).astype(np.int64)
            endpoint = draw(dirty, counts_end["none"], rng).astype(np.int64)
            shift = float(exact + rng.normal(0.0, 1e-4))
            target, const = rp09._hamiltonian_target(bank.words, terms, shift)
            est = Analysis(dict(
                hist=hist, refresh=refresh, w=np.zeros((int(bank.sizes.sum()), 2)),
                loc=np.vstack(eb.target_loc), const=const, shift=shift, sizes=bank.sizes,
                masks=np.concatenate(bank.masks), sign=np.concatenate(bank.sign)))
            est.arm("learned")
            factor = features(est)
            # A ZZ from a+1 leaves X_a unchanged, so the wrong-pair probe sees no ZZ.
            errors = x_probe(a0, b0, rates * drift, 0 * seen if condition == "wrong_pair" else seen,
                             EPS / 4, extra_rng)
            ests = {"none": est, "probe": with_probe(est, errors), "oracle": with_oracle(est, final)}
            ends = {"none": endpoint, "oracle": endpoint,
                    "probe": thin(endpoint, counts_end["probe"], extra_rng)}
            fit = ests["probe"].fit
            z_err = fit.log_inverse[-n // 2:] + np.log(np.cos(0 * seen if condition == "wrong_pair" else seen))
            pulls.append((float(np.sqrt(np.mean(z_err**2))),
                          float(np.mean(z_err**2 / (fit.gradient[-n // 2:] ** 2 @ fit.variances)))))
            prob = pilot / counts_pilot[:, None]
            pen = ridge(bank.sizes, counts_pilot)
            rhs0 = ambient_rhs(sector, n_sec, 0, pad_target(target, len(words)), const)
            for fix in CORRECTIONS:
                e, where = ests[fix], wheres[fix]
                cov, jac, width = moments_for_readers(e, prob, factor, masks, signs, where, counts_pilot)
                p_fit, _ = fit_populations(eb, idx, masks, signs, where, e, prob, counts_pilot)
                mix = transfer @ p_fit
                mix = mix[mix.sum(1) > 1e-3]
                extras = {"sector": csr_matrix((0, len(words))), "hf1": hf1[n_sec:],
                          "site": csr_matrix(mix / mix.sum(1, keepdims=True) @ lost_rows)}
                for name in CONSTRAINTS:
                    extra = extras[name]
                    mat = (vstack([sector, extra], format="csr") @ agg).tocsr()
                    st = build_qp_state(cov, width, pen, counts_end[fix], jac, mat,
                                        np.vstack([rhs0, np.tile(-const, (extra.shape[0], 1))]),
                                        q_b=bases.get(name))
                    if name != "site":
                        bases[name] = st.q_b
                    ev = evaluate_general(e, np.split(st.w0, st.cuts), masks, signs, where, const, dirty,
                                          clean, counts_end[fix], shift, exact, exact, ends[fix])
                    assert not ev["pop_failed"] and not ev["draw_failed"]
                    rows.setdefault(f"{name}/{fix}", []).append(dict(
                        family=fam, draw=ev["draw"], half_width=ev["half_width"], covered=ev["covered_root"],
                        pop_error=ev["error"], loss=ev["loss"], shot=ev["shot"], cal=ev["cal"], mse=ev["mse"]))
    assert n1 == hf1.shape[0] - n_sec
    return dict(label=label, condition=condition, profile=profile, families=families,
                probe_rms_error=float(np.mean([p[0] for p in pulls])),
                probe_mean_square_pull=float(np.mean([p[1] for p in pulls])),
                elapsed_s=round(time.monotonic() - start, 1), rows=rows)


PAIRS = (("site/probe", "site/none"), ("site/probe", "hf1/none"), ("site/probe", "site/oracle"),
         ("hf1/probe", "hf1/none"), ("sector/probe", "sector/none"), ("site/probe", "sector/probe"))


def summarize(case: dict[str, Any], resamples: int = 10000) -> dict[str, Any]:
    cols = {k: {f: np.array([r[f] for r in v], dtype=float) for f in v[0]} for k, v in case["rows"].items()}
    size = len(case["families"])
    pick = np.random.default_rng(17).integers(size, size=(resamples, size))
    arms = {k: dict(
        pred_rmse=float(np.sqrt(c["mse"].mean())), sampled_rmse=float(np.sqrt((c["draw"] ** 2).mean())),
        bias=float(c["pop_error"].mean()), bias_se=float(c["pop_error"].std(ddof=1) / np.sqrt(size)),
        loss=float(c["loss"].mean()), shot_var=float(c["shot"].mean()), cal_var=float(c["cal"].mean()),
        mean_width=float(2 * c["half_width"].mean()), hits=int(c["covered"].sum()), n=size)
        for k, c in cols.items()}
    paired = {}
    for a, b in PAIRS:
        for tag, d in (("pred", cols[a]["mse"] - cols[b]["mse"]),
                       ("sampled", cols[a]["draw"] ** 2 - cols[b]["draw"] ** 2)):
            lo, hi = np.percentile(d[pick].mean(1), [2.5, 97.5])
            paired[f"{a} - {b} {tag}"] = [float(d.mean()), float(lo), float(hi)]
    return dict(arms=arms, paired=paired)


def replay_gate(label: str) -> None:
    """The `none` arms must equal the committed sccg_state_loss rows on shared families."""
    old = json.loads(RECORD.read_bytes())["cases"][f"{label}__guadalupe"]["rows"]
    new = run_case(label, [4000, 4001, 4002], "native", "guadalupe")["rows"]
    for name in CONSTRAINTS:
        for a, b in zip(new[f"{name}/none"], old[name][:3], strict=True):
            for k in a:
                assert abs(a[k] - b[k]) <= 2e-6 * max(1, abs(b[k])), (label, name, k, a[k], b[k])
    print(f"replayed {label}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--case", choices=sorted(CASES), default="beh2_corr_q50")
    ap.add_argument("--condition", choices=CONDITIONS, default="native")
    ap.add_argument("--profile", choices=("guadalupe", "boston"), default="guadalupe")
    ap.add_argument("--start", type=int, default=4100)
    ap.add_argument("--count", type=int, default=40)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    if args.replay:
        return replay_gate(args.case)
    case = run_case(args.case, list(range(args.start, args.start + args.count)), args.condition, args.profile)
    case["summary"] = summarize(case)
    print(f"\n{args.case} {args.condition} {args.profile} n={args.count} {case['elapsed_s']}s "
          f"probe rms {case['probe_rms_error']:.2e} pull^2 {case['probe_mean_square_pull']:.2f}")
    keys = ("pred_rmse", "sampled_rmse", "bias", "bias_se", "loss", "shot_var", "cal_var", "mean_width")
    print(f"{'arm':14}" + "".join(f"{k:>13}" for k in keys) + " hits")
    for k, s in case["summary"]["arms"].items():
        print(f"{k:14}" + "".join(f"{s[f]:13.4f}" for f in keys) + f"{s['hits']:5d}")
    for k, v in case["summary"]["paired"].items():
        print(f"  {k:36} {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]")
    if args.output:
        args.output.write_text(json.dumps(case, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
