"""Exploratory: electron-loss protection that follows the prepared state (correlated inputs).

The RP-09 correlated benchmark protects the energy estimate against single-electron loss from
the Hartree-Fock determinant only. This script compares, on the same pilot and endpoint draws:

  sector     no loss protection
  hf1, hf2   hard zeros on HF one-loss (and two-loss) states: the RP-09 constraints
  topK       hard zeros on every one-loss state of the K heaviest pilot determinants
  full       hard zeros on the whole one-loss sector
  softM      penalty M * eps^2 * sum_y pi_y R_y^2 over one-loss states y
  site       one hard row per spin orbital q: sum_x p(x) n_q(x) R(x with q emptied) = 0
  site_true  the same rows from the exact populations (simulation diagnostic)

R_y is the estimator's diagonal value on lost state y. Populations p are fitted to the pilot's
corrected pure-Z parities, so no Z-basis setting or added shot is needed. The site rows cancel the
mean loss shift for any site-dependent loss rates, but only while lost states carry no coherence.
`coh` stresses violate that by applying the coherent jump sigma^-_q to the prepared state.

All arms except `E_*` use the target plus off-list pure-Z readers. Nothing here is preregistered.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.optimize import nnls
from scipy.sparse import csr_matrix, vstack

from benchmarks import run_mixed_channel as t
from benchmarks import sccg_rp07_rp09 as rp09
from benchmarks.check_h2o_naive_baseline import pauli_operator
from benchmarks.h2o_pooled_design import draw, estimate, ridge, walsh
from benchmarks.mixed_channel import apply, register, twirl_zz, zz_masks
from benchmarks.noisy_readout_product import ProductReadoutSimulator
from benchmarks.sccg_core import (
    ambient_rhs,
    build_ambient_word_matrix,
    build_expanded_bank,
    build_reader_aggregation,
    device_profile,
    evaluate_general,
    load_bank_state,
    loss_diagonal_matrix,
    moments_for_readers,
    pad_target,
    word_bitmasks,
)
from benchmarks.sccg_pricing import build_qp_state
from benchmarks.sccg_rp01_rp02 import select_pool_readers
from benchmarks.sector_pilot import blocks
from paper_calibrated_subspace.cancellation import features
from paper_calibrated_subspace.covariance import Analysis
from paper_calibrated_subspace.oracle import law

EPS = 1e-3  # total one-electron loss probability in the simulated preparation
TOPS = (2, 4, 8)
SOFTS = (0.1, 1.0, 10.0, 100.0, 1000.0)
ARCHIVE = Path(__file__).with_name("sccg_rp09_correlated.json")


def loss_transfer(n: int, basis: np.ndarray, lost: np.ndarray) -> np.ndarray:
    """T[q, y, x] = 1 when emptying occupied qubit q of determinant x leaves state y."""
    where = {int(y): i for i, y in enumerate(lost)}
    out = np.zeros((n, len(lost), len(basis)))
    for j, x in enumerate(basis):
        for q in range(n):
            bit = 1 << (n - 1 - q)
            if int(x) & bit:
                out[q, where[int(x) ^ bit], j] = 1.0
    return out


def fit_populations(eb: Any, idx: list, masks: list, signs: list, loc: list, est: Analysis,
                    prob: np.ndarray, counts: np.ndarray) -> tuple[np.ndarray, int]:
    """Weighted nonnegative fit of determinant populations to corrected pilot Z parities."""
    flip, phase, _ = word_bitmasks(eb.all_words, eb.n)
    word = np.concatenate(idx)
    group = np.repeat(np.arange(len(idx)), [len(i) for i in idx])
    keep = flip[word] == 0
    scale = np.exp(np.vstack(loc) @ est.fit.log_inverse)
    z = walsh(apply(prob, est.dual))[group, np.concatenate(masks)]
    mean = (z * scale * np.concatenate(signs))[keep]
    weight = (np.sqrt(counts[group]) / scale)[keep]
    parity = np.array([i.bit_count() % 2 for i in range(1 << eb.n)])
    design = 1.0 - 2.0 * parity[eb.basis[None, :] & phase[word[keep], None]]
    norm = np.full((1, len(eb.basis)), 10 * weight.max())
    p, _ = nnls(np.vstack([design * weight[:, None], norm]), np.r_[mean * weight, norm[0, 0]])
    rank = int(np.linalg.matrix_rank(np.vstack([design, np.ones(len(eb.basis))])))
    return p / p.sum(), rank


def jump_probabilities(bank: Any, psi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ideal setting distributions after a jump on each qubit: (occupation, dephased, coherent)."""
    n = bank.n
    zero = np.zeros(n)

    def probs(v: np.ndarray) -> np.ndarray:
        sim = ProductReadoutSimulator(v, n, zero, zero, p1=0.0, p2=0.0, routing=2.0)
        return np.array([sim.probabilities(s) for s in bank.b["settings"]])

    unit: dict[int, np.ndarray] = {}
    occ, deph, coh = np.zeros(n), [], []
    for q in range(n):
        bit = 1 << (n - 1 - q)
        v = np.zeros(1 << n, dtype=complex)
        src = np.array([x for x in range(1 << n) if x & bit])
        v[src ^ bit] = psi[src]
        occ[q] = np.linalg.norm(v) ** 2
        if occ[q] < 1e-12:  # an empty orbital cannot lose an electron
            occ[q] = 0.0
            deph.append(probs(psi))
            coh.append(probs(psi))
            continue
        v /= math.sqrt(occ[q])
        mix = 0.0
        for y in np.flatnonzero(np.abs(v) ** 2 > 1e-14):
            if y not in unit:
                e = np.zeros(1 << n, dtype=complex)
                e[y] = 1.0
                unit[y] = probs(e)
            mix = mix + np.abs(v[y]) ** 2 * unit[y]
        deph.append(mix)
        coh.append(probs(v))
    return occ, np.array(deph), np.array(coh)


def beh2_case(q_val: float) -> tuple[Any, list, np.ndarray, float]:
    """The RP-09 two-determinant BeH2 state with doubly excited weight q_val."""
    bank = load_bank_state("beh2")[0][0]
    src = json.loads((Path(__file__).parent / "configs/phase19_banks/beh2.json").read_bytes())
    terms = [(int(w), float.fromhex(c)) for w, c in src["coefficients_hex"]]
    h = pauli_operator(8, terms)
    hf = int(bank.b["record"]["hf_index"])
    dbl = max((int(j) for j in blocks(8)[0] if j != hf), key=lambda j: abs(h[j, hf]))
    psi = np.zeros(1 << 8, dtype=complex)
    psi[hf] = math.sqrt(1 - q_val)
    psi[dbl] = -math.sqrt(q_val) if h[dbl, hf].real > 0 else math.sqrt(q_val)
    return bank, terms, psi, float(np.real(psi.conj() @ (h @ psi)))


CASES = {
    "beh2_corr_q20": lambda: beh2_case(0.20),
    "beh2_corr_q50": lambda: beh2_case(0.50),
    "hubbard4": rp09._compile_hubbard4_bank,
}


def run_case(label: str, families: list[int], profile: str, no_zz: bool = False) -> dict[str, Any]:
    start = time.monotonic()
    bank, terms, psi, exact = CASES[label]()
    eb = build_expanded_bank(label, bank)
    n, words = bank.n, eb.all_words
    gates = [s.clifford.gates for s in bank.b["settings"]]
    zz = [zz_masks(g, n) for g in gates]
    clean_raw, prep_raw = rp09._state_probabilities(bank, psi, EPS)
    occ, deph_raw, coh_raw = jump_probabilities(bank, psi)
    share = occ / occ.sum()
    np.testing.assert_allclose(
        prep_raw, (1 - EPS) * clean_raw + EPS * np.tensordot(share, deph_raw, 1), atol=1e-12)

    lost = np.concatenate([blocks(n)[1], blocks(n)[3]])
    transfer = loss_transfer(n, eb.basis, lost)
    true_p = np.abs(psi[eb.basis]) ** 2
    sector, n_sec, _ = build_ambient_word_matrix(n, eb.basis, eb.hf, words, single_loss=False)
    hf1, _, n1 = build_ambient_word_matrix(n, eb.basis, eb.hf, words)
    hf2, _, n2 = build_ambient_word_matrix(n, eb.basis, eb.hf, words, two_loss=True)
    lost_rows = loss_diagonal_matrix(n, lost, words)
    pools = {k: select_pool_readers(eb, k)[:4] for k in ("target", "pure_z")}
    agg = {k: build_reader_aggregation(v[0], len(words)) for k, v in pools.items()}
    readers = {k: np.concatenate(v[1]).size for k, v in pools.items()}
    bases: dict[Any, np.ndarray] = {}
    rows: dict[str, list[dict[str, float]]] = {}
    fits = []

    with device_profile(profile):
        a0, b0 = t.device(n)
        n_g = len(bank.idx)

        def spread(total: int) -> np.ndarray:
            return total // n_g + (np.arange(n_g) < total % n_g).astype(np.int64)

        counts_pilot = spread(t.PILOT)
        counts_end = spread(16_000_000 - t.PILOT - 400_000 - 60_000 * n)
        for fam in families:
            # Same seed path and draw order as run_correlated_benchmark, checked by --replay.
            key = fam + 80000
            rng = np.random.default_rng([20261222, key])
            perm = rng.permutation(n).tolist()
            groups = [perm[:3], perm[3:6]] + [perm[q:q + 2] for q in range(6, n, 2)]
            truth = [(g, t.channel(a0[g], b0[g], True)) for g in groups]
            rates = t.pattern(key, n)
            drift = float(rng.choice([0.8, 1.0, 1.2]))

            def dist(src: np.ndarray, factor: float) -> np.ndarray:
                p = law(src, gates, rates, n, factor)
                return apply(p if no_zz else twirl_zz(p, zz), truth)

            pilot_law, dirty, clean = dist(prep_raw, 1.0), dist(prep_raw, drift), dist(clean_raw, drift)
            hist = register(truth, n, EPS / 4, rng)
            refresh = t.probe(a0, b0, rates * drift, EPS / 4, rng)
            pilot = draw(pilot_law, counts_pilot, rng).astype(np.int64)
            endpoint = draw(dirty, counts_end, rng).astype(np.int64)
            shift = float(exact + rng.normal(0.0, 1e-4))
            target, const = rp09._hamiltonian_target(bank.words, terms, shift)
            padded = pad_target(target, len(words))
            est = Analysis(dict(
                hist=hist, refresh=refresh, w=np.zeros((int(bank.sizes.sum()), 2)),
                loc=np.vstack(eb.target_loc), const=const, shift=shift, sizes=bank.sizes,
                masks=np.concatenate(bank.masks), sign=np.concatenate(bank.sign)))
            est.arm("learned")
            factor = features(est)
            prob = pilot / counts_pilot[:, None]
            pen = ridge(bank.sizes, counts_pilot)
            moments = {k: moments_for_readers(est, prob, factor, *v[1:], counts_pilot)
                       for k, v in pools.items()}
            p_fit, rank = fit_populations(eb, *pools["pure_z"], est, prob, counts_pilot)
            fits.append((0.5 * float(np.abs(p_fit - true_p).sum()), rank))
            heavy = np.argsort(-p_fit, kind="stable")
            site_deph = [dist(x, drift) for x in deph_raw]
            site_coh = [dist(x, drift) for x in coh_raw]

            def hard(states: np.ndarray) -> tuple[csr_matrix, np.ndarray]:
                return lost_rows[states], np.tile(-const, (len(states), 1))

            def site(p: np.ndarray) -> tuple[csr_matrix, np.ndarray]:
                mix = transfer @ p
                mix = mix[mix.sum(1) > 1e-3]
                mix /= mix.sum(1, keepdims=True)
                return csr_matrix(mix @ lost_rows), np.tile(-const, (len(mix), 1))

            def fixed(mat: csr_matrix, n_loss: int) -> tuple[csr_matrix, np.ndarray]:
                return mat[n_sec:], np.tile(-const, (n_loss, 1))

            pi = transfer.sum(0) @ p_fit
            pi /= pi.sum()
            empty = csr_matrix((0, len(words))), np.zeros((0, 2))
            arms: dict[str, tuple] = {
                "E_hf1": ("target", fixed(hf1, n1), 0.0, "hf1"),
                "E_site": ("target", site(p_fit), 0.0, None),
                "sector": ("pure_z", empty, 0.0, "sector"),
                "hf1": ("pure_z", fixed(hf1, n1), 0.0, "hf1"),
                "hf2": ("pure_z", fixed(hf2, n2), 0.0, "hf2"),
                "full": ("pure_z", hard(np.arange(len(lost))), 0.0, "full"),
                "site": ("pure_z", site(p_fit), 0.0, None),
                "site_true": ("pure_z", site(true_p), 0.0, "site_true"),
            }
            for k in TOPS:
                reach = transfer[:, :, heavy[:k][p_fit[heavy[:k]] > 1e-3]].sum((0, 2))
                arms[f"top{k}"] = ("pure_z", hard(np.flatnonzero(reach)), 0.0, None)
            for m in SOFTS:
                arms[f"soft{m:g}"] = ("pure_z", empty, m, "sector")

            for name, (pool, (extra, extra_rhs), soft, cache) in arms.items():
                cov, jac, width = moments[pool]
                _, masks, signs, loc = pools[pool]
                mat = (vstack([sector, extra], format="csr") @ agg[pool]).tocsr()
                rhs = np.vstack([ambient_rhs(sector, n_sec, 0, padded, const), extra_rhs])
                slot = (pool, cache)
                kwargs: dict[str, Any] = {}
                if soft:
                    root_pi = np.sqrt(pi)[:, None]
                    kwargs = dict(gamma=soft * EPS**2, penalty_d=-root_pi * const,
                                  penalty_t=(lost_rows @ agg[pool]).toarray() * root_pi)
                try:
                    st = build_qp_state(cov, width, pen, counts_end, jac, mat, rhs,
                                        q_b=bases.get(slot) if cache else None, **kwargs)
                except ValueError as err:
                    if "infeasible" not in str(err):
                        raise
                    rows.setdefault(name, []).append(dict(infeasible=1.0))
                    continue
                if cache:
                    bases[slot] = st.q_b
                ev = evaluate_general(est, np.split(st.w0, st.cuts), masks, signs, loc, const, dirty,
                                      clean, counts_end, shift, exact, exact, endpoint)
                tables = ev["tables"]
                assert not ev["pop_failed"] and not ev["draw_failed"]

                def pop(src: np.ndarray) -> np.ndarray:
                    return np.array(estimate(src, tables, const, population=True)[0])

                rd0 = pop(clean)

                def moved(rd: np.ndarray) -> float:
                    r, d = (1 - EPS) * rd0 + EPS * rd
                    return float(1000 * (r / d - rd0[0] / rd0[1]))

                sd, sc = (np.array([pop(x) for x in site_deph]), np.array([pop(x) for x in site_coh]))
                rows.setdefault(name, []).append(dict(
                    family=fam, draw=ev["draw"], half_width=ev["half_width"], covered=ev["covered_root"],
                    pop_error=ev["error"], loss=ev["loss"], shot=ev["shot"], cal=ev["cal"], mse=ev["mse"],
                    coh_loss=moved(share @ sc),
                    site_worst=max(abs(moved(x)) for x in sd),
                    coh_site_worst=max(abs(moved(x)) for x in sc)))
                # The native mixture must be the occupation-weighted sum of single-site jumps.
                assert abs(moved(share @ sd) - ev["loss"]) < 1e-7
    return dict(label=label, no_zz=no_zz, families=families, profile=profile, exact_energy=exact, readers=readers,
                population_tv_mean=float(np.mean([f[0] for f in fits])),
                population_rank=[min(f[1] for f in fits), len(eb.basis)],
                elapsed_s=round(time.monotonic() - start, 1), rows=rows)


def summarize(case: dict[str, Any], base: str = "hf1", resamples: int = 10000) -> dict[str, Any]:
    out = {}
    ref = case["rows"][base]
    rng = np.random.default_rng(17)
    pick = rng.integers(len(ref), size=(resamples, len(ref)))
    for name, recs in case["rows"].items():
        if any("infeasible" in r for r in recs):
            out[name] = dict(infeasible=sum("infeasible" in r for r in recs), n=len(recs))
            continue
        col = {k: np.array([r[k] for r in recs], dtype=float) for k in recs[0]}
        item = dict(
            n=len(recs), pred_rmse=float(np.sqrt(col["mse"].mean())),
            sampled_rmse=float(np.sqrt((col["draw"] ** 2).mean())),
            mean_bias=float(col["pop_error"].mean()), loss=float(col["loss"].mean()),
            shot_var=float(col["shot"].mean()), cal_var=float(col["cal"].mean()),
            coh_loss_rms=float(np.sqrt((col["coh_loss"] ** 2).mean())),
            site_worst=float(col["site_worst"].mean()), coh_site_worst=float(col["coh_site_worst"].mean()),
            mean_width=float(2 * col["half_width"].mean()), hits=int(col["covered"].sum()))
        for tag, a, b in (("pred", col["mse"], np.array([r["mse"] for r in ref])),
                          ("sampled", col["draw"] ** 2, np.array([r["draw"] for r in ref]) ** 2)):
            delta = a - b
            lo, hi = np.percentile(delta[pick].mean(1), [2.5, 97.5])
            item[f"d_{tag}_mse"] = [float(delta.mean()), float(lo), float(hi)]
        out[name] = item
    return out


def replay_gate(profile: str = "guadalupe") -> None:
    """Reproduce the archived RP-09 rows for the four shared arms on families 2100-2109."""
    old = json.loads(ARCHIVE.read_bytes())["rp09_correlated"]
    pairs = [(c, c, {"E_hf1": "E_both", "hf1": "F_purez", "hf2": "F_purez_hard2l"})
             for c in ("beh2_corr_q20", "beh2_corr_q50")]
    # In RP-09's sector_only Hubbard run "hard2l" means HF one-loss rows.
    pairs += [("hubbard4", "hubbard4_mott_sector_only", {"sector": "F_purez", "hf1": "F_purez_hard2l"}),
              ("hubbard4", "hubbard4_mott_full1l", {"full": "F_purez"})]
    done: dict[str, Any] = {}
    for case, archived, names in pairs:
        if case not in done:
            done[case] = summarize(run_case(case, list(range(2100, 2110)), profile))
        for mine, theirs in names.items():
            a, b = done[case][mine], old[archived]["summary"][theirs]
            for x, y in (("pred_rmse", "pred_rmse"), ("sampled_rmse", "sampled_rmse"), ("loss", "mean_loss"),
                         ("shot_var", "shot_var"), ("cal_var", "cal_var"), ("mean_width", "mean_width"),
                         ("hits", "root_hits")):
                assert abs(a[x] - b[y]) < 1e-6 * max(1, abs(b[y])), (archived, mine, x, a[x], b[y])
            print(f"replayed {archived}/{theirs}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replay", action="store_true", help="only check the archived RP-09 arms")
    ap.add_argument("--case", choices=sorted(CASES), action="append")
    ap.add_argument("--start", type=int, default=4000)
    ap.add_argument("--count", type=int, default=40)
    ap.add_argument("--profile", choices=("guadalupe", "boston"), default="guadalupe")
    ap.add_argument("--no-zz", action="store_true", help="diagnostic: remove the simulated twirled ZZ noise")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    if args.replay:
        return replay_gate()
    record = dict(evidence="exploratory", eps=EPS, cases={})
    for label in args.case or sorted(CASES):
        case = run_case(label, list(range(args.start, args.start + args.count)), args.profile, args.no_zz)
        case["summary"] = summarize(case)
        record["cases"][label] = case
        print(f"\n{label} {args.profile} n={args.count} {case['elapsed_s']}s "
              f"population TV {case['population_tv_mean']:.4f} rank {case['population_rank']}")
        print(f"{'arm':10}{'predRMSE':>9}{'sampRMSE':>9}{'bias':>8}{'loss':>8}{'cohloss':>8}{'site':>8}"
              f"{'cohsite':>8}{'shot':>8}{'cal':>8}{'width':>8}{'hit':>4}  d_pred_mse [95%]")
        for name, s in case["summary"].items():
            if "infeasible" in s:
                print(f"{name:10} infeasible {s['infeasible']}/{s['n']}")
                continue
            print(f"{name:10}" + "".join(f"{s[k]:{w}.4f}" for k, w in (
                ("pred_rmse", 9), ("sampled_rmse", 9), ("mean_bias", 8), ("loss", 8), ("coh_loss_rms", 8),
                ("site_worst", 8), ("coh_site_worst", 8), ("shot_var", 8), ("cal_var", 8), ("mean_width", 8)))
                + f"{s['hits']:4d}  {s['d_pred_mse'][0]:+.4f} [{s['d_pred_mse'][1]:+.4f},{s['d_pred_mse'][2]:+.4f}]")
    if args.output:
        args.output.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
