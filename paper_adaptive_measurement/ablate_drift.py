"""Paired common-drift endpoint ablation for the two correlated subspace roots.

Run from the repository root with python -m paper_adaptive_measurement.ablate_drift.
Replay the joint-probe branch of benchmarks.correlated_combined.run_family.
Use the archived pre-drift commitment and record the new histogram digest before any fit.
"""
import csv
import json
from pathlib import Path

import numpy as np

from benchmarks import correlated_combined as cc

HERE = Path(__file__).resolve().parent
SCENARIO = "before/drift_common_10"
CASES = ("beh2_corr_q20_subspace", "hubbard4_u2_subspace")


def replay(case, record):
    spec = cc.build_case_spec(case)
    n, bank, gates = spec["n"], spec["bank"], spec["gates"]
    family = record["family"]
    key = family + 80000
    index = cc.SCENARIOS.index(SCENARIO)
    rng = np.random.default_rng([20261222, key])
    frames = np.random.default_rng([20261226, key])
    noise = cc.zzs.make_noise("combined", n, frames)
    events = [cc.zzs.pauli_events(g, n, noise) for g in gates]
    perm = rng.permutation(n).tolist()
    assert n == 8
    blocks = [perm[:3], perm[3:6], perm[6:]]
    a, b = cc.t.device(n)
    truth = [(g, cc.t.channel(a[g], b[g], True)) for g in blocks]
    rates = cc.t.pattern(key, n)
    drift = float(rng.choice([0.8, 1.0, 1.2]))
    initial = cc.mc.register(truth, n, cc.EPS / 4, rng)
    audit = record["pre_drift_calibration"]["joint"]
    cal = audit["shots"]
    hist = cc.draw_pre_drift_register(
        initial, truth, n, cal, np.random.default_rng([20261227, key, 1])
    )
    assert int(hist.sum()) == cal
    digest = cc._hist_sha256(hist)

    def source():
        laws = cc.zzs.coherent_probabilities(spec["states"], gates, n, noise, frames)
        lost = np.tensordot(spec["lost_weight"][spec["used"]], laws[1:], 1)
        return laws[0], (1 - cc.EPS) * laws[0] + cc.EPS * lost

    a1, b1, channel = cc.apply_readout_drift(a, b, truth, "drift_common_10", key)

    def observe(state, multiplier):
        raw = cc.law(state, gates, rates, n, multiplier)
        return cc.mc.apply(cc.zzs.flip_channel(raw, events), channel)

    pilot_law = observe(source()[1], 1.0)
    clean, dirty = source()
    end_law = observe(dirty, drift)
    clean_law = observe(clean, drift)
    probes = np.random.default_rng([20270201, key, index, 0])
    refresh = cc.zzs.z_probe(a1, b1, rates * drift, noise, cc.EPS / 4, probes)
    joint = cc.zzs.joint_probe(channel, rates * drift, noise, n, cc.EPS / 4, probes)
    # The subspace estimator supplies its own constant and shift after the pilot.
    base = cc.make_scaled_analysis(hist, refresh, spec["eb"], np.array([0., 1.]), 0.)
    factor = cc.features(base)
    est = cc.zzs.with_joint(base, joint, factor)
    loc = [np.hstack([x, cc.zzs.generator_hits(g, m, n)])
           for x, g, m in zip(spec["eb"].target_loc, gates, bank.masks, strict=True)]
    pilot = cc.CorrelatedPilot(spec, est, loc).run(
        pilot_law, cc.PILOT_EFFICIENT, np.random.default_rng([20270202, key, index, 1, 0])
    )
    target, const = bank.target(pilot["v"], pilot["shift"])
    counts = pilot["hist"].sum(1)
    where = spec["where"]["joint"]
    pool = cc.TOTAL_SHOTS - cc.PILOT_EFFICIENT - 80000 - 60000 * n - n * cc.ZZ_SHOTS

    def planner(prior):
        return cc.CorrelatedDriftPlanner(
            spec, est, factor, pilot["hist"] / counts[:, None], counts, where,
            target, const, pool, reg_0=cal, drift_prior=prior,
        )

    w, paid, spend = planner(0.10).plan(calibration=cal)
    off = planner(0.0)
    w_off, paid_off, spend_off = off.plan(calibration=cal)
    assert spend == spend_off == cal
    # At the locked calibration count the register scaling factor is exactly 1.
    jac = [np.hstack([jr, jf]) for jr, jf in zip(off.jac_reg, off.jac_fixed, strict=True)]
    qp = cc.build_qp_state(off.cov, off.widths, off.pen, paid, jac, spec["b_sec"],
                           off.rhs, cal_weight=1.0, q_b=off.q_b)
    fixed = list(np.split(qp.w0, qp.cuts))

    def endpoint(allocation):
        assert allocation.sum() + cal == pool
        seed = [20270203, key, index, cc.ARMS.index("drift/joint"), 0]
        return cc.draw(end_law, allocation, np.random.default_rng(seed)).astype(np.int64)

    same = endpoint(paid)
    result = dict(case=case, family=family, calibration=cal, endpoint=int(paid.sum()),
                  register_sha256=digest)
    for label, weights, allocation, draws in (
        ("aj", w, paid, same), ("fixed", fixed, paid, same),
        ("refit", w_off, paid_off, endpoint(paid_off)),
    ):
        ev = cc.evaluate_correlated_arm(
            spec, est, weights, where, const, end_law, clean_law, allocation,
            pilot["shift"], spec["exact_root"], cc.exact_quotient_on_psi(spec, pilot["v"]), draws,
        )
        assert not ev["failed"]
        result[label] = ev["draw"]
        result[label + "_risk"] = ev["mse"]
        if label == "aj":
            result["selection"] = ev["selection_error"]
    return result


def main():
    archive = json.loads((HERE.parent / "benchmarks/correlated_combined.json").read_bytes())
    assert archive["schema_version"] == "correlated_combined_v2"
    if not __debug__:
        raise RuntimeError("Run without -O for verification")
    temp = HERE / "drift_ablation.csv.tmp"
    with cc.device_profile("guadalupe"), temp.open("w", newline="") as f:
        writer = None
        for case in CASES:
            for row in archive["cases"][case + "__guadalupe"]["rows"]:
                result = replay(case, row)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(result), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(result)
                f.flush()
                old = row["scenarios"][SCENARIO]["arms"]["drift/joint"]
                print(case, row["family"], "AJ minus archive", result["aj"] - old["draw"], flush=True)
    temp.replace(HERE / "drift_ablation.csv")


if __name__ == "__main__":
    main()
