"""Cross-check the new results against the archived scoring pipeline. No IBM access."""

from pathlib import Path
import numpy as np
from paper_calibrated_subspace import review_stress as s
from paper_calibrated_subspace.review_summary import read


def check():
    s.recent.use("boston")
    s.rp.device = s.t.device
    s.rp.channel = s.t.channel
    state = s.t.setup("beh2", Path("."))
    sources = s.sources(state)
    for src in sources.values():
        assert src.min() >= 0
        np.testing.assert_allclose(src.sum(1), 1, rtol=0, atol=1e-12)
    b = state[0]
    cohort = np.hstack([read(f) for f in sorted(Path(".").glob("review_boston_*.csv"))])
    for j in (1600, 1601, 1799):
        row = s.t.trial(state, "beh2", j)
        data = s.rp.replay(state, row)
        pred = s.family(state, row, data, sources, True)
        baseline = s.recent.capped_channel
        assert s.t.channel is baseline
        from paper_calibrated_subspace import boston_beh2 as bb

        original = bb.run_family(state, row, data)
        for rec in pred:
            target = cohort[(cohort["family"] == j) & (cohort["arm"] == rec["arm"])]
            assert len(target) == 1
            for key in rec:
                if key != "arm":
                    np.testing.assert_allclose(rec[key], target[key][0], atol=1e-8, rtol=0)
            for key in ("mse", "draw", "loss", "shot", "cal"):
                np.testing.assert_allclose(rec[key], original[rec["arm"]][key], atol=1e-8, rtol=0)
        # Check dual-table expectation in the bootstrap against explicit score tables.
        hist = data["observed_16"].astype(int)
        h = hist / hist.sum(1)[:, None]
        rng = np.random.default_rng([7132, j])
        for _ in range(4):
            cal = rng.multinomial(1250, data["hist"] / 1250)
            fit = s.Analysis(dict(data, hist=cal))
            fit.arm("learned")
            z = (
                s.t.walsh(s.t.apply(h, fit.dual))[fit.g, fit.masks]
                * fit.sign
                * np.exp(fit.loc @ fit.fit.log_inverse)
            )
            np.testing.assert_allclose(
                fit.const + z @ fit.w,
                s.t.estimate(hist, fit.tables, fit.const)[0],
                atol=1e-12,
                rtol=0,
            )
        assert abs(b.root - row["root"]) < 1e-10
    print("Stress results, original five arms and bootstrap dual scores verified.")


if __name__ == "__main__":
    check()
