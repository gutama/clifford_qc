"""Cross-check the new results against the archived scoring pipeline. No IBM access."""

from pathlib import Path
import numpy as np
from paper_calibrated_subspace import review_stress as s
from paper_calibrated_subspace import boston_beh2 as bb
from paper_calibrated_subspace import review_reference
from paper_calibrated_subspace.review_summary import read

KEYS = (1600, 1601, 1799)


def check_csv(record, target):
    """Allow cross-CPU LAPACK rounding only for archived floating-point observables."""
    assert len(target) == 1
    assert set(record) == set(target.dtype.names)
    for key, value in record.items():
        actual = target[key][0]
        if key in ("arm", "family", "exact", "p"):
            assert value == actual
        else:
            np.testing.assert_allclose(
                value,
                actual,
                atol=1e-7,
                rtol=0,
                err_msg=f"family {record['family']} {record.get('arm', 'reference')} {key}",
            )


def check_coherence(state, data):
    """Enumerate word connections and compare coherent and mixed ideal ratios."""
    bank, _, gates, *_ = state
    hf = bank.b["record"]["hf_index"]
    assert hf == 240 and len(bank.words) == 295
    letters = (np.asarray(bank.words)[:, None] >> (2 * np.arange(8))) & 3
    flips = ((letters == 1) | (letters == 2)) @ (128 >> np.arange(8))
    counts = np.bincount(hf ^ flips, minlength=256)
    outside = np.setdiff1d(np.flatnonzero(counts), s.t.blocks(8)[0])
    assert outside.tolist() == [0, 255] and counts[0] == counts[255] == 37
    assert counts[48] == 0

    tables = bank.score_tables(np.split(data["w"], np.cumsum(bank.sizes)[:-1]))

    def ratio(prob):
        (r, d), _ = s.t.estimate(prob, tables, data["const"], population=True)
        assert d > 0.05
        return 1000 * r / d

    f = np.array([s.amplitudes(g, hf) for g in gates])
    for index in (48, 0):
        l_state = np.array([s.amplitudes(g, index) for g in gates])
        mixed = ratio(0.999 * abs(f) ** 2 + 0.001 * abs(l_state) ** 2)
        shifts = [
            ratio(abs(np.sqrt(0.999) * f + phase * np.sqrt(0.001) * l_state) ** 2) - mixed
            for phase in (1, -1)
        ]
        if index == 48:
            np.testing.assert_allclose(shifts, 0, atol=1e-10, rtol=0)
        else:
            np.testing.assert_allclose(shifts, [0.161429835, -0.161430196], atol=1e-7, rtol=0)
            print("Boston 1600 Original vacuum shifts (0, pi), mHa:", shifts)


def check_profile(directory, profile):
    state = s.t.setup("beh2", Path("."))
    sources = s.sources(state)
    for src in sources.values():
        assert src.min() >= 0
        np.testing.assert_allclose(src.sum(1), 1, rtol=0, atol=1e-12)
    cohort = np.hstack([read(f) for f in sorted(directory.glob(f"review_{profile}_*.csv"))])
    boston = profile == "boston"
    for j in KEYS:
        row = s.t.trial(state, "beh2", j)
        data = s.rp.replay(state, row)
        original = bb.run_family(state, row, data) if boston else None
        for rec in s.family(state, row, data, sources, boston):
            target = cohort[(cohort["family"] == j) & (cohort["arm"] == rec["arm"])]
            check_csv(rec, target)
            if boston:
                for key in ("mse", "draw", "loss", "shot", "cal"):
                    np.testing.assert_allclose(
                        rec[key], original[rec["arm"]][key], atol=1e-8, rtol=0
                    )
        if not boston:
            continue
        if j == 1600:
            check_coherence(state, data)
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
        assert abs(state[0].root - row["root"]) < 1e-10


def check(directory=Path(".")):
    from unittest.mock import patch

    reference = read(directory / "review_reference.csv")
    for row in review_reference.run(KEYS):
        check_csv(
            row, reference[(reference["family"] == row["family"]) & (reference["p"] == row["p"])]
        )
    check_profile(directory, "guadalupe")
    # Local overrides leave the registered device and the caller's state unchanged.
    device, _ = s.recent.marginals("boston")
    with (
        patch.multiple(s.t, device=device, channel=s.recent.capped_channel),
        patch.multiple(s.rp, device=device, channel=s.recent.capped_channel),
    ):
        check_profile(directory, "boston")
    print("Verified both profiles, reference inputs, coherence control and bootstrap scores.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Checks require assertions. Remove -O/-OO and unset PYTHONOPTIMIZE.")
    check()
