"""Freeze both HF plans and swap the endpoint input only. See review_stress.py for environment."""

from pathlib import Path
import csv
import numpy as np
from scipy.sparse import eye
from benchmarks import run_mixed_channel as t
from paper_calibrated_subspace.review_stress import amplitudes
from paper_calibrated_subspace.covariance import Analysis
from paper_calibrated_subspace.oracle import law, setup_family
from paper_calibrated_subspace.replay import replay


def run(keys=range(1600, 1800)):
    state = t.setup("beh2", Path("."))
    bank, a, gates, loc, masks, _, _ = state
    assert 60 in t.blocks(8)[0]
    x, y = [np.array([amplitudes(g, i) for g in gates]) for i in (240, 60)]
    probs = [abs(np.sqrt(1 - p) * x + np.sqrt(p) * y) ** 2 for p in (0, 0.2, 0.5)]
    np.testing.assert_allclose(probs[0], bank.probs, atol=1e-12)
    for j in keys:
        row = t.trial(state, "beh2", j)
        data = replay(state, row)
        truth, rates, _, cal, early, inputs, (v, s), _ = setup_family(state, row, data)
        target, const = bank.target(v, s)
        (ww, cw), _, _, _ = t.plan(
            bank, loc, eye(len(target), format="csr"), inputs, cal, early, t.PILOT, v, s
        )
        est = Analysis(data)
        plans = [
            ("word", np.vstack(ww), cw),
            ("sector", data["w"], data["observed_16"].sum(1).astype(int)),
        ]
        for p, src in zip((0, 0.2, 0.5), probs, strict=True):
            noisy = t.apply(t.twirl_zz(law(src, gates, rates, 8, row["drift"]), masks), truth)
            result = dict(family=j, p=p)
            for key, w, c in plans:
                assert sum(c) == 11200000
                ideal = bank.score_tables(np.split(w, np.cumsum(bank.sizes)[:-1]))
                (nr, dd), _ = t.estimate(src, ideal, const, population=True)
                if key == "word":
                    ref = (nr, dd)
                else:
                    np.testing.assert_allclose([nr, dd], ref, rtol=0, atol=1e-8)
                est.w = w
                est.arm("learned")
                (r, d), cov = t.estimate(noisy, est.tables, const, population=True)
                assert d > 0.05 and dd > 0.05
                g = np.array([1 / d, -r / d**2])
                result[key] = 1e6 * g @ (cov / c).sum(2) @ g
                result[key + "_bias"] = 1e3 * (r / d - nr / dd)
                result[key + "_den"] = d
            yield result


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Checks require assertions. Remove -O/-OO and unset PYTHONOPTIMIZE.")
    with open("review_reference.csv", "w") as out:
        for i, row in enumerate(run()):
            if not i:
                writer = csv.DictWriter(out, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            out.flush()
