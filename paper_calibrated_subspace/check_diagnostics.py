"""Fast archive and numerical checks for the post hoc study. No plotting dependency."""

import itertools
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paper_calibrated_subspace import check_covariance as cov
from paper_calibrated_subspace import results
from paper_calibrated_subspace import hardware
from paper_calibrated_subspace.stress import masked
from paper_calibrated_subspace.water_array import array_inputs, sparse_fit
from benchmarks.mixed_channel import channel, device, apply, calibration
from benchmarks.run_mixed_channel import SYSTEMS


def check_tables():
    tables = cov.check()
    here = Path(__file__).resolve().parent
    coverage = (here / "coverage.tex").read_text().splitlines()[4:8]
    paired = (here / "two_targets.tex").read_text().splitlines()[4:8]
    import csv

    with (here / "targets.csv").open() as f:
        targets = list(csv.DictReader(f))
    for name, line, pairs in zip(SYSTEMS, coverage, paired, strict=True):
        r = tables[name, "learned", 16]
        values = [
            str(r[3]),
            f"{r[4]:.3f}",
            str(r[5]),
            f"{r[6]:.3f}",
            str(r[9]),
            f"{r[10]:.3f}",
            f"{100 * r[7]:.1f}--{100 * r[8]:.1f}",
        ]
        assert line.split(" & ")[1:] == values[:-1] + [values[-1] + r" \\"]
        cells = [a["root_hits"] + "/" + a["endpoint_hits"] for a in targets if a["bank"] == name]
        assert pairs.split(" & ")[1:] == cells[:-1] + [cells[-1] + r" \\"]
        for a in targets:
            if a["bank"] == name:
                stats = tables[name, "learned", int(a["budget_M"])]
                assert int(a["root_hits"]) == stats[5] and int(a["split_hits"]) == stats[9]
                assert int(a["d_failures"]) == 0


def controls():
    rng = np.random.default_rng(730)
    m = rng.dirichlet(np.ones(4), size=4)
    z = np.arange(4)
    p = 0.002
    # Explicitly enumerate all masks and all patterns of failed requested flips.
    ref = np.zeros_like(m)
    for requested in z:
        for failed in z:
            if failed & ~requested:
                continue
            weight = (
                p ** int(failed).bit_count() * (1 - p) ** int(requested ^ failed).bit_count() / 4
            )
            ref += weight * m[z ^ requested ^ failed][:, z ^ requested]
    np.testing.assert_allclose(masked(m, p), ref, atol=1e-14)
    # The common floor must apply to calibration AND prediction, even at zero SE.
    score = results.scores(np.ones(40), np.zeros(40), np.arange(39.0), np.zeros(39))
    assert score["normalized_width"] == score["split_width"] == 74.0
    x = array_inputs()
    assert len(np.unique(x, axis=0)) == 32
    a, b = device(10)
    groups = [[0, 4, 5], [3, 2, 1], [8, 9], [6, 7]]
    truth = [(g, channel(a[g], b[g], True)) for g in groups]
    sites, model, edges, _ = sparse_fit(x, truth, 0.0, rng)
    assert sorted(edges) == sorted(sorted(e) for g in groups for e in itertools.pairwise(g))
    assert len(sites) == 10 and len(model) == 4
    # Check full recovery in the population limit and the ordering of inverses.
    law = apply(np.eye(8), [([0, 2, 1], channel(a[:3], b[:3], True))])
    recovered = calibration(law)[1]
    np.testing.assert_allclose(apply(np.eye(8), recovered), law, atol=1e-12)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Checks require assertions. Remove -O/-OO and unset PYTHONOPTIMIZE.")
    controls()
    hardware.check()
    results.diagnostics(False)
    results.other(False)
    check_tables()
    from paper_calibrated_subspace.review_checks import checks
    checks()
    from paper_calibrated_subspace import check_hardware, boston_beh2
    check_hardware.check()
    boston_beh2.check()
    from paper_calibrated_subspace import review_summary, review_verify
    here = Path(__file__).resolve().parent
    transfer = (here / "transfer.tex").read_text()
    for name, first, change, low, high in review_summary.report(here):
        label = f"{first}--{first + 39}"
        expected = f"{label} (${change:.3f}$ $[{low:.3f},{high:.3f}]$)"
        assert expected in transfer, f"{name} sampled MSE mismatch: {expected}"
    review_verify.check(here)
    print(
        "Checked post hoc study, full covariance, input array, mask law, coverage tables, "
        "Boston BeH2 four-fit archive and IBM Kingston hardware archive."
    )
