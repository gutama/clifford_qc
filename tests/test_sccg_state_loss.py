"""State-following loss protection: exact cancellation and the committed exploratory record."""
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")

from benchmarks import sccg_state_loss as study  # noqa: E402
from benchmarks.sector_pilot import blocks  # noqa: E402

RECORD = Path(study.__file__).with_name("sccg_state_loss.json")


def test_loss_transfer_moves_each_occupied_electron():
    basis = blocks(8)[0]
    lost = np.concatenate([blocks(8)[1], blocks(8)[3]])
    transfer = study.loss_transfer(8, basis, lost)
    assert np.array_equal(transfer.sum((0, 1)), [int(x).bit_count() for x in basis])
    q, y, x = np.argwhere(transfer)[7]
    assert int(basis[x]) ^ int(lost[y]) == 1 << (7 - q)


def test_site_rows_cancel_every_dephased_site_and_hf_rows_do_not():
    case = study.run_case("beh2_corr_q50", [4000], "guadalupe")
    row = {k: v[0] for k, v in case["rows"].items()}
    assert case["population_rank"] == [36, 36]
    assert row["site_true"]["site_worst"] < 2e-3 < 0.1 < row["hf1"]["site_worst"]
    assert abs(row["site"]["loss"]) < 0.01 < abs(row["hf1"]["loss"])
    # Site rows see only populations: a coherent jump leaves a nonzero remainder.
    assert row["site_true"]["coh_site_worst"] > row["site_true"]["site_worst"]


def test_record_summaries_follow_from_family_rows():
    cases = json.loads(RECORD.read_bytes())["cases"]
    assert len(cases) == 7
    for case in cases.values():
        again = study.summarize(case, resamples=10)
        for arm, old in case["summary"].items():
            for key in set(old) - {"d_pred_mse", "d_sampled_mse"}:
                assert again[arm][key] == pytest.approx(old[key], abs=1e-5, rel=1e-5)
