"""Predicted energy shift from lost electrons, at the endpoint and in calibration."""
import json

import numpy as np
import pytest

pytest.importorskip("scipy")
from benchmarks import automatic_shot_split as split  # noqa: E402
from benchmarks import h2o_adaptive_groups as groups  # noqa: E402
from benchmarks import loss_aware_planner as study  # noqa: E402
from benchmarks import mixed_channel as mc  # noqa: E402
from benchmarks.sccg_core import load_bank_state  # noqa: E402


def register_law(truth, loss):
    """Exact calibration distribution, scaled to look like a very large register."""
    x = mc.bits(8)
    states = np.diag(1 - loss * x.sum(1))
    i, q = np.nonzero(x)
    states[i, i ^ (1 << (7 - q))] = loss
    return mc.apply(states, truth) * 1e9


def test_loss_slope_matches_the_exact_shift_and_the_penalty_removes_it(tmp_path):
    state = load_bank_state("beh2", tmp_path)[0]
    bank, sector = state[:2]
    library = [tuple(g) for g in json.loads(split.library_path("beh2").read_bytes())["groups"]]
    fam, model, design, _, target, const = groups.prepare(state, "beh2", 9001)
    hf, pool, rate = bank.b["record"]["hf_index"], groups.endpoint_shots(8) + split.REGISTER, 1e-5
    views = [groups.Groups(bank, model, library, loss) for loss in (0., rate)]
    fams = [fam | dict(hist=register_law(fam["truth"], loss), loss=loss) for loss in (0., rate)]
    aware = study.LossPlanner(views[0], design, sector, fam, target, pool, hf)
    plain = split.Planner(views[0], design, sector, fam, target, pool)
    slopes = []
    for planner in (plain, aware):
        weights, counts, shots, _ = planner.plan(None)
        assert counts.sum() + shots == pool
        errors = [groups.evaluate(v, f, weights, counts, const, bank.root, ("gates", "zz"))[0]
                  for v, f in zip(views, fams, strict=True)]
        slope = 1000 * aware.slope(weights).sum()
        assert slope == pytest.approx((errors[1] - errors[0]) / rate, rel=.01, abs=2.)
        slopes.append(abs(slope))
    assert slopes[1] < slopes[0] / 10


def test_record_matches_its_rows():
    path = split.library_path("beh2").with_name("loss_aware_planner.json")
    record = json.loads(path.read_bytes())["systems"]
    assert {k: len(v["rows"]) for k, v in record.items()} == dict(water=8, h4=32, lih=32, beh2=32)
    for system in record.values():
        for arm, values in study.report(system["rows"]).items():
            for key, value in values.items():
                assert value == pytest.approx(system["summary"][arm][key])
