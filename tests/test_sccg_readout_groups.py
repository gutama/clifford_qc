"""Noise-scaled readout-pair detection finds the Boston pairs that the fixed cutoff misses."""
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
from benchmarks import mixed_channel as mc  # noqa: E402
from benchmarks import sccg_readout_groups as study  # noqa: E402

RECORD = Path(study.__file__).with_name("sccg_readout_groups.json")


def test_pair_standard_errors_match_resampling():
    rng = np.random.default_rng(1)
    blocks = [([0, 1, 2], mc.channel(np.full(3, 0.01), np.full(3, 0.02), True)),
              ([3, 4], mc.channel(np.full(2, 0.01), np.full(2, 0.02), True))]
    runs = [study.pair_statistics(mc.register(blocks, 5, 0.0, rng)) for _ in range(300)]
    upper = np.triu_indices(5, 1)
    spread = np.std([c for c, _ in runs], axis=0, ddof=1)[upper]
    np.testing.assert_allclose(np.mean([e for _, e in runs], axis=0)[upper], spread, rtol=0.2)


def test_scaled_rule_fixes_boston_and_keeps_guadalupe():
    boston, guadalupe = study.detection("boston", 60), study.detection("guadalupe", 60)
    assert boston["wrong"]["fixed"] > 0
    assert boston["wrong"]["scaled"] == guadalupe["wrong"]["scaled"] == guadalupe["wrong"]["fixed"] == 0


def test_record_replays_the_confirmatory_errors_and_its_summaries():
    record = json.loads(RECORD.read_bytes())
    declared = json.loads(RECORD.with_name("sccg_zz_confirmatory_S2_beh2_q50_boston.json").read_bytes())
    rows = record["cases"]["boston_confirmatory__fixed"]["rows"]
    for a, b in zip(rows, declared["case"]["rows"]["sector/joint"], strict=True):
        assert a["family"] == b["family"] and a["pop_error"] == pytest.approx(b["pop_error"], abs=1e-5)
    for case in record["cases"].values():
        assert study.summarize(case["rows"]) == pytest.approx(case["summary"], rel=1e-5)


def test_missed_pair_family_is_repaired():
    fixed, scaled = (study.run(rule, "boston", [4221])[0] for rule in ("fixed", "scaled"))
    assert not fixed["groups_correct"] and scaled["groups_correct"]
    assert fixed["pop_error"] > 0.3 and abs(scaled["pop_error"]) < 0.15
