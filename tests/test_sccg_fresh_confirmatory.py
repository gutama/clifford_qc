"""Verification tests for the fresh measurement-only SCCG confirmatory run (families 9600-9799)."""
from __future__ import annotations

import copy
import json

import pytest

pytest.importorskip("scipy")
from benchmarks import sccg_fresh_confirmatory as conf  # noqa: E402

DECL = conf.load()


def test_declaration_is_consistent_and_measurement_only() -> None:
    conf.check(DECL)
    assert DECL["status"] == "frozen"
    assert DECL["plan_omega_mode"] == "zero"
    assert DECL["seed_inclusive_max_added"] is True
    specs = conf.cohort_specs(DECL)
    assert set(specs) == {"primary", "S2_beh2_boston_16M", "S3_lih_guadalupe_16M"}
    all_fams = [f for s in specs.values() for f in conf.families(s)]
    assert len(all_fams) == len(set(all_fams)) == 200
    assert min(all_fams) == 9600 and max(all_fams) == 9799


def test_invalid_declarations_are_refused() -> None:
    bad = copy.deepcopy(DECL)
    bad["plan_omega_mode"] = "pilot"
    with pytest.raises(ValueError, match="plan_omega_mode"):
        conf.check(bad)

    bad = copy.deepcopy(DECL)
    bad["primary"]["family_start"] = 3000
    bad["primary"]["family_end"] = 3079
    with pytest.raises(ValueError, match="used families"):
        conf.check(bad)

    bad = copy.deepcopy(DECL)
    bad["secondary_claims"][1]["family_start"] = 9600
    bad["secondary_claims"][1]["family_end"] = 9679
    with pytest.raises(ValueError, match="shares families"):
        conf.check(bad)

    with pytest.raises(ValueError, match="differs"):
        conf.check(dict(DECL, source_sha256={"benchmarks/sccg_fresh_confirmatory.py": "0" * 64}))

    with pytest.raises(RuntimeError, match="reviewed and frozen"):
        conf.require_frozen(dict(DECL, status="draft"))


def test_committed_verdict_matches_cohort_files_and_invariants() -> None:
    decl_sha = conf.sha256(conf.DECLARATION)
    parts = {sid: json.loads(conf.part_path(sid).read_bytes()) for sid in conf.cohort_specs(DECL)}
    recomputed = conf.finalize(DECL, decl_sha, parts)
    committed = json.loads(conf.OUTPUT.read_bytes())

    assert committed["declaration_sha256"] == decl_sha
    assert committed["plan_omega_mode"] == "zero"
    assert recomputed["primary_gates"] == committed["primary_gates"]
    assert recomputed["primary_gates"]["ALL_PRIMARY_GATES_PASSED"] is True

    # Verify measurement-only and seed-inclusive cap invariants on every single family across all cohorts.
    for sid, part in parts.items():
        assert part["plan_omega_mode"] == "zero"
        assert part["telemetry"]["all_plan_omega_zero"] is True
        assert part["telemetry"]["max_added_selected"] <= int(DECL["candidate"]["max_added"])
        for row in part["per_family_compact"]:
            assert row["plan_omega"] == 0.0
            assert row["G_added"] <= int(DECL["candidate"]["max_added"])
        assert sid == part["_provenance"]["stage"]

    for claim, rec in recomputed["secondary_holm_bonferroni"].items():
        saved = committed["secondary_holm_bonferroni"][claim]
        assert rec["claimed"] == saved["claimed"]
        assert rec["all_ucls_pass"] == saved["all_ucls_pass"]
        assert rec["holm_p"] == pytest.approx(saved["holm_p"], rel=1e-12, abs=1e-15)
    assert committed["secondary_holm_bonferroni"]["S1_beh2_guadalupe_two_loss"]["claimed"] is True
    assert committed["secondary_holm_bonferroni"]["S2_beh2_boston_16M"]["claimed"] is True
    assert committed["secondary_holm_bonferroni"]["S2_beh2_boston_16M__two_loss"]["claimed"] is True
    assert committed["secondary_holm_bonferroni"]["S3_lih_guadalupe_16M"]["claimed"] is False
