"""The frozen equilibrium-water basis is intact, well conditioned and different from the stretched one."""
import json

import numpy as np
import pytest

pytest.importorskip("scipy")
from benchmarks import build_h2o_equilibrium_basis as build  # noqa: E402
from benchmarks import equilibrium_water as screen  # noqa: E402
from benchmarks.check_h2o_naive_baseline import exact_bank  # noqa: E402

RECORD = json.loads(build.OUTPUT.read_bytes())["systems"]["h2o_qsci_equilibrium"]


def test_digests():
    body = {k: v for k, v in RECORD.items() if k != "basis_sha256"}
    assert build.digest(RECORD["hamiltonian_terms"]) == RECORD["hamiltonian_sha256"]
    assert build.digest(body) == RECORD["basis_sha256"]


def test_basis_reaches_the_ground_state():
    s, h, root, ground, hf = exact_bank(dict(system=dict(source=str(build.OUTPUT.relative_to(build.ROOT)),
                                                        id="h2o_qsci_equilibrium")))
    d = np.sqrt(np.diag(s).real)
    assert np.linalg.cond(s / np.outer(d, d)) < 2
    assert 0 <= root - ground < 1e-8
    assert root == pytest.approx(RECORD["source_exact_packet_energy"], abs=1e-9)
    assert 1000 * (h[0, 0].real - root) == pytest.approx(35.32, abs=.01)


def test_geometry_is_half_the_stretched_one():
    stretched = json.loads(build.FROZEN.read_bytes())["systems"]["h2o_qsci_stretched"]["construction"]
    here = RECORD["construction"]
    assert here["bond_scale"] == 1 and stretched["bond_scale"] == 2
    for a, b in zip(here["geometry_angstrom"], stretched["geometry_angstrom"], strict=True):
        assert a[0] == b[0]
        np.testing.assert_allclose(2 * np.array(a[1]), b[1])
    assert here["active_spatial_orbitals"] == stretched["active_spatial_orbitals"]


def test_library_has_distinct_valid_groups():
    groups = json.loads(build.OUTPUT.parents[1].joinpath("equilibrium_water_library.json").read_bytes())["groups"]
    assert len(groups) == len(set(map(tuple, groups))) == 1299
    assert all(len(g) == 5 and 0 <= min(g) and max(g) < 15 for g in groups)


def test_record_matches_its_rows():
    record = json.loads(build.OUTPUT.parents[1].joinpath("equilibrium_water.json").read_bytes())
    assert [r["family"] for r in record["rows"]] == list(range(8201, 8217))
    for part, groups in screen.report(record["rows"]).items():
        flat = groups if part == "drift" else dict(all=groups)
        saved = record["summary"][part] if part == "drift" else dict(all=record["summary"][part])
        for scenario, arms in flat.items():
            for arm, values in arms.items():
                for key, value in values.items():
                    assert value == pytest.approx(saved[scenario][arm][key])


def test_planner_and_pilot_together():
    """The combined ratio quoted in the write-up."""
    rows = json.loads(build.OUTPUT.parents[1].joinpath("equilibrium_water.json").read_bytes())["rows"]
    before, after = (np.array([x["error"]**2 + x["shot"] for x in arms]) for arms in (
        [r["drift"]["scenarios"]["base"]["current/1"] for r in rows],
        [r["pilot"]["arms"]["library/0.5"] for r in rows]))
    draws = np.random.default_rng(0).integers(0, 16, (20000, 16))
    interval = np.percentile(after[draws].mean(1) / before[draws].mean(1), [2.5, 97.5])
    assert after.mean() / before.mean() == pytest.approx(.182, abs=.001)
    np.testing.assert_allclose(interval, [.12, .29], atol=.005)
    assert (after < before).all()
