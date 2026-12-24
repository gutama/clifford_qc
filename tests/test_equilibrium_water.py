"""The frozen equilibrium-water basis is intact, well conditioned and different from the stretched one."""
import json

import numpy as np
import pytest

pytest.importorskip("scipy")
from benchmarks import build_h2o_equilibrium_basis as build  # noqa: E402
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
