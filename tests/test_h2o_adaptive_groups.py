"""Product-group model, block solver and pruning used by the adaptive-groups screen."""
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("scipy")
from scipy.sparse import csr_matrix  # noqa: E402

from benchmarks import h2o_adaptive_groups as study  # noqa: E402
from benchmarks.h2o_gate_scores import rescale  # noqa: E402
from benchmarks.h2o_sector_split import restrictions, sector_basis  # noqa: E402

LIBRARY = Path(study.__file__).with_name("h2o_adaptive_groups_library.json")
RECORD = Path(study.__file__).with_name("h2o_adaptive_groups.json")


@pytest.fixture(scope="module")
def problem():
    saved = json.loads(LIBRARY.read_bytes())
    sets = [tuple((name, tuple(qs)) for name, qs in g) for g in saved["pair_circuits"]]
    letters = [(0, 0)] + [(a, b) for a in range(4) for b in range(4) if a or b]
    # Every word supported on the last two pairs.
    words = sorted((a << 12) | (b << 14) | (c << 16) | (d << 18)
                   for (a, b), (c, d) in itertools.product(letters, repeat=2) if a or b or c or d)
    bank = SimpleNamespace(n=10, words=words, b=dict(record=dict(hf_index=0b1111110000)))
    alpha, beta = study.t.device(10)
    early = SimpleNamespace(log_inverse=np.array([.0013, .0065]))
    model = study.Model(bank, sets, study.t.assignment(alpha, beta), early)
    sector = restrictions(words, 10, [sector_basis()])
    return saved, sets, bank, early, model, study.Design(model, csr_matrix(sector), words)


def test_catalogue_is_every_commuting_two_qubit_set(problem):
    _, sets, *_ = problem
    assert len({study.commuting_set(g) for g in sets}) == 15
    assert max(sum(name == "CZ" for name, _ in g) for g in sets) == 1


def test_model_covariance_matches_the_full_circuit_distribution(problem):
    _, _, bank, early, model, _ = problem
    group = (0, 3, 9, 14, 11)
    view = study.Groups(bank, model, [group], 0.)
    i, cov = model.covariance(group)
    np.testing.assert_array_equal(i, view.idx[0])
    cal = study.t.assignment(*study.t.device(10))
    rates = study.planned_rates(early)
    p = study.noisy(view.gates, view.ideal, {q: rates[len(q) - 1] for q in study.t.locations(10)})[0]
    p = study.assignment_probabilities(p, cal.cal.alpha, cal.cal.beta)
    x = np.random.default_rng(1).normal(size=(len(i), 1))
    hits = [np.column_stack([view.loc[0][:, :10].sum(1), view.loc[0][:, 10:].sum(1)])]
    score = view.score_tables(rescale([x], hits, early.log_inverse), cal.scores)[0][0]
    assert p @ score**2 - (p @ score)**2 == pytest.approx((x.T @ cov @ x).item(), rel=1e-9)


def test_candidate_score_is_the_exact_variance_drop(problem):
    *_, model, design = problem
    rng = np.random.default_rng(2)
    groups = [(0, 0, 0, a, b) for a in range(15) for b in range(15)]
    target = rng.normal(size=len(design.flip))
    design.load(groups)
    share, dual, value = design.optimize(target, np.full(len(groups), 1 / len(groups)), 3)
    trial = np.array([[0, 0, 0, 7, 12]])
    drop = study.SHARE * study.candidate_scores(design, dual, trial)[0]
    j = groups.index(tuple(trial[0]))
    more = share.copy()
    more[j] += study.SHARE
    # A repeated group adds a second, independent block with the same precision.
    assert value - design.solve(target, more)[1] == pytest.approx(drop, rel=1e-7)


def test_pruning_keeps_every_sector_equation_reachable(problem):
    *_, design = problem
    groups = [(0, 0, 0, a, b) for a in range(15) for b in range(15)]
    share = np.random.default_rng(3).dirichlet(np.ones(len(groups)))
    keep = design.prune(groups, share, 150)
    assert len(keep) == len(set(keep)) == 150
    design.load([groups[j] for j in keep])
    normal = design.solve(np.ones(len(design.flip)), np.full(150, 1 / 150))[3]
    assert np.linalg.eigvalsh(normal).min() > 1e-6
    with pytest.raises(ArithmeticError, match="sector equation"):
        design.prune(groups[:3], share[:3], 3)


def test_record_matches_its_rows_and_the_library(problem):
    saved, sets, *_ = problem
    record = json.loads(RECORD.read_bytes())
    groups = [tuple(g) for g in saved["groups"]]
    assert len(set(groups)) == 1344 and max(map(max, groups)) < len(sets)
    assert saved["family"] not in [r["family"] for r in record["rows"]]
    for arm, values in study.summarize(record["rows"]).items():
        assert values == pytest.approx(record["summary"][arm])


@pytest.mark.parametrize("system,size", [("h4", 433), ("lih", 213), ("beh2", 32)])
def test_other_molecule_records_match_their_rows_and_libraries(system, size):
    record = json.loads(RECORD.with_name("adaptive_groups_other_molecules.json").read_bytes())["systems"][system]
    library = json.loads(RECORD.with_name(f"adaptive_groups_library_{system}.json").read_bytes())
    assert len({tuple(g) for g in library["groups"]}) == size and library["family"] == 6000
    assert [r["family"] for r in record["rows"]] == list(range(6001, 6017))
    for arm, values in study.summarize(record["rows"]).items():
        assert values == pytest.approx(record["summary"][arm])


def test_zz_cannot_change_outcomes_of_a_determinant(problem):
    saved, _, bank, _, model, _ = problem
    view = study.Groups(bank, model, [tuple(g) for g in saved["groups"][:40]], 1e-4)
    assert any(any(z) for z in view.zz)
    np.testing.assert_allclose(study.t.twirl_zz(view.lossy, view.zz), view.lossy, atol=1e-14)
