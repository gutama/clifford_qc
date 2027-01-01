"""Invariants of the adaptive-rank benchmark and consistency of its committed record."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
from benchmarks import mixed_channel as mc  # noqa: E402
from benchmarks import rank_coupling_study as rc  # noqa: E402
from benchmarks import summarize_rank_coupling as summary  # noqa: E402

RECORD = Path(__file__).resolve().parents[1] / "benchmarks" / "rank_coupling_study.json.gz"


@pytest.fixture(scope="module")
def design() -> rc.Design:
    return rc.Design("beh2_q20", Path("unused"))


def setup(d: rc.Design, shots: int = 2_000_000, seed: int = 0):
    a, b = rc.t.device(d.n)
    truth = [(g, rc.t.channel(a[g], b[g], True)) for g in ([0, 1, 2], [3, 4, 5], [6, 7])]
    rng = np.random.default_rng(seed)
    cal = rc.Calibration(rc.register(truth, d.n, 800_000, rng))
    law = mc.apply(d.ideal, truth)
    return truth, cal, law, rc.draw(law, rc.spread(shots, d.groups), rng)


def test_noiseless_pilot_recovers_pencil_and_keeps_every_generator(design: rc.Design) -> None:
    truth, cal, law, _ = setup(design)
    cal.blocks = truth
    cal.dual = [(g, np.linalg.inv(m)) for g, m in truth]
    cal.scores = mc.apply(rc.walsh(np.eye(1 << design.n)), truth, inverse=True)
    cal.single = cal.scores.astype(np.float32)
    gls = rc.Gls(design, cal, law * 1e9, 0.0)
    gls.jac[:] = 0.0
    gls.load(gls.pilot)
    s, h = rc.matrices(design, gls.words())
    np.testing.assert_allclose(s, design.s, atol=1e-9)
    np.testing.assert_allclose(h, design.h, atol=1e-9)
    pick = rc.direction(design, gls, "coupling", s, h)
    assert pick["rank"] == design.size and abs(pick["selection"]) < 1e-3


def test_weights_match_word_estimates_and_conserve_sector_targets(design: rc.Design) -> None:
    _, cal, _, hist = setup(design)
    gls = rc.Gls(design, cal, hist, rc.DRIFT)
    target = np.random.default_rng(1).normal(size=(len(design.bank.words), 2))
    w = gls.weights(target)
    np.testing.assert_allclose(w.T @ gls.y, target.T @ gls.words(), atol=1e-9)
    summed = np.zeros_like(target)
    np.add.at(summed, design.word, w)
    for words, dense, _, _ in design.parts:
        np.testing.assert_allclose(dense @ summed[words], dense @ target[words], atol=1e-8)


def test_calibration_and_drift_jacobian_match_finite_differences(design: rc.Design) -> None:
    truth, cal, law, _ = setup(design)
    col, step = 1, 1e-6
    sites, mat = cal.blocks[0]
    p = mat[:, col]
    move = np.zeros_like(mat)
    move[0, col], move[1, col] = step, -step

    def means(blocks: list) -> np.ndarray:
        dual = [(g, np.linalg.inv(m)) for g, m in blocks]
        return rc.walsh(mc.apply(law, dual))[design.owner, design.mask] * design.sign

    slope = (means([(sites, mat + move), *cal.blocks[1:]]) - means([(sites, mat - move), *cal.blocks[1:]])) / (2 * step)
    k = len(mat)
    lam, u = np.linalg.eigh((np.diag(p) - np.outer(p, p)) * k / cal.shots)
    coef = (u[:, 1:].T @ (move[:, col] / step)) / np.sqrt(lam[1:])
    jac = cal.jacobian(design, law, 0.0)[:, col * (k - 1):(col + 1) * (k - 1)]
    np.testing.assert_allclose(jac @ coef, slope, atol=1e-6)
    assert cal.jacobian(design, law, 0.1).shape[1] == cal.jacobian(design, law, 0.0).shape[1] + 2 * design.n + 1


def test_reported_pilot_variance_matches_repeated_draws(design: rc.Design) -> None:
    _, cal, law, hist = setup(design)
    gls = rc.Gls(design, cal, hist, 0.0)
    gls.jac[:] = 0.0  # shots only: the calibration is held fixed below
    gls.load(gls.pilot)
    v = rc.ritz(design.s, design.h, np.arange(design.size))[1]
    target, _ = design.functional(v, v, design.root)
    w = gls.weights(target[:, None])[:, 0]
    rng = np.random.default_rng(2)
    table = gls.tables(w[:, None])[0]
    draws = [(rc.draw(law, gls.pilot, rng) / gls.pilot[:, None] * table).sum() for _ in range(1500)]
    assert np.var(draws) / gls.variance([target])[0] == pytest.approx(1.0, abs=0.15)


def test_coupling_rule_drops_uncoupled_and_keeps_weakly_overlapping_directions() -> None:
    """A direction is judged by its energy coupling against noise, never by its overlap eigenvalue."""
    class Fixed:
        def variance(self, targets: list) -> np.ndarray:
            return np.array([1e-4 * (abs(x) ** 2).sum() for x in targets])

    class Plain:
        def functional(self, x: np.ndarray, v: np.ndarray, _: float) -> tuple[np.ndarray, float]:
            return np.array([np.linalg.norm(x) * np.linalg.norm(v)]), 0.0

    c = 0.95  # generator 1 nearly parallel to the reference; generator 2 orthogonal and barely coupled
    s = np.array([[1, c, 0], [c, 1, 0], [0, 0, 1]], complex)
    frame = np.array([[1, 0, 0], [c, np.sqrt(1 - c * c), 0], [0, 0, 1]])
    physical = np.array([[-1, 0.5, 1e-3], [0.5, 0, 0], [1e-3, 0, 0]])
    keep, log = rc.coupling_rank(s, frame @ physical @ frame.T + 0j, Plain(), Fixed())
    assert keep.tolist() == [0, 1] and len(log) == 1


def test_every_arm_reports_and_reruns_are_identical(design: rc.Design, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rc, "SCENARIOS", ("before/drift_common_10",))
    a = rc.run_cell(design, 4_000_000, 3)
    assert a == rc.run_cell(design, 4_000_000, 3)
    assert set(a["scenarios"]["before/drift_common_10"]) == set(rc.ARMS)


@pytest.mark.skipif(not RECORD.exists(), reason="record not built")
def test_committed_record_reproduces_its_summary_and_first_family(design: rc.Design) -> None:
    record = summary.load(RECORD)
    assert record["schema"] == rc.SCHEMA
    for cell in record["cells"].values():
        assert cell["summary"] == json.loads(json.dumps(summary.summarize(cell["rows"])))
    row = record["cells"]["beh2_q20@16M"]["rows"][0]
    again = rc.run_cell(design, 16_000_000, row["family"])
    for label, arms in row["scenarios"].items():
        for arm, old in arms.items():
            assert again["scenarios"][label][arm]["error"] == pytest.approx(old["error"], rel=1e-4, abs=1e-5)
