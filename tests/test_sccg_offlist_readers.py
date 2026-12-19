"""Structural checks only: no endpoint or calibration data."""
import csv
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("scipy")

from benchmarks import audit_offlist_readers as rp
from benchmarks.check_h2o_naive_baseline import pauli_operator


@pytest.mark.parametrize("protected", [False, True])
def test_block_span_matches_dense_pauli_actions(protected):
    # A genuine four-site spin block, all nonidentity words, including
    # purely imaginary actions and new flip masks absent from the target.
    n, hf = 4, 12
    basis = np.array([3, 6, 9, 12])
    target = [3, 12, 17, 18, 68, 80]
    extra = sorted(set(range(1, 256)) - set(target))
    labels, old, new = rp.classify(n, basis, hf, target, extra, protected=protected)

    def action(word):
        full = pauli_operator(n, [(word, 1.)])
        block = full[np.ix_(basis, basis)].ravel()
        loss = full.diagonal().real[[4, 8]] if protected else []
        return np.r_[block.real, block.imag, loss]

    a = np.column_stack([action(w) for w in target])
    b = np.column_stack([action(w) for w in extra])
    assert old == np.linalg.matrix_rank(a)
    assert new == np.linalg.matrix_rank(np.column_stack((a, b)))
    expected = [0 if not v.any() else
                1 if np.linalg.matrix_rank(np.column_stack((a, v))) == old else 2
                for v in b.T]
    assert set(expected) == {0, 1, 2}
    np.testing.assert_array_equal(labels, expected)


def test_loss_rows_change_feasibility():
    # ZI and IZ are opposite on the one-particle sector, equal on vacuum.
    args = (2, np.array([1, 2]), 2, [3], [12])
    assert rp.classify(*args, protected=False)[0].tolist() == [1]
    assert rp.classify(*args, protected=True)[0].tolist() == [2]


def test_classify_empty_inputs():
    basis = np.array([1, 2])
    labels, old, new = rp.classify(2, basis, 2, [], [], protected=True)
    assert labels.tolist() == [] and (old, new) == (0, 0)
    labels, old, new = rp.classify(2, basis, 2, [3], [], protected=True)
    assert labels.tolist() == [] and (old, new) == (1, 1)
    labels, old, new = rp.classify(2, basis, 2, [], [3], protected=True)
    assert labels.tolist() == [2] and (old, new) == (0, 1)


@pytest.fixture
def tiny():
    setting = SimpleNamespace(clifford=SimpleNamespace(gates=[]))
    return SimpleNamespace(n=2, words=[3], b={"settings": [setting]},
                           idx=[[0]], sign=[[1]], masks=[[2]])


@pytest.mark.parametrize("n", [0, 16])
def test_unsupported_qubit_count_rejected(tiny, n):
    tiny.n = n
    with pytest.raises(ValueError, match="1 <= n <= 15"):
        rp.census(tiny)


@pytest.mark.parametrize("field,value", [("sign", -1), ("masks", 1), ("idx", -1)])
def test_corrupt_target_rejected(tiny, field, value):
    setattr(tiny, field, [[value]])
    with pytest.raises(ValueError, match="setting 0"):
        rp.census(tiny)


def test_duplicate_target_rejected(tiny):
    tiny.idx, tiny.sign, tiny.masks = [[0, 0]], [[1, 1]], [[2, 2]]
    with pytest.raises(ValueError, match="duplicate"):
        rp.census(tiny)


def test_signed_offlist_parity():
    # C = H S S H = X, hence C^dagger Z C = -Z on qubit zero.
    gates = [(gate, (0,)) for gate in ("H", "S", "S", "H")]
    setting = SimpleNamespace(clifford=SimpleNamespace(gates=gates))
    bank = SimpleNamespace(n=2, words=[12], b={"settings": [setting]},
                           idx=[[0]], sign=[[1]], masks=[[1]])
    rows, _ = rp.census(bank)
    assert rows.tolist() == [[0, 3, -1, 2], [0, 15, -1, 3]]


def test_beryllium_replay_and_export(tmp_path):
    with rp.REFERENCE.open() as f:
        reference = next(r for r in csv.DictReader(f) if r["bank"] == "beh2")
    bank = rp.trial.beryllium()
    path = tmp_path / "beh2.npz"
    result = rp.audit(bank, reference, path)
    assert result == json.loads(rp.RESULT.read_text())["beh2"]
    with np.load(path, allow_pickle=False) as rows:
        assert not set(rows["word"]).intersection(bank.words)
        assert len(set(zip(rows["setting"], rows["mask"]))) == result["offlist_slots"]
        assert set(rows["sign"]) == {-1, 1}
        for mode in ("sector", "protected"):
            for i, label in enumerate(rows["classes"]):
                assert (rows[mode] == i).sum() == result[mode]["slots"][label]


def test_out_of_sector_reference_rejected():
    with rp.REFERENCE.open() as f:
        reference = next(r for r in csv.DictReader(f) if r["bank"] == "beh2")
    bank = rp.trial.beryllium()
    bank.b["record"] = dict(bank.b["record"], hf_index=0)
    with pytest.raises(ValueError, match="outside spin sector"):
        rp.audit(bank, reference)


def test_cli_check_beh2(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["audit_offlist_readers", "--bank", "beh2", "--check"])
    rp.main()
    payload = json.loads(capsys.readouterr().out)
    assert payload == {"beh2": json.loads(rp.RESULT.read_text())["beh2"]}


def test_archived_census_accounting():
    records = json.loads(rp.RESULT.read_text())
    assert set(records) == set(rp.trial.SYSTEMS)
    assert sum(r["stored"] for r in records.values()) == 123964
    for row in records.values():
        assert row["parity_slots"] == row["stored"] + row["offlist_slots"]
        for mode in ("sector", "protected"):
            r = row[mode]
            assert sum(r["words"].values()) == row["offlist_words"]
            assert sum(r["slots"].values()) == row["offlist_slots"]
            assert r["target_rank"] + r["incremental_rank"] == r["expanded_rank"]
            assert r["added_feasible_dimensions"] == row["offlist_slots"] - r["incremental_rank"]
