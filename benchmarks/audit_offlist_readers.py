"""RP-01: signed parity census on fixed molecular circuits. No fitted moments."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmarks import run_mixed_channel as trial
from benchmarks.h2o_pooled_design import Bank
from benchmarks.sector_pilot import blocks
from paper_calibrated_subspace.readers import decode

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "paper_calibrated_subspace/readers.csv"
RESULT = ROOT / "benchmarks/sccg_offlist_readers.json"
CLASSES = ("null", "representable", "block_only")
TOL = 1e-10


def census(bank):
    """Return (setting, packed word, sign, output mask) in setting/mask order."""
    if not 1 <= bank.n <= 15:
        raise ValueError(
            f"unsupported qubit count {bank.n}; packed int32 word codes require 1 <= n <= 15"
        )
    target = set(bank.words)
    if len(target) != len(bank.words) or 0 in target:
        raise ValueError("expected distinct nonidentity target words")
    seen = set()
    rows = []
    digest = hashlib.sha256()
    for g, (setting, idx, signs, masks) in enumerate(zip(
            bank.b["settings"], bank.idx, bank.sign, bank.masks, strict=True)):
        stored = {}
        for i, sign, mask in zip(idx, signs, masks, strict=True):
            if not 0 <= i < len(bank.words) or bank.words[i] in stored:
                raise ValueError(f"setting {g}: invalid or duplicate target index")
            stored[bank.words[i]] = (sign, mask)
        physical = decode(bank.n, setting.clifford.gates)
        if {w: pair for w, pair in physical.items() if w in target} != stored:
            raise ValueError(f"setting {g}: target word, sign or mask mismatch")
        seen.update(stored)
        # Decoder emits increasing masks. Commit the complete physical map,
        # even for settings whose target counts happen to coincide.
        table = np.array([(g, w, s, m) for w, (s, m) in physical.items()], dtype="<i4")
        if not np.array_equal(table[:, 3], np.arange(1, 1 << bank.n)):
            raise ValueError(f"setting {g}: incomplete parity basis")
        digest.update(table.tobytes())
        rows.append(table[[w not in target for w in physical]])
    if seen != target:
        raise ValueError("uncovered target word")
    return np.concatenate(rows), digest.hexdigest()


def classify(n, basis, hf, targets, candidates, *, protected):
    """Classify distinct off-list words in one ambient real action space.

    Each XOR mask occupies disjoint matrix entries. Even/odd Y counts
    occupy independent real/imaginary coordinates for real coefficients.
    One triangle suffices by Hermiticity. Overall column signs (including
    i**#Y after separating quadratures) cannot affect span or rank.
    """
    words = np.concatenate((targets, candidates)).astype(np.int64)
    labels = np.zeros(len(candidates), dtype=np.int8)
    if not len(words):
        return labels, 0, 0
    letters = (words[:, None] >> (2 * np.arange(n))) & 3
    bits = 1 << np.arange(n - 1, -1, -1)
    flip = ((letters == 1) | (letters == 2)) @ bits
    phase = (letters >= 2) @ bits
    key = 2 * flip + ((letters == 2).sum(axis=1) % 2)
    parity = np.array([i.bit_count() % 2 for i in range(1 << n)])
    loss = [hf ^ int(b) for b in bits if hf & int(b)]
    old_rank = new_rank = 0
    order = np.argsort(key, kind="stable")
    for group in np.split(order, np.flatnonzero(np.diff(key[order])) + 1):
        x = flip[group[0]]
        inputs = basis[np.isin(basis ^ x, basis) & (basis <= (basis ^ x))]
        if protected and x == 0:
            # Only diagonal words contribute to the hard single-loss rows.
            inputs = np.r_[inputs, loss].astype(int)
        if not len(inputs):
            continue  # identically zero action
        matrix = 1. - 2. * parity[inputs[:, None] & phase[group]]
        count = np.count_nonzero(group < len(targets))
        old, singular, _ = np.linalg.svd(matrix[:, :count], full_matrices=False)
        rank = int(np.count_nonzero(singular > TOL))
        old_rank += rank
        new_rank += rank
        if count == len(group):
            continue
        old = old[:, :rank]
        added = matrix[:, count:]
        residual = added - old @ (old.T @ added)
        labels[group[count:] - len(targets)] = np.where(
            np.linalg.norm(residual, axis=0) <= TOL, 1, 2)
        new_rank += int(np.linalg.matrix_rank(matrix, tol=TOL)) - rank
    return labels, old_rank, new_rank


def audit(bank, reference, export=None):
    rows, digest = census(bank)
    slots = len(bank.idx) * ((1 << bank.n) - 1)
    counts = dict(settings=len(bank.idx), words=len(bank.words), stored=slots - len(rows))
    if any(int(reference[k]) != v for k, v in counts.items()):
        raise ValueError("target census differs from archived bank")
    words, inverse = np.unique(rows[:, 1], return_inverse=True)
    hf = int(bank.b["record"]["hf_index"])
    basis = blocks(bank.n)[0]
    if hf not in basis:
        raise ValueError("reference outside spin sector")
    result = dict(**counts, signed_map_sha256=digest, parity_slots=slots,
                  offlist_slots=len(rows), offlist_words=len(words))
    columns = []
    for name in ("sector", "protected"):
        protected = name == "protected"
        labels, old, new = classify(bank.n, basis, hf, bank.words, words, protected=protected)
        if old != int(reference["rank"]) + (hf.bit_count() if protected else 0):
            raise ValueError(f"{name}: baseline action rank differs from manuscript")
        slot_labels = labels[inverse]
        columns.append(slot_labels)
        result[name] = dict(
            target_rank=old, expanded_rank=new, incremental_rank=new - old,
            added_feasible_dimensions=len(rows) - (new - old),
            words=dict(zip(CLASSES, np.bincount(labels, minlength=3).tolist())),
            slots=dict(zip(CLASSES, np.bincount(slot_labels, minlength=3).tolist())),
        )
    if export is not None:
        # Preserve repeats: equal words in distinct settings are separate readers.
        np.savez_compressed(export, setting=rows[:, 0], word=rows[:, 1],
                            sign=rows[:, 2], mask=rows[:, 3], classes=CLASSES,
                            sector=columns[0], protected=columns[1])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", choices=trial.SYSTEMS, action="append")
    parser.add_argument("--cache", type=Path, help="optional frozen water circuit cache file")
    parser.add_argument("--export", type=Path, help="directory for per-bank signed NPZ tables")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path)
    mode.add_argument("--check", action="store_true", help="compare selected banks to committed census")
    args = parser.parse_args()
    if not __debug__:
        parser.error("dependency integrity checks require assertions")
    if args.export:
        args.export.mkdir(parents=True, exist_ok=True)
    with REFERENCE.open() as f:
        refs = {r["bank"]: r for r in csv.DictReader(f)}
    results = {}
    for name in dict.fromkeys(args.bank or refs):
        if name == "water":
            # Structural construction only, not a pinned statistical replay.
            bank = Bank(args.cache)
        elif name == "beh2":
            bank = trial.beryllium()
        else:
            bank = trial.prepare(name, None)
        results[name] = audit(bank, refs[name], args.export / f"{name}.npz" if args.export else None)
    if args.check:
        expected = json.loads(RESULT.read_text())
        if any(row != expected.get(name) for name, row in results.items()):
            raise SystemExit("off-list reader census changed")
    data = json.dumps(results, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(data)
    else:
        print(data, end="")


if __name__ == "__main__":
    main()
