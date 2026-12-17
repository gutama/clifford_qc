"""Enumerate physical signed readers without using the compiler's readout map."""

import argparse
import csv
from pathlib import Path

import numpy as np

from benchmarks import run_mixed_channel as trial
from benchmarks.sector_pilot import blocks


def decode(n, gates):
    """Return word -> (sign, output parity mask) for every nonempty parity."""
    masks = np.arange(1, 1 << n)
    # Track i**phase X**x Z**z. Qubit zero is the high bit of the outcome
    # but the low pair of bits in a packed word. Conjugate backwards.
    x = np.zeros((n, len(masks)), dtype=int)
    z = (masks >> np.arange(n - 1, -1, -1)[:, None]) & 1
    phase = np.zeros_like(masks)
    for gate, sites in reversed(gates):
        q = sites[0]
        if gate == "H":
            phase += 2 * x[q] * z[q]
            x[q], z[q] = z[q].copy(), x[q].copy()
        elif gate in ("S", "SDG"):
            phase += (-1 if gate == "S" else 1) * x[q]
            z[q] ^= x[q]
        elif gate == "CZ":
            r = sites[1]
            phase += 2 * x[q] * x[r]
            z[q] ^= x[r]
            z[r] ^= x[q]
        else:
            raise ValueError(gate)
    phase -= (x * z).sum(axis=0)
    assert not np.any(phase % 2)
    words = (1 << (2 * np.arange(n))) @ ((x ^ z) + 2 * z)
    assert len(set(words)) == len(masks) and 0 not in words
    return dict(zip(words, zip(1 - (phase & 2), masks, strict=True), strict=True))


def audit(bank, name):
    index = {word: j for j, word in enumerate(bank.words)}
    hits = np.zeros(len(index), dtype=int)
    missing = extra = wrong = 0
    for g, setting in enumerate(bank.b["settings"]):
        physical = {
            index[w]: pair
            for w, pair in decode(bank.n, setting.clifford.gates).items()
            if w in index
        }
        stored = dict(zip(bank.idx[g], zip(bank.sign[g], bank.masks[g], strict=True), strict=True))
        assert len(stored) == len(bank.idx[g])
        missing += len(physical.keys() - stored.keys())
        extra += len(stored.keys() - physical.keys())
        wrong += sum(physical[j] != stored[j] for j in physical.keys() & stored.keys())
        hits[list(physical)] += 1
    rank = trial.restrictions(bank.words, bank.n, blocks(bank.n)[:1]).shape[0]
    return dict(
        bank=name,
        settings=len(bank.idx),
        words=len(index),
        stored=bank.sizes.sum(),
        physical=hits.sum(),
        missing=missing,
        extra=extra,
        wrong=wrong,
        unread=(hits == 0).sum(),
        singleton=(hits == 1).sum(),
        rank=rank,
        sector_nullity=bank.sizes.sum() - rank,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cache", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    assert __debug__
    with args.output.open("w") as f:
        for name in reversed(trial.SYSTEMS):
            bank = trial.beryllium() if name == "beh2" else trial.prepare(name, args.cache)
            row = audit(bank, name)
            print(row, flush=True)
            if not f.tell():
                writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            assert not any(row[k] for k in ("missing", "extra", "wrong", "unread"))
