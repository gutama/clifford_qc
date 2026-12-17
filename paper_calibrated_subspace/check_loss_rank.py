"""Verify the added rank of the HF loss rows and the disjoint-pair readout circuits."""

from pathlib import Path
import sys

import numpy as np
from scipy.linalg import eigh

from benchmarks import run_mixed_channel as t
from paper_calibrated_subspace.cancellation import protected


def check(name, cache):
    bank, a, circuits, *_ = t.setup(name, cache)
    n = bank.n
    hf = bank.b["record"]["hf_index"]
    ne = hf.bit_count()
    assert hf == (2**ne - 1) << (n - ne)
    gate_types = set()
    for circuit in circuits:
        used = set()
        for g, sites in circuit:
            gate_types.add(g)
            if g == "CZ":
                assert not used.intersection(sites)
                used.update(sites)
    assert gate_types <= {"H", "CZ", "S", "SDG"}
    target, const = bank.target(eigh(bank.b["H"], bank.b["S"])[1][:, 0], bank.root)
    constraint, rhs = protected(bank, a, target, const)
    loss = constraint[a.shape[0] :].toarray()
    residual = loss - (a.T @ (a @ loss.T)).T
    added = np.linalg.matrix_rank(residual, tol=1e-8)
    assert added == ne == (6 if name == "water" else 4)
    assert np.max(abs(loss @ rhs + const)) < 1e-8
    print(
        name,
        a.shape[0],
        a.shape[0] + added,
        sorted(gate_types),
        "ideal wordwise loss diagonals at the bank root",
        loss @ target + const,
        flush=True,
    )


if __name__ == "__main__":
    assert __debug__
    for system in t.SYSTEMS:
        check(system, Path(sys.argv[1]))
