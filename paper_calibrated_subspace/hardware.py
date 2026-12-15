"""Export the logical BeH2 measurement bank. No backend connection or job submission."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmarks.run_mixed_channel import beryllium


def simulate(gates):
    """Independent ideal check with qubit 0 as the high bit."""
    state = np.zeros(256, complex)
    state[0] = 1
    idx = np.arange(256)
    for name, sites in gates:
        bit = 1 << (7 - sites[0])
        on = (idx & bit) != 0
        if name == "H":
            state = (np.where(on, -state, state) + state[idx ^ bit]) / np.sqrt(2)
        elif name == "X":
            state = state[idx ^ bit]
        elif name == "CZ":
            state[on & ((idx & (1 << (7 - sites[1]))) != 0)] *= -1
        elif name in ("S", "SDG"):
            state[on] *= 1j if name == "S" else -1j
        else:
            raise ValueError(name)
    return abs(state) ** 2


def manifest():
    bank = beryllium()
    settings = []
    for i, z in enumerate(bank.b["settings"]):
        gates = [("X", [q]) for q in range(4)] + list(z.clifford.gates)
        np.testing.assert_allclose(simulate(gates), bank.probs[i], atol=1e-13)
        readers = [
            [int(bank.words[j]), int(sign), int(m)]
            for j, sign, m in zip(bank.idx[i], bank.sign[i], bank.masks[i], strict=True)
        ]
        settings.append(dict(index=i, gates=gates, readers=readers))
    assert len(settings) == 32 and len(set(j for s in settings for j, _, _ in s["readers"])) == 295
    return (
        json.dumps(
            dict(
                status="logical circuits only",
                n=8,
                initial="00000000",
                measure="Z on all after gates",
                bit_order="q0 most significant output bit",
                reader_fields=["Pauli code", "sign", "output parity mask"],
                settings=settings,
            ),
            separators=(",", ":"),
        )
        + "\n"
    )


def check(write=False):
    path = Path(__file__).with_name("beh2_settings.json")
    s = manifest()
    if write:
        path.write_text(s)
    else:
        assert path.read_text() == s


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    check(p.parse_args().write)
