"""Replay validation using the paid endpoint count throughout the solve."""

import sys, json
from pathlib import Path
import numpy as np
from paper_calibrated_subspace.allocation import simulate, policy, t
from paper_calibrated_subspace.results import load


def run(cache, dest, part=0, parts=1):
    old = load("validation")
    dest.mkdir(exist_ok=True, parents=True)
    for bank in t.SYSTEMS:
        state = t.setup(bank, cache)
        alt = policy(bank, load("diagnostics"))
        for i in range(500, 540)[part::parts]:
            key = f"{bank}_{i}"
            path = dest / (key + ".json")
            if path.exists():
                continue
            result = simulate(state, bank, i, alt, refit=True)
            np.testing.assert_allclose(
                result["original"]["error"], old[key]["original"]["error"], rtol=0, atol=1e-7
            )
            if bank in ("lih", "beh2"):
                synced = simulate(state, bank, i, alt, align=True)["original"]
                r = t.trial(state, bank, i)
                ref = r["results"][3]["learned"]
                np.testing.assert_allclose(
                    [
                        synced["error"],
                        np.sqrt(synced["components"][0]),
                        synced["denominator"],
                        synced["selection"],
                    ],
                    ref + [r["selection"]],
                    rtol=0,
                    atol=1e-8,
                )
                result.update(registered=ref[0], aligned=synced["error"])
            path.write_text(json.dumps(result, allow_nan=False))
            print(key, flush=True)
        del state


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), *map(int, sys.argv[3:]))
