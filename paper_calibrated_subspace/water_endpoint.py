"""Remove endpoint-draw variation from all three S5 water plans."""

from pathlib import Path
import argparse
import json

import numpy as np

from paper_calibrated_subspace.allocation import simulate, policy, t
from paper_calibrated_subspace.results import load


def run(cache, dest, part, parts):
    dest.mkdir(exist_ok=True, parents=True)
    old, new = load("validation"), load("followup")
    state = t.setup("water", cache)
    alt = policy("water", load("diagnostics"))
    for i in range(500, 540)[part::parts]:
        key = f"water_{i}"
        result = simulate(state, "water", i, alt, refit=True, integrate=True)
        out = {}
        for label, archive, arm in (
            ("original", old, "original"),
            ("rescaled", old, "allocated"),
            ("allocated", new, "allocated"),
        ):
            row = result[label]
            for col in ("error", "denominator"):
                np.testing.assert_allclose(row[col], archive[key][arm][col], atol=1e-7, rtol=0)
            out[label] = [row[k] for k in ("error", "pop_error", "variance", "pop_den")]
        (dest / f"{key}.json").write_text(json.dumps(out, allow_nan=False))
        print(key, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cache", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    args = ap.parse_args()
    assert __debug__ and 0 <= args.part < args.parts
    run(args.cache, args.dest, args.part, args.parts)
