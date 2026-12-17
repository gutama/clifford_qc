"""Exploratory transfer of the mixed-channel study to a recent IBM readout snapshot.

The registered producer (run_mixed_channel.py) and its channel are frozen.
This driver reuses its trial() unchanged and swaps in two things only:

* readout marginals from a recent published snapshot (configs/<device>_marginals.json);
* a capped planted correlation.  Each edge's strength is min(planted, room/2) with
  room = min(p_k(1-p_{k+1}), (1-p_k)p_{k+1}) for the intended input.  The registered
  additive strengths need every single-flip probability to exceed them, which fails
  on low-error devices.  The cap never binds on the registered Guadalupe extract.

Family keys, permutations, drift, gate rates and all shot counts follow the
registered study, so each transfer family pairs with its registered namesake.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from benchmarks import run_mixed_channel as registered
from benchmarks.mixed_channel import bits

STRENGTH = np.array([.0004, .0012, .0016, .002])
CONFIGS = Path(__file__).with_name("configs")


def capped_channel(a, b, correlated):
    """registered channel() with each edge capped at half of its admissible shift."""
    n = len(a)
    x = bits(n)
    flips = x[:, None, :] ^ x[None, :, :]
    p = np.where(x, b, a)
    factors = np.where(flips, p, 1-p)
    mat = factors.prod(2)
    if correlated:
        for k in range(n-1):
            room = np.minimum(p[:, k]*(1-p[:, k+1]), (1-p[:, k])*p[:, k+1])
            strength = np.minimum(STRENGTH[2*x[:, k]+x[:, k+1]], room/2)
            sign = 1-2*(flips[:, :, k] ^ flips[:, :, k+1])
            other = np.delete(factors, [k, k+1], axis=2).prod(2)
            mat += strength*sign*other
        # Where both edges of a middle site bind, an entry is zero up to rounding.
        assert mat.min() > -1e-15
        mat = np.maximum(mat, 0.)
    assert mat.min() >= 0 and np.allclose(mat.sum(0), 1.)
    return mat


def marginals(name):
    src = json.loads((CONFIGS/f"{name}_marginals.json").read_bytes())

    def device(n):
        return tuple(np.array(src[f"prob_meas{x}_prep{1-x}"][:n]) for x in (1, 0))
    return device, src


def water_setup(dest):
    """h2o_pooled_design.setup without its exact-interpreter pin (exploratory runs only)."""
    from benchmarks.h2o_pooled_design import Bank
    dest = Path(dest)
    dest.mkdir(exist_ok=True, parents=True)
    return Bank(dest.parent/"cache.json"), dest


def use(name):
    """Point the registered producer at a recent snapshot and the capped channel."""
    from benchmarks import sector_pilot
    device, src = marginals(name)
    registered.device = device
    registered.channel = capped_channel
    sector_pilot.setup = water_setup
    return src


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="boston")
    ap.add_argument("--system", choices=registered.SYSTEMS, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--families", type=int, nargs="+", default=range(304, 383))
    args = ap.parse_args()
    if not __debug__ or any(os.environ.get(k+"_NUM_THREADS") != "1" for k in ("MKL", "OPENBLAS", "OMP")):
        ap.error("use assertions and one numerical thread")
    src = use(args.device)
    args.dest.mkdir(parents=True, exist_ok=True)
    state = registered.setup(args.system, args.cache)
    for i in args.families:
        out = args.dest/f"{args.system}_{i}.json"
        if out.exists():
            continue
        start = time.monotonic()
        row = registered.trial(state, args.system, i)
        row.update(profile=dict(backend=src["backend"], date=src["date"], sha256=src["sha256"],
                                sites=src["sites"], generator="capped"))
        out.with_suffix(".tmp").write_text(json.dumps(row, allow_nan=False))
        out.with_suffix(".tmp").replace(out)
        print(out.name, round(time.monotonic()-start, 2), flush=True)
