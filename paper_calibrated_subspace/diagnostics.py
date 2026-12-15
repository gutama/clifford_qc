"""Learned-block post hoc diagnostics. Cache built by replay.py with and without --training."""

from pathlib import Path
import argparse
import json

import numpy as np

from benchmarks.h2o_pooled_design import estimate, digest
from benchmarks.run_mixed_channel import SYSTEMS
from paper_calibrated_subspace.replay import records
from paper_calibrated_subspace.covariance import Analysis, register_variance


def diagnostics(a, h, test):
    ratio, d, shot, g, e = a.gradients(h)
    p = a.refresh.ravel() / a.refresh_shots
    var = p * (1 - p) / a.refresh_shots
    components = np.array([shot, register_variance(a.hist, g), var @ e**2]) * 1e6
    out = dict(components=components.tolist())
    if test:
        _, _, sd, gd, ed = a.gradients(h, denominator=True)
        vd = sd + register_variance(a.hist, gd) + var @ ed**2
        # Ratio curvature is -Cov(linearized quotient, D)/D.
        _, cov = estimate(h, a.tables, a.const)
        shot_cross = np.array([1.0, -ratio]) @ cov.sum(2)[:, 1] / d
        size = a.hist.sum(1)
        prob = a.hist / size[:, None]
        centered = gd - (gd * prob).sum(1)[:, None]
        cal_cross = (((centered * g * prob).sum(1)) / size).sum() + var @ (e * ed)
        out.update(
            relative_se=np.sqrt(vd) / d,
            shot_bias=-1000 * shot_cross / d,
            ratio_bias=-1000 * (shot_cross + cal_cross) / d,
        )
    return ratio, d, out


def run(cache, dest, part, parts):
    dest.mkdir(exist_ok=True, parents=True)
    for name in SYSTEMS:
        for test in (True, False):
            for row in records(name, not test)[part::parts]:
                key = f"{name}_{row['family']}"
                out = dest / (key + ".json")
                if out.exists():
                    continue
                with np.load(cache / (key + ".npz")) as f:
                    a = Analysis(f)
                    a.arm("learned")
                    data = []
                    for obs in row["results"]:
                        h = f[f"observed_{obs['budget']}"].astype(np.int64)
                        assert digest(h) == obs["observed"]
                        ratio, d, z = diagnostics(a, h, test)
                        np.testing.assert_allclose(
                            [1000 * (f["shift"] + ratio - row["root"]), np.sqrt(z["components"][0]), d],
                            obs["learned"],
                            atol=1e-8,
                            rtol=1e-10,
                        )
                        data.append(z)
                out.write_text(json.dumps(data, allow_nan=False))
                print(key, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cache", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    run(**vars(ap.parse_args()))
