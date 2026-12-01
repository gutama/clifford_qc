"""Fixed-data exploratory comparators, distinct from precision certificates."""
from __future__ import annotations

from numbers import Integral

import numpy as np

from .linalg import solve_projected
from .pencil import hermitian_parameter_layout, hermitian_parameters, _validated_covariance


def partitioned_pencil(session, cache, blocks, *, solver_options=None):
    """Solve predeclared principal subpencils using the same joint measurements.

    Blocks are positions in the declared bank (not global generator IDs). The
    full bank must be covered; overlap between blocks is allowed. The minimum
    of the block energies is a best-block approximation, NOT an estimate of
    the full-span eigenvalue with a guaranteed bias or coverage. This is a
    principal-subspace partitioning comparator, not a reproduction of every
    published partitioned QSE construction.
    """
    m = len(session.indices)
    blocks = tuple(tuple(block) for block in blocks)
    if (not blocks or any(not b or len(set(b)) != len(b) for b in blocks)
            or any(isinstance(i, (bool, np.bool_)) or not isinstance(i, Integral)
                   or not 0 <= int(i) < m for b in blocks for i in b)
            or set(i for b in blocks for i in b) != set(range(m))):
        raise ValueError("nonempty unique-position blocks must cover the full bank")
    s, h = session.matrices(cache)
    options = dict(solver_options or {})
    rows = []
    for block in blocks:
        ix = np.ix_(block, block)
        try:
            point = solve_projected(s[ix], h[ix], **options)
            rows.append({"block": list(block), "energy": float(point.ground_energy),
                         "rank": point.effective_rank, "error": None})
        except (ValueError, np.linalg.LinAlgError) as exc:
            rows.append({"block": list(block), "energy": None, "rank": None,
                         "error": f"{type(exc).__name__}: {exc}"})
    failed = sum(row["error"] is not None for row in rows)
    valid = [row["energy"] for row in rows if row["energy"] is not None]
    return {"status": "incomplete" if failed else "completed", "blocks": rows,
            "energy": min(valid) if valid and not failed else None,
            "diagnostic_best_successful_block": min(valid) if valid else None,
            "failed_blocks": failed, "additional_shots": 0,
            "scope": "best declared principal block, not full-bank ground-root coverage"}


def _from_coordinates(coords, size):
    matrix = np.zeros((size, size), complex)
    for (i, j, part), value in zip(hermitian_parameter_layout(size), coords, strict=True):
        matrix[i, j] += value if part == "real" else 1j*value
    return np.triu(matrix)+np.triu(matrix, 1).conj().T


def trimmed_gaussian_posterior(session, cache, *, draws=200, seed=0, delta=.05,
                                minimum_accepted=20, solver_options=None):
    """Approximate flat-prior Gaussian pencil posterior restricted to PD overlap.

    Draw S/H jointly in the Hermitian coordinate basis from the plug-in
    measured covariance. Rejection restricts the Gaussian to positive overlap
    and full retained rank; it is a declared approximate posterior, not a
    calibrated confidence interval or an exact likelihood/posterior from the
    raw multinomial counts. Report every rejection, and abstain below the
    declared number of accepted draws. Never use to claim an adaptive stop.
    """
    from ..sampled_reference import nonnegative_integer

    draws = nonnegative_integer(draws, "draws")
    minimum_accepted = nonnegative_integer(minimum_accepted, "minimum_accepted")
    seed = nonnegative_integer(seed, "seed")
    if not (draws >= minimum_accepted >= 2 and 0 < delta < 1):
        raise ValueError("require draws >= minimum_accepted >= 2 and delta in (0,1)")
    m = len(session.indices)
    s, h = session.matrices(cache)
    center = np.concatenate((hermitian_parameters(s), hermitian_parameters(h)))
    covariance = _validated_covariance(session.entry_covariance(cache), m)
    values, vectors = np.linalg.eigh(covariance)
    square_root = vectors*np.sqrt(np.maximum(values, 0))
    rng = np.random.default_rng(seed)
    options = dict(solver_options or {})
    accepted = []
    rejections = {"nonpositive_overlap": 0, "reduced_rank": 0, "solve_failure": 0}
    for _ in range(draws):
        sample = center + square_root@rng.normal(size=center.size)
        ss = _from_coordinates(sample[:m*m], m)
        hh = _from_coordinates(sample[m*m:], m)
        try:
            if np.linalg.eigvalsh(ss)[0] <= 0:
                rejections["nonpositive_overlap"] += 1
                continue
            point = solve_projected(ss, hh, **options)
            if point.effective_rank != m:
                rejections["reduced_rank"] += 1
                continue
            energy = float(point.ground_energy)
            if not np.isfinite(energy):
                raise ValueError("nonfinite posterior sample")
        except (ValueError, np.linalg.LinAlgError):
            rejections["solve_failure"] += 1
            continue
        accepted.append(energy)
    finished = len(accepted) >= minimum_accepted
    interval = None
    if finished:
        low, median, high = np.quantile(accepted, [delta/2, .5, 1-delta/2])
        interval = {"lower": float(low), "median": float(median), "upper": float(high),
                    "posterior_mass": 1-delta}
    return {"status": "completed" if finished else "insufficient_accepted_draws",
            "draws": draws, "seed": seed, "accepted": len(accepted), "rejections": rejections,
            "posterior_interval": interval, "additional_shots": 0,
            "scope": "approximate joint Gaussian plug-in posterior with PD/full-rank trimming; not coverage"}


__all__ = ["partitioned_pencil", "trimmed_gaussian_posterior"]
