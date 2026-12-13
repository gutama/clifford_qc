"""Per-reader inverse attenuation and shared calibration for the H2O experiment."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEPTHS = np.array([128, 64])
SHOTS = 20000  # per gate type and preparation


def exposures(n, gates, masks):
    """Back-propagate output Z masks, counting hits immediately AFTER each gate.

    The second column counts routed CZ instructions. Their decay is calibrated
    end to end, so a routing multiplier must not be applied again.
    """
    z = np.array(masks, dtype=np.int64)
    x = np.zeros_like(z)
    count = np.zeros((len(z), 2), dtype=np.int64)
    for name, qs in reversed(gates):
        a = 1 << (n-1-qs[0])
        if name == "CZ":
            b = 1 << (n-1-qs[1])
            count[:, 1] += ((x | z) & (a | b)) != 0
            z ^= ((x & a) != 0)*b ^ ((x & b) != 0)*a
        else:
            count[:, 0] += ((x | z) & a) != 0
            if name == "H":
                swap = (x ^ z) & a
                x ^= swap
                z ^= swap
            elif name in ("S", "SDG"):
                z ^= x & a
            else:
                raise ValueError(f"unsupported Clifford gate {name}")
    return count


@dataclass(frozen=True)
class GateFit:
    log_inverse: np.ndarray
    gradient: np.ndarray
    variances: np.ndarray


def fit_decay(readout, errors):
    """Fit negative log decay and differentiate in independent primitive rates.

    Coordinates are alpha, beta, H zero/one errors and CZ zero/one errors.
    In particular, both gate calibrations depend on the SAME alpha0, beta0
    as the assignment score. Their errors cannot be propagated independently.
    """
    e = np.asarray(errors)
    if e.shape != (2, 2) or e.dtype.kind not in "iu" or np.any((e < 0) | (e > SHOTS)):
        raise ValueError("invalid gate calibration counts")
    p = e / SHOTS
    contrast = 1-p.sum(axis=1)
    det = readout.determinants[0]
    if det <= 0 or np.any(contrast <= 0):
        raise ArithmeticError("nonpositive gate or readout calibration contrast")
    inv = -np.log(contrast/det) / DEPTHS
    jac = np.zeros((2, 2*readout.n+4))
    jac[:, [0, readout.n]] = -1/(DEPTHS[:, None]*det)
    jac[0, -4:-2] = 1/(DEPTHS[0]*contrast[0])
    jac[1, -2:] = 1/(DEPTHS[1]*contrast[1])
    var = np.r_[readout.parameter_variance, (p*(1-p)/SHOTS).ravel()]
    return GateFit(inv, jac, var)


def correct_moments(base, means, exposure, fit):
    """Transform a block of signed, assignment-corrected single-shot scores."""
    cov, jac, ranges = base
    factors = np.exp(exposure @ fit.log_inverse)
    joint = np.pad(jac, ((0, 0), (0, len(fit.variances)-jac.shape[1]))) + means[:, None]*(exposure @ fit.gradient)
    return cov*np.outer(factors, factors), joint*factors[:, None], ranges*factors


def planning_moments(bank, base, means, hits, fit):
    cov, jac, ranges, _ = base
    blocks = [correct_moments((cov[g], jac[g], ranges[g]),
                              means[g, bank.masks[g]]*bank.sign[g], v, fit)
              for g, v in enumerate(hits)]
    c, j, w = zip(*blocks, strict=True)
    return c, j, w, fit.variances


def rescale(rows, hits, inverse):
    return [x*np.exp(h @ inverse)[:, None] for x, h in zip(rows, hits, strict=True)]


def shared_gradient(bank, corrected, cal, h, hits, fit):
    """Sum target gradients across all settings before taking their covariance.

    corrected includes the fitted attenuation factor exactly once. At this
    step the acquired plan (including weights and counts) is held fixed.
    """
    means = cal.means(h)
    g = np.repeat(np.arange(len(bank.masks)), bank.sizes)
    m = np.concatenate(bank.masks)
    x = np.vstack(corrected)*np.concatenate(bank.sign)[:, None]
    mu = means[g, m]
    n = cal.cal.n
    grad = np.zeros((len(fit.variances) if fit else 2*n, x.shape[1]))
    for q, det in enumerate(cal.cal.determinants):
        bit = 1 << (n-1-q)
        active = np.flatnonzero(m & bit)
        rest = means[g[active], m[active] ^ bit]
        grad[q] = (mu[active]+rest) @ x[active]/det
        grad[q+n] = (mu[active]-rest) @ x[active]/det
    if fit:
        grad += fit.gradient.T @ (np.vstack(hits).T @ (mu[:, None]*x))
    return grad
