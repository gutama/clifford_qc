"""Joint S/H risk screening of nested measured overlap eigenspaces.

The admission score is a *heuristic*, not a confidence bound: it uses the
grouped plug-in covariance, a one-count word-resolution floor, and a
whole-pencil perturbation expression in measured-whitened coordinates.
The selected span is data dependent. A reduced solve is a diagnostic of
that span only, not a full-bank root estimate or variational certificate.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Any

import numpy as np

from ..measurement.session import grouped_cache_fingerprint
from .linalg import (DEFAULT_MAX_CONDITION, DEFAULT_NORM_FLOOR, DEFAULT_TAU_S,
                     SubspaceResult, canonical_eigh, normalize_overlap)
from .pencil import _validated_covariance, hermitian_parameter_layout


@dataclass(frozen=True)
class JointRiskPolicy:
    """Predeclared risk budget (energy units) and covariance multiplier."""

    max_error: float
    sigma_multiplier: float = 3.0

    def __post_init__(self):
        for name in ("max_error", "sigma_multiplier"):
            value = getattr(self, name)
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                    or not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be positive and finite")


@dataclass(frozen=True)
class JointSpanEstimate:
    point: SubspaceResult | None
    diagnostics: dict


def _basis(m):
    """Hermitian coordinate basis, matching SharedMeasurement's layout."""
    out = np.zeros((m*m, m, m), complex)
    for k, (i, j, part) in enumerate(hermitian_parameter_layout(m)):
        value = 1. if part == "real" else 1j
        out[k, i, j] = value
        out[k, j, i] = np.conjugate(value)
    return out


def _entry_floor(left, right, shift, word_floor):
    """One-count floors after merging the coefficients of H - shift*S."""
    return np.array([sum(abs(h.coefficients.get(w, 0.)-shift*s.coefficients.get(w, 0.))
                         *word_floor[w] for w in h.coefficients.keys() | s.coefficients.keys())
                     for s, h in zip(left, right, strict=True)], float)


def _frobenius_spread(transformed, factor):
    # Sum E|entry error|^2; no independent-entry assumption. Off-diagonal
    # complex entries are counted twice, as in the Hermitian Frobenius norm.
    spread = float(np.linalg.norm(np.einsum("kab,kl->lab", transformed, factor,
                                          optimize=True)))
    if not math.isfinite(spread):
        raise ValueError("nonfinite projected covariance")
    return spread


def joint_span_diagnostic(session, cache, policy: JointRiskPolicy, *,
                          tau_s=DEFAULT_TAU_S, rel_tau=0., max_condition=DEFAULT_MAX_CONDITION,
                          norm_floor=DEFAULT_NORM_FLOOR) -> JointSpanEstimate:
    """Choose the largest admissible prefix of measured overlap eigenmodes.

    Measure joint fluctuations in S and H-Ec*S after congruence by each
    measured-whitened prefix. Reject a prefix unless its normalized overlap
    lower margin is positive and the perturbation score is within the budget.
    The covariance has cross-block S/H terms from the same joint histograms.
    One-count floors counter zero empirical variance for unobserved outcomes,
    but do not turn the score into statistical coverage. No exact oracle or
    state is consulted. A zero-rank result explicitly abstains.
    """
    if not isinstance(policy, JointRiskPolicy):
        raise TypeError("policy must be a JointRiskPolicy")
    for name, value in (("tau_s", tau_s), ("rel_tau", rel_tau), ("norm_floor", norm_floor)):
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                or not math.isfinite(value) or value < 0):
            raise ValueError(f"invalid {name}")
    if (isinstance(max_condition, (bool, np.bool_)) or not isinstance(max_condition, Real)
            or math.isnan(max_condition) or max_condition <= 0):
        raise ValueError("invalid max_condition")
    if cache.pooling != "assigned":
        raise ValueError("joint risk requires assigned pooling")
    m = len(session.indices)
    diag: dict[str, Any] = {"status": "abstained", "scope": "no stable measured span",
            "evidence": "heuristic_joint_covariance_and_count_floor",
            "required_rank": m, "retained_rank": 0, "unresolved_modes": m,
            "numeric_rank": 0, "max_error": float(policy.max_error),
            "sigma_multiplier": float(policy.sigma_multiplier), "candidates": [],
            "dead_generators": list(range(m)), "excluded_overlap_modes": []}
    S, H = session.matrices(cache)
    if not np.all(np.isfinite(H)):
        raise ValueError("nonfinite Hamiltonian")
    try:
        overlap = normalize_overlap(S, norm_floor=norm_floor)
    except ValueError:
        if np.all(np.isfinite(S)) and not np.any(S.diagonal().real > norm_floor**2):
            return JointSpanEstimate(None, diag)
        raise
    vals, vectors = canonical_eigh(overlap.matrix)
    vals, vectors = vals[::-1], vectors[:, ::-1]
    def excluded(rank):
        # Report overlap modes in the measured normalized coordinate basis
        # (not physical states, and not inverted near-null directions).
        return [{"eigenvalue": float(vals[k]),
                 "normalized_coefficients": [[float(z.real), float(z.imag)]
                    for z in vectors[:, k]]}
                for k in range(rank, len(vals))]

    cutoff = max(tau_s, rel_tau*float(vals[0]), float(vals[0])/float(max_condition))
    numeric_rank = int(np.count_nonzero((vals > cutoff) & (vals > 0)))
    diag.update(numeric_rank=numeric_rank, overlap_eigenvalues=vals.tolist(),
                numeric_cutoff=float(cutoff), live_generators=overlap.indices.tolist(),
                dead_generators=np.flatnonzero(~overlap.live).tolist(),
                excluded_overlap_modes=excluded(0))
    if not numeric_rank:
        return JointSpanEstimate(None, diag)
    functions = session.entry_functionals()
    count = m*m
    sfunc, hfunc = functions[:count], functions[count:]
    word_floor = {}
    for w in session.words:
        shots = cache.shots(w.code)
        if shots < 1:
            raise ValueError("joint risk requires every assigned word measured")
        word_floor[w.code] = min(2., 2./shots)
    s_floor = np.array([sum(abs(c)*word_floor[w] for w,c in f.coefficients.items())
                        for f in sfunc], float)
    covariance = _validated_covariance(session.entry_covariance(cache), m)
    cv, cq = np.linalg.eigh(covariance)
    factor = cq*np.sqrt(np.maximum(cv,0.))
    sfactor, hfactor = factor[:count], factor[count:]
    basis = _basis(m)
    full_frame = np.zeros((m,numeric_rank), complex)
    full_frame[overlap.indices, :] = (vectors[:, :numeric_rank]
                / overlap.scaling[overlap.indices, None] / np.sqrt(vals[:numeric_rank]))
    for rank in range(numeric_rank, 0, -1):
        F = full_frame[:, :rank]
        # Correct the measured metric in the candidate coordinates; avoids
        # treating numerical near-null whitening residual as sampling noise.
        metric = F.conj().T@S@F
        eig, q = np.linalg.eigh((metric+metric.conj().T)/2)
        candidate: dict[str, Any] = {"rank": rank, "accepted": False}
        diag["candidates"].append(candidate)
        if eig[0] <= 0 or not np.all(np.isfinite(eig)):
            candidate["reason"] = "numerical_metric"
            continue
        F = F@(q/np.sqrt(eig))
        measured_s = F.conj().T@S@F
        measured_h = F.conj().T@H@F
        roots, coeff = canonical_eigh((measured_h+measured_h.conj().T)/2)
        if not np.all(np.isfinite(roots)):
            candidate["reason"] = "nonfinite_roots"
            continue
        center = float(roots[0]/2+roots[-1]/2)
        transformed = np.einsum("ia,kij,jb->kab", F.conj(), basis, F, optimize=True)
        basis_norm = np.linalg.norm(transformed, axis=(1,2))
        s_spread = _frobenius_spread(transformed, sfactor)
        h_spread = _frobenius_spread(transformed, hfactor-center*sfactor)
        es = policy.sigma_multiplier*s_spread+float(s_floor@basis_norm)
        eh = policy.sigma_multiplier*h_spread+float(_entry_floor(sfunc,hfunc,center,word_floor)@basis_norm)
        lower = float(np.linalg.eigvalsh((measured_s+measured_s.conj().T)/2)[0])-es
        if not all(map(math.isfinite, (es, eh, lower))):
            candidate["reason"] = "nonfinite_risk"
            continue
        candidate.update(energy_shift=center, overlap_spread=s_spread,
                         shifted_hamiltonian_spread=h_spread, overlap_radius=float(es),
                         shifted_hamiltonian_radius=float(eh), overlap_lower_margin=lower)
        risk = (eh+float(np.max(np.abs(roots-center)))*es)/lower if lower > 0 else math.inf
        candidate["risk_score"] = float(risk) if math.isfinite(risk) else None
        if not math.isfinite(risk) or risk > policy.max_error:
            candidate["reason"] = "overlap_unresolved" if lower <= 0 else "joint_risk"
            continue
        candidate.update(accepted=True, reason="admitted")
        full = rank == m
        diag.update(status="full_span" if full else "reduced_span",
                    scope="full declared span" if full else "selected reduced span only",
                    retained_rank=rank, unresolved_modes=m-rank,
                    excluded_overlap_modes=excluded(rank))
        resources = dict(session.bank.resources(session.indices))
        resources.update(joint_span=diag, overlap_threshold=float(cutoff),
                         spectral_certificate=False, shots=cache.total_shots,
                         circuits=cache.total_circuits)
        point = SubspaceResult(tuple(float(x) for x in roots), F@coeff,
                   tuple(session.bank.generator(i).label for i in session.indices),
                   tuple(float(x) for x in vals), float(vals[0]/vals[rank-1]), rank,
                   resources, bank=session.bank, indices=tuple(session.indices),
                   estimator_parameters={"tau_s": tau_s, "rel_tau": rel_tau,
                                         "max_condition": max_condition, "norm_floor": norm_floor,
                                         "joint_risk": {"max_error": policy.max_error,
                                                        "sigma_multiplier": policy.sigma_multiplier}},
                   measurement_fingerprint=grouped_cache_fingerprint(cache))
        return JointSpanEstimate(point, diag)
    return JointSpanEstimate(None, diag)


__all__ = ["JointRiskPolicy", "JointSpanEstimate", "joint_span_diagnostic"]
