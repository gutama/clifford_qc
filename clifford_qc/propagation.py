"""Adaptive Clifford and Pauli-rotor Heisenberg operator propagation.

Propagates sparse operators in ``Cl(2n, C)`` backward through IR ``Program``
instances using the vectorized :class:`clifford_qc.soa_kernel.PauliSoA`
representation:

* **Zero-branching Clifford steps.** Every :class:`NamedClifford` gate and
  every Clifford-angle :class:`Rotor` (``theta = k * pi / 2``) permutes Pauli
  words 1-to-1 with exact ``+/-1`` phases.
* **Clifford-frame absorption.** :func:`absorb_cliffords` pushes all
  ``NamedClifford`` gates and Clifford-angle rotors through non-Clifford rotors
  by exact Heisenberg conjugation, separating a program into a Clifford prefix
  and a pure non-Clifford rotor sequence with identical unitary semantics.
* **Adaptive truncation with certified bounds.** :class:`TruncationPolicy`
  supports coefficient magnitude, Pauli weight, encoding-invariant Clifford
  algebra grade (Majorana length), top-K support cap, and per-step L2-mass
  budgeting, reporting cumulative Hilbert-Schmidt and Pauli-L1 drop bounds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence, Union

import numpy as np

from .ir import (
    CLIFFORD_GATES,
    NamedClifford,
    PauliSum,
    PauliWord,
    Program,
    Rotor,
)
from .multivector import MV
from .soa_kernel import (
    PauliSoA,
    _PHASE4_C,
    _canonical_complex,
    _multiword_sort_key,
    _sort_reduce_multiword,
    _sort_reduce_single,
    _xor_reduce_last_axis,
    int_codes_to_array,
    lane_mask_for_width,
    multiword_lane_masks,
    popcount_array,
)

ObservableLike = Union[PauliSoA, PauliSum, MV, PauliWord]


# ---------------------------------------------------------------------------
# Precomputed exact signed lookup tables for all NamedClifford gates
# ---------------------------------------------------------------------------


def _build_clifford_tables() -> tuple[
    dict[str, tuple[np.ndarray, np.ndarray]],
    dict[str, tuple[np.ndarray, np.ndarray]],
]:
    """Derive exact 1Q (4-entry) and 2Q (16-entry) conjugation tables from MV.

    Returns ``(adjoint_tables, forward_tables)`` where:
    * ``adjoint_tables[name]`` maps local Pauli code ``p`` to ``(sign, image)``
      satisfying ``U^dag P U = sign * P'`` (Heisenberg backward step).
    * ``forward_tables[name]`` satisfies ``U P U^dag = sign * P'``.
    """
    adj_tables: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    fwd_tables: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, (arity, builder) in CLIFFORD_GATES.items():
        U = builder(arity, *range(arity))
        Ud = U.dagger()
        size = 1 << (2 * arity)
        adj_sign = np.empty(size, dtype=np.int8)
        adj_img = np.empty(size, dtype=np.uint8)
        fwd_sign = np.empty(size, dtype=np.int8)
        fwd_img = np.empty(size, dtype=np.uint8)
        for code in range(size):
            P = MV(arity, {code: 1.0})
            for dst_sign, dst_img, prod in (
                (adj_sign, adj_img, Ud * P * U),
                (fwd_sign, fwd_img, U * P * Ud),
            ):
                terms = {k: v for k, v in prod.terms.items() if abs(v) > 1e-9}
                if len(terms) != 1:
                    raise AssertionError(
                        f"Clifford gate {name} mapped code {code} to {len(terms)} terms"
                    )
                ((img_code, coeff),) = terms.items()
                if abs(coeff.imag) > 1e-9 or abs(abs(coeff.real) - 1.0) > 1e-9:
                    raise AssertionError(
                        f"Clifford gate {name} produced non-real/non-unit phase {coeff}"
                    )
                dst_sign[code] = int(round(coeff.real))
                dst_img[code] = img_code
        adj_tables[name] = (adj_sign, adj_img)
        fwd_tables[name] = (fwd_sign, fwd_img)
    return adj_tables, fwd_tables


_CLIFFORD_ADJOINT_TABLES, _CLIFFORD_FORWARD_TABLES = _build_clifford_tables()


# ---------------------------------------------------------------------------
# Vectorized Pauli weight & Clifford grade (Majorana length)
# ---------------------------------------------------------------------------


def pauli_weights_soa(soa: PauliSoA) -> np.ndarray:
    """Pauli weight (number of non-identity sites) for every term in ``soa``."""
    t = soa.codes.shape[0]
    if t == 0:
        return np.empty(0, dtype=np.int16)
    if not soa.is_multiword:
        dtype = soa.codes.dtype
        lo = lane_mask_for_width(soa.n, dtype)
        one = dtype.type(1)
        non_id = (soa.codes & lo) | ((soa.codes >> one) & lo)
        return popcount_array(non_id)
    masks = multiword_lane_masks(soa.n)
    one = np.uint64(1)
    non_id = (soa.codes & masks[None, :]) | ((soa.codes >> one) & masks[None, :])
    return popcount_array(non_id).sum(axis=1, dtype=np.int16)


def clifford_grades_soa(soa: PauliSoA) -> np.ndarray:
    """Clifford algebra grade (JW Majorana blade length) for every term.

    Matches ``blade_mask(n, code).bit_count()`` identically while operating
    vectorized across all stored terms in ``soa`` for any ``n >= 1``.
    """
    t = soa.codes.shape[0]
    if t == 0:
        return np.empty(0, dtype=np.int16)
    n = soa.n
    grades = np.zeros(t, dtype=np.int16)
    parity = np.zeros(t, dtype=np.uint8)
    multi = soa.is_multiword
    codes = soa.codes
    for j in range(n - 1, -1, -1):
        if multi:
            limb, offset = divmod(j, 32)
            letter = ((codes[:, limb] >> np.uint64(2 * offset)) & np.uint64(3)).astype(np.uint8)
        else:
            letter = ((codes >> codes.dtype.type(2 * j)) & codes.dtype.type(3)).astype(np.uint8)
        # Undo the Z-string from odd number of generators on qubits > j:
        # {0:3, 3:0, 1:2, 2:1} is bitwise XOR with 3.
        adj = letter ^ (parity * np.uint8(3))
        grades += (adj & np.uint8(1)) + ((adj >> np.uint8(1)) & np.uint8(1))
        parity ^= (letter & np.uint8(1)) ^ ((letter >> np.uint8(1)) & np.uint8(1))
    return grades


# ---------------------------------------------------------------------------
# Truncation policy and propagation report
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TruncationPolicy:
    """Adaptive truncation rules applied after each non-Clifford rotor step.

    The default retains every nonzero coefficient. An explicit ``tol`` drops
    magnitudes at or below the cutoff after merging, with both norms charged
    to the report. ``threshold`` drops magnitudes strictly below the cutoff.
    All active criteria are composed: structural filters (``threshold``,
    ``max_weight``, ``max_grade``) run first, followed by adaptive
    ``l2_drop_budget`` (per-step HS norm drop cap, smallest terms first) and
    finally ``max_terms`` (top-K cap by ``|c_P|``).
    """

    threshold: float = 0.0
    max_weight: int | None = None
    max_grade: int | None = None
    max_terms: int | None = None
    l2_drop_budget: float | None = None
    tol: float = 0.0

    def __post_init__(self) -> None:
        if self.threshold < 0.0:
            raise ValueError("threshold must be non-negative")
        if self.max_weight is not None and self.max_weight < 0:
            raise ValueError("max_weight must be non-negative")
        if self.max_grade is not None and self.max_grade < 0:
            raise ValueError("max_grade must be non-negative")
        if self.max_terms is not None and self.max_terms < 1:
            raise ValueError("max_terms must be positive")
        if self.l2_drop_budget is not None and self.l2_drop_budget < 0.0:
            raise ValueError("l2_drop_budget must be non-negative")
        if self.tol < 0.0:
            raise ValueError("tol must be non-negative")

    @property
    def is_exact(self) -> bool:
        return (
            self.tol == 0.0
            and self.threshold == 0.0
            and self.max_weight is None
            and self.max_grade is None
            and self.max_terms is None
            and self.l2_drop_budget is None
        )


@dataclass(frozen=True)
class PropagationReport:
    """Summary metrics and certified truncation bounds for one propagation."""

    final_terms: int
    peak_terms: int
    clifford_steps: int
    non_clifford_steps: int
    cum_hs_drop: float
    cum_l1_drop: float


# ---------------------------------------------------------------------------
# Vectorized Clifford and Pauli-rotor conjugation on PauliSoA
# ---------------------------------------------------------------------------


def _sort_unique_bijection(
    n: int, codes: np.ndarray, coeffs: np.ndarray
) -> PauliSoA:
    """Restore canonical sorted order after a 1-to-1 Clifford permutation."""
    if codes.shape[0] <= 1:
        return PauliSoA(n, codes, _canonical_complex(coeffs), tol=0.0, is_sorted_unique=True)
    if codes.ndim == 1:
        order = np.argsort(codes, kind="quicksort")
    else:
        order = np.argsort(_multiword_sort_key(codes), kind="quicksort")
    return PauliSoA(
        n,
        np.ascontiguousarray(codes[order]),
        _canonical_complex(coeffs[order]),
        tol=0.0,
        is_sorted_unique=True,
    )


def _extract_lane(codes: np.ndarray, q: int, multi: bool) -> np.ndarray:
    if not multi:
        return ((codes >> codes.dtype.type(2 * q)) & codes.dtype.type(3)).astype(np.uint8)
    limb, offset = divmod(q, 32)
    return ((codes[:, limb] >> np.uint64(2 * offset)) & np.uint64(3)).astype(np.uint8)


def _write_lane(codes: np.ndarray, q: int, vals: np.ndarray, multi: bool) -> None:
    if not multi:
        dtype = codes.dtype
        shift = dtype.type(2 * q)
        mask = ~(dtype.type(3) << shift)
        codes[:] = (codes & mask) | (vals.astype(dtype) << shift)
    else:
        limb, offset = divmod(q, 32)
        shift = np.uint64(2 * offset)
        mask = ~(np.uint64(3) << shift)
        codes[:, limb] = (codes[:, limb] & mask) | (vals.astype(np.uint64) << shift)


def conjugate_named_clifford_soa(
    soa: PauliSoA,
    gate: NamedClifford,
    *,
    adjoint: bool = True,
) -> PauliSoA:
    """Exact 1-to-1 conjugation of ``soa`` by a :class:`NamedClifford` gate.

    With ``adjoint=True`` (default), returns ``U^dag O U`` (Heisenberg backward).
    With ``adjoint=False``, returns ``U O U^dag`` (forward).
    """
    if soa.codes.shape[0] == 0:
        return soa
    tables = _CLIFFORD_ADJOINT_TABLES if adjoint else _CLIFFORD_FORWARD_TABLES
    sign_tab, img_tab = tables[gate.name]
    multi = soa.is_multiword
    new_codes = soa.codes.copy()
    if len(gate.qubits) == 1:
        q = gate.qubits[0]
        local = _extract_lane(new_codes, q, multi)
        signs = sign_tab[local]
        imgs = img_tab[local]
        _write_lane(new_codes, q, imgs, multi)
    else:
        a, b = gate.qubits
        la = _extract_lane(new_codes, a, multi)
        lb = _extract_lane(new_codes, b, multi)
        local = la | (lb << np.uint8(2))
        signs = sign_tab[local]
        imgs = img_tab[local]
        _write_lane(new_codes, a, imgs & np.uint8(3), multi)
        _write_lane(new_codes, b, imgs >> np.uint8(2), multi)
    new_coeffs = soa.coeffs * signs
    return _sort_unique_bijection(soa.n, new_codes, new_coeffs)


def _commute_and_product_single(
    n: int, codes: np.ndarray, q_code_int: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For single-word ``codes`` and scalar ``q_code_int``, return
    ``(anti_mask, prod_codes_anti, i_phase_anti)`` where ``i_phase_anti`` is
    ``i * phase(Q * P)`` for the anticommuting entries.
    """
    dtype = codes.dtype
    lo = lane_mask_for_width(n, dtype)
    one = dtype.type(1)
    q = dtype.type(q_code_int)

    zq = (q >> one) & lo
    xq = (q & lo) ^ zq
    pq = int(popcount_array(np.array([xq & zq], dtype=dtype))[0])

    zp = (codes >> one) & lo
    xp = (codes & lo) ^ zp
    anti_mask = (popcount_array((zq & xp) ^ (xq & zp)) & 1).astype(np.bool_)

    if not bool(np.any(anti_mask)):
        return anti_mask, np.empty(0, dtype=dtype), np.empty(0, dtype=np.complex128)

    ca = codes[anti_mask]
    za = zp[anti_mask]
    xa = xp[anti_mask]
    pa = popcount_array(xa & za)

    prod = ca ^ q
    zc = (prod >> one) & lo
    xc = (prod & lo) ^ zc
    e = (pq + pa - popcount_array(xc & zc) + (popcount_array(zq & xa) << 1)) & 3
    # i * phase(Q * P) = (1j)**(e + 1)
    i_phase = _PHASE4_C[(e + 1) & 3]
    return anti_mask, prod, i_phase


def _commute_and_product_multiword(
    n: int, codes: np.ndarray, q_code_int: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Multiword version of :func:`_commute_and_product_single` for ``n > 32``."""
    masks = multiword_lane_masks(n)
    one = np.uint64(1)
    q_row = int_codes_to_array(n, [q_code_int])[0]  # shape (w,)

    zq = (q_row >> one) & masks
    xq = (q_row & masks) ^ zq
    pq = int(popcount_array(xq & zq).sum())

    zp = (codes >> one) & masks[None, :]
    xp = (codes & masks[None, :]) ^ zp
    symp_xor = _xor_reduce_last_axis((zq[None, :] & xp) ^ (xq[None, :] & zp))
    anti_mask = (popcount_array(symp_xor) & 1).astype(np.bool_)

    if not bool(np.any(anti_mask)):
        return (
            anti_mask,
            np.empty((0, codes.shape[1]), dtype=np.uint64),
            np.empty(0, dtype=np.complex128),
        )

    ca = codes[anti_mask]
    za = zp[anti_mask]
    xa = xp[anti_mask]
    pa = popcount_array(xa & za).sum(axis=1, dtype=np.int16)

    prod = ca ^ q_row[None, :]
    zc = (prod >> one) & masks[None, :]
    xc = (prod & masks[None, :]) ^ zc
    pc = popcount_array(xc & zc).sum(axis=1, dtype=np.int16)
    cross = popcount_array(zq[None, :] & xa).sum(axis=1, dtype=np.int16)
    e = (pq + pa - pc + (cross << 1)) & 3
    i_phase = _PHASE4_C[(e + 1) & 3]
    return anti_mask, prod, i_phase


def _quarter_turns(theta: float, snap_tol: float = 0.0) -> int | None:
    """Recognize k*pi/2 by reconstructing the angle, even if division rounds.

    Only explicit frame snapping may approximate a nearby rotation. Keep k
    unreduced so absorption can distinguish I from the global phase -I.
    """
    unit = math.pi / 2
    k = round(theta / unit)
    return k if abs(theta - k * unit) <= snap_tol * unit else None


def _rotor_trig(theta: float) -> tuple[float, float]:
    """Cosine and sine with exact signed permutations at quarter turns."""
    k = _quarter_turns(theta)
    if k is None:
        return math.cos(theta), math.sin(theta)
    return ((1., 0.), (0., 1.), (-1., 0.), (0., -1.))[k % 4]


def conjugate_rotor_soa(
    soa: PauliSoA,
    q_code: int,
    theta: float,
    *,
    tol: float = 0.0,
) -> PauliSoA:
    """Compute ``R_Q(theta)^dag O R_Q(theta)`` directly on ``PauliSoA``.

    For commuting terms ``[P, Q] = 0``, ``P`` is unchanged.
    For anticommuting terms ``{P, Q} = 0``, ``P -> cos(theta) P + i sin(theta) Q P``.
    Clifford angles (``theta = k * pi / 2``) execute with zero branching.
    """
    if soa.codes.shape[0] == 0:
        return soa
    c, s = _rotor_trig(theta)
    if s == 0.0 and c > 0.0:
        return soa

    if soa.is_multiword:
        anti_mask, prod_codes, i_phase = _commute_and_product_multiword(
            soa.n, soa.codes, q_code
        )
    else:
        anti_mask, prod_codes, i_phase = _commute_and_product_single(
            soa.n, soa.codes, q_code
        )

    if not bool(np.any(anti_mask)):
        return soa

    # Zero-branching Clifford fast paths
    if s == 0.0:
        # theta = pi (mod 2*pi): flip sign on anticommuting terms
        new_coeffs = soa.coeffs.copy()
        new_coeffs[anti_mask] *= -1.0
        return PauliSoA(
            soa.n, soa.codes.copy(), _canonical_complex(new_coeffs), tol=0.0, is_sorted_unique=True
        )

    if c == 0.0:
        # theta = +/- pi/2: bijection, replace anticommuting codes with Q*P
        new_codes = soa.codes.copy()
        new_coeffs = soa.coeffs.copy()
        new_codes[anti_mask] = prod_codes
        new_coeffs[anti_mask] = new_coeffs[anti_mask] * (s * i_phase)
        return _sort_unique_bijection(soa.n, new_codes, new_coeffs)

    # General non-Clifford rotation: branch anticommuting terms and merge
    comm_mask = ~anti_mask
    comm_codes = soa.codes[comm_mask]
    comm_coeffs = soa.coeffs[comm_mask]
    anti_codes = soa.codes[anti_mask]
    anti_coeffs = soa.coeffs[anti_mask]

    if soa.is_multiword:
        all_codes = np.vstack((comm_codes, anti_codes, prod_codes))
    else:
        all_codes = np.concatenate((comm_codes, anti_codes, prod_codes))
    all_coeffs = np.concatenate((
        comm_coeffs,
        anti_coeffs * c,
        anti_coeffs * (s * i_phase),
    ))
    if soa.is_multiword:
        u_codes, u_coeffs = _sort_reduce_multiword(
            all_codes, all_coeffs.real, all_coeffs.imag, tol=tol
        )
    else:
        u_codes, u_coeffs = _sort_reduce_single(
            all_codes, all_coeffs.real, all_coeffs.imag, tol=tol
        )
    return PauliSoA(soa.n, u_codes, u_coeffs, tol=0.0, is_sorted_unique=True)


# ---------------------------------------------------------------------------
# Adaptive truncation on PauliSoA
# ---------------------------------------------------------------------------


def truncate_soa(
    soa: PauliSoA, policy: TruncationPolicy
) -> tuple[PauliSoA, float, float]:
    """Apply ``policy`` to ``soa``, returning ``(truncated, hs_drop, l1_drop)``."""
    t = soa.codes.shape[0]
    if t == 0 or policy.is_exact:
        return soa, 0.0, 0.0

    mags = np.abs(soa.coeffs)
    keep = mags > policy.tol

    if policy.threshold > 0.0:
        keep &= mags >= policy.threshold
    if policy.max_weight is not None:
        keep &= pauli_weights_soa(soa) <= policy.max_weight
    if policy.max_grade is not None:
        keep &= clifford_grades_soa(soa) <= policy.max_grade

    surv_idx = np.flatnonzero(keep)

    if policy.l2_drop_budget is not None and surv_idx.size > 0:
        dropped_sq = float(np.sum(mags[~keep] ** 2))
        budget_sq = policy.l2_drop_budget * policy.l2_drop_budget
        if dropped_sq < budget_sq:
            order = np.argsort(mags[surv_idx], kind="quicksort")
            sorted_idx = surv_idx[order]
            sorted_sq = mags[sorted_idx] ** 2
            cum_sq = dropped_sq + np.cumsum(sorted_sq)
            n_extra_drop = int(np.searchsorted(cum_sq, budget_sq, side="right"))
            if n_extra_drop > 0:
                surv_idx = np.sort(sorted_idx[n_extra_drop:])

    if policy.max_terms is not None and surv_idx.size > policy.max_terms:
        order_desc = np.argsort(mags[surv_idx], kind="quicksort")[::-1]
        sorted_idx = surv_idx[order_desc]
        surv_idx = np.sort(sorted_idx[:policy.max_terms])

    if surv_idx.size == t:
        return soa, 0.0, 0.0

    truncated = PauliSoA(
        soa.n,
        np.ascontiguousarray(soa.codes[surv_idx]),
        soa.coeffs[surv_idx].copy(),
        tol=0.0,
        is_sorted_unique=True,
    )
    # Account once for the union of all cuts. hypot avoids squaring away
    # a very small but nonzero discarded coefficient.
    keep.fill(False)
    keep[surv_idx] = True
    dropped = mags[~keep]
    return truncated, np.hypot.reduce(dropped, keepdims=True).item(), float(np.sum(dropped))


# ---------------------------------------------------------------------------
# High-level Program propagation and Clifford-frame absorption
# ---------------------------------------------------------------------------


def _as_soa(obs: ObservableLike) -> PauliSoA:
    if isinstance(obs, PauliSoA):
        return obs
    if isinstance(obs, PauliWord):
        return PauliSoA(obs.n, int_codes_to_array(obs.n, [obs.code]), np.array([1.0 + 0j]))
    if isinstance(obs, PauliSum):
        return PauliSoA.from_terms(obs.n, obs.terms, tol=0.0)
    if isinstance(obs, MV):
        return PauliSoA.from_mv(obs, tol=0.0)
    raise TypeError(f"unsupported observable type {type(obs).__name__}")


def _propagate_step(
    cur: PauliSoA,
    op: NamedClifford | Rotor,
    bindings: Mapping[str, float],
    policy: TruncationPolicy,
) -> tuple[PauliSoA, bool, float, float]:
    """One shared Heisenberg step, returning operator, Clifford flag and drops."""
    if isinstance(op, NamedClifford):
        return conjugate_named_clifford_soa(cur, op), True, 0.0, 0.0
    theta = op.resolved_angle(bindings)
    # Reduce duplicate codes before cutting any term. Otherwise the report
    # misses loss introduced by the lower-level coefficient tolerance.
    rotated = conjugate_rotor_soa(cur, op.word.code, theta, tol=0.0)
    if _quarter_turns(theta) is not None:
        return rotated, True, 0.0, 0.0
    result, hs, l1 = truncate_soa(rotated, policy)
    return result, False, hs, l1


def propagate_operator(
    program: Program,
    observable: ObservableLike,
    values: Sequence[float] | Mapping[str, float] | None = None,
    *,
    policy: TruncationPolicy | None = None,
) -> tuple[PauliSoA, PropagationReport]:
    """Propagate ``observable`` backward through ``program`` in the Heisenberg picture.

    Computes an exact or adaptively truncated approximation to ``U^dag O U``
    where ``U = op_L ... op_1`` is the program unitary.
    """
    soa = _as_soa(observable)
    if soa.n != program.n:
        raise ValueError(f"observable has {soa.n} qubits, program has {program.n}")
    bindings = program.parameters.bind(values) if len(program.parameters) else {}
    pol = policy if policy is not None else TruncationPolicy()

    cur = soa
    peak_terms = cur.codes.shape[0]
    clifford_steps = 0
    non_clifford_steps = 0
    cum_hs_drop = 0.0
    cum_l1_drop = 0.0

    for op in reversed(program.ops):
        cur, is_clif, d_hs, d_l1 = _propagate_step(cur, op, bindings, pol)
        if is_clif:
            clifford_steps += 1
        else:
            non_clifford_steps += 1
        cum_hs_drop += d_hs
        cum_l1_drop += d_l1
        if cur.codes.shape[0] > peak_terms:
            peak_terms = cur.codes.shape[0]

    return cur, PropagationReport(
        final_terms=int(cur.codes.shape[0]),
        peak_terms=int(peak_terms),
        clifford_steps=clifford_steps,
        non_clifford_steps=non_clifford_steps,
        cum_hs_drop=cum_hs_drop,
        cum_l1_drop=cum_l1_drop,
    )


def absorb_cliffords(
    program: Program,
    values: Sequence[float] | Mapping[str, float] | None = None,
    *,
    snap_tol: float = 0.0,
) -> tuple[Program, Program]:
    """Push all Clifford operations to the front of ``program`` with zero branching.

    Returns ``(prefix, suffix)`` with ``U = U_suffix @ U_prefix``. By default
    only exact quarter turns are absorbed. A positive ``snap_tol`` explicitly
    permits rounding angles within that many quarter turns of an integer,
    so the factorization then represents the snapped program.
    """
    if not math.isfinite(snap_tol) or snap_tol < 0:
        raise ValueError("snap_tol must be finite and non-negative")
    n = program.n
    bindings = program.parameters.bind(values) if len(program.parameters) else {}

    # In reverse list order, C is the frame after each rotor. Moving it
    # earlier in execution uses C R_P(theta) = R_{C P C^dag}(theta) C.
    clifford_ops_rev: list[NamedClifford | Rotor] = []
    rotor_ops_rev: list[Rotor] = []

    for op in reversed(program.ops):
        if isinstance(op, NamedClifford):
            clifford_ops_rev.append(op)
        else:
            theta = op.resolved_angle(bindings)
            k_exact = _quarter_turns(theta, snap_tol)
            if k_exact is not None:
                if k_exact % 8 != 0:
                    clifford_ops_rev.append(Rotor(op.word, (k_exact % 8) * (math.pi / 2.0)))
                continue
            # Conjugate P by C_after: C_after P C_after^dag.
            # C_after in list order is reversed(clifford_ops_rev), so in unitary
            # product C_after = c_last ... c_first. Thus C_after P C_after^dag
            # applies c_first (...) c_first^dag first, then ..., then c_last (...) c_last^dag.
            word_soa = PauliSoA(
                n, int_codes_to_array(n, [op.word.code]), np.array([1.0 + 0j])
            )
            for c_op in reversed(clifford_ops_rev):
                if isinstance(c_op, NamedClifford):
                    word_soa = conjugate_named_clifford_soa(word_soa, c_op, adjoint=False)
                else:
                    # Forward conjugation U P U^dag = R_Q(ang) P R_Q(ang)^dag = R_Q(-ang)^dag P R_Q(-ang)
                    word_soa = conjugate_rotor_soa(
                        word_soa, c_op.word.code, -c_op.resolved_angle({}), tol=0.0
                    )
            if word_soa.codes.shape[0] != 1:
                raise AssertionError("Clifford frame conjugation did not preserve single Pauli word")
            sign = float(word_soa.coeffs[0].real)
            new_code = (
                int(word_soa.codes[0])
                if not word_soa.is_multiword
                else int(
                    sum(
                        int(word_soa.codes[0, limb]) << (64 * limb)
                        for limb in range(word_soa.codes.shape[1])
                    )
                )
            )
            rotor_ops_rev.append(Rotor(PauliWord(n, new_code), sign * theta))

    clifford_prefix = Program(n, reversed(clifford_ops_rev))
    rotor_suffix = Program(n, reversed(rotor_ops_rev))
    return clifford_prefix, rotor_suffix
