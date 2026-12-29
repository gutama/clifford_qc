"""Symplectic variance-aware sorted insertion (VarSI), repacking, and ratio-aware grouping.

This module implements covariance-aware and multi-objective Pauli measurement grouping
without materializing dense ``O(W^2)`` conflict graphs or dense ``O(W^2)`` global
covariance matrices:

- **Symplectic isotropic-basis cache** (:class:`SymplecticGroup`): maintains at most
  ``n`` independent GF(2) block-commuting generators per setting so compatibility
  checks cost ``O(n)`` bitmask operations rather than scanning all group members.
- **Lazy covariance providers** (:class:`ExactMVCovariance`,
  :class:`StatevectorCovariance`, :class:`DeterminantCovariance`,
  :class:`EmpiricalCovariance`, :class:`HistogramCovariance`,
  :class:`SparseDictionaryCovariance`, :class:`IdentityCovariance`): evaluate and
  cache only the compatible pairs touched during grouping or relocation.
- **Ratio-aware effective observable** (:func:`ratio_influence_coefficients`): maps
  numerator ``O_R`` and denominator ``O_D`` of ``E = s + R / D`` to the first-order
  influence observable ``O_eff = O_R / D - (R / D^2) O_D`` from pilot estimates (or
  an explicitly labeled oracle).
- **VarSI family** (:func:`varsi_partition`, :func:`varsi_ordered_partition`,
  :func:`varsi_refine_partition`, :func:`varsi_greedy_partition`): supports
  magnitude-ordered ``SI``, individual-variance-ordered ``VarSI-O``, local-relocation
  refinement ``VarSI-R``, combined ``VarSI-OR``, and globally greedy ``VarSI-G``
  (Huidobro-Meezs and Vargas-Hernandez, arXiv:2607.02794), generalized to arbitrary
  ``k``-commutativity, multi-target subspace objectives, optional circuit-cost
  multipliers, and GALIC :class:`~clifford_qc.measurement.weighted_planning.NoiseGatePolicy`.
- **Overlapping repacking** (:func:`posthoc_repack`, :func:`adhoc_repack`): implements
  post-hoc basis-span expansion and deterministic ad-hoc overlapping insertion ordered
  by ``v_i / mu_i`` (Rowland et al., arXiv:2604.07156).
- **Portfolio selection** (:func:`select_grouping_candidate`): generates multiple
  candidate designs and picks the winner on an independent validation objective.

NumPy is the only dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real
import time
from typing import Any, Callable, Mapping, Protocol, Sequence

import numpy as np

from ..ir import PauliSum
from ..multivector import MV
from ..pauli_kernel import pauli_lane_mask, validate_word_code, word_mul
from .block_commuting import block_ranges
from .block_synthesis import local_code
from .cache import GroupedWordCache
from .functionals import WordFunctional
from .graph_state import graph_diagonalizer, native_stats
from .cost import SettingResources
from .weighted_planning import NoiseGatePolicy

VARSI_VARIANTS = ("si", "varsi_o", "varsi_r", "varsi_or", "varsi_g")
_LOCAL_GATES = ("H", "S", "SDG")


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or int(value) < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _finite_real(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real scalar")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    return out


def _validate_codes(n: int, codes: Sequence[int]) -> tuple[int, ...]:
    n = _positive_int(n, "n")
    out: list[int] = []
    for code in codes:
        if isinstance(code, (bool, np.bool_)) or not isinstance(code, Integral):
            raise TypeError("word codes must be integers")
        int_code = int(code)
        validate_word_code(n, int_code)
        out.append(int_code)
    if len(set(out)) != len(out):
        raise ValueError("word codes must be distinct")
    return tuple(out)


def _local_xz(code: int, size: int) -> int:
    x = z = 0
    for q in range(size):
        letter = (code >> (2 * q)) & 3
        if letter in (1, 2):
            x |= 1 << q
        if letter in (2, 3):
            z |= 1 << q
    return x | (z << size)


def _code_xz_planes(n: int, code: int) -> tuple[int, int]:
    """Return packed symplectic ``(x_plane, z_plane)`` on even lane bits."""
    lo = pauli_lane_mask(n)
    z_plane = (code >> 1) & lo
    x_plane = (code & lo) ^ z_plane
    return x_plane, z_plane


def _block_lane_masks(n: int, block_size: int) -> tuple[int, ...]:
    return tuple(pauli_lane_mask(size) << (2 * start) for start, size in block_ranges(n, block_size))


def _block_symplectic_commute_planes(
    xa: int,
    za: int,
    xb: int,
    zb: int,
    block_masks: tuple[int, ...],
) -> bool:
    cross = (xa & zb) ^ (za & xb)
    if cross == 0:
        return True
    for mask in block_masks:
        if (cross & mask).bit_count() & 1:
            return False
    return True


def _extract_signed_target(target: Any) -> dict[int, float]:
    """Extract real non-identity coefficients ``{code: c_w}`` from a linear target."""
    if isinstance(target, WordFunctional):
        return {
            int(code): float(val)
            for code, val in target.coefficients.items()
            if int(code) != 0 and float(val) != 0.0
        }
    if isinstance(target, (MV, PauliSum)):
        out: dict[int, float] = {}
        for code, val in target.terms.items():
            if int(code) == 0:
                continue
            if abs(val.imag) > 1e-12:
                raise ValueError("Hermitian observable required (non-zero imaginary coefficient)")
            if val.real != 0.0:
                out[int(code)] = float(val.real)
        return out
    if isinstance(target, Mapping):
        out = {}
        for code, val in target.items():
            if isinstance(code, (bool, np.bool_)) or not isinstance(code, Integral) or int(code) < 0:
                raise ValueError("target mapping keys must be non-negative integer Pauli codes")
            if int(code) == 0:
                continue
            fval = _finite_real(val, "coefficient")
            if fval != 0.0:
                out[int(code)] = fval
        return out
    raise TypeError("target must be a WordFunctional, MV, PauliSum, or Mapping[int, float]")


def _normalize_targets(
    targets: Any,
    target_weights: Sequence[float] | None = None,
) -> tuple[tuple[float, dict[int, float]], ...]:
    """Normalize one or multiple linear targets into ``((beta_k, coeffs_k), ...)``."""
    is_seq = (
        isinstance(targets, Sequence)
        and not isinstance(targets, (str, bytes, bytearray, MV, PauliSum, WordFunctional))
    )
    if not is_seq:
        if target_weights is not None:
            raise ValueError("target_weights applies only when targets is a sequence")
        return ((1.0, _extract_signed_target(targets)),)
    items = list(targets)
    if not items:
        return ()
    if target_weights is None:
        betas = [1.0] * len(items)
    else:
        betas = [_finite_real(w, "target_weight") for w in target_weights]
        if len(betas) != len(items):
            raise ValueError("target_weights length must match targets length")
        if any(b < 0.0 for b in betas):
            raise ValueError("target_weights must be non-negative")
    out: list[tuple[float, dict[int, float]]] = []
    for beta, item in zip(betas, items, strict=True):
        if beta > 0.0:
            coeffs = _extract_signed_target(item)
            if coeffs:
                out.append((beta, coeffs))
    return tuple(out)


def ratio_influence_coefficients(
    numerator: Any,
    denominator: Any,
    r_estimate: float,
    d_estimate: float,
    *,
    denominator_floor: float = 1e-6,
    source: str = "pilot",
) -> dict[int, float]:
    """Construct first-order ratio-influence coefficients ``O_eff = O_R / D - (R / D^2) O_D``.

    For a Rayleigh-quotient estimator ``E_hat = s + R_hat / D_hat``, the first-order
    differential is ``dE = dR / D - (R / D^2) dD``. Grouping or splitting on ``O_eff``
    directly targets the ratio's leading shot variance, capturing numerator--denominator
    covariance cancellations that separate grouping misses.

    ``source`` must label the origin of ``(r_estimate, d_estimate)`` (for example
    ``"pilot"`` for deployable measurement-only planning or ``"oracle"`` for an
    explicitly labeled oracle comparison).
    """
    if source not in ("pilot", "oracle"):
        raise ValueError("source must be 'pilot' or 'oracle'")
    r_val = _finite_real(r_estimate, "r_estimate")
    d_val = _finite_real(d_estimate, "d_estimate")
    floor = _finite_real(denominator_floor, "denominator_floor")
    if floor <= 0.0:
        raise ValueError("denominator_floor must be positive")
    if abs(d_val) <= floor:
        raise ValueError(
            f"|d_estimate|={abs(d_val):.3e} does not exceed denominator_floor={floor:.3e}"
        )
    r_map = _extract_signed_target(numerator)
    d_map = _extract_signed_target(denominator)
    inv_d = 1.0 / d_val
    ratio_scale = -r_val / (d_val * d_val)
    out: dict[int, float] = {}
    for code in set(r_map) | set(d_map):
        val = inv_d * r_map.get(code, 0.0) + ratio_scale * d_map.get(code, 0.0)
        if abs(val) > 1e-15:
            out[code] = val
    return out


# ---------------------------------------------------------------------------
# Symplectic isotropic-basis cache (O(n) compatibility without O(W^2) graphs)
# ---------------------------------------------------------------------------


class SymplecticGroup:
    """Block-commuting Pauli group tracked by an isotropic GF(2) generator basis.

    For ``block_size == 1`` (QWC), maintains per-qubit letter reference counts so both
    addition and removal are ``O(weight) <= O(n)`` and compatibility is ``O(1)``.

    For ``block_size >= 2`` (``k``-commutativity up to full commutation ``k >= n``),
    maintains at most ``k_b`` independent GF(2) generators per contiguous block ``b``
    (at most ``n`` generators total across all blocks). By bilinearity of the block
    symplectic form, a Pauli word commutes with the entire group iff it commutes with
    those ``<= n`` generators.
    """

    def __init__(self, n: int, block_size: int) -> None:
        self.n = _positive_int(n, "n")
        self.block_size = _positive_int(block_size, "block_size")
        self._ranges = block_ranges(self.n, self.block_size)
        self._block_masks = _block_lane_masks(self.n, self.block_size)
        self._lane_mask = pauli_lane_mask(self.n)
        self.members: list[int] = []  # word indices
        self._member_codes: dict[int, int] = {}

        # Fast path for QWC (k = 1): merged non-identity code + per-qubit letter counts
        self._is_qwc = self.block_size == 1
        self._qwc_merged: int = 0
        self._qwc_nz: int = 0
        self._qwc_counts: list[list[int]] = [[0, 0, 0, 0] for _ in range(self.n)] if self._is_qwc else []

        # General k-commuting isotropic basis per block:
        #   _block_pivots[b]: pivot_bit -> reduced_xz
        #   _block_gens[b]:   list of (local_code, x_plane_shifted, z_plane_shifted)
        #   _block_local_counts[b]: local_code -> multiplicity among members
        n_blocks = len(self._ranges)
        self._block_pivots: list[dict[int, int]] = [{} for _ in range(n_blocks)]
        self._block_gens: list[list[tuple[int, int, int]]] = [[] for _ in range(n_blocks)]
        self._block_gen_codes: list[set[int]] = [set() for _ in range(n_blocks)]
        self._block_local_counts: list[dict[int, int]] = [{} for _ in range(n_blocks)]
        self._all_gens: list[tuple[int, int]] = []

    def __len__(self) -> int:
        return len(self.members)

    @property
    def generator_count(self) -> int:
        """Number of independent symplectic generators currently cached (always <= n)."""
        if self._is_qwc:
            return self._qwc_nz.bit_count()
        return len(self._all_gens)

    def _insert_block_generator(self, b: int, lc: int) -> None:
        if lc == 0:
            return
        start, size = self._ranges[b]
        pivots = self._block_pivots[b]
        reduced = _local_xz(lc, size)
        for bit in sorted(pivots, reverse=True):
            if (reduced >> bit) & 1:
                reduced ^= pivots[bit]
        if reduced:
            pivots[reduced.bit_length() - 1] = reduced
            lo = pauli_lane_mask(size)
            zb = ((lc >> 1) & lo) << (2 * start)
            xb = ((lc & lo) ^ ((lc >> 1) & lo)) << (2 * start)
            self._block_gens[b].append((lc, xb, zb))
            self._block_gen_codes[b].add(lc)
            self._all_gens.append((xb, zb))

    def _rebuild_block(self, b: int) -> None:
        self._block_pivots[b].clear()
        self._block_gens[b].clear()
        self._block_gen_codes[b].clear()
        for lc in sorted(self._block_local_counts[b]):
            self._insert_block_generator(b, lc)
        self._all_gens = [(xb, zb) for gens in self._block_gens for _, xb, zb in gens]

    def is_compatible_xz(self, xp: int, zp: int) -> bool:
        """Fast compatibility check given precomputed symplectic ``(x_plane, z_plane)``."""
        if not self.members:
            return True
        for gx, gz in self._all_gens:
            if ((xp & gz) ^ (zp & gx)).bit_count() & 1:
                return False
        return True

    def is_compatible(self, code: int) -> bool:
        """Whether ``code`` block-commutes with every member currently in the group."""
        if not self.members or code == 0:
            return True
        if self._is_qwc:
            lo = self._lane_mask
            nz = (code & lo) | ((code >> 1) & lo)
            diff = code ^ self._qwc_merged
            nz_d = (diff & lo) | ((diff >> 1) & lo)
            return (nz & self._qwc_nz & nz_d) == 0
        xp, zp = _code_xz_planes(self.n, code)
        return self.is_compatible_xz(xp, zp)

    def add(self, word_idx: int, code: int) -> None:
        """Insert a compatible word into the group and update its isotropic basis."""
        if word_idx in self._member_codes:
            raise ValueError(f"word index {word_idx} is already in group")
        self.members.append(word_idx)
        self._member_codes[word_idx] = code
        if self._is_qwc:
            for q in range(self.n):
                letter = (code >> (2 * q)) & 3
                if letter:
                    self._qwc_counts[q][letter] += 1
                    self._qwc_merged |= letter << (2 * q)
                    self._qwc_nz |= 1 << (2 * q)
            return
        for b, (start, size) in enumerate(self._ranges):
            lc = local_code(code, start, size)
            if lc == 0:
                continue
            counts = self._block_local_counts[b]
            prev = counts.get(lc, 0)
            counts[lc] = prev + 1
            if prev == 0:
                self._insert_block_generator(b, lc)

    def remove(self, word_idx: int) -> int:
        """Remove ``word_idx`` from the group and maintain the isotropic basis."""
        code = self._member_codes.pop(word_idx)
        self.members.remove(word_idx)
        if self._is_qwc:
            for q in range(self.n):
                letter = (code >> (2 * q)) & 3
                if letter:
                    self._qwc_counts[q][letter] -= 1
                    if self._qwc_counts[q][letter] == 0:
                        self._qwc_merged &= ~(3 << (2 * q))
                        self._qwc_nz &= ~(1 << (2 * q))
            return code
        for b, (start, size) in enumerate(self._ranges):
            lc = local_code(code, start, size)
            if lc == 0:
                continue
            counts = self._block_local_counts[b]
            rem = counts[lc] - 1
            if rem == 0:
                del counts[lc]
                if lc in self._block_gen_codes[b]:
                    self._rebuild_block(b)
            else:
                counts[lc] = rem
        return code

    def compiled_resources(
        self,
        diag_cache: dict[tuple[int, tuple[int, ...]], tuple[int, int, int, int]],
        extra_code: int | None = None,
    ) -> SettingResources:
        """Exact ``graph_state`` gate/depth resources of this group (optionally plus ``extra_code``)."""
        total_1q = 0
        total_2q = 0
        max_d1 = 0
        max_d2 = 0
        for b, (start, size) in enumerate(self._ranges):
            if self._is_qwc:
                merged = self._qwc_merged if extra_code is None else (self._qwc_merged | extra_code)
                letter = (merged >> (2 * start)) & 3
                if letter == 1:
                    n1, n2, d1, d2 = 1, 0, 1, 0
                elif letter == 2:
                    n1, n2, d1, d2 = 2, 0, 2, 0
                else:
                    n1, n2, d1, d2 = 0, 0, 0, 0
            else:
                basis_codes = [lc for lc, _, _ in self._block_gens[b]]
                if extra_code is not None:
                    lc_extra = local_code(extra_code, start, size)
                    if lc_extra != 0 and lc_extra not in self._block_local_counts[b]:
                        basis_codes.append(lc_extra)
                # Filter to independent sorted basis for cache key stability
                pivots: dict[int, int] = {}
                kept: list[int] = []
                for lc in sorted(set(basis_codes)):
                    red = _local_xz(lc, size)
                    for bit in sorted(pivots, reverse=True):
                        if (red >> bit) & 1:
                            red ^= pivots[bit]
                    if red:
                        pivots[red.bit_length() - 1] = red
                        kept.append(lc)
                if not kept:
                    n1, n2, d1, d2 = 0, 0, 0, 0
                else:
                    key = (size, tuple(kept))
                    cached = diag_cache.get(key)
                    if cached is None:
                        diag = graph_diagonalizer(kept, size)
                        counts, _crit, d1_val, d2_val = native_stats(diag)
                        cached = (
                            sum(int(counts[g]) for g in _LOCAL_GATES),
                            int(counts["CZ"]),
                            int(d1_val),
                            int(d2_val),
                        )
                        diag_cache[key] = cached
                    n1, n2, d1, d2 = cached
            total_1q += n1
            total_2q += n2
            if d1 > max_d1:
                max_d1 = d1
            if d2 > max_d2:
                max_d2 = d2
        return SettingResources(n_1q=total_1q, n_2q=total_2q, d_1q=max_d1, d_2q=max_d2)


# ---------------------------------------------------------------------------
# Lazy, memory-safe covariance providers (never allocate W x W)
# ---------------------------------------------------------------------------


class CovarianceProvider(Protocol):
    """Lazy Pauli covariance oracle for compatible Pauli words."""

    def mean(self, code: int) -> float: ...
    def variance(self, code: int) -> float: ...
    def covariance(self, code_a: int, code_b: int) -> float: ...


class IdentityCovariance:
    """State-independent uncorrelated covariance: ``C_ii = 1``, ``C_ij = 0``."""

    def __init__(self) -> None:
        self.queries = 0

    def mean(self, code: int) -> float:
        return 1.0 if code == 0 else 0.0

    def variance(self, code: int) -> float:
        self.queries += 1
        return 0.0 if code == 0 else 1.0

    def covariance(self, code_a: int, code_b: int) -> float:
        self.queries += 1
        if code_a == code_b:
            return 0.0 if code_a == 0 else 1.0
        return 0.0


class ExactMVCovariance:
    """Lazy exact covariance from an :class:`~clifford_qc.multivector.MV` density."""

    def __init__(self, reference: MV) -> None:
        if not isinstance(reference, MV):
            raise TypeError("reference must be an MV density")
        self.n = reference.n
        self._terms = reference.terms
        self._scale = float(2**self.n)
        self._mean_cache: dict[int, float] = {0: 1.0}
        self._cov_cache: dict[tuple[int, int], float] = {}
        self.queries = 0

    def mean(self, code: int) -> float:
        val = self._mean_cache.get(code)
        if val is None:
            raw = self._terms.get(code)
            val = 0.0 if raw is None else float(self._scale * raw.real)
            self._mean_cache[code] = val
        return val

    def variance(self, code: int) -> float:
        self.queries += 1
        mu = self.mean(code)
        return max(0.0, 1.0 - mu * mu)

    def covariance(self, code_a: int, code_b: int) -> float:
        self.queries += 1
        if code_a == code_b:
            mu = self.mean(code_a)
            return max(0.0, 1.0 - mu * mu)
        key = (code_a, code_b) if code_a < code_b else (code_b, code_a)
        cached = self._cov_cache.get(key)
        if cached is not None:
            return cached
        phase, prod = word_mul(self.n, code_a, code_b)
        if abs(phase.imag) > 1e-12:
            raise ValueError("covariance requested for anticommuting Pauli words")
        cov = float(phase.real * self.mean(prod) - self.mean(code_a) * self.mean(code_b))
        self._cov_cache[key] = cov
        return cov


class StatevectorCovariance:
    """Lazy exact covariance from a pure statevector ``psi`` of length ``2**n``.

    Uses MSB-first computational basis convention (qubit 0 is bit ``n - 1``), matching
    :mod:`clifford_qc.states` and molecular sector simulations, without constructing a
    dense ``4**n`` density multivector.
    """

    def __init__(self, state: np.ndarray, n: int) -> None:
        self.n = _positive_int(n, "n")
        psi = np.asarray(state, dtype=np.complex128).ravel()
        if psi.shape != (1 << self.n,):
            raise ValueError(f"state must have length {1 << self.n}, got {psi.shape}")
        norm_sq = float(np.vdot(psi, psi).real)
        if norm_sq <= 0.0 or not math.isfinite(norm_sq):
            raise ValueError("state must have finite positive norm")
        self._psi = psi / math.sqrt(norm_sq)
        self._idx = np.arange(1 << self.n, dtype=np.int64)
        self._parity = np.array([i.bit_count() & 1 for i in range(1 << self.n)], dtype=np.int8)
        self._mean_cache: dict[int, float] = {0: 1.0}
        self._cov_cache: dict[tuple[int, int], float] = {}
        self.queries = 0

    def mean(self, code: int) -> float:
        val = self._mean_cache.get(code)
        if val is not None:
            return val
        flip = 0
        phase_mask = 0
        y_count = 0
        for q in range(self.n):
            letter = (code >> (2 * q)) & 3
            bit = 1 << (self.n - 1 - q)
            if letter == 1:
                flip |= bit
            elif letter == 2:
                flip |= bit
                phase_mask |= bit
                y_count += 1
            elif letter == 3:
                phase_mask |= bit
        # P |j> = i^{#Y} (-1)^{popcount(j & phase_mask)} |j ^ flip>
        signs = 1.0 - 2.0 * self._parity[self._idx & phase_mask]
        phase = (1j**y_count) * signs
        exp_val = complex(np.vdot(self._psi[self._idx ^ flip], phase * self._psi))
        val = float(exp_val.real)
        self._mean_cache[code] = val
        return val

    def variance(self, code: int) -> float:
        self.queries += 1
        mu = self.mean(code)
        return max(0.0, 1.0 - mu * mu)

    def covariance(self, code_a: int, code_b: int) -> float:
        self.queries += 1
        if code_a == code_b:
            mu = self.mean(code_a)
            return max(0.0, 1.0 - mu * mu)
        key = (code_a, code_b) if code_a < code_b else (code_b, code_a)
        cached = self._cov_cache.get(key)
        if cached is not None:
            return cached
        phase, prod = word_mul(self.n, code_a, code_b)
        if abs(phase.imag) > 1e-12:
            raise ValueError("covariance requested for anticommuting Pauli words")
        cov = float(phase.real * self.mean(prod) - self.mean(code_a) * self.mean(code_b))
        self._cov_cache[key] = cov
        return cov


class DeterminantCovariance:
    """``O(1)`` exact lazy covariance for a single computational basis state ``|bitstring>``.

    Ideal for scalable Hartree--Fock benchmarks (e.g. 16,811-word stretched H2O or
    larger registers up to arbitrary ``n``) with zero ``2**n`` statevector memory.
    Uses MSB-first qubit ordering: qubit ``0`` corresponds to bit ``n - 1``.
    """

    def __init__(self, n: int, bitstring: int) -> None:
        self.n = _positive_int(n, "n")
        if isinstance(bitstring, (bool, np.bool_)) or not isinstance(bitstring, Integral):
            raise TypeError("bitstring must be an integer")
        self.bitstring = int(bitstring)
        if not 0 <= self.bitstring < (1 << self.n):
            raise ValueError("bitstring out of range for n qubits")
        self._z_plane_state: int = 0
        for q in range(self.n):
            if (self.bitstring >> (self.n - 1 - q)) & 1:
                self._z_plane_state |= 1 << (2 * q)
        self._lane_mask: int = int(pauli_lane_mask(self.n))
        self.queries: int = 0

    def mean(self, code: int) -> float:
        if code == 0:
            return 1.0
        lo = self._lane_mask
        z_plane = (code >> 1) & lo
        x_plane = (code & lo) ^ z_plane
        if x_plane != 0:
            return 0.0
        return -1.0 if ((z_plane & self._z_plane_state).bit_count() & 1) else 1.0

    def variance(self, code: int) -> float:
        self.queries += 1
        mu = self.mean(code)
        return max(0.0, 1.0 - mu * mu)

    def covariance(self, code_a: int, code_b: int) -> float:
        self.queries += 1
        lo = self._lane_mask
        za = (code_a >> 1) & lo
        xa = (code_a & lo) ^ za
        if code_a == code_b:
            return 0.0 if xa == 0 else 1.0
        zb = (code_b >> 1) & lo
        xb = (code_b & lo) ^ zb
        if ((xa & zb) ^ (za & xb)).bit_count() & 1:
            raise ValueError("covariance requested for anticommuting Pauli words")
        if xa != xb or xa == 0:
            return 0.0
        phase, prod = word_mul(self.n, code_a, code_b)
        return float(phase.real * self.mean(prod))


class SparseDictionaryCovariance:
    """Lazy covariance backed by explicit sparse means and optional pair covariances."""

    def __init__(
        self,
        means: Mapping[int, float] | None = None,
        pair_covariances: Mapping[tuple[int, int], float] | None = None,
        *,
        default_variance: float = 1.0,
        shrinkage: float = 0.0,
    ) -> None:
        self._means: dict[int, float] = {int(k): float(v) for k, v in (means or {}).items()}
        self._means[0] = 1.0
        self._pairs: dict[tuple[int, int], float] = {}
        for (a, b), val in (pair_covariances or {}).items():
            ia, ib = int(a), int(b)
            key = (ia, ib) if ia <= ib else (ib, ia)
            self._pairs[key] = float(val)
        self._default_var = max(0.0, _finite_real(default_variance, "default_variance"))
        self._shrinkage = _finite_real(shrinkage, "shrinkage")
        if not 0.0 <= self._shrinkage <= 1.0:
            raise ValueError("shrinkage must lie in [0, 1]")
        self.queries = 0

    def mean(self, code: int) -> float:
        return self._means.get(code, 0.0)

    def variance(self, code: int) -> float:
        self.queries += 1
        if code == 0:
            return 0.0
        if (code, code) in self._pairs:
            return max(0.0, self._pairs[(code, code)])
        if code in self._means:
            mu = self._means[code]
            return max(0.0, 1.0 - mu * mu)
        return self._default_var

    def covariance(self, code_a: int, code_b: int) -> float:
        self.queries += 1
        if code_a == code_b:
            return self.variance(code_a)
        key = (code_a, code_b) if code_a < code_b else (code_b, code_a)
        raw = self._pairs.get(key, 0.0)
        return (1.0 - self._shrinkage) * raw


class EmpiricalCovariance:
    """Measurement-only lazy covariance built from a :class:`GroupedWordCache`.

    Uses observed pilot means and joint within-setting covariances wherever pairs were
    jointly measured in the pilot, with optional shrinkage toward the diagonal and
    Jeffreys variance floor for finite-sample stability. Unobserved cross-pairs return
    ``0.0`` (honestly reflecting that pilot histograms cannot see unmeasured products).
    """

    def __init__(
        self,
        cache: GroupedWordCache,
        *,
        shrinkage: float = 0.0,
        min_pair_shots: int = 2,
    ) -> None:
        if not isinstance(cache, GroupedWordCache):
            raise TypeError("cache must be a GroupedWordCache")
        if not 0.0 <= shrinkage <= 1.0:
            raise ValueError("shrinkage must lie in [0, 1]")
        self.n = cache.n
        self._cache = cache
        self._shrinkage = float(shrinkage)
        self._min_pair_shots = _positive_int(min_pair_shots, "min_pair_shots")
        self._mean_cache: dict[int, float] = {0: 1.0}
        self._var_cache: dict[int, float] = {0: 0.0}
        self._cov_cache: dict[tuple[int, int], float] = {}
        self._group_states = list(cache.group_states())
        # Readers are found on demand, because a qubit-wise setting reads every word that
        # matches its basis, not only the words the pilot partition assigned to it.
        self._bases: list[dict[int, str]] = [dict(gs["basis"]) for gs in self._group_states]
        self._reader_cache: dict[int, dict[int, tuple[float, tuple[int, ...]]]] = {}
        self.queries = 0

    def _readers(self, code: int) -> dict[int, tuple[float, tuple[int, ...]]]:
        """``{group index: (sign, bit positions)}`` over every setting that reads ``code``."""
        cached = self._reader_cache.get(code)
        if cached is not None:
            return cached
        letters = {q: "IXYZ"[(code >> (2 * q)) & 3] for q in range(self.n) if (code >> (2 * q)) & 3}
        out: dict[int, tuple[float, tuple[int, ...]]] = {}
        for g_idx, gstate in enumerate(self._group_states):
            explicit = gstate["readouts"].get(code)
            if explicit is not None:
                out[g_idx] = (float(explicit[0]), tuple(int(p) for p in explicit[1]))
            elif gstate["setting_key"] is None:
                basis = self._bases[g_idx]
                if all(basis.get(q) == letter for q, letter in letters.items()):
                    out[g_idx] = (1.0, tuple(gstate["support"].index(q) for q in letters))
        self._reader_cache[code] = out
        return out

    @staticmethod
    def _parity_value(bits: str, sgn: float, pos: tuple[int, ...]) -> float:
        ones = 0
        for p in pos:
            if bits[p] == "1":
                ones += 1
        return -sgn if (ones & 1) else sgn

    def _eval_group_word_mean_var(self, code: int) -> tuple[float, float]:
        readers = self._readers(code)
        if not readers:
            return 0.0, 1.0
        total_shots = 0
        weighted_sum = 0.0
        for g_idx, (sgn, pos) in readers.items():
            gs = self._group_states[g_idx]
            shots = int(gs["shots"])
            if shots <= 0:
                continue
            acc = 0.0
            for bits, cnt in gs["hist"].items():
                acc += self._parity_value(bits, sgn, pos) * cnt
            weighted_sum += acc
            total_shots += shots
        if total_shots <= 0:
            return 0.0, 1.0
        mu = weighted_sum / total_shots
        # Jeffreys floor prevents zero-variance collapse on tiny pilots
        var = max(max(0.0, 1.0 - mu * mu), 1.0 / (total_shots + 2.0))
        return mu, var

    def mean(self, code: int) -> float:
        val = self._mean_cache.get(code)
        if val is None:
            mu, var = self._eval_group_word_mean_var(code)
            self._mean_cache[code] = mu
            self._var_cache[code] = var
            return mu
        return val

    def variance(self, code: int) -> float:
        self.queries += 1
        val = self._var_cache.get(code)
        if val is None:
            mu, var = self._eval_group_word_mean_var(code)
            self._mean_cache[code] = mu
            self._var_cache[code] = var
            return var
        return val

    def covariance(self, code_a: int, code_b: int) -> float:
        self.queries += 1
        if code_a == code_b:
            return self.variance(code_a)
        key = (code_a, code_b) if code_a < code_b else (code_b, code_a)
        cached = self._cov_cache.get(key)
        if cached is not None:
            return cached
        ga = self._readers(code_a)
        gb = self._readers(code_b)
        if not ga or not gb:
            self._cov_cache[key] = 0.0
            return 0.0
        shared = ga.keys() & gb.keys()
        if not shared:
            self._cov_cache[key] = 0.0
            return 0.0
        total_w = 0.0
        cov_acc = 0.0
        for g_idx in shared:
            gs = self._group_states[g_idx]
            shots = int(gs["shots"])
            if shots < self._min_pair_shots:
                continue
            sa, pa = ga[g_idx]
            sb, pb = gb[g_idx]
            sum_a = sum_b = sum_ab = 0.0
            for bits, cnt in gs["hist"].items():
                va = self._parity_value(bits, sa, pa)
                vb = self._parity_value(bits, sb, pb)
                sum_a += va * cnt
                sum_b += vb * cnt
                sum_ab += (va * vb) * cnt
            ma = sum_a / shots
            mb = sum_b / shots
            c_g = (sum_ab / shots - ma * mb) * (shots / (shots - 1.0))
            cov_acc += shots * c_g
            total_w += shots
        cov = (1.0 - self._shrinkage) * (cov_acc / total_w) if total_w > 0.0 else 0.0
        self._cov_cache[key] = cov
        return cov


class HistogramCovariance:
    """Measurement-only lazy covariance from dense setting histograms via Walsh transform.

    Matches the ``(G, 2**n)`` histogram array convention used by the calibrated readout
    and molecular studies.
    """

    def __init__(
        self,
        n: int,
        histograms: np.ndarray,
        setting_codes: Sequence[Sequence[int]],
        setting_masks: Sequence[Sequence[int]],
        setting_signs: Sequence[Sequence[float]],
        *,
        shrinkage: float = 0.0,
    ) -> None:
        self.n = _positive_int(n, "n")
        if not 0.0 <= shrinkage <= 1.0:
            raise ValueError("shrinkage must lie in [0, 1]")
        self._shrinkage = float(shrinkage)
        h = np.asarray(histograms, dtype=float)
        if h.ndim != 2 or h.shape[1] != (1 << self.n):
            raise ValueError(f"histograms must have shape (G, {1 << self.n})")
        counts = h.sum(axis=1)
        # Fast Walsh-Hadamard transform on probabilities
        z = h / np.maximum(counts[:, None], 1.0)
        for b in range(self.n):
            view = z.reshape(len(z), -1, 2, 1 << b)
            left, right = view[:, :, 0], view[:, :, 1]
            left[:], right[:] = left + right, left - right
        self._walsh = z
        self._counts = counts
        self._readers: dict[int, dict[int, tuple[int, float]]] = {}
        for g, (codes_g, masks_g, signs_g) in enumerate(
            zip(setting_codes, setting_masks, setting_signs, strict=True)
        ):
            for c, m, s in zip(codes_g, masks_g, signs_g, strict=True):
                self._readers.setdefault(int(c), {})[g] = (int(m), float(s))
        self._mean_cache: dict[int, float] = {0: 1.0}
        self._var_cache: dict[int, float] = {0: 0.0}
        self._cov_cache: dict[tuple[int, int], float] = {}
        self.queries = 0

    def mean(self, code: int) -> float:
        cached = self._mean_cache.get(code)
        if cached is not None:
            return cached
        entries = self._readers.get(code)
        if not entries:
            self._mean_cache[code] = 0.0
            self._var_cache[code] = 1.0
            return 0.0
        num = 0.0
        den = 0.0
        for g, (mask, sgn) in entries.items():
            cnt = float(self._counts[g])
            if cnt <= 0.0:
                continue
            num += cnt * (sgn * float(self._walsh[g, mask]))
            den += cnt
        mu = num / den if den > 0.0 else 0.0
        var = max(max(0.0, 1.0 - mu * mu), 1.0 / (den + 2.0)) if den > 0.0 else 1.0
        self._mean_cache[code] = mu
        self._var_cache[code] = var
        return mu

    def variance(self, code: int) -> float:
        self.queries += 1
        val = self._var_cache.get(code)
        if val is None:
            self.mean(code)
            return self._var_cache[code]
        return val

    def covariance(self, code_a: int, code_b: int) -> float:
        self.queries += 1
        if code_a == code_b:
            return self.variance(code_a)
        key = (code_a, code_b) if code_a < code_b else (code_b, code_a)
        cached = self._cov_cache.get(key)
        if cached is not None:
            return cached
        ea = self._readers.get(code_a)
        eb = self._readers.get(code_b)
        if not ea or not eb:
            self._cov_cache[key] = 0.0
            return 0.0
        shared = ea.keys() & eb.keys()
        if not shared:
            self._cov_cache[key] = 0.0
            return 0.0
        cov_acc = 0.0
        total_w = 0.0
        for g in shared:
            cnt = float(self._counts[g])
            if cnt < 2.0:
                continue
            ma, sa = ea[g]
            mb, sb = eb[g]
            va = float(self._walsh[g, ma])
            vb = float(self._walsh[g, mb])
            vab = float(self._walsh[g, ma ^ mb])
            c_g = (vab - va * vb) * (sa * sb) * (cnt / (cnt - 1.0))
            cov_acc += cnt * c_g
            total_w += cnt
        cov = (1.0 - self._shrinkage) * (cov_acc / total_w) if total_w > 0.0 else 0.0
        self._cov_cache[key] = cov
        return cov


# ---------------------------------------------------------------------------
# VarSI algorithms & objective evaluation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VarSIResult:
    """Result of a VarSI or SI measurement grouping pass."""

    variant: str
    block_size: int
    codes: tuple[int, ...]
    groups: tuple[tuple[int, ...], ...]
    objective: float
    group_variances: tuple[float, ...]
    group_costs: tuple[float, ...]
    sweeps_completed: int
    moves_accepted: int
    covariance_queries: int
    elapsed_seconds: float

    @property
    def n_settings(self) -> int:
        return len(self.groups)

    @property
    def shot_shares(self) -> tuple[float, ...]:
        """Optimal continuous Neyman shot allocation ``m_g / M``."""
        weights = [
            math.sqrt(max(0.0, v) / max(c, 1e-15))
            for v, c in zip(self.group_variances, self.group_costs, strict=True)
        ]
        total = sum(weights)
        if total <= 0.0:
            n_g = len(self.groups)
            return tuple(1.0 / n_g for _ in range(n_g)) if n_g else ()
        return tuple(w / total for w in weights)


def _prepare_target_vectors(
    codes: tuple[int, ...],
    targets: tuple[tuple[float, dict[int, float]], ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(betas [K], coeffs [W, K])`` aligned with ``codes``."""
    w = len(codes)
    if not targets:
        return np.ones(1, dtype=float), np.zeros((w, 1), dtype=float)
    betas = np.array([b for b, _ in targets], dtype=float)
    mat = np.zeros((w, len(targets)), dtype=float)
    for k, (_, cmap) in enumerate(targets):
        for i, code in enumerate(codes):
            val = cmap.get(code)
            if val:
                mat[i, k] = val
    return betas, mat


def _group_variance_direct(
    members: Sequence[int],
    codes: tuple[int, ...],
    betas: np.ndarray,
    coeffs: np.ndarray,
    cov: CovarianceProvider,
) -> float:
    """Compute ``V_g = sum_k beta_k a_{k,g}^T C_g a_{k,g}`` over ``members``."""
    if not members:
        return 0.0
    m = len(members)
    var = 0.0
    for pos_i in range(m):
        idx_i = members[pos_i]
        ai = coeffs[idx_i]
        w_ii = float(np.dot(betas, ai * ai))
        if w_ii != 0.0:
            var += w_ii * cov.variance(codes[idx_i])
        for pos_j in range(pos_i + 1, m):
            idx_j = members[pos_j]
            w_ij = float(np.dot(betas, ai * coeffs[idx_j]))
            if w_ij != 0.0:
                var += 2.0 * w_ij * cov.covariance(codes[idx_i], codes[idx_j])
    return max(0.0, var)


def evaluate_grouping_objective(
    codes: Sequence[int],
    groups: Sequence[Sequence[int]],
    targets: Any,
    covariance: CovarianceProvider,
    *,
    target_weights: Sequence[float] | None = None,
    group_cost_fn: Callable[[Sequence[int]], float] | None = None,
) -> tuple[float, tuple[float, ...], tuple[float, ...]]:
    """Evaluate ``J(G) = (sum_g sqrt(c_g * V_g))^2`` for a disjoint grouping.

    Returns ``(objective, group_variances, group_costs)``.
    """
    codes_t = tuple(int(c) for c in codes)
    norm_targets = _normalize_targets(targets, target_weights)
    betas, coeff_mat = _prepare_target_vectors(codes_t, norm_targets)
    variances: list[float] = []
    costs: list[float] = []
    sigma_sum = 0.0
    for grp in groups:
        v_g = _group_variance_direct(grp, codes_t, betas, coeff_mat, covariance)
        c_g = 1.0 if group_cost_fn is None else float(group_cost_fn(grp))
        if c_g <= 0.0 or not math.isfinite(c_g):
            raise ValueError("group cost must be finite and positive")
        variances.append(v_g)
        costs.append(c_g)
        sigma_sum += math.sqrt(max(0.0, c_g * v_g))
    return sigma_sum * sigma_sum, tuple(variances), tuple(costs)


def _make_group_cost_evaluator(
    n: int,
    block_size: int,
    gate_cost_weight: float,
    diag_cache: dict[tuple[int, tuple[int, ...]], tuple[int, int, int, int]],
) -> Callable[[SymplecticGroup, int | None], float]:
    """Per-group cost multiplier ``c_g = 1 + gate_cost_weight * n_2q(g)``."""
    if gate_cost_weight == 0.0:
        def _unit_cost(_grp: SymplecticGroup, _extra: int | None = None) -> float:
            return 1.0

        return _unit_cost
    if gate_cost_weight < 0.0:
        raise ValueError("gate_cost_weight must be non-negative")

    def _cost(grp: SymplecticGroup, extra: int | None = None) -> float:
        res = grp.compiled_resources(diag_cache, extra_code=extra)
        return 1.0 + gate_cost_weight * res.n_2q

    return _cost


def _symplectic_first_fit(
    n: int,
    codes: tuple[int, ...],
    block_size: int,
    order: Sequence[int],
    *,
    noise_gate: NoiseGatePolicy | None = None,
) -> list[SymplecticGroup]:
    """First-fit insertion using :class:`SymplecticGroup` isotropic bases."""
    groups: list[SymplecticGroup] = []
    diag_cache: dict[tuple[int, tuple[int, ...]], tuple[int, int, int, int]] = {}
    gate_active = noise_gate is not None and (
        noise_gate.max_routed_two_qubit_gates is not None or noise_gate.enforce_fidelity_floor
    )
    use_xz = block_size > 1
    for idx in order:
        code = codes[idx]
        placed = False
        if use_xz and code != 0:
            xp, zp = _code_xz_planes(n, code)
            for grp in groups:
                if not grp.is_compatible_xz(xp, zp):
                    continue
                if gate_active:
                    assert noise_gate is not None
                    res = grp.compiled_resources(diag_cache, extra_code=code)
                    if not noise_gate.admits(res, n):
                        continue
                grp.add(idx, code)
                placed = True
                break
        else:
            for grp in groups:
                if not grp.is_compatible(code):
                    continue
                if gate_active:
                    assert noise_gate is not None
                    res = grp.compiled_resources(diag_cache, extra_code=code)
                    if not noise_gate.admits(res, n):
                        continue
                grp.add(idx, code)
                placed = True
                break
        if not placed:
            new_grp = SymplecticGroup(n, block_size)
            new_grp.add(idx, code)
            groups.append(new_grp)
    return groups


def varsi_ordered_partition(
    n: int,
    codes: Sequence[int],
    block_size: int,
    targets: Any,
    covariance: CovarianceProvider,
    *,
    target_weights: Sequence[float] | None = None,
    noise_gate: NoiseGatePolicy | None = None,
    gate_cost_weight: float = 0.0,
) -> VarSIResult:
    """``VarSI-O``: Sorted Insertion ordered by individual variance ``v_i = sum_k beta_k a_{k,i}^2 C_ii``."""
    t0 = time.monotonic()
    n = _positive_int(n, "n")
    block_size = _positive_int(block_size, "block_size")
    codes_t = _validate_codes(n, codes)
    if not codes_t:
        return VarSIResult("varsi_o", block_size, (), (), 0.0, (), (), 0, 0, 0, 0.0)
    norm_targets = _normalize_targets(targets, target_weights)
    betas, coeff_mat = _prepare_target_vectors(codes_t, norm_targets)
    q_before = getattr(covariance, "queries", 0)
    indiv_var = np.empty(len(codes_t), dtype=float)
    mag_sq = np.einsum("k,ik->i", betas, coeff_mat * coeff_mat)
    for i, code in enumerate(codes_t):
        indiv_var[i] = float(mag_sq[i]) * covariance.variance(code)
    order = sorted(
        range(len(codes_t)),
        key=lambda i: (-indiv_var[i], -float(mag_sq[i]), codes_t[i]),
    )
    sym_groups = _symplectic_first_fit(n, codes_t, block_size, order, noise_gate=noise_gate)
    diag_cache: dict[tuple[int, tuple[int, ...]], tuple[int, int, int, int]] = {}
    cost_fn = _make_group_cost_evaluator(n, block_size, gate_cost_weight, diag_cache)
    variances = tuple(
        _group_variance_direct(g.members, codes_t, betas, coeff_mat, covariance) for g in sym_groups
    )
    costs = tuple(cost_fn(g, None) for g in sym_groups)
    obj = sum(math.sqrt(max(0.0, c * v)) for c, v in zip(costs, variances, strict=True)) ** 2
    q_after = getattr(covariance, "queries", 0)
    return VarSIResult(
        variant="varsi_o",
        block_size=block_size,
        codes=codes_t,
        groups=tuple(tuple(g.members) for g in sym_groups),
        objective=obj,
        group_variances=variances,
        group_costs=costs,
        sweeps_completed=0,
        moves_accepted=0,
        covariance_queries=max(0, q_after - q_before),
        elapsed_seconds=time.monotonic() - t0,
    )


def varsi_refine_partition(
    n: int,
    codes: Sequence[int],
    block_size: int,
    initial_groups: Sequence[Sequence[int]],
    targets: Any,
    covariance: CovarianceProvider,
    *,
    target_weights: Sequence[float] | None = None,
    max_sweeps: int = 20,
    tol: float = 1e-12,
    noise_gate: NoiseGatePolicy | None = None,
    gate_cost_weight: float = 0.0,
    max_active_words: int | None = None,
    allow_new_group: bool = True,
    variant_label: str = "varsi_r",
) -> VarSIResult:
    """``VarSI-R``: Monotonic local word-relocation refinement over symplectic isotropic groups.

    Each sweep iterates over words (optionally restricted to the top ``max_active_words``
    by individual variance contribution for very large banks) and relocates word ``i``
    from ``g_src`` to the best compatible ``g_dst`` (or a new singleton group when
    ``allow_new_group=True``) whenever ``sqrt(c'_{src} V'_{src}) + sqrt(c'_{dst} V'_{dst})``
    strictly improves by more than ``tol``.

    Compatibility is checked against each group's ``<= n``-generator isotropic basis,
    and variance changes use exact ``O(|g|)`` incremental covariance sums.
    """
    t0 = time.monotonic()
    n = _positive_int(n, "n")
    block_size = _positive_int(block_size, "block_size")
    max_sweeps = _positive_int(max_sweeps, "max_sweeps") if max_sweeps > 0 else 0
    codes_t = _validate_codes(n, codes)
    if not codes_t:
        return VarSIResult(variant_label, block_size, (), (), 0.0, (), (), 0, 0, 0, 0.0)
    norm_targets = _normalize_targets(targets, target_weights)
    betas, coeff_mat = _prepare_target_vectors(codes_t, norm_targets)
    q_before = getattr(covariance, "queries", 0)

    sym_groups: list[SymplecticGroup] = []
    owner = np.full(len(codes_t), -1, dtype=int)
    for g_id, grp in enumerate(initial_groups):
        if not grp:
            continue
        sg = SymplecticGroup(n, block_size)
        for idx in grp:
            idx_i = int(idx)
            if not 0 <= idx_i < len(codes_t):
                raise ValueError("group index out of range")
            if owner[idx_i] != -1:
                raise ValueError("initial_groups must be a disjoint partition")
            if not sg.is_compatible(codes_t[idx_i]):
                raise ValueError("initial_groups contains an incompatible pair")
            sg.add(idx_i, codes_t[idx_i])
            owner[idx_i] = len(sym_groups)
        sym_groups.append(sg)
    if np.any(owner < 0):
        raise ValueError("initial_groups must cover every word exactly once")

    diag_cache: dict[tuple[int, tuple[int, ...]], tuple[int, int, int, int]] = {}
    cost_fn = _make_group_cost_evaluator(n, block_size, gate_cost_weight, diag_cache)
    gate_active = noise_gate is not None and (
        noise_gate.max_routed_two_qubit_gates is not None or noise_gate.enforce_fidelity_floor
    )

    # Precompute diagonal variance contributions and word sweep order
    n_words = len(codes_t)
    w_diag = np.einsum("k,ik->i", betas, coeff_mat * coeff_mat)
    diag_var = np.array(
        [float(w_diag[i]) * covariance.variance(codes_t[i]) for i in range(n_words)],
        dtype=float,
    )
    active_indices = [i for i in range(n_words) if float(w_diag[i]) > 0.0]
    active_indices.sort(key=lambda i: (-diag_var[i], -float(w_diag[i]), codes_t[i]))
    if max_active_words is not None and len(active_indices) > max_active_words:
        active_indices = active_indices[:max_active_words]

    # Per-group current variance and cost
    g_var = [
        _group_variance_direct(sg.members, codes_t, betas, coeff_mat, covariance)
        for sg in sym_groups
    ]
    g_cost = [cost_fn(sg, None) for sg in sym_groups]

    use_xz = block_size > 1
    xz_planes: list[tuple[int, int]] = (
        [_code_xz_planes(n, c) for c in codes_t] if use_xz else []
    )
    single_target = len(betas) == 1
    beta0 = float(betas[0]) if single_target else 1.0
    c0_list = [float(x) for x in coeff_mat[:, 0]] if single_target else []

    def _cross_sum(word_i: int, grp_members: Sequence[int]) -> float:
        """2 * sum_{j in grp, j != word_i} (sum_k beta_k a_{k,i} a_{k,j}) Cov(P_i, P_j)."""
        ci = codes_t[word_i]
        acc = 0.0
        if single_target:
            bi = beta0 * c0_list[word_i]
            if bi == 0.0:
                return 0.0
            for idx_j in grp_members:
                if idx_j == word_i:
                    continue
                cj = c0_list[idx_j]
                if cj != 0.0:
                    acc += (bi * cj) * covariance.covariance(ci, codes_t[idx_j])
            return 2.0 * acc
        ai = coeff_mat[word_i]
        for idx_j in grp_members:
            if idx_j == word_i:
                continue
            w_ij = float(np.dot(betas, ai * coeff_mat[idx_j]))
            if w_ij != 0.0:
                acc += w_ij * covariance.covariance(ci, codes_t[idx_j])
        return 2.0 * acc

    sweeps_done = 0
    total_moves = 0
    for _sweep in range(max_sweeps):
        sweeps_done += 1
        moved_in_sweep = 0
        for word_i in active_indices:
            src = int(owner[word_i])
            sg_src = sym_groups[src]
            code_i = codes_t[word_i]
            d_i = float(diag_var[word_i])

            # Compute exact variance of src after removing word_i
            if len(sg_src) == 1:
                v_src_after = 0.0
                c_src_after = 1.0
            else:
                cross_src = _cross_sum(word_i, sg_src.members)
                v_src_after = max(0.0, g_var[src] - d_i - cross_src)
                if gate_cost_weight > 0.0:
                    # Temporarily remove to compute exact post-removal cost
                    sg_src.remove(word_i)
                    c_src_after = cost_fn(sg_src, None)
                    sg_src.add(word_i, code_i)
                else:
                    c_src_after = 1.0

            old_src_term = math.sqrt(max(0.0, g_cost[src] * g_var[src]))
            new_src_term = math.sqrt(max(0.0, c_src_after * v_src_after))

            best_delta = -tol
            best_dst: int | None = None  # -1 means open a new singleton group
            best_v_dst_after = 0.0
            best_c_dst_after = 1.0

            # Option 1: open a new singleton group (beneficial under strong positive covariance)
            if allow_new_group and len(sg_src) > 1:
                # Singleton has zero 2Q gates, so cost = 1.0
                delta_new = (new_src_term + math.sqrt(max(0.0, d_i))) - old_src_term
                if delta_new < best_delta:
                    best_delta = delta_new
                    best_dst = -1
                    best_v_dst_after = max(0.0, d_i)
                    best_c_dst_after = 1.0

            # Option 2: move to any existing compatible group
            xp_i, zp_i = xz_planes[word_i] if use_xz else (0, 0)
            for dst, sg_dst in enumerate(sym_groups):
                if dst == src or len(sg_dst) == 0:
                    continue
                if use_xz and code_i != 0:
                    if not sg_dst.is_compatible_xz(xp_i, zp_i):
                        continue
                elif not sg_dst.is_compatible(code_i):
                    continue
                if gate_active:
                    assert noise_gate is not None
                    res = sg_dst.compiled_resources(diag_cache, extra_code=code_i)
                    if not noise_gate.admits(res, n):
                        continue
                c_dst_after = cost_fn(sg_dst, code_i)
                cross_dst = _cross_sum(word_i, sg_dst.members)
                v_dst_after = max(0.0, g_var[dst] + d_i + cross_dst)
                old_pair = old_src_term + math.sqrt(max(0.0, g_cost[dst] * g_var[dst]))
                new_pair = new_src_term + math.sqrt(max(0.0, c_dst_after * v_dst_after))
                delta = new_pair - old_pair
                if delta < best_delta:
                    best_delta = delta
                    best_dst = dst
                    best_v_dst_after = v_dst_after
                    best_c_dst_after = c_dst_after

            if best_dst is not None:
                sg_src.remove(word_i)
                g_var[src] = v_src_after
                g_cost[src] = c_src_after
                if best_dst == -1:
                    new_sg = SymplecticGroup(n, block_size)
                    new_sg.add(word_i, code_i)
                    sym_groups.append(new_sg)
                    g_var.append(best_v_dst_after)
                    g_cost.append(best_c_dst_after)
                    owner[word_i] = len(sym_groups) - 1
                else:
                    sym_groups[best_dst].add(word_i, code_i)
                    g_var[best_dst] = best_v_dst_after
                    g_cost[best_dst] = best_c_dst_after
                    owner[word_i] = best_dst
                moved_in_sweep += 1
                total_moves += 1

        if moved_in_sweep == 0:
            break

    # Compact non-empty groups and recompute exact variances to avoid any drift
    final_groups: list[tuple[int, ...]] = []
    final_vars: list[float] = []
    final_costs: list[float] = []
    for sg in sym_groups:
        if len(sg) == 0:
            continue
        members_t = tuple(sg.members)
        final_groups.append(members_t)
        final_vars.append(_group_variance_direct(members_t, codes_t, betas, coeff_mat, covariance))
        final_costs.append(cost_fn(sg, None))
    obj = sum(math.sqrt(max(0.0, c * v)) for c, v in zip(final_costs, final_vars, strict=True)) ** 2
    q_after = getattr(covariance, "queries", 0)
    return VarSIResult(
        variant=variant_label,
        block_size=block_size,
        codes=codes_t,
        groups=tuple(final_groups),
        objective=obj,
        group_variances=tuple(final_vars),
        group_costs=tuple(final_costs),
        sweeps_completed=sweeps_done,
        moves_accepted=total_moves,
        covariance_queries=max(0, q_after - q_before),
        elapsed_seconds=time.monotonic() - t0,
    )


def varsi_greedy_partition(
    n: int,
    codes: Sequence[int],
    block_size: int,
    targets: Any,
    covariance: CovarianceProvider,
    *,
    target_weights: Sequence[float] | None = None,
    noise_gate: NoiseGatePolicy | None = None,
    gate_cost_weight: float = 0.0,
) -> VarSIResult:
    """``VarSI-G``: Globally greedy selection of ``(word, destination)`` minimizing marginal objective."""
    t0 = time.monotonic()
    n = _positive_int(n, "n")
    block_size = _positive_int(block_size, "block_size")
    codes_t = _validate_codes(n, codes)
    if not codes_t:
        return VarSIResult("varsi_g", block_size, (), (), 0.0, (), (), 0, 0, 0, 0.0)
    norm_targets = _normalize_targets(targets, target_weights)
    betas, coeff_mat = _prepare_target_vectors(codes_t, norm_targets)
    q_before = getattr(covariance, "queries", 0)

    diag_cache: dict[tuple[int, tuple[int, ...]], tuple[int, int, int, int]] = {}
    cost_fn = _make_group_cost_evaluator(n, block_size, gate_cost_weight, diag_cache)
    gate_active = noise_gate is not None and (
        noise_gate.max_routed_two_qubit_gates is not None or noise_gate.enforce_fidelity_floor
    )

    n_words = len(codes_t)
    w_diag = np.einsum("k,ik->i", betas, coeff_mat * coeff_mat)
    diag_var = np.array(
        [float(w_diag[i]) * covariance.variance(codes_t[i]) for i in range(n_words)],
        dtype=float,
    )
    remaining = set(range(n_words))
    sym_groups: list[SymplecticGroup] = []
    g_var: list[float] = []
    g_cost: list[float] = []

    # Seed first group with highest individual variance word
    seed = max(remaining, key=lambda i: (diag_var[i], float(w_diag[i]), -codes_t[i]))
    remaining.remove(seed)
    sg0 = SymplecticGroup(n, block_size)
    sg0.add(seed, codes_t[seed])
    sym_groups.append(sg0)
    g_var.append(max(0.0, float(diag_var[seed])))
    g_cost.append(cost_fn(sg0, None))

    while remaining:
        best_score = float("inf")
        best_choice: tuple[int, int, float, float] | None = None  # (word, dst, v_after, c_after)
        for word_i in sorted(remaining):
            code_i = codes_t[word_i]
            ai = coeff_mat[word_i]
            d_i = float(diag_var[word_i])

            # Candidate: new group
            new_inc = math.sqrt(max(0.0, d_i))
            if new_inc < best_score:
                best_score = new_inc
                best_choice = (word_i, -1, max(0.0, d_i), 1.0)

            for dst, sg_dst in enumerate(sym_groups):
                if not sg_dst.is_compatible(code_i):
                    continue
                if gate_active:
                    assert noise_gate is not None
                    res = sg_dst.compiled_resources(diag_cache, extra_code=code_i)
                    if not noise_gate.admits(res, n):
                        continue
                cross = 0.0
                for idx_j in sg_dst.members:
                    w_ij = float(np.dot(betas, ai * coeff_mat[idx_j]))
                    if w_ij != 0.0:
                        cross += w_ij * covariance.covariance(code_i, codes_t[idx_j])
                v_after = max(0.0, g_var[dst] + d_i + 2.0 * cross)
                c_after = cost_fn(sg_dst, code_i)
                inc = math.sqrt(max(0.0, c_after * v_after)) - math.sqrt(
                    max(0.0, g_cost[dst] * g_var[dst])
                )
                if inc < best_score:
                    best_score = inc
                    best_choice = (word_i, dst, v_after, c_after)

        assert best_choice is not None
        w_pick, dst_pick, v_pick, c_pick = best_choice
        remaining.remove(w_pick)
        if dst_pick == -1:
            sg = SymplecticGroup(n, block_size)
            sg.add(w_pick, codes_t[w_pick])
            sym_groups.append(sg)
            g_var.append(v_pick)
            g_cost.append(c_pick)
        else:
            sym_groups[dst_pick].add(w_pick, codes_t[w_pick])
            g_var[dst_pick] = v_pick
            g_cost[dst_pick] = c_pick

    final_groups = tuple(tuple(sg.members) for sg in sym_groups)
    final_vars = tuple(
        _group_variance_direct(grp, codes_t, betas, coeff_mat, covariance) for grp in final_groups
    )
    final_costs = tuple(cost_fn(sg, None) for sg in sym_groups)
    obj = sum(math.sqrt(max(0.0, c * v)) for c, v in zip(final_costs, final_vars, strict=True)) ** 2
    q_after = getattr(covariance, "queries", 0)
    return VarSIResult(
        variant="varsi_g",
        block_size=block_size,
        codes=codes_t,
        groups=final_groups,
        objective=obj,
        group_variances=final_vars,
        group_costs=final_costs,
        sweeps_completed=0,
        moves_accepted=0,
        covariance_queries=max(0, q_after - q_before),
        elapsed_seconds=time.monotonic() - t0,
    )


def varsi_partition(
    n: int,
    codes: Sequence[int],
    block_size: int,
    targets: Any,
    covariance: CovarianceProvider | None = None,
    *,
    variant: str = "varsi_or",
    target_weights: Sequence[float] | None = None,
    max_sweeps: int = 20,
    tol: float = 1e-12,
    noise_gate: NoiseGatePolicy | None = None,
    gate_cost_weight: float = 0.0,
    max_active_words: int | None = None,
    allow_new_group: bool = True,
) -> VarSIResult:
    """Unified entry point for ``SI``, ``VarSI-O``, ``VarSI-R``, ``VarSI-OR``, and ``VarSI-G``."""
    if variant not in VARSI_VARIANTS:
        raise ValueError(f"variant must be one of {VARSI_VARIANTS}, got {variant!r}")
    cov: CovarianceProvider = IdentityCovariance() if covariance is None else covariance
    n = _positive_int(n, "n")
    block_size = _positive_int(block_size, "block_size")
    codes_t = _validate_codes(n, codes)
    if not codes_t:
        return VarSIResult(variant, block_size, (), (), 0.0, (), (), 0, 0, 0, 0.0)
    if variant == "varsi_o":
        return varsi_ordered_partition(
            n,
            codes_t,
            block_size,
            targets,
            cov,
            target_weights=target_weights,
            noise_gate=noise_gate,
            gate_cost_weight=gate_cost_weight,
        )
    if variant == "varsi_g":
        return varsi_greedy_partition(
            n,
            codes_t,
            block_size,
            targets,
            cov,
            target_weights=target_weights,
            noise_gate=noise_gate,
            gate_cost_weight=gate_cost_weight,
        )

    # Build SI seed (for 'si' or 'varsi_r') or VarSI-O seed (for 'varsi_or')
    if variant == "varsi_or":
        seed_res = varsi_ordered_partition(
            n,
            codes_t,
            block_size,
            targets,
            cov,
            target_weights=target_weights,
            noise_gate=noise_gate,
            gate_cost_weight=gate_cost_weight,
        )
        return varsi_refine_partition(
            n,
            codes_t,
            block_size,
            seed_res.groups,
            targets,
            cov,
            target_weights=target_weights,
            max_sweeps=max_sweeps,
            tol=tol,
            noise_gate=noise_gate,
            gate_cost_weight=gate_cost_weight,
            max_active_words=max_active_words,
            allow_new_group=allow_new_group,
            variant_label="varsi_or",
        )

    t0 = time.monotonic()
    norm_targets = _normalize_targets(targets, target_weights)
    betas, coeff_mat = _prepare_target_vectors(codes_t, norm_targets)
    mag_sq = np.einsum("k,ik->i", betas, coeff_mat * coeff_mat)
    order = sorted(range(len(codes_t)), key=lambda i: (-float(mag_sq[i]), codes_t[i]))
    sym_groups = _symplectic_first_fit(n, codes_t, block_size, order, noise_gate=noise_gate)
    seed_groups = tuple(tuple(g.members) for g in sym_groups)
    if variant == "si":
        q_before = getattr(cov, "queries", 0)
        diag_cache: dict[tuple[int, tuple[int, ...]], tuple[int, int, int, int]] = {}
        cost_fn = _make_group_cost_evaluator(n, block_size, gate_cost_weight, diag_cache)
        variances = tuple(
            _group_variance_direct(grp, codes_t, betas, coeff_mat, cov) for grp in seed_groups
        )
        costs = tuple(cost_fn(sg, None) for sg in sym_groups)
        obj = sum(math.sqrt(max(0.0, c * v)) for c, v in zip(costs, variances, strict=True)) ** 2
        q_after = getattr(cov, "queries", 0)
        return VarSIResult(
            variant="si",
            block_size=block_size,
            codes=codes_t,
            groups=seed_groups,
            objective=obj,
            group_variances=variances,
            group_costs=costs,
            sweeps_completed=0,
            moves_accepted=0,
            covariance_queries=max(0, q_after - q_before),
            elapsed_seconds=time.monotonic() - t0,
        )
    return varsi_refine_partition(
        n,
        codes_t,
        block_size,
        seed_groups,
        targets,
        cov,
        target_weights=target_weights,
        max_sweeps=max_sweeps,
        tol=tol,
        noise_gate=noise_gate,
        gate_cost_weight=gate_cost_weight,
        max_active_words=max_active_words,
        allow_new_group=allow_new_group,
        variant_label="varsi_r",
    )


# ---------------------------------------------------------------------------
# Rowland et al. (2026) Repacking (post-hoc & ad-hoc overlapping groups)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RepackingResult:
    """Overlapping measurement groups produced by post-hoc or ad-hoc repacking."""

    mode: str
    block_size: int
    codes: tuple[int, ...]
    groups: tuple[tuple[int, ...], ...]
    assigned_groups: tuple[tuple[int, ...], ...]
    multiplicities: tuple[int, ...]
    shot_weighted_variance: float
    shot_shares: tuple[float, ...]
    added_memberships: int

    @property
    def n_settings(self) -> int:
        return len(self.groups)

    @property
    def mean_multiplicity(self) -> float:
        return float(sum(self.multiplicities) / len(self.multiplicities)) if self.multiplicities else 0.0


def _shot_weighted_overlap_variance(
    codes: tuple[int, ...],
    groups: Sequence[Sequence[int]],
    betas: np.ndarray,
    coeff_mat: np.ndarray,
    cov: CovarianceProvider,
    *,
    iterations: int = 25,
) -> tuple[float, tuple[float, ...]]:
    """Evaluate Rowland's shot-weighted overlapping estimator ``w_{gi} = m_g / sum_{h ni i} m_h``.

    Iteratively updates continuous shares ``m_g`` proportional to ``sqrt(V_g(w))`` where
    ``w_{gi}`` splits each word proportionally to group shot shares.
    """
    n_g = len(groups)
    if n_g == 0:
        return 0.0, ()
    idx_by_g: list[np.ndarray] = []
    cov_by_g: list[np.ndarray] = []
    coeff_by_g: list[np.ndarray] = []
    for grp in groups:
        idx_arr = np.asarray(grp, dtype=np.int64)
        idx_by_g.append(idx_arr)
        m = len(grp)
        c_mat = np.zeros((m, m), dtype=float)
        for p in range(m):
            wi = grp[p]
            ci = codes[wi]
            c_mat[p, p] = cov.variance(ci)
            for q in range(p + 1, m):
                val = cov.covariance(ci, codes[grp[q]])
                c_mat[p, q] = c_mat[q, p] = val
        cov_by_g.append(c_mat)
        coeff_by_g.append(coeff_mat[idx_arr] if m else np.zeros((0, coeff_mat.shape[1]), dtype=float))

    # Sparse incidence matrix word_mass = incidence @ shares
    n_w = len(codes)
    shares = np.full(n_g, 1.0 / n_g, dtype=float)
    best_var = float("inf")
    best_shares = shares.copy()
    for _ in range(iterations):
        word_mass = np.zeros(n_w, dtype=float)
        for g_idx, idx_arr in enumerate(idx_by_g):
            if len(idx_arr):
                word_mass[idx_arr] += shares[g_idx]
        g_vars = np.zeros(n_g, dtype=float)
        for g_idx, (idx_arr, c_mat, a_g) in enumerate(zip(idx_by_g, cov_by_g, coeff_by_g, strict=True)):
            if len(idx_arr) == 0:
                continue
            frac = shares[g_idx] / np.maximum(word_mass[idx_arr], 1e-15)
            scaled = a_g * frac[:, None]
            # sum_k beta_k * (scaled[:, k]^T @ c_mat @ scaled[:, k])
            quad = np.sum(scaled * (c_mat @ scaled), axis=0)
            g_vars[g_idx] = max(0.0, float(np.dot(betas, quad)))
        total_var = float(np.sum(g_vars / np.maximum(shares, 1e-15)))
        if total_var < best_var:
            best_var = total_var
            best_shares = shares.copy()
        sds = np.sqrt(g_vars)
        sd_sum = float(sds.sum())
        if sd_sum <= 0.0:
            break
        nxt = np.maximum(sds / sd_sum, 1e-9)
        nxt /= nxt.sum()
        if float(np.max(np.abs(nxt - shares))) < 1e-8:
            shares = nxt
            break
        shares = 0.7 * nxt + 0.3 * shares
        shares /= shares.sum()
    return float(best_var), tuple(float(x) for x in best_shares)


def posthoc_repack(
    n: int,
    codes: Sequence[int],
    block_size: int,
    base_groups: Sequence[Sequence[int]],
    targets: Any,
    covariance: CovarianceProvider | None = None,
    *,
    target_weights: Sequence[float] | None = None,
) -> RepackingResult:
    """Post-hoc repacking: add every bank word lying in each existing group's GF(2) span.

    Because any element of the GF(2) span of a commuting group is already mapped to a
    ``Z``-only parity by the group's existing diagonalizer, this adds overlapping readers
    at **zero** new circuits and **zero** extra two-qubit gates.
    """
    n = _positive_int(n, "n")
    block_size = _positive_int(block_size, "block_size")
    codes_t = _validate_codes(n, codes)
    cov: CovarianceProvider = IdentityCovariance() if covariance is None else covariance
    norm_targets = _normalize_targets(targets, target_weights)
    betas, coeff_mat = _prepare_target_vectors(codes_t, norm_targets)

    ranges = block_ranges(n, block_size)
    assigned_t = tuple(tuple(int(i) for i in grp) for grp in base_groups if grp)
    overlapped: list[tuple[int, ...]] = []
    mult = np.zeros(len(codes_t), dtype=int)
    added = 0
    for grp in assigned_t:
        # Build per-block GF(2) pivot span of the existing diagonalizer
        block_pivots: list[dict[int, int]] = []
        for start, size in ranges:
            pivots: dict[int, int] = {}
            for idx in grp:
                lc = local_code(codes_t[idx], start, size)
                if lc == 0:
                    continue
                red = _local_xz(lc, size)
                for bit in sorted(pivots, reverse=True):
                    if (red >> bit) & 1:
                        red ^= pivots[bit]
                if red:
                    pivots[red.bit_length() - 1] = red
            block_pivots.append(pivots)

        members = set(grp)
        for idx, code in enumerate(codes_t):
            if idx in members:
                continue
            in_span = True
            for b, (start, size) in enumerate(ranges):
                lc = local_code(code, start, size)
                if lc == 0:
                    continue
                red = _local_xz(lc, size)
                pivots = block_pivots[b]
                for bit in sorted(pivots, reverse=True):
                    if (red >> bit) & 1:
                        red ^= pivots[bit]
                if red != 0:
                    in_span = False
                    break
            if in_span:
                members.add(idx)
                added += 1
        ordered = tuple(sorted(members))
        overlapped.append(ordered)
        for idx in ordered:
            mult[idx] += 1

    var, shares = _shot_weighted_overlap_variance(codes_t, overlapped, betas, coeff_mat, cov)
    return RepackingResult(
        mode="posthoc",
        block_size=block_size,
        codes=codes_t,
        groups=tuple(overlapped),
        assigned_groups=assigned_t,
        multiplicities=tuple(int(x) for x in mult),
        shot_weighted_variance=var,
        shot_shares=shares,
        added_memberships=added,
    )


def adhoc_repack(
    n: int,
    codes: Sequence[int],
    block_size: int,
    base_groups: Sequence[Sequence[int]],
    targets: Any,
    covariance: CovarianceProvider | None = None,
    *,
    target_weights: Sequence[float] | None = None,
    max_passes: int = 4,
    noise_gate: NoiseGatePolicy | None = None,
) -> RepackingResult:
    """Rowland et al. (2026) deterministic ad-hoc repacking on top of any base partition.

    Iteratively orders words by descending effective variance weight ``v_i / mu_i``
    (where ``v_i = sum_k beta_k a_{k,i}^2 C_ii`` and ``mu_i`` is current group
    multiplicity) and inserts each word into the compatible existing group that expands
    its multiplicity before circuit synthesis (subject to optional ``noise_gate``).

    Unlike :func:`posthoc_repack`, ad-hoc repacking may extend an under-determined
    group's isotropic basis (up to maximal dimension ``n``) when compatible, strictly
    enlarging the overlapping reader set fed to ICS or sector-constrained splitting.
    """
    n = _positive_int(n, "n")
    block_size = _positive_int(block_size, "block_size")
    max_passes = _positive_int(max_passes, "max_passes")
    codes_t = _validate_codes(n, codes)
    cov: CovarianceProvider = IdentityCovariance() if covariance is None else covariance
    norm_targets = _normalize_targets(targets, target_weights)
    betas, coeff_mat = _prepare_target_vectors(codes_t, norm_targets)

    assigned_t = tuple(tuple(int(i) for i in grp) for grp in base_groups if grp)
    sym_groups: list[SymplecticGroup] = []
    member_sets: list[set[int]] = []
    mult = np.zeros(len(codes_t), dtype=int)
    for grp in assigned_t:
        sg = SymplecticGroup(n, block_size)
        mset: set[int] = set()
        for idx in grp:
            sg.add(idx, codes_t[idx])
            mset.add(idx)
            mult[idx] += 1
        sym_groups.append(sg)
        member_sets.append(mset)

    w_diag = np.einsum("k,ik->i", betas, coeff_mat * coeff_mat)
    indiv_v = np.array(
        [float(w_diag[i]) * cov.variance(codes_t[i]) for i in range(len(codes_t))],
        dtype=float,
    )
    diag_cache: dict[tuple[int, tuple[int, ...]], tuple[int, int, int, int]] = {}
    gate_active = noise_gate is not None and (
        noise_gate.max_routed_two_qubit_gates is not None or noise_gate.enforce_fidelity_floor
    )

    use_xz = block_size > 1
    xz_planes = [_code_xz_planes(n, c) for c in codes_t] if use_xz else []
    added = 0
    for _ in range(max_passes):
        added_this_pass = 0
        # Order words by descending v_i / mu_i (Rowland ad-hoc priority)
        order = sorted(
            range(len(codes_t)),
            key=lambda i: (-indiv_v[i] / max(int(mult[i]), 1), -float(w_diag[i]), codes_t[i]),
        )
        for idx in order:
            if indiv_v[idx] <= 0.0 and float(w_diag[idx]) <= 0.0:
                continue
            code = codes_t[idx]
            xp_i, zp_i = xz_planes[idx] if use_xz else (0, 0)
            # Prefer inserting into the highest-weight compatible group not yet holding idx
            for g_id, sg in enumerate(sym_groups):
                if idx in member_sets[g_id]:
                    continue
                if use_xz and code != 0:
                    if not sg.is_compatible_xz(xp_i, zp_i):
                        continue
                elif not sg.is_compatible(code):
                    continue
                if gate_active:
                    assert noise_gate is not None
                    res = sg.compiled_resources(diag_cache, extra_code=code)
                    if not noise_gate.admits(res, n):
                        continue
                sg.add(idx, code)
                member_sets[g_id].add(idx)
                mult[idx] += 1
                added += 1
                added_this_pass += 1
                break
        if added_this_pass == 0:
            break

    # Complete each extended group with every bank word already in its GF(2) span (zero new gates)
    ranges = block_ranges(n, block_size)
    for mset in member_sets:
        block_pivots: list[dict[int, int]] = []
        for start, size in ranges:
            pivots: dict[int, int] = {}
            for idx in mset:
                lc = local_code(codes_t[idx], start, size)
                if lc == 0:
                    continue
                red = _local_xz(lc, size)
                for bit in sorted(pivots, reverse=True):
                    if (red >> bit) & 1:
                        red ^= pivots[bit]
                if red:
                    pivots[red.bit_length() - 1] = red
            block_pivots.append(pivots)
        for idx, code in enumerate(codes_t):
            if idx in mset:
                continue
            in_span = True
            for b, (start, size) in enumerate(ranges):
                lc = local_code(code, start, size)
                if lc == 0:
                    continue
                red = _local_xz(lc, size)
                pivots = block_pivots[b]
                for bit in sorted(pivots, reverse=True):
                    if (red >> bit) & 1:
                        red ^= pivots[bit]
                if red != 0:
                    in_span = False
                    break
            if in_span:
                mset.add(idx)
                mult[idx] += 1
                added += 1

    overlapped = tuple(tuple(sorted(mset)) for mset in member_sets)
    var, shares = _shot_weighted_overlap_variance(codes_t, overlapped, betas, coeff_mat, cov)
    return RepackingResult(
        mode="adhoc",
        block_size=block_size,
        codes=codes_t,
        groups=overlapped,
        assigned_groups=assigned_t,
        multiplicities=tuple(int(x) for x in mult),
        shot_weighted_variance=var,
        shot_shares=shares,
        added_memberships=added,
    )


# ---------------------------------------------------------------------------
# Multi-candidate portfolio selector (guards against single-heuristic regression)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CandidateSelectionResult:
    """Winner and full comparison ledger across candidate grouping heuristics."""

    winner_name: str
    winner: VarSIResult
    validation_objectives: dict[str, float]
    candidates: dict[str, VarSIResult]


def select_grouping_candidate(
    n: int,
    codes: Sequence[int],
    block_size: int,
    targets: Any,
    planning_covariance: CovarianceProvider,
    validation_covariance: CovarianceProvider | None = None,
    *,
    variants: Sequence[str] = ("si", "varsi_o", "varsi_r", "varsi_or"),
    target_weights: Sequence[float] | None = None,
    max_sweeps: int = 20,
    noise_gate: NoiseGatePolicy | None = None,
    gate_cost_weight: float = 0.0,
    max_active_words: int | None = None,
    evaluator: Callable[[VarSIResult], float] | None = None,
) -> CandidateSelectionResult:
    """Build multiple candidate groupings and pick the best on a validation objective.

    Addresses the empirical finding (e.g. stretched H2O) that no single VarSI variant
    dominates every Hamiltonian or downstream overlapping optimizer. If ``evaluator``
    is supplied (for instance, downstream overlapping ICS or sector-constrained split
    variance), candidates are ranked by ``evaluator(cand)``; otherwise they are ranked
    by ``evaluate_grouping_objective`` under ``validation_covariance`` (defaulting to
    ``planning_covariance``), including the ``gate_cost_weight`` setting costs.
    """
    val_cov = planning_covariance if validation_covariance is None else validation_covariance
    setting_cost = _make_group_cost_evaluator(n, block_size, gate_cost_weight, {})
    codes_t = tuple(int(c) for c in codes)

    def _group_cost(members: Sequence[int]) -> float:
        grp = SymplecticGroup(n, block_size)
        for idx in members:
            grp.add(idx, codes_t[idx])
        return setting_cost(grp, None)

    candidates: dict[str, VarSIResult] = {}
    val_scores: dict[str, float] = {}
    for var_name in variants:
        res = varsi_partition(
            n,
            codes,
            block_size,
            targets,
            planning_covariance,
            variant=var_name,
            target_weights=target_weights,
            max_sweeps=max_sweeps,
            noise_gate=noise_gate,
            gate_cost_weight=gate_cost_weight,
            max_active_words=max_active_words,
        )
        candidates[var_name] = res
        if evaluator is not None:
            val_scores[var_name] = float(evaluator(res))
        else:
            val_obj, _, _ = evaluate_grouping_objective(
                res.codes,
                res.groups,
                targets,
                val_cov,
                target_weights=target_weights,
                group_cost_fn=None if gate_cost_weight == 0.0 else _group_cost,
            )
            val_scores[var_name] = float(val_obj)
    winner_name = min(val_scores, key=lambda k: (val_scores[k], k))
    return CandidateSelectionResult(
        winner_name=winner_name,
        winner=candidates[winner_name],
        validation_objectives=val_scores,
        candidates=candidates,
    )


__all__ = [
    "VARSI_VARIANTS",
    "CandidateSelectionResult",
    "CovarianceProvider",
    "DeterminantCovariance",
    "EmpiricalCovariance",
    "ExactMVCovariance",
    "HistogramCovariance",
    "IdentityCovariance",
    "RepackingResult",
    "SparseDictionaryCovariance",
    "StatevectorCovariance",
    "SymplecticGroup",
    "VarSIResult",
    "adhoc_repack",
    "evaluate_grouping_objective",
    "posthoc_repack",
    "ratio_influence_coefficients",
    "select_grouping_candidate",
    "varsi_greedy_partition",
    "varsi_ordered_partition",
    "varsi_partition",
    "varsi_refine_partition",
]
