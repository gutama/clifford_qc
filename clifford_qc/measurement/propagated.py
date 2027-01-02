"""Sparse Heisenberg priors for grouped, calibrated measurement decisions.

The propagator sees the preparation circuit and a classical input ensemble.
Only counts and calibration effort depend on it. The endpoint uses fresh
joint outcomes and an independently fitted assignment channel.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
import math
from typing import Any, Mapping, Sequence

import numpy as np

from ..ir import PauliWord, Program
from ..pauli_kernel import word_mul
from ..propagation import TruncationPolicy, propagate_operator
from ..reference_states import immutable_array
from .adaptive_planner import proportional_integer_counts, walsh_transform
from .compiled import CompiledSetting
from .varsi import DeterminantCovariance, _finite_real, _positive_int, _validate_codes


@dataclass(frozen=True)
class Moment:
    """Planning mean and two absolute error radii, never endpoint variances."""

    value: float
    propagation: float
    sampling: float


class PropagatedCovariance:
    """Lazy VarSI-compatible prior for U rho U†, qubit 0 leftmost.

    An integer is an exact input determinant. A sequence denotes iid draws
    from a diagonal input mixture, before U. The Hoeffding radius covers
    all 4**n exact output Pauli means simultaneously for a fixed U. The
    deterministic drop bound applies to the empirical input separately.
    With refinement_limit, double the top-K cap for individual words until
    the drop is within tolerance or the limit is reached. Keep the smallest
    observed bound, since the truncation path can change nonmonotonically.
    """

    def __init__(
        self,
        program: Program,
        initial: int | Sequence[int] = 0,
        *,
        policy: TruncationPolicy | None = None,
        values: Sequence[float] | Mapping[str, float] | None = None,
        delta: float = 0.05,
        refinement_limit: int | None = None,
        tolerance: float = 0.0,
    ):
        if not 0 < delta < 1:
            raise ValueError("delta must lie in (0, 1)")
        self.n = program.n
        self._program = Program(self.n, program.ops, parameters=program.parameters)
        self._values = program.parameters.bind(values)
        self._policy = policy or TruncationPolicy()
        self._limit = refinement_limit
        self._tolerance = _finite_real(tolerance, "tolerance")
        if self._tolerance < 0:
            raise ValueError("negative tolerance")
        if refinement_limit is not None:
            if (
                self._policy.max_terms is None
                or _positive_int(refinement_limit, "refinement_limit") < self._policy.max_terms
            ):
                raise ValueError("refinement needs an initial max_terms at or below its limit")
        self.retries = 0
        exact = isinstance(initial, (int, np.integer))
        if isinstance(initial, (int, np.integer)):
            draws: tuple[int, ...] = (initial,)
        else:
            draws = tuple(initial)
        if not draws or any(
            isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) for x in draws
        ):
            raise ValueError("expected nonempty integer input determinants")
        self.sample_size = 0 if exact else len(draws)
        self._inputs = [
            (DeterminantCovariance(self.n, bits), count / len(draws))
            for bits, count in Counter(draws).items()
        ]
        self._radius = (
            0.0
            if exact
            else min(2.0, math.sqrt(2 * (math.log(2 / delta) + self.n * math.log(4)) / len(draws)))
        )
        self._cache = {0: Moment(1.0, 0.0, 0.0)}
        self.peak_terms = 0

    @property
    def propagated_words(self) -> int:
        return len(self._cache) - 1

    @property
    def above_tolerance(self) -> int:
        return sum(m.propagation > self._tolerance for m in self._cache.values())

    def moment(self, code: int) -> Moment:
        if isinstance(code, (bool, np.bool_)) or not isinstance(code, (int, np.integer)):
            raise ValueError("expected an integer Pauli code")
        if code not in self._cache:
            op, report = propagate_operator(
                self._program, PauliWord(self.n, int(code)), self._values, policy=self._policy
            )
            self.peak_terms = max(self.peak_terms, report.peak_terms)
            cap = self._policy.max_terms
            while (
                self._limit is not None
                and cap is not None
                and cap < self._limit
                and report.cum_l1_drop > self._tolerance
            ):
                cap = min(2 * cap, self._limit)
                trial, info = propagate_operator(
                    self._program,
                    PauliWord(self.n, int(code)),
                    self._values,
                    policy=replace(self._policy, max_terms=cap),
                )
                self.retries += 1
                self.peak_terms = max(self.peak_terms, info.peak_terms)
                if info.cum_l1_drop < report.cum_l1_drop:
                    op, report = trial, info
            terms = op.to_terms()
            value = math.fsum(
                p * coeff.real * state.mean(key)
                for key, coeff in terms.items()
                for state, p in self._inputs
            )
            if not math.isfinite(value + report.cum_l1_drop):
                raise ValueError("nonfinite propagated moment")
            value = max(-1.0, min(1.0, value))
            # The exact mean lies in [-1, 1], however large the drop bound is.
            drop = min(report.cum_l1_drop, 1 + abs(value))
            self._cache[code] = Moment(value, drop, self._radius)
        return self._cache[code]

    def mean(self, code: int) -> float:
        return self.moment(code).value

    def variance(self, code: int) -> float:
        return 1 - self.mean(code) ** 2

    def covariance(self, code_a: int, code_b: int) -> float:
        phase, product = word_mul(self.n, code_a, code_b)
        if phase.imag:
            raise ValueError("joint measurement requires commuting words")
        return phase.real * self.mean(product) - self.mean(code_a) * self.mean(code_b)


@dataclass(frozen=True)
class AssignmentBlock:
    """Column-stochastic P(observed | input), sites ordered MSB first."""

    sites: tuple[int, ...]
    matrix: np.ndarray

    def __post_init__(self) -> None:
        sites = tuple(self.sites)
        size = 1 << len(sites)
        mat = np.asarray(self.matrix, float)
        if (
            not sites
            or any(type(q) is not int or q < 0 for q in sites)
            or len(set(sites)) != len(sites)
            or mat.shape != (size, size)
            or not np.all(np.isfinite(mat))
            or np.any(mat < 0)
            or not np.allclose(mat.sum(axis=0), 1, atol=1e-12, rtol=0)
            or np.linalg.cond(mat) > 1e8
        ):
            raise ValueError("invalid or ill-conditioned assignment block")
        object.__setattr__(self, "sites", sites)
        object.__setattr__(self, "matrix", immutable_array(mat))


class _Channel:
    """Local inverse scores and Fourier expansions, without a 2**n table."""

    def __init__(self, n: int, blocks: Sequence[AssignmentBlock], max_terms: int | None = None):
        self.n = n
        self.max_terms = max_terms
        sites = [q for b in blocks for q in b.sites]
        if sorted(sites) != list(range(n)):
            raise ValueError("assignment blocks must partition the register")
        self.blocks = tuple(blocks)
        self.period = max(len(b.matrix) for b in blocks)
        self.signs = [walsh_transform(np.eye(len(b.matrix))) for b in blocks]
        self.scores = [np.linalg.solve(b.matrix.T, h.T).T for b, h in zip(blocks, self.signs)]
        # Local mask -> Z Pauli code on the full register.
        self.codes = [
            [
                sum(3 << (2 * q) for j, q in enumerate(reversed(b.sites)) if (mask >> j) & 1)
                for mask in range(len(b.matrix))
            ]
            for b in blocks
        ]

    def masks(self, positions: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(
            sum(1 << j for j, q in enumerate(reversed(b.sites)) if q in positions)
            for b in self.blocks
        )

    def product(self, a: tuple[int, ...], b: tuple[int, ...]) -> tuple[dict[int, float], float]:
        """Pull back a same-shot product. Only overlapping blocks branch.

        Each overlapping block can multiply the number of terms. Keep the
        ``max_terms`` largest and return a bound on the sum of the others,
        which holds because every parity mean lies in [-1, 1].
        """
        terms, dropped = {0: 1.0}, 0.0
        for i, (x, y) in enumerate(zip(a, b)):
            if not x or not y:
                if x or y:
                    terms = {key | self.codes[i][x ^ y]: v for key, v in terms.items()}
                continue
            mat = self.blocks[i].matrix
            square = self.scores[i][x] * self.scores[i][y]
            local = walsh_transform(square @ mat) / len(mat)
            # Coefficients that cancel exactly can survive as rounding noise.
            noise = 4 * np.finfo(float).eps * len(mat) * np.max(np.abs(square))
            local = np.where(np.abs(local) > noise, local, 0.0)
            terms = {
                key | self.codes[i][j]: v * c
                for j, c in enumerate(local)
                if c
                for key, v in terms.items()
            }
            dropped *= float(np.abs(local).sum())
            if self.max_terms is not None and len(terms) > self.max_terms:
                ranked = sorted(terms.items(), key=lambda item: (-abs(item[1]), item[0]))
                terms = dict(ranked[: self.max_terms])
                dropped += math.fsum(abs(v) for _, v in ranked[self.max_terms :])
        return terms, dropped

    def calibration_floor(self) -> int:
        """Shots per column for which a singular fit has probability at most 1%.

        A fit A + E is invertible when the Frobenius norm of A^-1 E is below
        one. Markov's inequality on its square, summed over blocks, gives
        the shot count.
        """
        spread = 0.0
        for block in self.blocks:
            inverse = np.linalg.inv(block.matrix)
            centered = (inverse**2) @ block.matrix - (inverse @ block.matrix) ** 2
            spread += float(centered.sum())
        return max(1, math.ceil(100 * spread))

def _readers(setting: CompiledSetting, target: Mapping[int, float], channel: _Channel):
    for code in setting.assigned_word_codes:
        sign, positions = setting.readouts[code]
        yield sign * target[code], channel.masks(positions)


def calibrated_scores(
    setting: CompiledSetting,
    target: Mapping[int, float],
    blocks: Sequence[AssignmentBlock],
    outcomes: Sequence[str],
    *,
    survival: float = 1.0,
) -> np.ndarray:
    """Score fresh observed strings using fitted blocks and known gate survival."""
    if 0 in setting.assigned_word_codes:
        raise ValueError("add the identity offset separately")
    if not 0 < survival <= 1:
        raise ValueError("survival must lie in (0, 1]")
    channel = _Channel(setting.n, blocks)
    if any(len(s) != setting.n or set(s) - {"0", "1"} for s in outcomes):
        raise ValueError("expected full-register binary strings")
    indices = [
        np.array([int("".join(s[q] for q in b.sites), 2) for s in outcomes], int) for b in blocks
    ]
    result = np.zeros(len(outcomes))
    for weight, masks in _readers(setting, target, channel):
        score = np.full(len(outcomes), weight / survival)
        for table, mask, index in zip(channel.scores, masks, indices):
            score *= table[mask, index]
        result += score
    return result


@dataclass(frozen=True)
class SettingForecast:
    """Ideal Born variance, extra device variance and planning diagnostics."""

    mean: Moment
    second: Moment
    state_variance: float
    measurement_variance: float
    protected_variance: float
    calibration_slope: np.ndarray
    drift_slope: np.ndarray


def _forecast(
    prior: PropagatedCovariance,
    setting: CompiledSetting,
    target: Mapping[int, float],
    channel: _Channel,
    survival: float,
    drift_modes: Sequence[Sequence[np.ndarray]],
) -> SettingForecast:
    cliff: Any = setting.clifford
    inverse = (
        cliff.inverse()
        if hasattr(cliff, "inverse")
        else type(cliff)(setting.n, cliff.tableau.inverse())
    )

    @lru_cache(None)
    def parity(z: int) -> Moment:
        phase, word = inverse.conjugate(PauliWord(setting.n, z))
        m = prior.moment(word.code)
        return Moment(phase.real * m.value, m.propagation, m.sampling)

    def evaluate(terms: Mapping[int, float], noisy: bool = False) -> tuple[Moment, float]:
        """Moment and its combined radius, clipping each parity to [-1, 1]."""
        value = drop = sampling = radius = 0.0
        for z, coeff in terms.items():
            if noisy and z:
                coeff *= survival
            m = parity(z)
            value += coeff * m.value
            drop += abs(coeff) * m.propagation
            sampling += abs(coeff) * m.sampling
            radius += abs(coeff) * min(m.propagation + m.sampling, 1 + abs(m.value))
        return Moment(value, drop, sampling), radius

    readers = list(_readers(setting, target, channel))
    first: dict[int, float] = defaultdict(float)
    ideal: dict[int, float] = defaultdict(float)
    second: dict[int, float] = defaultdict(float)
    dropped = 0.0
    grads = [np.zeros_like(b.matrix) for b in channel.blocks]
    zs = [sum(row[x] for row, x in zip(channel.codes, masks)) for _, masks in readers]
    for j, (weight, masks) in enumerate(readers):
        z = zs[j]
        code = setting.assigned_word_codes[j]
        phase, word = inverse.conjugate(PauliWord(setting.n, z))
        if word.code != code or phase != setting.readouts[code][0]:
            raise ValueError("signed reader disagrees with setting Clifford")
        first[z] += weight
        for k in range(j + 1):
            other, masks_k = readers[k]
            coeff = weight * other * (1 if j == k else 2)
            ideal[z ^ zs[k]] += coeff
            product, rest_bound = channel.product(masks, masks_k)
            dropped += abs(coeff) * rest_bound / survival**2
            for key, c in product.items():
                second[key] += coeff * c / survival**2

        # d A^-1 = -A^-1 (dA) A^-1. Resolve the joint expectation
        # of the other-block parity with each input column of this block.
        for i, x in enumerate(masks):
            if not x:
                continue
            rest = z ^ channel.codes[i][x]
            moments = [
                parity(rest | y).value * (survival if rest or y else 1.0) for y in channel.codes[i]
            ]
            joint = channel.signs[i] @ moments / len(moments)
            grads[i] -= weight / survival * np.outer(channel.scores[i][x], joint)

    slopes = []
    for grad, block in zip(grads, channel.blocks):
        mat = block.matrix
        centered = grad - (mat * grad).sum(axis=0)
        slopes.append((centered * np.sqrt(len(mat) * mat)).ravel())
    (mean, mean_radius), (raw, _) = evaluate(first), evaluate(ideal)
    noisy, noisy_radius = evaluate(second, noisy=True)
    noisy = replace(noisy, propagation=noisy.propagation + dropped)
    state = max(0.0, raw.value - mean.value**2)
    device = max(0.0, noisy.value - raw.value)
    lower = max(0.0, abs(mean.value) - mean_radius)
    upper = noisy.value + noisy_radius + dropped - lower**2
    return SettingForecast(
        mean,
        noisy,
        state,
        device,
        max(state + device, upper),
        immutable_array(np.concatenate(slopes)),
        # The response to changing the true channel has the opposite sign
        # to changing the fitted inverse at the same operating point.
        immutable_array(
            [-sum(np.sum(g * d) for g, d in zip(grads, mode)) for mode in drift_modes], float
        ),
    )


@dataclass(frozen=True)
class PropagatedPlan:
    """Order matches settings. Variances are plug-in estimates at the frozen counts."""

    counts: tuple[int, ...]
    calibration_shots: int
    forecasts: tuple[SettingForecast, ...]
    state_variance: float
    measurement_variance: float
    calibration_variance: float
    drift_variance: float
    objective: float


def _constrained_counts(weights: np.ndarray, floors: np.ndarray, budget: int) -> np.ndarray:
    """Continuous square-root allocation with binding lower bounds.

    Each free coordinate gets the same multiple of its standard deviation.
    Fixing a violated floor can only decrease that multiple for the others.
    """
    counts = floors.astype(float)
    free = weights > 0
    while free.any():
        remaining = budget - counts[~free].sum()
        proposal = weights * (remaining / weights[free].sum())
        binding = free & (proposal < floors)
        if not binding.any():
            counts[free] = proposal[free]
            break
        free[binding] = False
    return counts


def _allocate(
    variances: np.ndarray, coeff: float, budget: int, minimum: int, floor: int, period: int
) -> tuple[int, np.ndarray]:
    """Solve jointly, then reallocate at the neighboring feasible calibration cycles."""
    sds = np.sqrt(variances)
    minima = np.full(len(sds), minimum, dtype=np.int64)
    joint = _constrained_counts(np.append(sds, math.sqrt(coeff)), np.append(minima, floor), budget)
    limit = (budget - minimum * len(sds)) // period * period
    lower = max(floor, min(limit, math.floor(joint[-1] / period) * period))

    def endpoint(cal: int) -> tuple[float, int, np.ndarray]:
        total = budget - cal
        continuous = _constrained_counts(sds, minima, total)
        # Round the excess over each floor, without adding the minima twice.
        counts = proportional_integer_counts(continuous - minima, total, minimum=minimum)
        risk = float(np.sum(variances / counts)) + (coeff / cal if cal else 0.0)
        return risk, cal, counts

    candidates = [endpoint(lower)]
    if lower < limit and coeff > 0:
        candidates.append(endpoint(lower + period))
    _, cal, counts = min(candidates, key=lambda item: item[0])
    return cal, counts


def plan_propagated_measurement(
    prior: PropagatedCovariance,
    settings: Sequence[CompiledSetting],
    target: Mapping[int, float],
    blocks: Sequence[AssignmentBlock],
    budget: int,
    *,
    survival: Sequence[float] | None = None,
    min_calibration: int | None = None,
    minimum: int = 2,
    protect: bool = True,
    drift_modes: Sequence[Sequence[np.ndarray]] = (),
    max_products: int = 1024,
) -> PropagatedPlan:
    """Allocate a fresh budget using prior channel matrices and a fixed partition.

    Blocks calibrate concurrently with equal shots per column. Gate noise
    replaces the entire ideal setting output with uniform bits with probability
    1-survival[g]. Nonidentity scores divide by survival[g]. Remove constants
    from target and add them back once after summing the setting means.
    Each drift mode gives one additive, zero-column-sum perturbation per
    block for a shared, independent, unit-variance nuisance coordinate.
    Its first-order risk affects comparisons of candidate designs and
    does not vanish as either shot count increases.
    By default a noisy channel gets enough calibration shots for a singular
    fit to have probability at most 1% at the prior matrices. An explicit
    min_calibration replaces that floor, and 0 leaves one shot per column.
    max_products caps the parities expanded for each same-shot product. The
    remainder enters the second moment's propagation radius.
    """
    budget, minimum = _positive_int(budget, "budget"), _positive_int(minimum, "minimum")
    max_products = _positive_int(max_products, "max_products")
    if min_calibration is not None and (isinstance(min_calibration, bool) or min_calibration != 0):
        min_calibration = _positive_int(min_calibration, "min_calibration")
    if not settings or any(s.n != prior.n or not s.assigned_word_codes for s in settings):
        raise ValueError("expected nonempty settings matching the preparation")
    if len({s.key for s in settings}) != len(settings):
        raise ValueError("duplicate setting key")
    codes = _validate_codes(prior.n, tuple(c for s in settings for c in s.assigned_word_codes))
    weights = {c: _finite_real(w, "weight") for c, w in target.items()}
    if 0 in codes or set(codes) != set(weights):
        raise ValueError("settings must partition exactly the nonidentity target")
    keep = [1.0] * len(settings) if survival is None else list(survival)
    if len(keep) != len(settings) or any(not 0 < p <= 1 for p in keep):
        raise ValueError("one survival in (0, 1] required per setting")
    channel = _Channel(prior.n, blocks, max_products)
    period = channel.period
    active = any(not np.array_equal(b.matrix, np.eye(len(b.matrix))) for b in blocks)
    if min_calibration is None:
        min_calibration = channel.calibration_floor() * period if active else 0
    floor = max(int(active), math.ceil(min_calibration / period)) * period
    limit = (budget - minimum * len(settings)) // period * period
    if floor > limit:
        raise ValueError("insufficient budget for calibration and setting minima")
    for mode in drift_modes:
        if len(mode) != len(blocks) or any(
            d.shape != b.matrix.shape
            or not np.all(np.isfinite(d))
            or not np.allclose(d.sum(axis=0), 0.0, atol=1e-12)
            for d, b in zip(mode, blocks)
        ):
            raise ValueError("each drift mode needs a zero-column-sum change per block")
    forecasts = tuple(
        _forecast(prior, s, weights, channel, p, drift_modes) for s, p in zip(settings, keep)
    )
    drift = np.sum([f.drift_slope for f in forecasts], axis=0)
    drift_var = float(drift @ drift)
    # The same fitted channel is reused across settings. Sum first, then square.
    slope = np.sum([f.calibration_slope for f in forecasts], axis=0)
    coeff = float(slope @ slope)
    variances = np.array(
        [
            f.protected_variance if protect else f.state_variance + f.measurement_variance
            for f in forecasts
        ]
    )
    cal, counts = _allocate(variances, coeff, budget, minimum, floor, period)
    cal_var = coeff / cal if cal else 0.0
    return PropagatedPlan(
        tuple(map(int, counts)),
        cal,
        forecasts,
        float(sum(f.state_variance / n for f, n in zip(forecasts, counts))),
        float(sum(f.measurement_variance / n for f, n in zip(forecasts, counts))),
        cal_var,
        drift_var,
        float(variances @ (1.0 / counts)) + cal_var + drift_var,
    )
