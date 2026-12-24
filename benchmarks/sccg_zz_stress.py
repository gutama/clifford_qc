"""Exploratory stress test of the ZZ calibration: unknown pairs, biased gate noise, coherent ZZ.

The single-qubit X probe of sccg_zz_calibration assumes that the ZZ after CZ(a, b) joins a to the
next pair. The `joint` probe drops that assumption at the same shot cost: per CZ edge, prepare a, b
and the ring neighbours p = a-1 and c = b+1 in |+> (or all |->), apply JOINT_DEPTH logical CZs and
read all four in X. The 15 parities resolve seven Z-type error generators per edge,

    Z_a Z_p, Z_a Z_c, Z_b Z_p, Z_b Z_c, Z_a, Z_b, Z_a Z_b,

by weighted least squares, after inverting the learned joint readout model and removing the
depolarizing part measured by the Z probes. Each branch keeps its histogram for every random frame.
The spread between frames sets the probe variance, so it covers frame and shot noise together.

Corrections: none, edge (the previous probe), joint, oracle (exact Z-type rates, no added shots).
Conditions (all Guadalupe or Boston readout, no ZZ drift):
  native         sign-averaged Z_a Z_c, 0.08 rad
  neighbours     all four pairs, each angle uniform in 0-0.08 rad
  z_biased       native plus Z_a and Z_b errors, each with probability 0.0005-0.002 per CZ
  x_biased       native plus X_a and X_b errors at the same rates: OUTSIDE the joint model
  coherent_raw   the native angle as a fixed-sign rotation, target circuits not twirled
  coherent_16    the same rotation with 16 random Pauli frames per setting
  combined       neighbours + z_biased, coherent, 16 frames
Deep probes always use random frames (PROBE_FRAMES per branch). Frame variance of the PILOT AND
ENDPOINT circuits is not in the intervals. The four pair signs multiply to +1 in every frame, so the
independent-generator model (and the oracle under coherent noise) drops a fourth-order term in the
X_a X_b and X_p X_c parities: see frame_factor. Depolarizing errors are propagated as if the
coherent rotation were absent, which drops terms of order (gate error) x (angle). Nothing here is
preregistered.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix, vstack

from benchmarks import run_mixed_channel as t
from benchmarks import sccg_rp07_rp09 as rp09
from benchmarks.h2o_pooled_design import draw, ridge, walsh
from benchmarks.h2o_spatial_refresh import GateFit
from benchmarks.mixed_channel import ANGLE, apply, register
from benchmarks.noisy_readout_product import _propagate
from benchmarks.sccg_core import (
    ambient_rhs,
    build_ambient_word_matrix,
    build_expanded_bank,
    build_reader_aggregation,
    device_profile,
    evaluate_general,
    loss_diagonal_matrix,
    moments_for_readers,
    pad_target,
)
from benchmarks.sccg_pricing import build_qp_state
from benchmarks.sccg_rp01_rp02 import select_pool_readers
from benchmarks.sccg_state_loss import CASES, EPS, fit_populations, loss_transfer
from benchmarks.sccg_zz_calibration import DEPTH, SHOTS, thin, with_probe, zz_hits
from benchmarks.sector_pilot import blocks
from paper_calibrated_subspace.cancellation import features
from paper_calibrated_subspace.covariance import Analysis
from paper_calibrated_subspace.oracle import law

JOINT_DEPTH = 64
PROBE_FRAMES = 100
FRAME_SHOTS = SHOTS // PROBE_FRAMES
FRAMES = 16
# Local qubit order of the joint probe: p, a, b, c. Generators as local bit masks (p = 8, ..., c = 1).
GENERATORS = np.array([0b1100, 0b0101, 0b1010, 0b0011, 0b0100, 0b0010, 0b0110])
ZZ_PAIRS = 4
LOCAL = np.arange(1, 16)
POP = np.array([i.bit_count() for i in range(16)])
DESIGN = (POP[LOCAL[:, None] & GENERATORS] % 2).astype(float)  # parity m flips under generator g
CONDITIONS = ("native", "neighbours", "z_biased", "x_biased", "coherent_raw", "coherent_16", "combined")
ARMS = (("sector", "none"), ("hf1", "none"), ("site", "none"), ("sector", "edge"), ("site", "edge"),
        ("sector", "joint"), ("site", "joint"), ("sector", "oracle"), ("site", "oracle"))
RECORD = Path(__file__).with_name("sccg_zz_calibration.json")


def local_sites(edge: int, n: int) -> list[int]:
    a = 2 * edge
    return [(a - 1) % n, a, a + 1, (a + 2) % n]


def generator_qubits(edge: int, g: int, n: int) -> list[int]:
    return [q for k, q in enumerate(local_sites(edge, n)) if GENERATORS[g] >> (3 - k) & 1]


def make_noise(condition: str, n: int, rng: np.random.Generator) -> dict[str, Any]:
    """Per-edge ZZ angles, Z-error and X-error probabilities, and the coherence setting."""
    m = n // 2
    angles = np.zeros((m, ZZ_PAIRS))
    angles[:, 1] = ANGLE
    z, x = np.zeros((m, 2)), np.zeros((m, 2))
    if condition in ("neighbours", "combined"):
        angles = rng.uniform(0.0, ANGLE, (m, ZZ_PAIRS))
    if condition in ("z_biased", "combined"):
        z = rng.uniform(0.0005, 0.002, (m, 2))
    if condition == "x_biased":
        x = rng.uniform(0.0005, 0.002, (m, 2))
    frames = {"coherent_raw": 1, "coherent_16": FRAMES, "combined": FRAMES}.get(condition, 0)
    return dict(angles=angles, z=z, x=x, frames=frames, twirled=condition != "coherent_raw")


def true_logs(noise: dict[str, Any]) -> np.ndarray:
    """Exact -log attenuation of each generator, shape (edges, 7)."""
    return np.column_stack([-np.log(np.cos(noise["angles"])), -np.log(1 - 2 * noise["z"]),
                            np.zeros(len(noise["z"]))])


def generator_hits(gates: Any, masks: np.ndarray, n: int) -> np.ndarray:
    """Per reader, edge and generator, count CZs after which the reader anticommutes with it."""
    z = np.array(masks, dtype=np.int64)
    x = np.zeros_like(z)
    out = np.zeros((len(z), n // 2, len(GENERATORS)), dtype=np.int64)
    for name, qs in reversed(gates):
        a = 1 << (n - 1 - qs[0])
        if name == "CZ":
            edge = min(qs) // 2
            for g in range(len(GENERATORS)):
                support = sum(1 << (n - 1 - q) for q in generator_qubits(edge, g, n))
                out[:, edge, g] += np.bitwise_count(x & support) % 2
            b = 1 << (n - 1 - qs[1])
            z ^= ((x & a) != 0) * b ^ ((x & b) != 0) * a
        elif name == "H":
            swap = (x ^ z) & a
            x ^= swap
            z ^= swap
        else:
            z ^= x & a
    return out.reshape(len(z), -1)


def pauli_events(gates: Any, n: int, noise: dict[str, Any]) -> list[tuple[float, int]]:
    """(probability, output flip) for every stochastic error after each CZ."""
    out = []
    for i, (name, qs) in enumerate(gates):
        if name != "CZ":
            continue
        edge = min(qs) // 2
        errors = [] if noise["frames"] else [
            (math.sin(noise["angles"][edge, g] / 2) ** 2, [], generator_qubits(edge, g, n))
            for g in range(ZZ_PAIRS)]
        for k in range(2):
            errors += [(noise["z"][edge, k], [], [2 * edge + k]), (noise["x"][edge, k], [2 * edge + k], [])]
        for prob, xs, zs in errors:
            if prob:
                flips = _propagate(xs, zs, gates[i + 1:])
                out.append((prob, sum(1 << (n - 1 - q) for q in flips)))
    return out


def flip_channel(probs: np.ndarray, events: list[list[tuple[float, int]]]) -> np.ndarray:
    out = probs.copy()
    index = np.arange(out.shape[1])
    for row, todo in zip(out, events, strict=True):
        for prob, mask in todo:
            if mask:
                row += prob * (row[index ^ mask] - row)
    return out


def coherent_probabilities(states: np.ndarray, gates: list, n: int, noise: dict[str, Any],
                           rng: np.random.Generator) -> np.ndarray:
    """Frame-averaged output laws, shape (states, settings, 2**n), with a ZZ rotation after each CZ."""
    index = np.arange(1 << n)
    spin = 1 - 2 * ((index[:, None] >> (n - 1 - np.arange(n))) & 1)
    out = np.zeros((len(states), len(gates), 1 << n))
    for s, circuit in enumerate(gates):
        for _ in range(noise["frames"]):
            v = states.astype(complex)
            for name, qs in circuit:
                bit = 1 << (n - 1 - qs[0])
                if name == "H":
                    low = index[index & bit == 0]
                    lo, hi = v[:, low].copy(), v[:, low | bit].copy()
                    v[:, low], v[:, low | bit] = (lo + hi) / math.sqrt(2), (lo - hi) / math.sqrt(2)
                elif name == "CZ":
                    edge = min(qs) // 2
                    v[:, (spin[:, qs[0]] < 0) & (spin[:, qs[1]] < 0)] *= -1
                    sign = rng.choice([-1, 1], n) if noise["twirled"] else np.ones(n)
                    phase = np.zeros(1 << n)
                    for g in range(ZZ_PAIRS):
                        i, j = generator_qubits(edge, g, n)
                        phase += noise["angles"][edge, g] * sign[i] * sign[j] * spin[:, i] * spin[:, j] / 2
                    v *= np.exp(-1j * phase)
                else:
                    v[:, spin[:, qs[0]] < 0] *= 1j if name == "S" else -1j
            out[:, s] += np.abs(v) ** 2 / noise["frames"]
    return out


def zz_phase(net: np.ndarray, frames: int) -> np.ndarray:
    """Diagonal phase on the four local qubits for net rotations of shape (frames, 4 pairs)."""
    spin = 1 - 2 * ((np.arange(16)[:, None] >> np.arange(3, -1, -1)) & 1)
    phase = np.zeros((frames, 16))
    for g in range(ZZ_PAIRS):
        i, j = [k for k in range(4) if GENERATORS[g] >> (3 - k) & 1]
        phase += net[:, g, None] * spin[:, i] * spin[:, j] / 2
    return phase


def x_parities(phase: np.ndarray) -> np.ndarray:
    """All 16 X-basis parities of exp(-i phase)|++++>."""
    amp = np.exp(-1j * phase) / 4
    return walsh(np.abs(walsh(amp.real) / 4 + 1j * walsh(amp.imag) / 4) ** 2)


def frame_factor(angles: np.ndarray) -> np.ndarray:
    """Exact parity attenuation per CZ, averaged over all 16 qubit-sign frames.

    The independent model multiplies cos(angle) over the pairs a parity sees. When it sees all four,
    the constraint that their signs multiply to +1 adds the product of the sines.
    """
    sign = 1 - 2 * ((np.arange(16)[:, None] >> np.arange(3, -1, -1)) & 1)
    pair = np.column_stack([sign[:, [k for k in range(4) if GENERATORS[g] >> (3 - k) & 1]].prod(1)
                            for g in range(ZZ_PAIRS)])
    return x_parities(zz_phase(pair * angles, 16)).mean(0)


def probe_parities(edge: int, rates: np.ndarray, noise: dict[str, Any], n: int, depth: int,
                   rng: np.random.Generator) -> np.ndarray:
    """Parities per frame, shape (frames, 16), local order p a b c, after `depth` CZs on |++++>."""
    sites = local_sites(edge, n)
    if noise["frames"]:
        # Net signed rotation per frame, averaged over the frames actually run.
        sign = rng.choice([-1, 1], (PROBE_FRAMES, depth, 4))
        net = np.column_stack([
            sign[:, :, [k for k in range(4) if GENERATORS[g] >> (3 - k) & 1]].prod(2).sum(1)
            * noise["angles"][edge, g] for g in range(ZZ_PAIRS)])
        par = x_parities(zz_phase(net, PROBE_FRAMES))
    else:
        par = np.ones((1, 16))
        par[:, 1:] = np.exp(-depth * DESIGN[:, :ZZ_PAIRS] @ -np.log(np.cos(noise["angles"][edge])))
    m = np.arange(16)
    on_a, on_b = m >> 2 & 1, m >> 1 & 1
    par = par * (1 - 2 * noise["z"][edge, 0]) ** (depth * on_a) * (1 - 2 * noise["z"][edge, 1]) ** (depth * on_b)
    # X_a alternates with X_a Z_b, so an X_b error is seen on half the cycles (and conversely).
    par *= (1 - 2 * noise["x"][edge, 1]) ** (depth / 2 * on_a) * (1 - 2 * noise["x"][edge, 0]) ** (depth / 2 * on_b)
    par *= (1 - 16 * rates[n + edge] / 15) ** (2 * depth * (on_a | on_b))
    for k, q in enumerate(sites):
        par *= (1 - 4 * rates[q] / 3) ** (2 * (m >> (3 - k) & 1))
    return par


def z_probe(a: np.ndarray, b: np.ndarray, rates: np.ndarray, noise: dict[str, Any], loss: float,
            rng: np.random.Generator) -> np.ndarray:
    """run_mixed_channel.probe with the X_a errors that its edge circuits (64 logical CZs) also see."""
    n = len(a)
    sites = np.r_[0:n, 0:n:2]
    decay = np.r_[(1 - 4 * rates[:n] / 3) ** 128,
                  (1 - 16 * rates[n:] / 15) ** 128 * (1 - 2 * noise["x"][:, 0]) ** 64]
    flip = (1 - decay) / 2
    det = (1 - a - b)[sites]
    return rng.binomial(SHOTS, np.column_stack((a[sites] + flip * det, b[sites] + (flip + loss * decay) * det)))


def edge_probe(a: np.ndarray, b: np.ndarray, rates: np.ndarray, noise: dict[str, Any], loss: float,
               rng: np.random.Generator, frame_rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray | None]:
    """Error counts, and the between-frame variance of each branch rate when frames are simulated."""
    n = len(a)
    sites = np.arange(0, n, 2)
    det = (1 - a - b)[sites]

    def rate(decay: np.ndarray) -> np.ndarray:
        flip = (1 - decay) / 2
        return np.stack((a[sites] + flip * det, b[sites] + (flip + loss * decay) * det), axis=-1)

    if not noise["frames"]:
        decay = np.array([probe_parities(e, rates, noise, n, DEPTH, frame_rng)[0, 0b0100] for e in range(n // 2)])
        return rng.binomial(SHOTS, rate(decay)), None
    # The two branches are separate circuits, so each draws its own frames.
    branch = [np.array([probe_parities(e, rates, noise, n, DEPTH, frame_rng)[:, 0b0100]
                        for e in range(n // 2)]).T for _ in range(2)]
    counts = rng.binomial(FRAME_SHOTS, np.stack([rate(branch[k])[..., k] for k in range(2)], axis=-1))
    return counts.sum(0), (counts / FRAME_SHOTS).var(0, ddof=1) / PROBE_FRAMES


def embed_local(sites: list[int], n: int) -> tuple[np.ndarray, np.ndarray]:
    """(local value of every n-bit state, n-bit state of every local value with other sites empty)."""
    index = np.arange(1 << n)
    local = sum((index >> (n - 1 - q) & 1) << (3 - k) for k, q in enumerate(sites))
    embed = np.array([sum((v >> (3 - k) & 1) << (n - 1 - q) for k, q in enumerate(sites)) for v in range(16)])
    return np.asarray(local), embed


def joint_laws(truth: list, rates: np.ndarray, noise: dict[str, Any], n: int, loss: float,
               rng: np.random.Generator) -> np.ndarray:
    """Exact four-bit output laws, shape (edges, 2 branches, frames, 16)."""
    out = []
    for e in range(n // 2):
        local, embed = embed_local(local_sites(e, n), n)
        for branch in range(2):
            p = walsh(probe_parities(e, rates, noise, n, JOINT_DEPTH, rng)) / 16
            if branch:
                p = p[:, ::-1]
                p = (1 - 4 * loss) * p + loss * sum(p[:, np.arange(16) ^ (1 << k)] for k in range(4))
            full = np.zeros((len(p), 1 << n))
            full[:, embed] = p
            seen = apply(full, truth)
            out.append(np.stack([seen[:, local == v].sum(1) for v in range(16)], axis=1))
    laws = np.array(out).reshape(n // 2, 2, -1, 16)
    return np.clip(laws, 0, None) / laws.sum(-1, keepdims=True)


def joint_probe(truth: list, rates: np.ndarray, noise: dict[str, Any], n: int, loss: float,
                rng: np.random.Generator) -> np.ndarray:
    """Four-bit histograms per frame, shape (edges, 2 branches, PROBE_FRAMES, 16)."""
    laws = joint_laws(truth, rates, noise, n, loss, rng)
    return rng.multinomial(FRAME_SHOTS, np.broadcast_to(laws, (n // 2, 2, PROBE_FRAMES, 16)))


def local_response(blocks_used: list, sites: list[int]) -> tuple[np.ndarray, list]:
    """Learned 16x16 readout of four sites, the others prepared empty, with pieces for derivatives."""
    y, x = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    parts: list[np.ndarray] = []
    pieces: list[Any] = []
    for group, mat in blocks_used:
        k = len(group)
        outer = np.arange(len(mat))
        inside = [(j, sites.index(q)) for j, q in enumerate(group) if q in sites]
        if not inside:
            pieces.append(None)
            continue
        weight = sum(1 << (k - 1 - j) for j, _ in inside)
        o = sum((y >> (3 - s) & 1) << (k - 1 - j) for j, s in inside)
        i = sum((x >> (3 - s) & 1) << (k - 1 - j) for j, s in inside)
        # Sum over outputs of the block's sites outside the probe.
        reduced = np.array([mat[(outer & weight) == v].sum(0) for v in outer])
        parts.append(reduced[o, i])
        pieces.append((o, i, len(parts) - 1, outer & weight))
    # Products of the other blocks are formed directly: learned entries can be exactly zero.
    product = [np.prod(parts[:k] + parts[k + 1:], axis=0) if len(parts) > 1 else np.ones((16, 16))
               for k in range(len(parts))]
    return np.prod(parts, axis=0), [None if v is None else (v[0], v[1], product[v[2]], v[3]) for v in pieces]


def predicted_covariance(contrast: np.ndarray, response: np.ndarray, inverse: np.ndarray,
                         counts: np.ndarray) -> np.ndarray:
    """Multinomial covariance of the 15 branch-averaged contrasts at model values `contrast`."""
    signs = 1.0 - 2.0 * (POP[LOCAL[:, None] & np.arange(16)] % 2)
    law4 = np.clip(walsh(np.r_[1.0, contrast][None])[0] / 16, 0.0, None)
    out = np.zeros((15, 15))
    for branch, count in enumerate(counts):
        seen = np.clip(response @ (law4[::-1] if branch else law4), 0.0, None)
        seen /= seen.sum()
        s = (((-1.0) ** POP[LOCAL])[:, None] ** branch * signs) @ inverse
        mean = s @ seen
        out += ((s * seen) @ s.T - np.outer(mean, mean)) / count / 4
    return out


def with_joint(est: Analysis, hist: np.ndarray, factor: np.ndarray) -> Analysis:
    """Append seven generators per edge, carrying all calibration covariance.

    `factor` is cancellation.features(est): the square root of the shared register covariance over
    the learned blocks followed by the single-site rates.
    """
    n, m, k_gen = est.n, est.n // 2, len(GENERATORS)
    old = est.fit
    k_old = old.gradient.shape[1]
    sizes = [len(b) ** 2 for _, b in est.blocks]
    starts = np.r_[0, np.cumsum(sizes)]
    signs = 1.0 - 2.0 * (POP[LOCAL[:, None] & np.arange(16)] % 2)
    member = (LOCAL[:, None] >> np.arange(3, -1, -1)) & 1
    touches = (LOCAL & 0b0110) != 0
    values = np.zeros((m, k_gen))
    grad = np.zeros((m, k_gen, k_old + m * k_gen))
    block_grad = np.zeros((m, k_gen, starts[-1]))
    shots_only = np.zeros((m, k_gen))
    for e in range(m):
        sites = local_sites(e, n)
        response, pieces = local_response(est.blocks, sites)
        inverse = np.linalg.inv(response)
        contrast, frame_cov, shot_cov = np.zeros(15), np.zeros((15, 15)), np.zeros((15, 15))
        d_block = np.zeros((15, starts[-1]))
        for branch in range(2):
            frames = hist[e, branch] / hist[e, branch].sum(1, keepdims=True)
            count, p = hist[e, branch].sum(), frames.mean(0)
            s = (((-1.0) ** POP[LOCAL])[:, None] ** branch * signs) @ inverse
            contrast += s @ p / 2
            # Frames are independent, so their spread contains both frame and shot noise.
            frame_cov += np.cov(s @ frames.T) / len(frames) / 4
            shot_cov += ((s * p) @ s.T - np.outer(s @ p, s @ p)) / count / 4
            prepared = inverse @ p
            for b, piece in enumerate(pieces):
                if piece is None:
                    continue
                o, i, others, project = piece
                k = len(est.blocks[b][1])
                g = -0.5 * s[:, :, None] * (others * prepared)[None]
                reduced = np.zeros((15, k, k))
                np.add.at(reduced, (slice(None), o, i), g)
                d_block[:, starts[b]:starts[b + 1]] += reduced[:, project].reshape(15, -1)
        # Parities indistinguishable from zero carry no usable logarithm.
        keep = contrast > 8 * np.sqrt(np.diag(frame_cov))
        if np.linalg.matrix_rank(DESIGN[keep]) < k_gen:
            raise ArithmeticError("joint ZZ probe does not resolve every generator")
        y = (-np.log(np.where(keep, contrast, 1.0)) - 2 * member @ old.log_inverse[sites]
             - JOINT_DEPTH * touches * old.log_inverse[n + e])
        dy = -2 * member @ old.gradient[sites] - JOINT_DEPTH * np.outer(touches, old.gradient[n + e])
        d_block /= -contrast[:, None]
        x = DESIGN[keep] * JOINT_DEPTH
        scale = np.outer(contrast, contrast)[np.ix_(keep, keep)]
        shared = np.hstack([d_block, dy[:, :2 * n]])[keep] @ factor
        fixed = shared @ shared.T + (dy[keep, 2 * n:] * old.variances[2 * n:]) @ dy[keep, 2 * n:].T
        # Weights must not follow the fluctuations of the data they weigh: on quiet edges a weight
        # built from the observed histogram locks onto rare counts and biases the fit. They use the
        # histogram predicted by a first diagonal fit; the frame spread sets the reported variance.
        first = x / (np.sqrt(np.diag(frame_cov))[keep] / contrast[keep])[:, None]
        start = np.linalg.lstsq(first, y[keep] * contrast[keep] / np.sqrt(np.diag(frame_cov))[keep], rcond=None)[0]
        known = y + np.log(np.where(keep, contrast, 1.0))
        smooth = np.exp(known - JOINT_DEPTH * DESIGN @ np.maximum(start, 0.0))
        weight_cov = predicted_covariance(smooth, response, inverse, hist[e].sum((1, 2)))
        inv = np.linalg.inv(weight_cov[np.ix_(keep, keep)] / np.outer(smooth, smooth)[np.ix_(keep, keep)] + fixed)
        gain = np.linalg.solve(x.T @ inv @ x, x.T @ inv)
        values[e] = gain @ y[keep]
        grad[e, :, :k_old] = gain @ dy[keep]
        block_grad[e] = gain @ d_block[keep]
        shots_only[e] = np.diag(gain @ (shot_cov[np.ix_(keep, keep)] / scale) @ gain.T)
        # Independent unit-variance directions for the correlated parity noise.
        root = np.linalg.cholesky(gain @ (frame_cov[np.ix_(keep, keep)] / scale) @ gain.T)
        lo = k_old + e * k_gen
        grad[e, :, lo:lo + k_gen] = root / np.sqrt(0.25 / SHOTS)
    pad = m * k_gen
    out = copy.copy(est)
    out.fit = GateFit(np.r_[old.log_inverse, values.ravel()],
                      np.vstack([np.hstack([old.gradient, np.zeros((len(old.gradient), pad))]),
                                 grad.reshape(-1, k_old + pad)]),
                      np.r_[old.variances, np.full(pad, 0.25 / SHOTS)])
    out.log_block_gradient = np.vstack([np.zeros((len(old.gradient), starts[-1])),
                                        block_grad.reshape(-1, starts[-1])])
    # Downstream code reads p(1-p)/shots from refresh pairs. A half count gives the 0.25/shots above.
    assert pad % 2 == 0
    out.refresh = np.vstack([est.refresh, np.full((pad // 2, 2), SHOTS // 2)])
    out.joint_variances = joint_variances(out, factor, shots_only.ravel())
    return out


def joint_variances(est: Analysis, factor: np.ndarray, shots_only: np.ndarray) -> dict[str, np.ndarray]:
    """Variance of each fitted generator, split into its independent sources."""
    k, n = len(shots_only), est.n
    g = est.fit.gradient[-k:]
    register_part = (np.hstack([est.log_block_gradient[-k:], g[:, :2 * n]]) @ factor) ** 2
    own = g[:, -k:] ** 2 @ est.fit.variances[-k:]
    return dict(register=register_part.sum(1), z_probe=g[:, 2 * n:-k] ** 2 @ est.fit.variances[2 * n:-k],
                probe=own, probe_shots_only=shots_only)


def with_oracle(est: Analysis, logs: np.ndarray) -> Analysis:
    old = est.fit
    out = copy.copy(est)
    out.fit = GateFit(np.r_[old.log_inverse, logs.ravel()],
                      np.vstack([old.gradient, np.zeros((logs.size, old.gradient.shape[1]))]), old.variances)
    return out


def run_case(label: str, families: list[int], condition: str, profile: str) -> dict[str, Any]:
    start = time.monotonic()
    bank, terms, psi, exact = CASES[label]()
    eb = build_expanded_bank(label, bank)
    n, words = bank.n, eb.all_words
    gates = [s.clifford.gates for s in bank.b["settings"]]
    clean_raw, prep_raw = rp09._state_probabilities(bank, psi, EPS)
    lost = np.concatenate([blocks(n)[1], blocks(n)[3]])
    transfer = loss_transfer(n, eb.basis, lost)
    # Lost states and weights of the native dephased loss model, for coherent simulation.
    lost_weight = transfer.sum(0) @ np.abs(psi[eb.basis]) ** 2
    lost_weight /= lost_weight.sum()
    used = np.flatnonzero(lost_weight > 1e-14)
    states = np.vstack([psi[None], np.eye(1 << n)[lost[used]]])
    sector, n_sec, _ = build_ambient_word_matrix(n, eb.basis, eb.hf, words, single_loss=False)
    hf1, _, _ = build_ambient_word_matrix(n, eb.basis, eb.hf, words)
    lost_rows = loss_diagonal_matrix(n, lost, words)
    idx, masks, signs, loc, _ = select_pool_readers(eb, "pure_z")
    where = {"none": loc,
             "edge": [np.hstack([a, zz_hits(g, m, n)]) for a, g, m in zip(loc, gates, masks, strict=True)],
             "joint": [np.hstack([a, generator_hits(g, m, n)]) for a, g, m in zip(loc, gates, masks, strict=True)]}
    where["oracle"] = where["joint"]
    agg = build_reader_aggregation(idx, len(words))
    bases: dict[str, np.ndarray] = {}
    rows: dict[str, list[dict[str, float]]] = {}
    probes = []

    with device_profile(profile):
        a0, b0 = t.device(n)
        n_g = len(bank.idx)

        def spread(total: int) -> np.ndarray:
            return total // n_g + (np.arange(n_g) < total % n_g).astype(np.int64)

        counts_pilot = spread(t.PILOT)
        total = 16_000_000 - t.PILOT - 400_000 - 60_000 * n
        paid = spread(total - n * SHOTS)
        counts_end = {"none": spread(total), "oracle": spread(total), "edge": paid, "joint": paid}
        for fam in families:
            # Archived streams first; the stress noise and joint probe use a separate stream.
            key = fam + 80000
            rng, extra_rng = np.random.default_rng([20261222, key]), np.random.default_rng([20261225, key])
            new_rng = np.random.default_rng([20261226, key])
            noise = make_noise(condition, n, new_rng)
            events = [pauli_events(g, n, noise) for g in gates]
            perm = rng.permutation(n).tolist()
            groups = [perm[:3], perm[3:6]] + [perm[q:q + 2] for q in range(6, n, 2)]
            truth = [(g, t.channel(a0[g], b0[g], True)) for g in groups]
            rates = t.pattern(key, n)
            drift = float(rng.choice([0.8, 1.0, 1.2]))

            def sources() -> tuple[np.ndarray, np.ndarray]:
                if not noise["frames"]:
                    return clean_raw, prep_raw
                every = coherent_probabilities(states, gates, n, noise, new_rng)
                return every[0], (1 - EPS) * every[0] + EPS * np.tensordot(lost_weight[used], every[1:], 1)

            def dist(src: np.ndarray, factor: float) -> np.ndarray:
                return apply(flip_channel(law(src, gates, rates, n, factor), events), truth)

            pilot_law = dist(sources()[1], 1.0)
            clean_src, prep_src = sources()
            dirty, clean = dist(prep_src, drift), dist(clean_src, drift)
            hist = register(truth, n, EPS / 4, rng)
            refresh = z_probe(a0, b0, rates * drift, noise, EPS / 4, rng)
            pilot = draw(pilot_law, counts_pilot, rng).astype(np.int64)
            endpoint = draw(dirty, counts_end["none"], rng).astype(np.int64)
            shift = float(exact + rng.normal(0.0, 1e-4))
            target, const = rp09._hamiltonian_target(bank.words, terms, shift)
            est = Analysis(dict(
                hist=hist, refresh=refresh, w=np.zeros((int(bank.sizes.sum()), 2)),
                loc=np.vstack(eb.target_loc), const=const, shift=shift, sizes=bank.sizes,
                masks=np.concatenate(bank.masks), sign=np.concatenate(bank.sign)))
            est.arm("learned")
            factor = features(est)
            logs = true_logs(noise)
            ests = {"none": est, "oracle": with_oracle(est, logs),
                    "edge": with_probe(est, *edge_probe(a0, b0, rates * drift, noise, EPS / 4, extra_rng, new_rng))}
            ends = {"none": endpoint, "oracle": endpoint, "edge": thin(endpoint, paid, extra_rng)}
            shots4 = joint_probe(truth, rates * drift, noise, n, EPS / 4, new_rng)
            ests["joint"] = with_joint(est, shots4, factor)
            ends["joint"] = thin(endpoint, paid, new_rng)
            parts = ests["joint"].joint_variances
            probes.append(dict(family=fam, error=(ests["joint"].fit.log_inverse[-logs.size:] - logs.ravel()).tolist(),
                               **{k: v.tolist() for k, v in parts.items()}))
            prob = pilot / counts_pilot[:, None]
            pen = ridge(bank.sizes, counts_pilot)
            rhs0 = ambient_rhs(sector, n_sec, 0, pad_target(target, len(words)), const)
            for fix in ("none", "edge", "joint", "oracle"):
                e = ests[fix]
                cov, jac, width = moments_for_readers(e, prob, factor, masks, signs, where[fix], counts_pilot)
                p_fit, _ = fit_populations(eb, idx, masks, signs, where[fix], e, prob, counts_pilot)
                mix = transfer @ p_fit
                mix = mix[mix.sum(1) > 1e-3]
                extras = {"sector": csr_matrix((0, len(words))), "hf1": hf1[n_sec:],
                          "site": csr_matrix(mix / mix.sum(1, keepdims=True) @ lost_rows)}
                for name in [c for c, f in ARMS if f == fix]:
                    extra = extras[name]
                    st = build_qp_state(cov, width, pen, counts_end[fix], jac,
                                        (vstack([sector, extra], format="csr") @ agg).tocsr(),
                                        np.vstack([rhs0, np.tile(-const, (extra.shape[0], 1))]),
                                        q_b=bases.get(name))
                    if name != "site":
                        bases[name] = st.q_b
                    ev = evaluate_general(e, np.split(st.w0, st.cuts), masks, signs, where[fix], const, dirty,
                                          clean, counts_end[fix], shift, exact, exact, ends[fix])
                    assert not ev["pop_failed"] and not ev["draw_failed"]
                    rows.setdefault(f"{name}/{fix}", []).append(dict(
                        family=fam, draw=ev["draw"], half_width=ev["half_width"], covered=ev["covered_root"],
                        pop_error=ev["error"], loss=ev["loss"], shot=ev["shot"], cal=ev["cal"], mse=ev["mse"]))
    return dict(label=label, condition=condition, profile=profile, families=families,
                joint_probe=probes,
                elapsed_s=round(time.monotonic() - start, 1), rows=rows)


def probe_summary(probes: list[dict[str, Any]]) -> dict[str, Any]:
    """Fit error and calibration of the joint probe, overall and per generator (pooled over edges)."""
    col = {k: np.array([p[k] for p in probes]).reshape(len(probes), -1, len(GENERATORS))
           for k in probes[0] if k != "family"}
    total = col["register"] + col["z_probe"] + col["probe"]
    pull = col["error"] ** 2 / total
    return dict(rms_error=float(np.sqrt((col["error"] ** 2).mean())), mean_square_pull=float(pull.mean()),
                mean_square_pull_by_generator=pull.mean((0, 1)).tolist(),
                mean_error_by_generator=col["error"].mean((0, 1)).tolist(),
                conditional_pull=float((col["error"] ** 2 / (
                    total - col["probe"] + col["probe_shots_only"])).mean()))


PAIRS = (("sector/joint", "sector/none"), ("sector/joint", "sector/edge"), ("sector/joint", "sector/oracle"),
         ("sector/edge", "sector/none"), ("sector/joint", "hf1/none"), ("site/joint", "sector/joint"))


def summarize(case: dict[str, Any], resamples: int = 10000) -> dict[str, Any]:
    cols = {k: {f: np.array([r[f] for r in v], dtype=float) for f in v[0]} for k, v in case["rows"].items()}
    size = len(case["families"])
    pick = np.random.default_rng(17).integers(size, size=(resamples, size))
    arms = {k: dict(
        pred_rmse=float(np.sqrt(c["mse"].mean())), sampled_rmse=float(np.sqrt((c["draw"] ** 2).mean())),
        bias=float(c["pop_error"].mean()), bias_se=float(c["pop_error"].std(ddof=1) / np.sqrt(size)),
        loss=float(c["loss"].mean()), shot_var=float(c["shot"].mean()), cal_var=float(c["cal"].mean()),
        mean_width=float(2 * c["half_width"].mean()), hits=int(c["covered"].sum()), n=size)
        for k, c in cols.items()}
    paired = {}
    for a, b in PAIRS:
        for tag, d in (("pred", cols[a]["mse"] - cols[b]["mse"]),
                       ("sampled", cols[a]["draw"] ** 2 - cols[b]["draw"] ** 2)):
            lo, hi = np.percentile(d[pick].mean(1), [2.5, 97.5])
            paired[f"{a} - {b} {tag}"] = [float(d.mean()), float(lo), float(hi)]
    return dict(arms=arms, paired=paired, joint_probe=probe_summary(case["joint_probe"]))


def replay_gate(label: str) -> None:
    """Native `none` and `edge` arms must equal the committed sccg_zz_calibration rows."""
    old = json.loads(RECORD.read_bytes())["cases"][f"{label}__native__guadalupe"]["rows"]
    new = run_case(label, [4100, 4101, 4102], "native", "guadalupe")["rows"]
    for mine, theirs in (("sector/none", "sector/none"), ("hf1/none", "hf1/none"), ("site/none", "site/none"),
                         ("sector/edge", "sector/probe"), ("site/edge", "site/probe")):
        for a, b in zip(new[mine], old[theirs][:3], strict=True):
            for k in a:
                assert abs(a[k] - b[k]) <= 2e-6 * max(1, abs(b[k])), (label, mine, k, a[k], b[k])
    print(f"replayed {label}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--case", choices=sorted(CASES), default="beh2_corr_q50")
    ap.add_argument("--condition", choices=CONDITIONS, default="native")
    ap.add_argument("--profile", choices=("guadalupe", "boston"), default="guadalupe")
    ap.add_argument("--start", type=int, default=4200)
    ap.add_argument("--count", type=int, default=40)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    if args.replay:
        return replay_gate(args.case)
    case = run_case(args.case, list(range(args.start, args.start + args.count)), args.condition, args.profile)
    case["summary"] = summarize(case)
    print(f"\n{args.case} {args.condition} {args.profile} n={args.count} {case['elapsed_s']}s "
          + "joint rms {rms_error:.2e} pull^2 {mean_square_pull:.2f} (shots only {conditional_pull:.2f})".format(
              **case["summary"]["joint_probe"]))
    keys = ("pred_rmse", "sampled_rmse", "bias", "bias_se", "loss", "shot_var", "cal_var", "mean_width")
    print(f"{'arm':14}" + "".join(f"{k:>13}" for k in keys) + " hits")
    for k, s in case["summary"]["arms"].items():
        print(f"{k:14}" + "".join(f"{s[f]:13.4f}" for f in keys) + f"{s['hits']:5d}")
    for k, v in case["summary"]["paired"].items():
        print(f"  {k:36} {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]")
    if args.output:
        args.output.write_text(json.dumps(case, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
