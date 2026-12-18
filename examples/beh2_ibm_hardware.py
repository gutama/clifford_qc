"""Self-contained BeH2 IBM Quantum hardware runner and offline AerSimulator validator.

Validates the 8-qubit BeH2 logical measurement bank from
``paper_calibrated_subspace/beh2_settings.json`` (32 Clifford settings, 295 Pauli
words) end-to-end on ``AerSimulator`` before any live IBM Quantum submission,
enforces zero-SWAP transpilation on 4 physical CZ pairs, complies with IBM
Quantum Open Plan rules (Job/Batch mode only, uniform shots per Sampler job,
client-side ``executor_sampler.Sampler``, big-endian ``q0``-MSB normalization),
and archives full provenance plus both ``clifford_qc`` package-level and 5-arm
subspace scoring.

Quick start (offline validation on AerSimulator, 0 RUs)::

    python examples/beh2_ibm_hardware.py --mode offline --output-dir work/beh2_offline

Live Open Plan micro smoke check (~0.2-0.4 RUs, runs offline preflight first)::

    IBM_QUANTUM_TOKEN=... python examples/beh2_ibm_hardware.py \\
        --mode smoke --instance clifford --output-dir work/beh2_smoke

Live Open Plan scoped BeH2 epoch (~3-4.5 RUs, runs offline preflight first)::

    IBM_QUANTUM_TOKEN=... python examples/beh2_ibm_hardware.py \\
        --mode hardware --instance clifford --confirm-hardware \\
        --output-dir work/beh2_epoch1

Re-score any saved raw archive offline without Qiskit or hardware access::

    python examples/beh2_ibm_hardware.py --mode rescore \\
        --input work/beh2_epoch1/run_record.json
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
from itertools import combinations
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.h2o_basis_constraints import build
from benchmarks.h2o_contrast_trials import Calibration, proportional, uniform
from benchmarks.h2o_gate_scores import GateFit, rescale
from benchmarks.h2o_pooled_design import digest as array_digest, estimate, walsh
from benchmarks.h2o_sector_split import restrictions
from benchmarks.h2o_spatial_refresh import locations
from benchmarks.mixed_channel import apply, bits, channel as synthetic_block_channel
from benchmarks.run_mixed_channel import beryllium
from benchmarks.sector_pilot import blocks, directions
from clifford_qc.backends.protocol import GroupSample, MeasurementBatch
from clifford_qc.measurement.calibrated_readout import (
    ReadoutCalibration,
    diagnose_product_calibration,
    readout_moments,
)
from clifford_qc.sampled_reference import PreparedSampledReference
from paper_calibrated_subspace.hardware import simulate as simulate_logical_gates

SCHEMA = "clifford_qc.beh2_ibm_hardware.v1"
MANIFEST_PATH = ROOT / "paper_calibrated_subspace" / "beh2_settings.json"
SUB_JOB_OVERHEAD_S = 2.0  # IBM estimate-job-run-time overhead per sub-job
DEFAULT_COV_THRESHOLD = 0.00052
N_QUBITS = 8
HF_BITSTRING = "11110000"  # q0 most significant bit (clifford_qc convention)


@dataclass(frozen=True)
class TranspileAudit:
    label: str
    logical_cz: int
    isa_cz: int
    swap_count: int
    fractional_gates: tuple[str, ...]
    ops: dict[str, int]
    depth: int
    depth_2q: int
    physical_edges: tuple[tuple[int, int], ...]
    per_shot_seconds: float


@dataclass(frozen=True)
class StageExecution:
    stage: str
    mode: str
    backend_name: str
    job_ids: tuple[str, ...]
    n_circuits: int
    shots_per_circuit: int
    total_shots: int
    estimated_seconds: float
    actual_seconds: float | None
    actual_ru: float | None
    wall_seconds: float
    started_utc: str
    finished_utc: str


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_provenance() -> dict[str, Any]:
    def run_git(*cmd: str) -> str | None:
        try:
            return subprocess.check_output(
                ["git", *cmd], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
            ).strip()
        except Exception:
            return None

    status = run_git("status", "--porcelain")
    return {
        "head": run_git("rev-parse", "HEAD"),
        "branch": run_git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(status),
        "status_porcelain": status.splitlines() if status else [],
        # The runner can be uncommitted when it runs; its own digest pins the acquisition code.
        "runner_sha256": sha256_bytes(Path(__file__).read_bytes()),
    }


def package_versions() -> dict[str, str | None]:
    pkgs = (
        "clifford-qc",
        "numpy",
        "scipy",
        "qiskit",
        "qiskit-ibm-runtime",
        "qiskit-aer",
        "samplomatic",
    )
    out: dict[str, str | None] = {"python": platform.python_version()}
    for pkg in pkgs:
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = None
    return out


# ---------------------------------------------------------------------------
# Logical BeH2 manifest & orthogonal array inputs
# ---------------------------------------------------------------------------


def load_beh2_manifest(manifest_path: Path = MANIFEST_PATH) -> tuple[dict[str, Any], str, Any]:
    """Load and cross-check ``beh2_settings.json`` against ``beryllium()``."""
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    if manifest["n"] != N_QUBITS or len(manifest["settings"]) != 32:
        raise ValueError("unexpected BeH2 manifest dimensions")
    if manifest["bit_order"] != "q0 most significant output bit":
        raise ValueError(f"unexpected bit_order: {manifest['bit_order']!r}")

    bank = beryllium()
    if len(bank.b["settings"]) != 32 or len(bank.words) != 295:
        raise ValueError("unexpected beryllium() bank dimensions")

    for i, setting in enumerate(manifest["settings"]):
        probs = simulate_logical_gates(setting["gates"])
        if not np.allclose(probs, bank.probs[i], atol=1e-13):
            raise ValueError(f"manifest setting {i} disagrees with beryllium() ideal probabilities")
        expected_readers = [
            [int(bank.words[j]), int(sign), int(mask)]
            for j, sign, mask in zip(bank.idx[i], bank.sign[i], bank.masks[i], strict=True)
        ]
        if setting["readers"] != expected_readers:
            raise ValueError(f"manifest setting {i} readers disagree with beryllium() bank")

    return manifest, sha256_bytes(raw), bank


def oa32_inputs(n: int = N_QUBITS) -> np.ndarray:
    """32-row strength-3 binary orthogonal array containing all-0 (row 0) and all-1 (row 16).

    Matches the first ``n`` columns of ``paper_calibrated_subspace/water_array.py``.
    Every 3-qubit subset visits each of the 8 patterns exactly 4 times.
    """
    if n != 8:
        raise ValueError("OA32 builder expects n=8 qubits")
    x = (bits(5) @ bits(5)[16 : 16 + n].T) % 2
    assert x.shape == (32, 8)
    assert np.all(x[0] == 0) and np.all(x[16] == 1)
    for triple in combinations(range(n), 3):
        counts = np.bincount(x[:, triple] @ np.array([4, 2, 1]), minlength=8)
        if not np.all(counts == 4):
            raise AssertionError(f"OA32 triple {triple} is not balanced")
    return x.astype(np.int64)


def physical_location_hits(
    gates: list[tuple[str, tuple[int, ...]]],
    masks: np.ndarray,
    n: int = N_QUBITS,
    *,
    count_virtual_phase: bool = False,
) -> np.ndarray:
    """Back-propagate Z parity masks and count gate exposures per physical site/edge.

    On IBM Heron hardware, ``S`` and ``SDG`` compile to virtual zero-duration
    ``rz(±pi/2)`` frame updates, whereas ``H`` executes a physical ``sx`` pulse
    and ``CZ`` executes a physical two-qubit gate. Setting
    ``count_virtual_phase=False`` (default) still propagates ``S``/``SDG``
    through the Clifford frame exactly while attributing physical gate error
    only to ``H`` and ``CZ``.
    """
    z = np.array(masks, dtype=np.int64)
    x = np.zeros_like(z)
    sites = locations(n)
    out = np.zeros((len(z), len(sites)), dtype=np.int64)
    for name, qs in reversed(gates):
        loc = sites.index(tuple(sorted(qs)))
        a = 1 << (n - 1 - qs[0])
        if name == "CZ" and len(qs) == 2:
            b = 1 << (n - 1 - qs[1])
            out[:, loc] += ((x | z) & (a | b)) != 0
            z ^= ((x & a) != 0) * b ^ ((x & b) != 0) * a
        elif name in ("H", "S", "SDG") and len(qs) == 1:
            if name == "H" or count_virtual_phase:
                out[:, loc] += ((x | z) & a) != 0
            if name == "H":
                swap = (x ^ z) & a
                x ^= swap
                z ^= swap
            else:
                z ^= x & a
        else:
            raise ValueError(f"unsupported Clifford gate {name!r} on {qs}")
    return out


# ---------------------------------------------------------------------------
# Endianness conversion & Qiskit circuit construction
# ---------------------------------------------------------------------------


def qiskit_counts_to_msb_row(counts: dict[str, int], n: int = N_QUBITS) -> np.ndarray:
    """Convert Qiskit little-endian counts (``q_{n-1}...q_0``) to a ``q0``-MSB row.

    In Qiskit, ``measure(range(n), range(n))`` places logical qubit 0 at the
    rightmost character of each bitstring. ``clifford_qc`` and
    ``beh2_settings.json`` place logical qubit 0 at the leftmost (most
    significant) bit. Reversing the bitstring aligns Qiskit outcomes to
    ``clifford_qc`` bit order.
    """
    row = np.zeros(1 << n, dtype=np.int64)
    for raw_bits, count in counts.items():
        bits_clean = raw_bits.replace(" ", "")
        if len(bits_clean) != n or set(bits_clean) - {"0", "1"}:
            raise ValueError(f"unexpected bitstring {raw_bits!r} for n={n}")
        msb_bits = bits_clean[::-1]
        row[int(msb_bits, 2)] += int(count)
    return row


def row_to_msb_dict(row: np.ndarray, n: int = N_QUBITS) -> dict[str, int]:
    return {format(idx, f"0{n}b"): int(val) for idx, val in enumerate(row) if int(val) > 0}


def assert_hf_endianness(hf_row: np.ndarray, *, min_prob: float = 0.5) -> dict[str, Any]:
    """Fail fast if unrotated HF setting (index=1) does not peak at ``11110000``."""
    total = int(hf_row.sum())
    if total <= 0:
        raise ValueError("empty HF histogram")
    top_idx = int(np.argmax(hf_row))
    top_bits = format(top_idx, f"0{N_QUBITS}b")
    hf_idx = int(HF_BITSTRING, 2)
    hf_prob = float(hf_row[hf_idx]) / total
    rev_hf_prob = float(hf_row[int(HF_BITSTRING[::-1], 2)]) / total
    if top_bits != HF_BITSTRING or hf_prob < min_prob:
        raise RuntimeError(
            f"HF endianness/preparation check failed: modal outcome={top_bits!r} "
            f"(p={hf_row[top_idx] / total:.4f}), P({HF_BITSTRING})={hf_prob:.4f}, "
            f"P({HF_BITSTRING[::-1]})={rev_hf_prob:.4f}"
        )
    return {
        "expected": HF_BITSTRING,
        "modal_bits": top_bits,
        "hf_probability": hf_prob,
        "reversed_hf_probability": rev_hf_prob,
        "shots": total,
    }


def _import_qiskit():
    from qiskit import QuantumCircuit
    from qiskit.transpiler import generate_preset_pass_manager

    return QuantumCircuit, generate_preset_pass_manager


def build_basis_prep_circuits(patterns: np.ndarray, prefix: str = "oa") -> list[Any]:
    QuantumCircuit, _ = _import_qiskit()
    circuits = []
    for idx, row in enumerate(patterns):
        qc = QuantumCircuit(N_QUBITS, N_QUBITS, name=f"{prefix}_{idx:02d}")
        for q, bit in enumerate(row):
            if int(bit) == 1:
                qc.x(q)
        qc.barrier()
        qc.measure(range(N_QUBITS), range(N_QUBITS))
        circuits.append(qc)
    return circuits


# Pauli codes: 0=I, 1=X, 2=Y, 3=Z (modulo global phase)
_PAULI_MUL = (
    (0, 1, 2, 3),
    (1, 0, 3, 2),
    (2, 3, 0, 1),
    (3, 2, 1, 0),
)


def _cz_pauli_conjugate(pa: int, pb: int) -> tuple[int, int]:
    """Return ``(qa, qb)`` such that ``CZ (pa x pb) CZ == ±(qa x qb)``."""
    xa, za = (pa in (1, 2)), (pa in (2, 3))
    xb, zb = (pb in (1, 2)), (pb in (2, 3))
    za_out = za ^ xb
    zb_out = zb ^ xa
    qa = 2 if (xa and za_out) else (1 if xa else (3 if za_out else 0))
    qb = 2 if (xb and zb_out) else (1 if xb else (3 if zb_out else 0))
    return qa, qb


def _apply_pauli(qc: Any, p: int, q: int) -> None:
    if p == 1:
        qc.x(q)
    elif p == 2:
        qc.y(q)
    elif p == 3:
        qc.z(q)


def build_setting_circuit(
    setting: dict[str, Any],
    *,
    name: str | None = None,
    twirl_rng: np.random.Generator | None = None,
    trex_mask: int | None = None,
) -> Any:
    """Build one logical BeH2 setting circuit with optional software CZ Pauli twirl and X mask."""
    QuantumCircuit, _ = _import_qiskit()
    qc = QuantumCircuit(N_QUBITS, N_QUBITS, name=name or f"beh2_s{setting['index']:02d}")
    for gate_name, sites in setting["gates"]:
        if gate_name == "CZ" and twirl_rng is not None:
            pa, pb = int(twirl_rng.integers(4)), int(twirl_rng.integers(4))
            qa, qb = _cz_pauli_conjugate(pa, pb)
            _apply_pauli(qc, pa, sites[0])
            _apply_pauli(qc, pb, sites[1])
            qc.barrier(sites[0], sites[1])
            qc.cz(sites[0], sites[1])
            qc.barrier(sites[0], sites[1])
            _apply_pauli(qc, qa, sites[0])
            _apply_pauli(qc, qb, sites[1])
        else:
            getattr(qc, gate_name.lower())(*sites)
    qc.barrier()
    if trex_mask is not None:
        for q in range(N_QUBITS):
            if (trex_mask >> (N_QUBITS - 1 - q)) & 1:
                qc.x(q)
        qc.barrier()
    qc.measure(range(N_QUBITS), range(N_QUBITS))
    return qc


def build_setting_circuits(manifest: dict[str, Any]) -> list[Any]:
    return [build_setting_circuit(setting) for setting in manifest["settings"]]


def build_trex_setting_circuit(
    setting: dict[str, Any],
    mask_int: int,
    name: str,
    *,
    twirl_rng: np.random.Generator | None = None,
) -> Any:
    """Append a software-tracked pre-readout X mask (``q0``-MSB) with optional CZ Pauli twirl."""
    return build_setting_circuit(setting, name=name, twirl_rng=twirl_rng, trex_mask=mask_int)


def build_probe_circuits(
    depth_1q: int,
    depth_2q: int,
    *,
    depth_2q_short: int | None = None,
    probe_2q_target: str = "even",
    twirl_2q_instances: int = 16,
    seed: int = 20261217,
) -> tuple[list[Any], list[int], list[int], dict[str, float | None]]:
    """Build parallel repeated-identity gate probes with software Pauli twirling on ``CZ^d``.

    Returns ``(circuits, expected_cz, probe_row_index, extra_1q_info)``.
    Logical probe rows:
    - 0: 1Q ``H^depth_1q`` on ``00000000``
    - 1: 1Q ``H^depth_1q`` on ``11111111``
    - 2: 2Q Pauli-twirled ``H(tgt) · CZ^depth_2q · H(tgt)`` on ``00000000``
    - 3: 2Q Pauli-twirled ``H(tgt) · CZ^depth_2q · H(tgt)`` with ``X`` on ``tgt`` qubits
    And when ``depth_2q_short`` is provided (e.g. ``2`` for 2-depth calibration):
    - 4: 2Q Pauli-twirled ``H(tgt) · CZ^depth_2q_short · H(tgt)`` on ``00000000``
    - 5: 2Q Pauli-twirled ``H(tgt) · CZ^depth_2q_short · H(tgt)`` with ``X`` on ``tgt`` qubits

    Setting ``probe_2q_target="odd"`` places ``H`` on the odd pair qubits
    ``(1, 3, 5, 7)``, matching all 36 ``H(b) · CZ(a, b) · H(b)`` motifs in the
    BeH2 measurement bank.
    """
    if depth_1q <= 0 or depth_1q % 2 != 0 or depth_2q <= 0 or depth_2q % 2 != 0:
        raise ValueError("probe depths must be positive even integers")
    if depth_2q_short is not None and (
        depth_2q_short <= 0 or depth_2q_short % 2 != 0 or depth_2q_short >= depth_2q
    ):
        raise ValueError("depth_2q_short must be a positive even integer < depth_2q")
    if probe_2q_target not in ("even", "odd"):
        raise ValueError("probe_2q_target must be 'even' or 'odd'")
    if twirl_2q_instances < 1:
        raise ValueError("twirl_2q_instances must be >= 1")
    QuantumCircuit, _ = _import_qiskit()
    rng = np.random.default_rng(seed + 4099)
    tgt_offset = 0 if probe_2q_target == "even" else 1
    tgt_qubits = list(range(tgt_offset, N_QUBITS, 2))

    circuits: list[Any] = []
    expected_cz: list[int] = []
    row_indices: list[int] = []

    # 1Q probes: all 8 sites simultaneously, prep 00000000 and 11111111
    for prep in (0, 1):
        qc = QuantumCircuit(N_QUBITS, N_QUBITS, name=f"probe_1q_prep{prep}")
        if prep == 1:
            for q in range(N_QUBITS):
                qc.x(q)
            qc.barrier()
        for _ in range(depth_1q):
            for q in range(N_QUBITS):
                qc.h(q)
            qc.barrier()
        qc.measure(range(N_QUBITS), range(N_QUBITS))
        circuits.append(qc)
        expected_cz.append(0)
        row_indices.append(prep)

    def _append_2q_depth(depth: int, base_row: int, tag: str) -> float:
        xy_pulse_counts: list[int] = []
        for prep in (0, 1):
            for tw_idx in range(twirl_2q_instances):
                qc = QuantumCircuit(
                    N_QUBITS, N_QUBITS, name=f"probe_2q_{tag}_prep{prep}_tw{tw_idx:02d}"
                )
                if prep == 1:
                    for q in tgt_qubits:
                        qc.x(q)
                    qc.barrier()
                for q in tgt_qubits:
                    qc.h(q)
                qc.barrier()

                pending = [0] * N_QUBITS
                tgt_xy = [0] * (N_QUBITS // 2)
                for _ in range(depth):
                    nxt_post = [0] * N_QUBITS
                    for pair_idx, q in enumerate(range(0, N_QUBITS, 2)):
                        pa = int(rng.integers(4))
                        pb = int(rng.integers(4))
                        qa, qb = _cz_pauli_conjugate(pa, pb)
                        merged_a = _PAULI_MUL[pa][pending[q]]
                        merged_b = _PAULI_MUL[pb][pending[q + 1]]
                        tgt_merged = merged_a if tgt_offset == 0 else merged_b
                        if tgt_merged in (1, 2):
                            tgt_xy[pair_idx] += 1
                        _apply_pauli(qc, merged_a, q)
                        _apply_pauli(qc, merged_b, q + 1)
                        nxt_post[q], nxt_post[q + 1] = qa, qb
                    qc.barrier()
                    for q in range(0, N_QUBITS, 2):
                        qc.cz(q, q + 1)
                    qc.barrier()
                    pending = nxt_post
                for pair_idx, q in enumerate(range(0, N_QUBITS, 2)):
                    tgt_pend = pending[q] if tgt_offset == 0 else pending[q + 1]
                    if tgt_pend in (1, 2):
                        tgt_xy[pair_idx] += 1
                    _apply_pauli(qc, pending[q], q)
                    _apply_pauli(qc, pending[q + 1], q + 1)
                qc.barrier()
                for q in tgt_qubits:
                    qc.h(q)
                qc.barrier()
                qc.measure(range(N_QUBITS), range(N_QUBITS))
                circuits.append(qc)
                expected_cz.append(4 * depth)
                row_indices.append(base_row + prep)
                xy_pulse_counts.extend(tgt_xy)
        return 2.0 + (float(np.mean(xy_pulse_counts)) if xy_pulse_counts else 0.0)

    mean_1q_long = _append_2q_depth(depth_2q, 2, f"d{depth_2q}")
    mean_1q_short: float | None = None
    if depth_2q_short is not None:
        mean_1q_short = _append_2q_depth(depth_2q_short, 4, f"d{depth_2q_short}")

    return (
        circuits,
        expected_cz,
        row_indices,
        {"long": mean_1q_long, "short": mean_1q_short},
    )


# ---------------------------------------------------------------------------
# Backend layout selection, calibration snapshot & zero-SWAP transpilation
# ---------------------------------------------------------------------------


def _safe_prop(props: Any, q: int, key: str) -> tuple[float | None, str | None]:
    if props is None:
        return None, None
    try:
        val, ts = props.qubit_property(q, key)
        return (
            float(val) if val is not None else None,
            ts.isoformat() if ts is not None else None,
        )
    except Exception:
        return None, None


def _edge_cz_error(target: Any, u: int, v: int) -> float | None:
    if "cz" not in target.operation_names:
        return None
    for pair in ((u, v), (v, u)):
        info = target["cz"].get(pair)
        if info is not None and info.error is not None:
            return float(info.error)
    return None


def _meas_error(target: Any, q: int) -> float | None:
    if "measure" not in target.operation_names:
        return None
    info = target["measure"].get((q,))
    if info is not None and info.error is not None:
        return float(info.error)
    return None


def select_four_pair_layout(
    backend: Any,
    explicit_layout: list[int] | None = None,
    *,
    layout_mode: str = "disjoint",
) -> list[int]:
    """Select or validate 8 physical qubits forming 4 connected ``CZ`` edges."""
    target = backend.target
    if "cz" not in target.operation_names:
        raise ValueError(
            f"backend {backend.name!r} does not expose native 'cz' gates "
            "(expected an IBM Heron or CZ-native backend)"
        )
    cz_edges = {
        (min(pair[0], pair[1]), max(pair[0], pair[1]))
        for pair in target["cz"].keys()
        if pair is not None and len(pair) == 2
    }

    if explicit_layout is not None:
        if len(explicit_layout) != N_QUBITS or len(set(explicit_layout)) != N_QUBITS:
            raise ValueError("--layout must specify 8 distinct physical qubit indices")
        for k in range(0, N_QUBITS, 2):
            edge = (
                min(explicit_layout[k], explicit_layout[k + 1]),
                max(explicit_layout[k], explicit_layout[k + 1]),
            )
            if edge not in cz_edges:
                raise ValueError(
                    f"requested pair ({explicit_layout[k]}, {explicit_layout[k + 1]}) "
                    f"is not a native CZ edge on {backend.name}"
                )
        return list(explicit_layout)

    if layout_mode == "adjacent":
        # Find an 8-qubit simple path minimizing total edge CZ + readout errors.
        adj: dict[int, list[int]] = {}
        for u, v in sorted(cz_edges):
            adj.setdefault(u, []).append(v)
            adj.setdefault(v, []).append(u)
        best_score = float("inf")
        best_path: list[int] | None = None

        def dfs(path: list[int], used: set[int], acc: float) -> None:
            nonlocal best_score, best_path
            if acc >= best_score:
                return
            if len(path) == N_QUBITS:
                best_score = acc
                best_path = list(path)
                return
            last = path[-1]
            for nxt in adj.get(last, ()):
                if nxt in used:
                    continue
                m_err = _meas_error(target, nxt)
                e_err = _edge_cz_error(target, last, nxt)
                if m_err is None or e_err is None or m_err >= 0.2 or e_err >= 0.1:
                    continue
                extra = m_err + (e_err if len(path) % 2 == 1 else 0.25 * e_err)
                used.add(nxt)
                path.append(nxt)
                dfs(path, used, acc + extra)
                path.pop()
                used.remove(nxt)

        starts = sorted(
            adj.keys(),
            key=lambda q: _meas_error(target, q) if _meas_error(target, q) is not None else 1.0,
        )[:24]
        for s in starts:
            ms = _meas_error(target, s)
            if ms is None or ms >= 0.2:
                continue
            dfs([s], {s}, ms)
        if best_path is not None:
            return best_path

    # Default: 4 lowest-error disjoint CZ pairs (prefer T1/T2 >= 60 us and no inter-pair edges).
    props = None
    if hasattr(backend, "properties"):
        try:
            props = backend.properties()
        except Exception:
            props = None
    neighbors: dict[int, set[int]] = {}
    for u, v in cz_edges:
        neighbors.setdefault(u, set()).add(v)
        neighbors.setdefault(v, set()).add(u)

    scored = []
    for u, v in sorted(cz_edges):
        e_cz = _edge_cz_error(target, u, v)
        eu = _meas_error(target, u)
        ev = _meas_error(target, v)
        if e_cz is None or eu is None or ev is None:
            continue
        if e_cz >= 0.1 or eu >= 0.2 or ev >= 0.2:
            continue
        t1u, _ = _safe_prop(props, u, "T1")
        t2u, _ = _safe_prop(props, u, "T2")
        t1v, _ = _safe_prop(props, v, "T1")
        t2v, _ = _safe_prop(props, v, "T2")
        coherence_ok = all(val is None or val >= 60e-6 for val in (t1u, t2u, t1v, t2v))
        scored.append((0 if coherence_ok else 1, e_cz + eu + ev, u, v))
    scored.sort()

    # Pass 1: strictly non-adjacent pairs (no coupling edge connecting distinct pairs).
    # Pass 2: fallback allowing adjacent pairs if topology is too small.
    for require_non_adjacent in (True, False):
        used_q: set[int] = set()
        blocked_q: set[int] = set()
        chosen: list[int] = []
        for _, _, u, v in scored:
            if u in used_q or v in used_q:
                continue
            if require_non_adjacent and (u in blocked_q or v in blocked_q):
                continue
            chosen.extend((u, v))
            used_q.update((u, v))
            blocked_q.update(neighbors.get(u, ()))
            blocked_q.update(neighbors.get(v, ()))
            if len(chosen) == N_QUBITS:
                return chosen
    raise RuntimeError(f"could not find 4 disjoint healthy CZ pairs on {backend.name}")


def capture_backend_snapshot(backend: Any, layout: list[int]) -> dict[str, Any]:
    """Record calibration parameters and timestamps for the chosen 8-qubit patch."""
    target = backend.target
    props = None
    if hasattr(backend, "properties"):
        try:
            props = backend.properties()
        except Exception:
            props = None

    qubits_info = []
    for logical, phys in enumerate(layout):
        p10, p10_ts = _safe_prop(props, phys, "prob_meas1_prep0")
        p01, p01_ts = _safe_prop(props, phys, "prob_meas0_prep1")
        t1, t1_ts = _safe_prop(props, phys, "T1")
        t2, t2_ts = _safe_prop(props, phys, "T2")
        sx_info = target["sx"].get((phys,)) if "sx" in target.operation_names else None
        x_info = target["x"].get((phys,)) if "x" in target.operation_names else None
        m_info = target["measure"].get((phys,)) if "measure" in target.operation_names else None
        qubits_info.append(
            {
                "logical": logical,
                "physical": phys,
                "readout_error": float(m_info.error)
                if m_info and m_info.error is not None
                else None,
                "readout_duration_s": (
                    float(m_info.duration) if m_info and m_info.duration is not None else None
                ),
                "prob_meas1_prep0": p10,
                "prob_meas0_prep1": p01,
                "readout_timestamp": p10_ts or p01_ts,
                "t1_s": t1,
                "t1_timestamp": t1_ts,
                "t2_s": t2,
                "t2_timestamp": t2_ts,
                "sx_error": float(sx_info.error) if sx_info and sx_info.error is not None else None,
                "sx_duration_s": (
                    float(sx_info.duration) if sx_info and sx_info.duration is not None else None
                ),
                "x_error": float(x_info.error) if x_info and x_info.error is not None else None,
            }
        )

    edges_info = []
    for k in range(0, N_QUBITS, 2):
        u, v = layout[k], layout[k + 1]
        cz_info = target["cz"].get((u, v)) or target["cz"].get((v, u))
        edges_info.append(
            {
                "logical_pair": [k, k + 1],
                "physical_pair": [u, v],
                "cz_error": float(cz_info.error) if cz_info and cz_info.error is not None else None,
                "cz_duration_s": (
                    float(cz_info.duration) if cz_info and cz_info.duration is not None else None
                ),
            }
        )

    reset_dur = None
    if "reset" in target.operation_names:
        r_info = target["reset"].get((layout[0],)) or target["reset"].get((0,))
        if r_info is not None and r_info.duration is not None:
            reset_dur = float(r_info.duration)

    return {
        "backend_name": backend.name,
        "num_qubits": int(backend.num_qubits),
        "operation_names": sorted(str(op) for op in backend.operation_names),
        "default_rep_delay_s": float(getattr(backend, "default_rep_delay", 250e-6) or 250e-6),
        "reset_duration_s": reset_dur if reset_dur is not None else 2.5e-6,
        "layout": list(layout),
        "last_update_date": (
            props.last_update_date.isoformat()
            if props is not None and getattr(props, "last_update_date", None) is not None
            else None
        ),
        "qubits": qubits_info,
        "edges": edges_info,
    }


def _estimate_per_shot_seconds(
    isa_circuit: Any, backend: Any, snapshot: dict[str, Any], sched_pm: Any
) -> float:
    """IBM estimate-job-run-time formula: ``circuit_duration + reset + rep_delay``."""
    rep_delay = snapshot["default_rep_delay_s"]
    reset_dur = snapshot["reset_duration_s"]
    try:
        scheduled = sched_pm.run(isa_circuit)
        circ_dur = float(scheduled.estimate_duration(backend.target))
    except Exception:
        circ_dur = 2.0e-6
    return circ_dur + reset_dur + rep_delay


def transpile_and_enforce_zero_swap(
    circuits: list[Any],
    expected_cz: list[int],
    backend: Any,
    layout: list[int],
    snapshot: dict[str, Any],
    *,
    optimization_level: int = 1,
    seed_transpiler: int = 20261217,
    min_sx_counts: list[int] | None = None,
) -> tuple[list[Any], list[TranspileAudit]]:
    """Transpile onto the full backend target and enforce strict zero-SWAP / exact-CZ rules."""
    _, generate_preset_pass_manager = _import_qiskit()
    allowed_edges = {
        (min(layout[k], layout[k + 1]), max(layout[k], layout[k + 1]))
        for k in range(0, N_QUBITS, 2)
    }
    allowed_qubits = set(layout)
    pm = generate_preset_pass_manager(
        target=backend.target,
        optimization_level=optimization_level,
        initial_layout=layout,
        seed_transpiler=seed_transpiler,
    )
    sched_pm = generate_preset_pass_manager(
        target=backend.target, optimization_level=0, scheduling_method="alap"
    )
    isa_list = pm.run(circuits)
    audits: list[TranspileAudit] = []

    for idx, (isa, want_cz) in enumerate(zip(isa_list, expected_cz, strict=True)):
        ops = {str(k): int(v) for k, v in isa.count_ops().items()}
        swaps = ops.get("swap", 0)
        if swaps != 0:
            raise RuntimeError(
                f"zero-SWAP violation on {isa.name}: transpiler inserted {swaps} SWAP(s)"
            )
        fractional = tuple(sorted(g for g in ("rx", "rzz") if ops.get(g, 0) > 0))
        if fractional:
            raise RuntimeError(
                f"unexpected fractional gates {fractional} on {isa.name}; "
                "use a standard Clifford/CZ ISA basis"
            )

        touched_edges: set[tuple[int, int]] = set()
        twoq_non_cz: Counter[str] = Counter()
        for inst in isa.data:
            q_indices = [isa.find_bit(q).index for q in inst.qubits]
            if any(q not in allowed_qubits for q in q_indices):
                raise RuntimeError(
                    f"routing violation on {isa.name}: {inst.operation.name} touched "
                    f"qubit(s) outside fixed layout {layout}: {q_indices}"
                )
            if inst.operation.name == "barrier":
                continue
            if inst.operation.num_qubits == 2:
                edge = (min(q_indices[0], q_indices[1]), max(q_indices[0], q_indices[1]))
                touched_edges.add(edge)
                if inst.operation.name != "cz":
                    twoq_non_cz[inst.operation.name] += 1
                if edge not in allowed_edges:
                    raise RuntimeError(
                        f"routed interaction violation on {isa.name}: two-qubit gate on "
                        f"unexpected physical edge {edge} (allowed: {sorted(allowed_edges)})"
                    )
        if twoq_non_cz:
            raise RuntimeError(f"unexpected non-CZ 2Q gates on {isa.name}: {dict(twoq_non_cz)}")
        isa_cz = ops.get("cz", 0)
        if isa_cz != want_cz:
            raise RuntimeError(
                f"CZ count mismatch on {isa.name}: expected {want_cz}, got {isa_cz} (ops={ops})"
            )
        if min_sx_counts is not None and ops.get("sx", 0) < min_sx_counts[idx]:
            raise RuntimeError(
                f"probe cancellation detected on {isa.name}: expected >={min_sx_counts[idx]} "
                f"sx gates, got {ops.get('sx', 0)}"
            )

        depth_2q = int(
            isa.depth(
                lambda inst: inst.operation.num_qubits == 2 and inst.operation.name != "barrier"
            )
        )
        per_shot = _estimate_per_shot_seconds(isa, backend, snapshot, sched_pm)
        audits.append(
            TranspileAudit(
                label=str(isa.name),
                logical_cz=int(want_cz),
                isa_cz=int(isa_cz),
                swap_count=0,
                fractional_gates=fractional,
                ops=ops,
                depth=int(isa.depth()),
                depth_2q=depth_2q,
                physical_edges=tuple(sorted(touched_edges)),
                per_shot_seconds=per_shot,
            )
        )
    return isa_list, audits


def compact_isa_to_layout(isa_circuit: Any, layout: list[int]) -> Any:
    """Compact a 156q ISA circuit onto its 8 active physical qubits with identical native gates."""
    QuantumCircuit, _ = _import_qiskit()
    inv = {phys: idx for idx, phys in enumerate(layout)}
    out = QuantumCircuit(len(layout), len(layout), name=isa_circuit.name)
    for inst in isa_circuit.data:
        qargs = [out.qubits[inv[isa_circuit.find_bit(q).index]] for q in inst.qubits]
        cargs = [out.clbits[isa_circuit.find_bit(c).index] for c in inst.clbits]
        out.append(inst.operation, qargs, cargs)
    return out


# ---------------------------------------------------------------------------
# Offline AerSimulator noise model & Open Plan Sampler execution
# ---------------------------------------------------------------------------


def build_sub_noise_model(snapshot: dict[str, Any]) -> Any:
    """Build an 8-qubit hardware-calibrated ``NoiseModel`` from the backend snapshot."""
    from qiskit_aer.noise import (
        NoiseModel,
        ReadoutError,
        depolarizing_error,
        thermal_relaxation_error,
    )

    nm = NoiseModel()
    for qinfo in snapshot["qubits"]:
        i = qinfo["logical"]
        p10 = qinfo["prob_meas1_prep0"]
        p01 = qinfo["prob_meas0_prep1"]
        r_err = qinfo["readout_error"]
        if p10 is None or p01 is None:
            e = float(r_err) if r_err is not None else 0.015
            p10 = p01 = e
        nm.add_readout_error(ReadoutError([[1.0 - p10, p10], [p01, 1.0 - p01]]), [i])

        t1 = qinfo["t1_s"]
        t2 = qinfo["t2_s"]
        for gate_name, err_key, dur_key in (
            ("sx", "sx_error", "sx_duration_s"),
            ("x", "x_error", "sx_duration_s"),
        ):
            g_err = qinfo[err_key]
            g_dur = qinfo[dur_key]
            q_err = None
            if g_err is not None and g_err > 0:
                q_err = depolarizing_error(min(float(g_err), 0.74), 1)
            if t1 and t2 and g_dur and g_dur > 0:
                t2_eff = min(float(t2), 2.0 * float(t1))
                therm = thermal_relaxation_error(float(t1), t2_eff, float(g_dur))
                q_err = therm if q_err is None else q_err.compose(therm)
            if q_err is not None:
                nm.add_quantum_error(q_err, [gate_name], [i])

    for einfo in snapshot["edges"]:
        u, v = einfo["logical_pair"]
        cz_err = einfo["cz_error"]
        cz_dur = einfo["cz_duration_s"]
        q_err = None
        if cz_err is not None and cz_err > 0:
            q_err = depolarizing_error(min(float(cz_err), 0.93), 2)
        qu = snapshot["qubits"][u]
        qv = snapshot["qubits"][v]
        if cz_dur and cz_dur > 0 and qu["t1_s"] and qu["t2_s"] and qv["t1_s"] and qv["t2_s"]:
            tu = thermal_relaxation_error(
                float(qu["t1_s"]), min(float(qu["t2_s"]), 2.0 * float(qu["t1_s"])), float(cz_dur)
            )
            tv = thermal_relaxation_error(
                float(qv["t1_s"]), min(float(qv["t2_s"]), 2.0 * float(qv["t1_s"])), float(cz_dur)
            )
            therm2 = tu.tensor(tv)
            q_err = therm2 if q_err is None else q_err.compose(therm2)
        if q_err is not None:
            nm.add_quantum_error(q_err, ["cz"], [u, v])
            nm.add_quantum_error(q_err, ["cz"], [v, u])
    return nm


def apply_synthetic_correlated_readout(
    rows: np.ndarray,
    rng: np.random.Generator,
    groups: tuple[list[int], ...] = ([0, 1, 2], [3, 4, 5], [6, 7]),
) -> np.ndarray:
    """Optional offline stress post-channel adding correlated multi-qubit bit flips."""
    alpha = np.full(N_QUBITS, 0.008)
    beta = np.full(N_QUBITS, 0.014)
    blocks_ch = [(g, synthetic_block_channel(alpha[g], beta[g], True)) for g in groups]
    trans = apply(np.eye(1 << N_QUBITS), blocks_ch)
    out = np.zeros_like(rows, dtype=np.int64)
    for r_idx, row in enumerate(rows):
        for state, cnt in enumerate(row):
            if cnt > 0:
                out[r_idx] += rng.multinomial(int(cnt), trans[state])
    return out


def job_overhead_seconds(pubs: int, max_pubs_per_job: int) -> float:
    """Each stage is submitted separately, including any partially filled final job."""
    if max_pubs_per_job < 1 or pubs < 0:
        raise ValueError("max_pubs_per_job must be positive and PUB count nonnegative")
    return SUB_JOB_OVERHEAD_S * math.ceil(pubs / max_pubs_per_job)


def finalized_usage(job):
    """Keep pending receipts distinct from zero usage."""
    for attempt in range(6):
        try:
            usage = (job.metrics() or {}).get("usage") or {}
            if usage.get("status") == "complete":
                return float(usage["qpu_charge_time_seconds"]), float(usage["value"])
        except Exception:
            # The result is still usable if metering is temporarily unavailable.
            pass
        if attempt < 5:
            time.sleep(1.0)
    return None, None


def complete_usage(values):
    """Never present a partial set of job or stage receipts as the total."""
    if not values or any(v is None or not math.isfinite(v) or v < 0 for v in values):
        return None
    return math.fsum(values)


class OpenPlanExecutor:
    """Unified Open Plan execution wrapper (AerSimulator offline OR IBM live QPU).

    Uses the explicit client-side ``qiskit_ibm_runtime.executor_sampler.Sampler``
    with uniform shots per job, Job or Batch mode (never ``Session``), and
    explicitly documented runtime mitigation flags.
    """

    def __init__(
        self,
        *,
        backend: Any,
        snapshot: dict[str, Any],
        layout: list[int],
        live: bool,
        execution_mode: str,
        sim_mode: str,
        seed: int,
        max_pubs_per_job: int,
        enable_gate_twirling: bool,
        enable_dd: bool,
        synthetic_correlated_readout: bool,
    ) -> None:
        from qiskit_aer import AerSimulator

        self.target_backend = backend
        self.snapshot = snapshot
        self.layout = layout
        self.live = live
        self.execution_mode = execution_mode
        self.sim_mode = sim_mode
        self.max_pubs_per_job = int(max_pubs_per_job)
        self.enable_gate_twirling = bool(enable_gate_twirling)
        self.enable_dd = bool(enable_dd)
        self.synthetic_correlated_readout = bool(synthetic_correlated_readout) and not live
        self.rng = np.random.default_rng(seed)
        self._batch_ctx = None
        self._active_mode: Any = None
        self._sampler: Any = None

        if live:
            self.exec_backend = backend
        elif sim_mode == "full-backend":
            self.exec_backend = AerSimulator.from_backend(backend, seed_simulator=seed)
        else:
            nm = build_sub_noise_model(snapshot)
            self.exec_backend = AerSimulator(noise_model=nm, seed_simulator=seed)

    def __enter__(self) -> OpenPlanExecutor:
        from qiskit_ibm_runtime import Batch
        from qiskit_ibm_runtime.executor_sampler import Sampler

        if self.execution_mode == "batch":
            self._batch_ctx = Batch(backend=self.exec_backend)
            self._active_mode = self._batch_ctx.__enter__()
        elif self.execution_mode == "job":
            self._active_mode = self.exec_backend
        else:
            raise ValueError(f"unsupported Open Plan execution mode {self.execution_mode!r}")

        sampler = Sampler(mode=self._active_mode)
        # Keep readout mitigation off at the runtime layer so clifford_qc's
        # own calibration/TREX estimators operate on raw hardware bitstrings.
        sampler.options.twirling.enable_gates = self.enable_gate_twirling
        sampler.options.twirling.enable_measure = False
        sampler.options.dynamical_decoupling.enable = self.enable_dd
        if self.enable_dd:
            sampler.options.dynamical_decoupling.sequence_type = "XY4"
        self._sampler = sampler
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._batch_ctx is not None:
            self._batch_ctx.__exit__(exc_type, exc_val, exc_tb)
            self._batch_ctx = None
        self._sampler = None
        self._active_mode = None

    def sampler_options_record(self) -> dict[str, Any]:
        return {
            "primitive": "qiskit_ibm_runtime.executor_sampler.Sampler",
            "execution_mode": self.execution_mode,
            "twirling_enable_gates": self.enable_gate_twirling,
            "twirling_enable_measure": False,
            "dynamical_decoupling_enable": self.enable_dd,
            "dynamical_decoupling_sequence": "XY4" if self.enable_dd else None,
            "max_pubs_per_job": self.max_pubs_per_job,
            "sim_mode": None if self.live else self.sim_mode,
            "synthetic_correlated_readout": self.synthetic_correlated_readout,
        }

    def run_uniform(
        self,
        stage: str,
        isa_circuits: list[Any],
        audits: list[TranspileAudit],
        shots: int,
    ) -> tuple[np.ndarray, StageExecution]:
        """Run uniform-shot PUBs in chunks of ``max_pubs_per_job`` (0.52+ compliant)."""
        if self._sampler is None:
            raise RuntimeError("OpenPlanExecutor must be used as a context manager")
        if shots <= 0 or not isa_circuits:
            raise ValueError("shots and isa_circuits must be non-empty/positive")

        started = utc_now()
        t0 = time.monotonic()
        exec_circuits = (
            isa_circuits
            if (self.live or self.sim_mode == "full-backend")
            else [compact_isa_to_layout(qc, self.layout) for qc in isa_circuits]
        )

        # Submit-all-then-collect across sub-jobs for maximum Batch efficiency.
        jobs = []
        if len(audits) != len(exec_circuits):
            raise ValueError("each submitted circuit needs a timing audit")
        est_seconds = job_overhead_seconds(len(exec_circuits), self.max_pubs_per_job)
        est_seconds += sum(a.per_shot_seconds * shots for a in audits)
        for start in range(0, len(exec_circuits), self.max_pubs_per_job):
            sub_circs = exec_circuits[start : start + self.max_pubs_per_job]
            jobs.append(self._sampler.run(sub_circs, shots=int(shots)))

        rows = np.zeros((len(isa_circuits), 1 << N_QUBITS), dtype=np.int64)
        job_ids: list[str] = []
        seconds = []
        resource_units = []

        cursor = 0
        for job in jobs:
            job_ids.append(str(job.job_id()))
            result = job.result()
            for pub_res in result:
                counts = pub_res.data.c.get_counts()
                rows[cursor] = qiskit_counts_to_msb_row(counts, N_QUBITS)
                cursor += 1
            if self.live:
                # Read both quantities from one finalized receipt. The SDK can
                # otherwise return a provisional zero while metering is pending.
                sec, ru = finalized_usage(job)
                seconds.append(sec)
                resource_units.append(ru)

        assert cursor == len(isa_circuits)
        if self.synthetic_correlated_readout:
            rows = apply_synthetic_correlated_readout(rows, self.rng)

        meta = StageExecution(
            stage=stage,
            mode=self.execution_mode,
            backend_name=self.snapshot["backend_name"],
            job_ids=tuple(job_ids),
            n_circuits=len(isa_circuits),
            shots_per_circuit=int(shots),
            total_shots=int(len(isa_circuits) * shots),
            estimated_seconds=float(est_seconds),
            actual_seconds=complete_usage(seconds),
            actual_ru=complete_usage(resource_units),
            wall_seconds=float(time.monotonic() - t0),
            started_utc=started,
            finished_utc=utc_now(),
        )
        return rows, meta


# ---------------------------------------------------------------------------
# Calibration, planning, Open Plan chunking, and clifford_qc scoring
# ---------------------------------------------------------------------------


def fit_oa_register(
    oa_patterns: np.ndarray,
    oa_hist: np.ndarray,
    *,
    cov_threshold: float = DEFAULT_COV_THRESHOLD,
    max_block_size: int = 3,
) -> dict[str, Any]:
    """Fit singletons, discovered correlated blocks (<=3), and TREX Walsh spectrum."""
    m, n = oa_patterns.shape
    if oa_hist.shape != (m, 1 << n):
        raise ValueError("OA histogram shape mismatch")
    row_totals = oa_hist.sum(axis=1)
    if np.any(row_totals <= 0):
        raise ValueError("OA calibration stratum has zero shots")

    labels = oa_patterns @ (1 << np.arange(n - 1, -1, -1))
    probs = oa_hist / row_totals[:, None]
    flip_idx = np.arange(1 << n)[None, :] ^ labels[:, None]
    # Uniformly averaged XOR error distribution across the M orthogonal-array strata
    xor_dist = np.take_along_axis(probs, flip_idx, axis=1).mean(axis=0)
    states = bits(n)
    mu = xor_dist @ states
    cov = (states.T * xor_dist) @ states - np.outer(mu, mu)

    groups: list[set[int]] = [{q} for q in range(n)]
    edges: list[list[int]] = []
    for i, j in sorted(combinations(range(n), 2), key=lambda ij: -cov[ij]):
        if cov[i, j] <= cov_threshold:
            break
        u = next(g for g in groups if i in g)
        v = next(g for g in groups if j in g)
        if u != v and len(u | v) <= max_block_size:
            u.update(v)
            groups.remove(v)
            edges.append([i, j])

    def fit_block(group: list[int]) -> tuple[list[int], np.ndarray]:
        w = 1 << np.arange(len(group) - 1, -1, -1)
        ix = oa_patterns[:, group] @ w
        iy = states[:, group] @ w
        basis = np.eye(1 << len(group))
        # Average normalized stratum distributions per local input so unequal
        # stratum shots cannot bias the marginalization.
        mat = (basis[ix].T @ (probs @ basis[iy])).T
        col_sums = mat.sum(axis=0, keepdims=True)
        if np.any(col_sums <= 0):
            raise ArithmeticError(f"empty block input stratum for {group}")
        return group, mat / col_sums

    sites = [fit_block([q]) for q in range(n)]
    learned = [fit_block(sorted(g)) for g in sorted(groups, key=lambda s: min(s))]
    walsh_attenuation = walsh(xor_dist[None])[0]
    if np.any(walsh_attenuation <= 0.05):
        raise ArithmeticError(
            f"degenerate TREX Walsh attenuation min={float(walsh_attenuation.min()):.4f}"
        )

    alpha = np.array([mat[1, 0] for _, mat in sites], dtype=float)
    beta = np.array([mat[0, 1] for _, mat in sites], dtype=float)
    det = 1.0 - alpha - beta
    if np.any(det <= 0.1):
        raise ArithmeticError(f"readout determinant collapsed: min={float(det.min()):.4f}")

    # Effective shots per site for 0 and 1 across the OA register
    n0 = np.array([int(row_totals[oa_patterns[:, q] == 0].sum()) for q in range(n)], dtype=float)
    n1 = np.array([int(row_totals[oa_patterns[:, q] == 1].sum()) for q in range(n)], dtype=float)
    pvar = np.r_[
        np.maximum(alpha * (1.0 - alpha), 0.25 / (n0 + 1.0)) / n0,
        np.maximum(beta * (1.0 - beta), 0.25 / (n1 + 1.0)) / n1,
    ]
    cal = Calibration(
        SimpleNamespace(n=n, alpha=alpha, beta=beta, determinants=det, parameter_variance=pvar)
    )

    return {
        "sites": sites,
        "learned": learned,
        "groups": [g for g, _ in learned],
        "edges": edges,
        "pair_covariances": cov[np.triu_indices(n, 1)].tolist(),
        "max_pair_covariance": float(np.max(np.abs(cov[np.triu_indices(n, 1)]))),
        "walsh_attenuation": walsh_attenuation,
        "cal": cal,
        "alpha": alpha,
        "beta": beta,
        "determinants": det,
    }


def fit_spatial_probes(
    cal_info: dict[str, Any],
    probe_hist: np.ndarray,
    depth_1q: int,
    depth_2q: int,
    *,
    depth_2q_short: int | None = None,
    extra_1q_per_2q_probe: float = 2.0,
    extra_1q_per_2q_short: float | None = None,
    probe_2q_target: str = "even",
    probe_model: str = "auto",
) -> dict[str, Any]:
    """Fit per-site (1Q) and per-edge (CZ) log-attenuations from 4-row or 6-row probes.

    Row layout of ``probe_hist``:
    - Row 0: 1Q ``H^depth_1q`` on prep ``00000000``
    - Row 1: 1Q ``H^depth_1q`` on prep ``11111111``
    - Row 2: 2Q ``H(tgt) · CZ^depth_2q · H(tgt)`` on prep ``0``
    - Row 3: 2Q ``H(tgt) · CZ^depth_2q · H(tgt)`` on prep ``1`` (X on ``tgt``)
    Optional 2-depth rows (when ``probe_hist.shape[0] == 6``):
    - Row 4: 2Q ``H(tgt) · CZ^depth_2q_short · H(tgt)`` on prep ``0``
    - Row 5: 2Q ``H(tgt) · CZ^depth_2q_short · H(tgt)`` on prep ``1`` (X on ``tgt``)

    When 2-depth rows are present, ``probe_model`` selects the 2Q estimator:
    - ``"eff1"`` (default for 6-row): depth-1 effective attenuation ``λ_boundary + λ_slope``
      ``= ((d_long - 1) L(d_short) - (d_short - 1) L(d_long)) / (d_long - d_short)``
    - ``"slope"``: per-CZ slope ``(L(d_long) - L(d_short)) / (d_long - d_short)``
    - ``"single"``: legacy single-depth ``L(d_long) / d_long``
    """
    n = N_QUBITS
    if probe_hist.shape not in ((4, 1 << n), (6, 1 << n)):
        raise ValueError("expected 4 or 6 probe histograms")
    has_short = probe_hist.shape[0] == 6
    if has_short and depth_2q_short is None:
        raise ValueError("6-row probe_hist requires depth_2q_short")
    if probe_2q_target not in ("even", "odd"):
        raise ValueError("probe_2q_target must be 'even' or 'odd'")
    model = ("eff1" if has_short else "single") if probe_model == "auto" else probe_model
    if model not in ("single", "slope", "eff1"):
        raise ValueError(f"unknown probe_model {probe_model!r}")
    if model in ("slope", "eff1") and not has_short:
        raise ValueError(f"probe_model={model!r} requires 6-row 2-depth probe_hist")

    totals = probe_hist.sum(axis=1)
    if np.any(totals <= 0):
        raise ValueError("probe circuit has zero shots")

    states = bits(n)
    probs = probe_hist / totals[:, None]
    p1 = probs @ states  # shape (4 or 6, 8)
    det = cal_info["determinants"]
    pvar_readout = cal_info["cal"].cal.parameter_variance

    # 1Q contrast per site q in 0..7: c_q = 1 - P(1|0) - P(0|1) = P(1|1) - P(1|0)
    err_1q_0 = p1[0]
    err_1q_1 = 1.0 - p1[1]
    c_1q = 1.0 - err_1q_0 - err_1q_1
    if np.any(c_1q <= 0.05):
        raise ArithmeticError(f"1Q probe contrast collapsed: min={float(c_1q.min()):.4f}")

    tgt = np.arange(0 if probe_2q_target == "even" else 1, n, 2)
    err_2q_0 = p1[2, tgt]
    err_2q_1 = 1.0 - p1[3, tgt]
    c_2q = 1.0 - err_2q_0 - err_2q_1
    if np.any(c_2q <= 0.05):
        raise ArithmeticError(f"2Q CZ probe contrast collapsed: min={float(c_2q.min()):.4f}")

    raw_log_1q = np.log(det / c_1q) / depth_1q
    log_1q = np.maximum(raw_log_1q, 0.0)
    e_long = float(extra_1q_per_2q_probe)
    L_long = np.log(det[tgt] / c_2q) - e_long * log_1q[tgt]
    single_log_2q = L_long / depth_2q

    c_2q_short: np.ndarray | None = None
    slope_log_2q: np.ndarray | None = None
    boundary_log_2q: np.ndarray | None = None
    eff1_log_2q: np.ndarray | None = None
    e_short = float(extra_1q_per_2q_short if extra_1q_per_2q_short is not None else 2.0)

    if has_short:
        assert depth_2q_short is not None
        err_s_0 = p1[4, tgt]
        err_s_1 = 1.0 - p1[5, tgt]
        c_2q_short = 1.0 - err_s_0 - err_s_1
        if np.any(c_2q_short <= 0.05):
            raise ArithmeticError(
                f"2Q short-depth CZ probe contrast collapsed: min={float(c_2q_short.min()):.4f}"
            )
        L_short = np.log(det[tgt] / c_2q_short) - e_short * log_1q[tgt]
        dd = float(depth_2q - depth_2q_short)
        slope_log_2q = (L_long - L_short) / dd
        boundary_log_2q = (depth_2q * L_short - depth_2q_short * L_long) / dd
        eff1_log_2q = boundary_log_2q + slope_log_2q

    if model == "single":
        w_short = 0.0
        w_long = 1.0 / depth_2q
        raw_log_2q = single_log_2q
    elif model == "slope":
        assert depth_2q_short is not None and slope_log_2q is not None
        dd = float(depth_2q - depth_2q_short)
        w_short = -1.0 / dd
        w_long = 1.0 / dd
        raw_log_2q = slope_log_2q
    else:
        assert depth_2q_short is not None and eff1_log_2q is not None
        dd = float(depth_2q - depth_2q_short)
        w_short = float(depth_2q - 1) / dd
        w_long = -float(depth_2q_short - 1) / dd
        raw_log_2q = eff1_log_2q

    log_2q = np.maximum(raw_log_2q, 0.0)
    log_inv = np.r_[log_1q, log_2q]

    # Exact Jacobian wrt [alpha_0..7, beta_0..7, err1q (16), err2q_long (8), (err2q_short (8))]
    n_loc = n + n // 2
    n0_1q, n1_1q, n0_2q, n1_2q = [float(x) for x in totals[:4]]
    var_parts = [
        np.column_stack(
            (
                np.maximum(err_1q_0 * (1.0 - err_1q_0), 0.25 / (n0_1q + 1.0)) / n0_1q,
                np.maximum(err_1q_1 * (1.0 - err_1q_1), 0.25 / (n1_1q + 1.0)) / n1_1q,
            )
        ).ravel(),
        np.column_stack(
            (
                np.maximum(err_2q_0 * (1.0 - err_2q_0), 0.25 / (n0_2q + 1.0)) / n0_2q,
                np.maximum(err_2q_1 * (1.0 - err_2q_1), 0.25 / (n1_2q + 1.0)) / n1_2q,
            )
        ).ravel(),
    ]
    if has_short:
        n0_s, n1_s = float(totals[4]), float(totals[5])
        var_parts.append(
            np.column_stack(
                (
                    np.maximum(err_s_0 * (1.0 - err_s_0), 0.25 / (n0_s + 1.0)) / n0_s,
                    np.maximum(err_s_1 * (1.0 - err_s_1), 0.25 / (n1_s + 1.0)) / n1_s,
                )
            ).ravel()
        )
    probe_vars = np.concatenate(var_parts)
    all_vars = np.r_[pvar_readout, probe_vars]
    jac = np.zeros((n_loc, len(all_vars)))
    for q in range(n):
        if raw_log_1q[q] > 0.0:
            jac[q, [q, q + n]] = -1.0 / (depth_1q * det[q])
            jac[q, 2 * n + 2 * q : 2 * n + 2 * q + 2] = 1.0 / (depth_1q * c_1q[q])
    for k, q in enumerate(tgt):
        row_idx = n + k
        if raw_log_2q[k] > 0.0:
            jac[row_idx, [q, q + n]] = -(w_short + w_long) / det[q]
            jac[row_idx, 2 * n + 2 * n + 2 * k : 2 * n + 2 * n + 2 * k + 2] = w_long / c_2q[k]
            if has_short and c_2q_short is not None and w_short != 0.0:
                short_off = 2 * n + 2 * n + n + 2 * k
                jac[row_idx, short_off : short_off + 2] = w_short / c_2q_short[k]
            if raw_log_1q[q] > 0.0:
                jac[row_idx] -= (w_short * e_short + w_long * e_long) * jac[q]

    spatial_gate_fit = GateFit(log_inv, jac, all_vars)

    # Compact 2-parameter summary GateFit for benchmarks.h2o_basis_constraints.build
    early_log = np.array([float(np.mean(log_1q)), float(np.mean(log_2q))], dtype=float)
    if not has_short:
        early_var = np.r_[
            pvar_readout,
            np.array(
                [
                    float(np.mean(probe_vars[0 : 2 * n : 2])) / n,
                    float(np.mean(probe_vars[1 : 2 * n : 2])) / n,
                    float(np.mean(probe_vars[2 * n :: 2])) / (n // 2),
                    float(np.mean(probe_vars[2 * n + 1 :: 2])) / (n // 2),
                ]
            ),
        ]
        early_jac = np.zeros((2, 2 * n + 4))
        early_jac[0, : 2 * n] = jac[:n, : 2 * n].mean(axis=0)
        early_jac[0, 2 * n : 2 * n + 2] = float(np.mean(1.0 / (depth_1q * c_1q)))
        early_jac[1, : 2 * n] = jac[n:, : 2 * n].mean(axis=0)
        early_jac[1, 2 * n + 2 : 2 * n + 4] = float(np.mean(1.0 / (depth_2q * c_2q)))
    else:
        mean_j2_probe = jac[n:, 2 * n :].mean(axis=0)
        var_2q_probe = float(np.sum((mean_j2_probe**2) * probe_vars))
        early_var = np.r_[
            pvar_readout,
            np.array(
                [
                    float(np.mean(probe_vars[0 : 2 * n : 2])) / n,
                    float(np.mean(probe_vars[1 : 2 * n : 2])) / n,
                    0.5 * var_2q_probe,
                    0.5 * var_2q_probe,
                ]
            ),
        ]
        early_jac = np.zeros((2, 2 * n + 4))
        early_jac[0, : 2 * n] = jac[:n, : 2 * n].mean(axis=0)
        early_jac[0, 2 * n : 2 * n + 2] = float(np.mean(1.0 / (depth_1q * c_1q)))
        early_jac[1, : 2 * n] = jac[n:, : 2 * n].mean(axis=0)
        early_jac[1, 2 * n + 2 : 2 * n + 4] = 1.0
    early_fit = GateFit(early_log, early_jac, early_var)

    return {
        "spatial_fit": spatial_gate_fit,
        "early_fit": early_fit,
        "depth_1q": int(depth_1q),
        "depth_2q": int(depth_2q),
        "depth_2q_short": int(depth_2q_short) if depth_2q_short is not None else None,
        "probe_2q_target": probe_2q_target,
        "probe_model": model,
        "extra_1q_per_2q_probe": e_long,
        "extra_1q_per_2q_short": e_short if has_short else None,
        "probe_shots": [int(x) for x in totals],
        "contrast_1q": c_1q.tolist(),
        "contrast_2q": c_2q.tolist(),
        "contrast_2q_short": c_2q_short.tolist() if c_2q_short is not None else None,
        "single_log_2q": single_log_2q.tolist(),
        "slope_log_2q": slope_log_2q.tolist() if slope_log_2q is not None else None,
        "boundary_log_2q": boundary_log_2q.tolist() if boundary_log_2q is not None else None,
        "eff1_log_2q": eff1_log_2q.tolist() if eff1_log_2q is not None else None,
        "raw_log_inverse": np.r_[raw_log_1q, raw_log_2q].tolist(),
        "clipped_log_inverse": log_inv.tolist(),
    }


def quantize_endpoint_chunks(
    planned_counts: np.ndarray,
    total_shots: int,
    chunk_shots: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize setting shot counts to integer multiples of ``chunk_shots`` (>= 1 chunk each)."""
    n_settings = len(planned_counts)
    total_chunks = max(n_settings, int(round(total_shots / chunk_shots)))
    extra = total_chunks - n_settings
    if extra == 0:
        chunks = np.ones(n_settings, dtype=np.int64)
    else:
        weights = np.maximum(np.asarray(planned_counts, dtype=float), 1.0)
        chunks = 1 + proportional(weights, extra)
    assert int(chunks.sum()) == total_chunks and int(chunks.min()) >= 1
    return chunks, chunks * int(chunk_shots)


def _local_view(x: np.ndarray, group: list[int], n: int) -> np.ndarray:
    axes = [0] + [q + 1 for q in range(n) if q not in group] + [q + 1 for q in group]
    return x.reshape((len(x),) + (2,) * n).transpose(axes).reshape(-1, 1 << len(group))


def _lift_oa(
    partials: list[tuple[list[int], np.ndarray]],
    oa_patterns: np.ndarray,
) -> np.ndarray:
    """Adjoint of strength-3 OA block marginalization into ``(M, 2^n)`` stratum frequencies."""
    m, n = oa_patterns.shape
    states = bits(n)
    grad = np.zeros((m, 1 << n), dtype=float)
    for group, deriv in partials:
        w = 1 << np.arange(len(group) - 1, -1, -1)
        ix = oa_patterns[:, group] @ w  # (M,)
        iy = states[:, group] @ w  # (2^n,)
        grad += deriv[iy[None, :], ix[:, None]] * (len(deriv) / m)
    return grad


def _register_variance(oa_hist: np.ndarray, grad: np.ndarray) -> float:
    sizes = oa_hist.sum(axis=1)
    p = oa_hist / sizes[:, None]
    z = grad - np.einsum("ij,ij->i", p, grad)[:, None]
    return float((np.einsum("ij,ij,ij->i", z, z, p) / sizes).sum())


def trex_cluster_variance(hist, pubs, tables, gradient):
    """Estimate endpoint variance from independent mask draws, including within-PUB noise.

    Each PUB is one uniform-shot mask draw. Repeat mask values are valid draws.
    The numerator and denominator share the same mask and the same shots.
    """
    grouped = [[] for _ in hist]
    for pub in pubs:
        g = pub["setting"]
        row = np.asarray(pub["unmasked_counts"])
        if not (0 <= g < len(hist) and 0 <= pub["mask_msb"] < hist.shape[1]):
            raise ValueError("invalid TREX setting or mask")
        if row.shape != hist[g].shape or row.dtype.kind not in "iu" or row.min() < 0:
            raise ValueError("invalid TREX PUB counts")
        grouped[g].append(row)
    variance = np.zeros(2)
    for g, draws in enumerate(grouped):
        if len(draws) < 2:
            raise ValueError("TREX requires at least two mask draws per setting")
        counts = np.stack(draws)
        size = counts.sum(axis=1)
        if (
            size.min() <= 0
            or size.min() != size.max()
            or not np.array_equal(counts.sum(0), hist[g])
        ):
            raise ValueError("inconsistent TREX PUB totals")
        means = counts @ np.stack([t[g] for t in tables], axis=1) / size[:, None]
        variance += np.var(np.column_stack((means @ gradient, means[:, 1])), axis=0, ddof=1) / len(
            draws
        )
    return variance


def score_arm_with_covariance(
    *,
    arm_name: str,
    bank: Any,
    endpoint_hist: np.ndarray,
    weights: list[np.ndarray],
    const: np.ndarray,
    shift: float,
    selected_energy: float,
    loc: list[np.ndarray],
    oa_patterns: np.ndarray,
    oa_hist: np.ndarray,
    cal_info: dict[str, Any],
    probe_info: dict[str, Any],
    trex_pubs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Score one mitigation arm with both shot-only and full calibration-propagated SE."""
    n = bank.n
    use_gates = arm_name not in ("raw", "no_gate")
    is_trex = arm_name == "trex"
    if arm_name == "raw":
        blocks_used: list[tuple[list[int], np.ndarray]] | None = None
    elif arm_name == "product":
        blocks_used = cal_info["sites"]
    elif arm_name in ("learned", "no_gate"):
        blocks_used = cal_info["learned"]
    elif is_trex:
        blocks_used = None
    else:
        raise ValueError(f"unknown arm {arm_name!r}")

    sfit: GateFit = probe_info["spatial_fit"]
    scaled = rescale(weights, loc, sfit.log_inverse) if use_gates else weights

    if arm_name == "raw":
        tables = bank.score_tables(scaled)
    elif is_trex:
        atten = cal_info["walsh_attenuation"]
        tables = bank.score_tables(scaled, lambda x: walsh(x / atten))
    else:
        assert blocks_used is not None
        base = bank.score_tables(scaled)
        tables = [apply(t, blocks_used, inverse=True) for t in base]

    (r, d), cov = estimate(endpoint_hist, tables, const)
    if not np.isfinite([r, d]).all() or d <= 0.05:
        return {
            "arm": arm_name,
            "resolved": False,
            "denominator": float(d) if np.isfinite(d) else None,
        }

    energy_ha = float(shift + r / d)
    grad_ratio = np.array([1.0 / d, -r / (d * d)])
    shot_var_ha2 = float(max(0.0, grad_ratio @ cov.sum(axis=2) @ grad_ratio))
    denom_se = float(math.sqrt(max(0.0, float(cov[1, 1].sum()))))

    se_scope = "fixed_randomizations"
    if is_trex and trex_pubs is not None:
        # Replace the pooled shot term. Adding the cluster estimate would double count.
        shot_var_ha2, denom_var = trex_cluster_variance(
            endpoint_hist, trex_pubs, tables, grad_ratio
        )
        denom_se = math.sqrt(denom_var)
        se_scope = "independent_endpoint_mask_pubs"

    # Calibration variance propagation (OA assignment register + gate refresh probes)
    reg_var_ha2 = 0.0
    probe_var_ha2 = 0.0
    if arm_name != "raw":
        p_end = endpoint_hist / endpoint_hist.sum(axis=1)[:, None]
        g_idx = np.repeat(np.arange(len(bank.masks)), bank.sizes)
        masks_flat = np.concatenate(bank.masks)
        signs_flat = np.concatenate(bank.sign)
        loc_flat = np.vstack(loc)
        scaled_flat = np.vstack(scaled)
        w_eff = (scaled_flat @ grad_ratio) * signs_flat

        if is_trex:
            atten = cal_info["walsh_attenuation"]
            means = walsh(p_end) / atten
            moments_flat = means[g_idx, masks_flat] * w_eff
            dalpha = -np.bincount(masks_flat, weights=moments_flat, minlength=len(atten)) / atten
            labels = oa_patterns @ (1 << np.arange(n - 1, -1, -1))
            oa_grad = walsh(dalpha[None])[0, labels[:, None] ^ np.arange(1 << n)] / len(oa_patterns)
        else:
            assert blocks_used is not None
            # Dual score table for the scalar ratio gradient
            score_mat = tables[0] * grad_ratio[0] + tables[1] * grad_ratio[1]
            # Exact inverse-channel means on the endpoint histograms:
            # E[(-1)^<m, x>] = sum_y p_end[g, y] * (apply(walsh(e_m), blocks, inverse=True))[y]
            inv_id = apply(np.eye(1 << n), blocks_used, inverse=True)
            cal_probs = p_end @ inv_id.T
            cal_walsh = walsh(cal_probs)
            moments_flat = cal_walsh[g_idx, masks_flat] * w_eff

            partials = []
            for group, mat in blocks_used:
                u = _local_view(p_end, group, n)
                v = _local_view(score_mat, group, n)
                partials.append((group, -(v.T @ u) @ np.linalg.inv(mat).T))
            oa_grad = _lift_oa(partials, oa_patterns)

        if use_gates:
            # Propagate gate-probe dependence on BOTH the assignment marginals and probe errors.
            sens = (moments_flat @ loc_flat) @ sfit.gradient
            gate_mats = [([q], np.array([[0.0, sens[n + q]], [sens[q], 0.0]])) for q in range(n)]
            oa_grad = oa_grad + _lift_oa(gate_mats, oa_patterns)
            probe_sens = sens[2 * n :]
            probe_var_ha2 = float(np.sum((probe_sens**2) * sfit.variances[2 * n :]))

        reg_var_ha2 = _register_variance(oa_hist, oa_grad)

    total_var_ha2 = shot_var_ha2 + reg_var_ha2 + probe_var_ha2
    shot_se_mha = 1000.0 * math.sqrt(shot_var_ha2)
    reg_se_mha = 1000.0 * math.sqrt(max(0.0, reg_var_ha2))
    probe_se_mha = 1000.0 * math.sqrt(max(0.0, probe_var_ha2))
    total_se_mha = 1000.0 * math.sqrt(max(0.0, total_var_ha2))
    err_root_mha = 1000.0 * (energy_ha - bank.root)
    err_sel_mha = 1000.0 * (energy_ha - selected_energy)
    err_fci_mha = 1000.0 * (energy_ha - bank.b["record"]["exact_ground"])

    return {
        "arm": arm_name,
        "resolved": True,
        "energy_ha": energy_ha,
        "error_vs_bank_root_mha": err_root_mha,
        "error_vs_selected_mha": err_sel_mha,
        "error_vs_exact_ground_mha": err_fci_mha,
        "denominator": float(d),
        "denominator_relative_se": denom_se / float(d),
        "se_scope": se_scope,
        "shot_se_mha": shot_se_mha,
        "register_cal_se_mha": reg_se_mha,
        "probe_cal_se_mha": probe_se_mha,
        "total_se_mha": total_se_mha,
        "ci95_vs_bank_root_mha": [
            err_root_mha - 1.959964 * total_se_mha,
            err_root_mha + 1.959964 * total_se_mha,
        ],
        "covers_bank_root_95": abs(err_root_mha) <= 1.959964 * total_se_mha,
        "covers_selected_95": abs(err_sel_mha) <= 1.959964 * total_se_mha,
    }


def validate_with_clifford_qc_package(
    bank: Any,
    oa_hist: np.ndarray,
    pilot_hist: np.ndarray,
    endpoint_hist: np.ndarray,
    reference_label: str,
) -> dict[str, Any]:
    """Run ``clifford_qc``'s strict package-level validation and product-readout diagnostics."""
    zero_hist = row_to_msb_dict(oa_hist[0], N_QUBITS)
    one_hist = row_to_msb_dict(oa_hist[16], N_QUBITS)
    prod_diag = diagnose_product_calibration(zero_hist, one_hist, delta=0.05)
    settings = tuple(bank.b["settings"])

    def make_batch(hist: np.ndarray, ref_id: str) -> MeasurementBatch:
        groups = []
        word_shots: dict[int, int] = {}
        plus_counts: dict[int, int] = {}
        for g_idx, setting in enumerate(settings):
            row = hist[g_idx]
            shots = int(row.sum())
            if shots == 0:
                continue
            hdict = row_to_msb_dict(row, N_QUBITS)
            group = GroupSample(
                support=tuple(range(N_QUBITS)),
                basis=(),
                hist=hdict,
                shots=shots,
                word_codes=setting.assigned_word_codes,
                setting_key=setting.key,
                readouts=dict(setting.readouts),
            )
            groups.append(group)
            for code in group.word_codes:
                sign, positions = group.readouts[code]
                word_shots[code] = shots
                plus_counts[code] = sum(
                    cnt
                    for bits_str, cnt in hdict.items()
                    if sign * ((-1) ** sum(bits_str[p] == "1" for p in positions)) == 1
                )
        return MeasurementBatch(
            n=N_QUBITS,
            shots=word_shots,
            plus_counts=plus_counts,
            circuits=len(groups),
            groups=tuple(groups),
            state_key=ref_id,
        )

    def draw_from(hist: np.ndarray):
        def _draw(req_settings, req_counts, seed, ref_id):
            del req_settings, req_counts, seed
            return make_batch(hist, ref_id)

        return _draw

    pilot_counts = tuple(int(x) for x in pilot_hist.sum(axis=1))
    end_counts = tuple(int(x) for x in endpoint_hist.sum(axis=1))
    ref_pilot = PreparedSampledReference(N_QUBITS, reference_label, draw_from(pilot_hist))
    obs_pilot = ref_pilot.sample(settings, pilot_counts, seed=101)
    ref_end = PreparedSampledReference(N_QUBITS, reference_label, draw_from(endpoint_hist))
    obs_end = ref_end.sample(settings, end_counts, seed=202)

    pkg_cal = ReadoutCalibration.from_histograms(
        ref_end.metadata.identity,
        seed=1,
        zero_hist=zero_hist,
        one_hist=one_hist,
        require_product=False,
    )
    moments_end = readout_moments(settings, obs_end, pkg_cal, include_overlaps=True)
    return {
        "reference_identity": ref_end.metadata.identity,
        "pilot_observation_identity": obs_pilot.identity,
        "endpoint_observation_identity": obs_end.identity,
        "calibration_identity": pkg_cal.identity,
        "product_calibration_diagnostic": {
            "compatible": bool(prod_diag["compatible"]),
            "flagged_pairs": [list(p) for p in prod_diag["flagged_pairs"]],
            "max_absolute_pair_covariance": float(prod_diag["max_absolute_pair_covariance"]),
            "delta": float(prod_diag["delta"]),
        },
        "two_circuit_alpha": pkg_cal.alpha.tolist(),
        "two_circuit_beta": pkg_cal.beta.tolist(),
        "two_circuit_determinants": pkg_cal.determinants.tolist(),
        "validated_pilot_shots": int(sum(pilot_counts)),
        "validated_endpoint_shots": int(moments_end.shots),
        "validated_groups": len(moments_end.groups),
    }


def score_full_epoch(
    *,
    bank: Any,
    oa_patterns: np.ndarray,
    oa_hist: np.ndarray,
    probe_hist: np.ndarray,
    pilot_hist: np.ndarray,
    endpoint_hist: np.ndarray,
    trex_hist: np.ndarray | None,
    depth_1q: int,
    depth_2q: int,
    cov_threshold: float,
    endpoint_target_shots: int,
    reference_label: str,
    trex_pubs: list[dict[str, Any]] | None = None,
    count_virtual_phase: bool = False,
    extra_1q_per_2q_probe: float = 2.0,
    depth_2q_short: int | None = None,
    extra_1q_per_2q_short: float | None = None,
    probe_2q_target: str = "even",
    probe_model: str = "auto",
    planning_probe_model: str | None = None,
) -> dict[str, Any]:
    """Run complete ``clifford_qc`` + 5-arm BeH2 scoring from raw ``q0``-MSB histograms."""
    hf_check_pilot = assert_hf_endianness(pilot_hist[1])
    hf_check_endpoint = assert_hf_endianness(endpoint_hist[1])

    cal_info = fit_oa_register(oa_patterns, oa_hist, cov_threshold=cov_threshold)

    def fit_model(model: str):
        return fit_spatial_probes(
            cal_info,
            probe_hist,
            depth_1q,
            depth_2q,
            depth_2q_short=depth_2q_short,
            extra_1q_per_2q_probe=extra_1q_per_2q_probe,
            extra_1q_per_2q_short=extra_1q_per_2q_short,
            probe_2q_target=probe_2q_target,
            probe_model=model,
        )

    # The planning fit determines the weights, even when replay changes the correction.
    probe_info = fit_model(probe_model)
    plan_info = (
        probe_info
        if planning_probe_model in (None, probe_model)
        else fit_model(planning_probe_model)
    )
    gates = [s.clifford.gates for s in bank.b["settings"]]
    loc = [
        physical_location_hits(g, m, bank.n, count_virtual_phase=count_virtual_phase)
        for g, m in zip(gates, bank.masks, strict=True)
    ]
    sector = restrictions(bank.words, bank.n, blocks(bank.n)[:1])

    # Pilot direction selection & sector-constrained endpoint weights
    v, shift = directions(bank, pilot_hist, cal_info["cal"], sector)[-1]
    selected_energy = float(bank.exact(v))
    target, const = bank.target(v, shift)
    initial = uniform(int(endpoint_target_shots), len(loc))
    _, (weights, planned_counts), record = build(
        bank,
        sector,
        pilot_hist,
        cal_info["cal"],
        plan_info["early_fit"],
        loc,
        target,
        const,
        initial,
        sectors=blocks(bank.n)[:1],
    )

    arms: dict[str, Any] = {}
    for arm_name in ("raw", "product", "learned", "no_gate"):
        arms[arm_name] = score_arm_with_covariance(
            arm_name=arm_name,
            bank=bank,
            endpoint_hist=endpoint_hist,
            weights=weights,
            const=const,
            shift=shift,
            selected_energy=selected_energy,
            loc=loc,
            oa_patterns=oa_patterns,
            oa_hist=oa_hist,
            cal_info=cal_info,
            probe_info=probe_info,
        )
    if trex_hist is not None:
        arms["trex"] = score_arm_with_covariance(
            arm_name="trex",
            trex_pubs=trex_pubs,
            bank=bank,
            endpoint_hist=trex_hist,
            weights=weights,
            const=const,
            shift=shift,
            selected_energy=selected_energy,
            loc=loc,
            oa_patterns=oa_patterns,
            oa_hist=oa_hist,
            cal_info=cal_info,
            probe_info=probe_info,
        )

    probe_model_comparison: dict[str, Any] | None = None
    if probe_hist.shape[0] == 6 and depth_2q_short is not None:
        probe_model_comparison = {}
        for m_name in ("single", "slope", "eff1"):
            m_probe = fit_model(m_name)
            m_arms: dict[str, Any] = {}
            for a_name, h_use in (
                ("product", endpoint_hist),
                *([("trex", trex_hist)] if trex_hist is not None else []),
            ):
                m_arms[a_name] = score_arm_with_covariance(
                    arm_name=a_name,
                    trex_pubs=trex_pubs,
                    bank=bank,
                    endpoint_hist=h_use,
                    weights=weights,
                    const=const,
                    shift=shift,
                    selected_energy=selected_energy,
                    loc=loc,
                    oa_patterns=oa_patterns,
                    oa_hist=oa_hist,
                    cal_info=cal_info,
                    probe_info=m_probe,
                )
            probe_model_comparison[m_name] = {
                "clipped_log_2q": m_probe["clipped_log_inverse"][N_QUBITS:],
                "arms": m_arms,
            }

    pkg_validation = validate_with_clifford_qc_package(
        bank, oa_hist, pilot_hist, endpoint_hist, reference_label
    )

    spatial_probes_out: dict[str, Any] = {
        "depth_1q": probe_info["depth_1q"],
        "depth_2q": probe_info["depth_2q"],
        "depth_2q_short": probe_info["depth_2q_short"],
        "probe_2q_target": probe_info["probe_2q_target"],
        "probe_model": probe_info["probe_model"],
        "probe_shots": probe_info["probe_shots"],
        "contrast_1q": probe_info["contrast_1q"],
        "contrast_2q": probe_info["contrast_2q"],
        "contrast_2q_short": probe_info["contrast_2q_short"],
        "single_log_2q": probe_info["single_log_2q"],
        "slope_log_2q": probe_info["slope_log_2q"],
        "boundary_log_2q": probe_info["boundary_log_2q"],
        "eff1_log_2q": probe_info["eff1_log_2q"],
        "raw_log_inverse": probe_info["raw_log_inverse"],
        "clipped_log_inverse": probe_info["clipped_log_inverse"],
    }

    return {
        "targets": {
            "bank_root_ha": float(bank.root),
            "exact_ground_ha": float(bank.b["record"]["exact_ground"]),
            "hf_energy_ha": float(bank.exact(np.array([1.0, 0.0, 0.0, 0.0, 0.0]))),
            "selected_energy_ha": selected_energy,
            "selection_error_mha": 1000.0 * (selected_energy - float(bank.root)),
            "bank_truncation_error_mha": 1000.0
            * (float(bank.root) - float(bank.b["record"]["exact_ground"])),
        },
        "hf_endianness_check": {
            "pilot": hf_check_pilot,
            "endpoint": hf_check_endpoint,
        },
        "oa_calibration": {
            "rows": int(len(oa_patterns)),
            "total_shots": int(oa_hist.sum()),
            "cov_threshold": float(cov_threshold),
            "discovered_groups": cal_info["groups"],
            "discovered_edges": cal_info["edges"],
            "max_pair_covariance": cal_info["max_pair_covariance"],
            "alpha": cal_info["alpha"].tolist(),
            "beta": cal_info["beta"].tolist(),
            "determinants": cal_info["determinants"].tolist(),
            "walsh_min": float(cal_info["walsh_attenuation"].min()),
        },
        "spatial_probes": spatial_probes_out,
        "probe_model_comparison": probe_model_comparison,
        "pilot_plan": {
            "probe_model": plan_info["probe_model"],
            "weights_sha256": array_digest(np.vstack(weights)),
            "ritz_vector": [float(x) for x in np.real(v)],
            "shift_ha": float(shift),
            "max_sector_constraint_defect": float(record["max_matrix_error"]),
            "planned_counts": [int(x) for x in planned_counts],
            "actual_endpoint_counts": [int(x) for x in endpoint_hist.sum(axis=1)],
        },
        "clifford_qc_package": pkg_validation,
        "arms": arms,
    }


# ---------------------------------------------------------------------------
# Backend connectors & orchestration modes
# ---------------------------------------------------------------------------


def load_fake_backend(name: str) -> Any:
    from qiskit_ibm_runtime import fake_provider

    cls = getattr(fake_provider, name, None)
    if cls is None:
        available = sorted(
            attr
            for attr in dir(fake_provider)
            if attr.startswith("Fake")
            and ("Kingston" in attr or "Fez" in attr or "Marrakesh" in attr)
        )
        raise ValueError(f"unknown fake backend {name!r}; Heron options include {available}")
    return cls()


def connect_live_backend(
    *,
    channel: str,
    instance: str | None,
    backend_name: str | None,
    token: str | None,
) -> tuple[Any, Any]:
    from qiskit_ibm_runtime import QiskitRuntimeService

    kwargs: dict[str, Any] = {"channel": channel}
    if token:
        kwargs["token"] = token
    if instance:
        kwargs["instance"] = instance
    service = QiskitRuntimeService(**kwargs)
    if backend_name:
        backend = service.backend(backend_name)
    else:
        backend = service.least_busy(operational=True, simulator=False, min_num_qubits=N_QUBITS)
    return service, backend


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _audit_to_dict(a: TranspileAudit) -> dict[str, Any]:
    return {
        "label": a.label,
        "logical_cz": a.logical_cz,
        "isa_cz": a.isa_cz,
        "swap_count": a.swap_count,
        "fractional_gates": list(a.fractional_gates),
        "ops": a.ops,
        "depth": a.depth,
        "depth_2q": a.depth_2q,
        "physical_edges": [list(e) for e in a.physical_edges],
        "per_shot_seconds": a.per_shot_seconds,
    }


def _stage_to_dict(s: StageExecution) -> dict[str, Any]:
    return {
        "stage": s.stage,
        "mode": s.mode,
        "backend_name": s.backend_name,
        "job_ids": list(s.job_ids),
        "n_circuits": s.n_circuits,
        "shots_per_circuit": s.shots_per_circuit,
        "total_shots": s.total_shots,
        "estimated_seconds": s.estimated_seconds,
        "estimated_ru": s.estimated_seconds / 60.0,
        "actual_seconds": s.actual_seconds,
        "actual_ru": s.actual_ru,
        "wall_seconds": s.wall_seconds,
        "started_utc": s.started_utc,
        "finished_utc": s.finished_utc,
    }


def _stage_from_dict(d: dict[str, Any]) -> StageExecution:
    return StageExecution(
        stage=str(d["stage"]),
        mode=str(d["mode"]),
        backend_name=str(d["backend_name"]),
        job_ids=tuple(str(x) for x in d["job_ids"]),
        n_circuits=int(d["n_circuits"]),
        shots_per_circuit=int(d["shots_per_circuit"]),
        total_shots=int(d["total_shots"]),
        estimated_seconds=float(d["estimated_seconds"]),
        actual_seconds=float(d["actual_seconds"]) if d.get("actual_seconds") is not None else None,
        actual_ru=float(d["actual_ru"]) if d.get("actual_ru") is not None else None,
        wall_seconds=float(d["wall_seconds"]),
        started_utc=str(d["started_utc"]),
        finished_utc=str(d["finished_utc"]),
    )


def checkpoint_context(snapshot, manifest_sha, args, live):
    """Bind calibration and pilot data to the ordered physical patch and experiment."""
    return dict(
        schema=2,
        live=live,
        backend=snapshot["backend_name"],
        layout=snapshot["layout"],
        calibration_time=snapshot["last_update_date"],
        snapshot_sha256=sha256_bytes(json.dumps(snapshot, sort_keys=True).encode()),
        manifest_sha256=manifest_sha,
        seed=args.seed,
        optimization_level=args.optimization_level,
        enable_dd=args.enable_dd,
        cal_shots=args.cal_shots,
        pilot_shots=args.pilot_shots,
        oa_sha256=array_digest(oa32_inputs(N_QUBITS)),
    )


def checkpoint(context, meta, key, hist, oa_job_ids):
    return {
        "context": context,
        "oa_job_ids": list(oa_job_ids),
        "meta": _stage_to_dict(meta),
        "hist_sha256": array_digest(hist),
        key: hist.tolist(),
    }


def load_checkpoints(oa_path, pilot_path, context):
    """Reject incomplete or incompatible records before opening a batch or spending RUs."""
    if not context["live"] or not context["calibration_time"]:
        raise ValueError("cannot verify live calibration timestamp for resume")
    loaded = []
    for path, stage, key, shots in (
        (oa_path, "oa32_calibration", "oa_hist", context["cal_shots"]),
        (pilot_path, "pilot", "pilot_hist", context["pilot_shots"]),
    ):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("context") != context:
            raise ValueError(f"{path}: missing or incompatible checkpoint provenance")
        meta = _stage_from_dict(data["meta"])
        hist = np.asarray(data[key])
        if (
            meta.backend_name != context["backend"]
            or meta.stage != stage
            or not meta.job_ids
            or meta.n_circuits != 32
            or meta.shots_per_circuit != shots
            or meta.total_shots != 32 * shots
            or hist.shape != (32, 256)
            or hist.dtype.kind not in "iu"
            or hist.min() < 0
            or not np.all(hist.sum(1) == shots)
            or data.get("hist_sha256") != array_digest(hist.astype(np.int64))
        ):
            raise ValueError(f"{path}: invalid checkpoint metadata or counts")
        if not loaded:
            oa_ids = list(meta.job_ids)
        if data.get("oa_job_ids") != oa_ids:
            raise ValueError(f"{path}: pilot and calibration come from different acquisitions")
        loaded.append((hist.astype(np.int64), meta))
    assert_hf_endianness(loaded[1][0][1])
    return loaded


def run_epoch(
    *,
    backend: Any,
    live: bool,
    args: argparse.Namespace,
    output_dir: Path,
    manifest: dict[str, Any],
    manifest_sha: str,
    bank: Any,
) -> dict[str, Any]:
    """Execute one complete BeH2 calibration + pilot + endpoint (+ optional TREX) epoch."""
    if args.enable_gate_twirling:
        raise ValueError(
            "Runtime twirling.enable_gates=True has a 0-CZ zero-fill bug on qiskit-ibm-runtime "
            "0.52.1; use the built-in software CZ Pauli twirling (--software-pauli-twirl, default on)."
        )
    if args.probe_model in ("eff1", "slope") and args.probe_depth_2q_short is None:
        raise ValueError("two-depth fit requires --probe-depth-2q-short")
    if live and args.synthetic_correlated_readout:
        raise ValueError("synthetic correlated readout is only for offline runs")
    if args.include_trex and (
        args.trex_masks_per_chunk < 2 or args.shot_chunk % args.trex_masks_per_chunk
    ):
        raise ValueError("TREX needs at least two masks per chunk dividing the shot count")
    explicit_layout = [int(x.strip()) for x in args.layout.split(",")] if args.layout else None
    layout = select_four_pair_layout(backend, explicit_layout, layout_mode=args.layout_mode)
    snapshot = capture_backend_snapshot(backend, layout)

    resume_oa_path = output_dir / "raw_stage1_oa32.json"
    resume_pilot_path = output_dir / "raw_stage3_pilot.json"
    resuming = bool(getattr(args, "resume_oa_pilot", False)) and live
    if resuming and not (resume_oa_path.exists() and resume_pilot_path.exists()):
        raise FileNotFoundError(
            f"--resume-oa-pilot requires existing {resume_oa_path} and {resume_pilot_path}"
        )

    context = checkpoint_context(snapshot, manifest_sha, args, live)
    if resuming:
        (oa_hist, meta_oa), (pilot_hist, meta_pilot) = load_checkpoints(
            resume_oa_path, resume_pilot_path, context
        )

    # 1. Build logical circuits and transpile with strict zero-SWAP / exact-CZ audit
    oa_patterns = oa32_inputs(N_QUBITS)
    oa_logical = build_basis_prep_circuits(oa_patterns, prefix="oa32")
    oa_isa, oa_audits = transpile_and_enforce_zero_swap(
        oa_logical,
        [0] * len(oa_logical),
        backend,
        layout,
        snapshot,
        optimization_level=args.optimization_level,
        seed_transpiler=args.seed,
    )

    if args.probe_shots % args.probe_twirls != 0:
        raise ValueError("--probe-shots must be divisible by --probe-twirls")
    probe_shots_per_pub = args.probe_shots // args.probe_twirls
    depth_2q_short = getattr(args, "probe_depth_2q_short", None)
    probe_2q_target = getattr(args, "probe_2q_target", "odd")
    probe_model = getattr(args, "probe_model", "auto")
    probe_logical, probe_cz, probe_row_idx, extra_1q_info = build_probe_circuits(
        args.probe_depth_1q,
        args.probe_depth_2q,
        depth_2q_short=depth_2q_short,
        probe_2q_target=probe_2q_target,
        twirl_2q_instances=args.probe_twirls,
        seed=args.seed,
    )
    extra_1q_long = float(extra_1q_info["long"])
    extra_1q_short = float(extra_1q_info["short"]) if extra_1q_info["short"] is not None else None
    n_probe_rows = 6 if depth_2q_short is not None else 4
    probe_min_sx = [N_QUBITS * args.probe_depth_1q, N_QUBITS * args.probe_depth_1q] + [0] * (
        len(probe_logical) - 2
    )
    probe_isa, probe_audits = transpile_and_enforce_zero_swap(
        probe_logical,
        probe_cz,
        backend,
        layout,
        snapshot,
        optimization_level=args.optimization_level,
        seed_transpiler=args.seed,
        min_sx_counts=probe_min_sx,
    )
    # Pack 1Q probes (repeated probe_twirls times) + 2Q twirled probes into uniform-shot jobs
    probe_pubs: list[Any] = []
    probe_pub_audits: list[TranspileAudit] = []
    probe_pub_rows: list[int] = []
    for idx in (0, 1):
        for _ in range(args.probe_twirls):
            probe_pubs.append(probe_isa[idx])
            probe_pub_audits.append(probe_audits[idx])
            probe_pub_rows.append(probe_row_idx[idx])
    for idx in range(2, len(probe_isa)):
        probe_pubs.append(probe_isa[idx])
        probe_pub_audits.append(probe_audits[idx])
        probe_pub_rows.append(probe_row_idx[idx])

    setting_logical = build_setting_circuits(manifest)
    setting_cz = [sum(1 for g, _ in s["gates"] if g == "CZ") for s in manifest["settings"]]
    setting_isa, setting_audits = transpile_and_enforce_zero_swap(
        setting_logical,
        setting_cz,
        backend,
        layout,
        snapshot,
        optimization_level=args.optimization_level,
        seed_transpiler=args.seed,
    )

    # Pre-flight RU estimate across stages that will actually submit on QPU
    mean_setting_per_shot = float(np.mean([a.per_shot_seconds for a in setting_audits]))

    def stage_time(audits, shots):
        return job_overhead_seconds(len(audits), args.max_pubs_per_job) + sum(
            a.per_shot_seconds * shots for a in audits
        )

    est_oa_s = 0.0 if resuming else stage_time(oa_audits, args.cal_shots)
    est_probe_s = stage_time(probe_pub_audits, probe_shots_per_pub)
    est_pilot_s = 0.0 if resuming else stage_time(setting_audits, args.pilot_shots)
    est_end_chunks = max(len(setting_audits), int(round(args.endpoint_shots / args.shot_chunk)))
    endpoint_runtime = est_end_chunks * args.shot_chunk * mean_setting_per_shot
    est_end_s = job_overhead_seconds(est_end_chunks, args.max_pubs_per_job) + endpoint_runtime
    est_trex_s = 0.0
    if args.include_trex:
        trex_pubs = est_end_chunks * args.trex_masks_per_chunk
        est_trex_s = job_overhead_seconds(trex_pubs, args.max_pubs_per_job) + endpoint_runtime
    est_total_s = est_oa_s + est_probe_s + est_pilot_s + est_end_s + est_trex_s
    est_total_ru = est_total_s / 60.0

    if live and est_total_ru > args.max_estimated_ru:
        raise RuntimeError(
            f"estimated QPU usage {est_total_ru:.2f} RUs ({est_total_s:.1f} s) exceeds "
            f"--max-estimated-ru={args.max_estimated_ru:.2f}; lower shot budgets or raise the cap"
        )

    stages_meta: list[StageExecution] = []
    trex_hist: np.ndarray | None = None
    trex_masks_record: list[dict[str, Any]] = []
    trex_pub_records = []
    use_sw_twirl = bool(getattr(args, "software_pauli_twirl", True))

    with OpenPlanExecutor(
        backend=backend,
        snapshot=snapshot,
        layout=layout,
        live=live,
        execution_mode=args.execution_mode,
        sim_mode=args.sim_mode,
        seed=args.seed,
        max_pubs_per_job=args.max_pubs_per_job,
        enable_gate_twirling=False,
        enable_dd=args.enable_dd,
        synthetic_correlated_readout=args.synthetic_correlated_readout,
    ) as runner:
        sampler_opts = runner.sampler_options_record()
        sampler_opts["software_pauli_twirl_cz"] = use_sw_twirl
        sampler_opts["probe_twirl_2q_instances"] = int(args.probe_twirls)

        # Stage 1: OA-32 assignment register
        if resuming:
            stages_meta.append(meta_oa)
            print(
                f"[stage 1/5] oa32_calibration RESUMED from checkpoint: {meta_oa.total_shots:,} "
                f"shots, jobs={list(meta_oa.job_ids)}, ru={meta_oa.actual_ru}",
                flush=True,
            )
        else:
            oa_hist, meta_oa = runner.run_uniform(
                "oa32_calibration", oa_isa, oa_audits, args.cal_shots
            )
            stages_meta.append(meta_oa)
            _save_json(
                resume_oa_path,
                checkpoint(context, meta_oa, "oa_hist", oa_hist, meta_oa.job_ids),
            )
            print(
                f"[stage 1/5] oa32_calibration done: {meta_oa.total_shots:,} shots, "
                f"jobs={list(meta_oa.job_ids)}, ru={meta_oa.actual_ru}, "
                f"wall={meta_oa.wall_seconds:.1f}s",
                flush=True,
            )

        # Stage 2: Spatial gate attenuation probes (software Pauli-twirled CZ)
        probe_raw_rows, meta_probe = runner.run_uniform(
            "spatial_probes", probe_pubs, probe_pub_audits, probe_shots_per_pub
        )
        stages_meta.append(meta_probe)
        probe_hist = np.zeros((n_probe_rows, 1 << N_QUBITS), dtype=np.int64)
        for row, p_row in zip(probe_raw_rows, probe_pub_rows, strict=True):
            probe_hist[p_row] += row
        _save_json(
            output_dir / "raw_stage2_probes.json",
            {
                "meta": _stage_to_dict(meta_probe),
                "probe_twirls": int(args.probe_twirls),
                "depth_2q_short": depth_2q_short,
                "probe_2q_target": probe_2q_target,
                "extra_1q_per_2q_probe": extra_1q_long,
                "extra_1q_per_2q_short": extra_1q_short,
                "probe_hist": probe_hist.tolist(),
            },
        )
        print(
            f"[stage 2/5] spatial_probes (twirled CZ, {n_probe_rows} rows) done: "
            f"{meta_probe.total_shots:,} shots, jobs={list(meta_probe.job_ids)}, "
            f"ru={meta_probe.actual_ru}, wall={meta_probe.wall_seconds:.1f}s",
            flush=True,
        )

        # Stage 3: Complete-bank pilot (32 settings, uniform shots)
        if resuming:
            stages_meta.append(meta_pilot)
            print(
                f"[stage 3/5] pilot RESUMED from checkpoint: {meta_pilot.total_shots:,} shots, "
                f"jobs={list(meta_pilot.job_ids)}, ru={meta_pilot.actual_ru}",
                flush=True,
            )
        else:
            pilot_hist, meta_pilot = runner.run_uniform(
                "pilot", setting_isa, setting_audits, args.pilot_shots
            )
            stages_meta.append(meta_pilot)
            _save_json(
                resume_pilot_path,
                checkpoint(context, meta_pilot, "pilot_hist", pilot_hist, meta_oa.job_ids),
            )
            print(
                f"[stage 3/5] pilot done: {meta_pilot.total_shots:,} shots, "
                f"jobs={list(meta_pilot.job_ids)}, ru={meta_pilot.actual_ru}, "
                f"wall={meta_pilot.wall_seconds:.1f}s",
                flush=True,
            )

        # Plan endpoint weights & Open Plan quantized shot chunks from Stage 1-3 data
        assert_hf_endianness(pilot_hist[1])
        cal_info = fit_oa_register(oa_patterns, oa_hist, cov_threshold=args.cov_threshold)
        probe_info = fit_spatial_probes(
            cal_info,
            probe_hist,
            args.probe_depth_1q,
            args.probe_depth_2q,
            depth_2q_short=depth_2q_short,
            extra_1q_per_2q_probe=extra_1q_long,
            extra_1q_per_2q_short=extra_1q_short,
            probe_2q_target=probe_2q_target,
            probe_model=probe_model,
        )
        short_str = (
            f", 2Q short(d={depth_2q_short})={[round(x, 4) for x in probe_info['contrast_2q_short']]}"
            if probe_info["contrast_2q_short"] is not None
            else ""
        )
        print(
            f"[plan] 1Q contrast min={min(probe_info['contrast_1q']):.4f}, "
            f"2Q long(d={args.probe_depth_2q})={[round(x, 4) for x in probe_info['contrast_2q']]}"
            f"{short_str} (model={probe_info['probe_model']})",
            flush=True,
        )
        gates = [s.clifford.gates for s in bank.b["settings"]]
        loc = [
            physical_location_hits(g, m, bank.n, count_virtual_phase=args.count_virtual_phase)
            for g, m in zip(gates, bank.masks, strict=True)
        ]
        sector = restrictions(bank.words, bank.n, blocks(bank.n)[:1])
        v, shift = directions(bank, pilot_hist, cal_info["cal"], sector)[-1]
        target, const = bank.target(v, shift)
        _, (_, planned_counts), _ = build(
            bank,
            sector,
            pilot_hist,
            cal_info["cal"],
            probe_info["early_fit"],
            loc,
            target,
            const,
            uniform(args.endpoint_shots, len(loc)),
            sectors=blocks(bank.n)[:1],
        )
        chunk_counts, quantized_shots = quantize_endpoint_chunks(
            planned_counts, args.endpoint_shots, args.shot_chunk
        )

        # Stage 4: Unmasked endpoint (uniform shots = args.shot_chunk per PUB, software CZ twirl)
        end_pub_setting: list[int] = []
        if use_sw_twirl:
            end_twirl_rng = np.random.default_rng(args.seed + 701)
            end_logical = []
            end_cz_expected = []
            for g_idx, n_chunks in enumerate(chunk_counts):
                for c_idx in range(int(n_chunks)):
                    end_logical.append(
                        build_setting_circuit(
                            manifest["settings"][g_idx],
                            name=f"beh2_end_s{g_idx:02d}_c{c_idx:02d}",
                            twirl_rng=end_twirl_rng if setting_cz[g_idx] > 0 else None,
                        )
                    )
                    end_cz_expected.append(setting_cz[g_idx])
                    end_pub_setting.append(g_idx)
            end_pubs, end_pub_audits = transpile_and_enforce_zero_swap(
                end_logical,
                end_cz_expected,
                backend,
                layout,
                snapshot,
                optimization_level=args.optimization_level,
                seed_transpiler=args.seed,
            )
        else:
            end_pubs = []
            end_pub_audits = []
            for g_idx, n_chunks in enumerate(chunk_counts):
                for _ in range(int(n_chunks)):
                    end_pubs.append(setting_isa[g_idx])
                    end_pub_audits.append(setting_audits[g_idx])
                    end_pub_setting.append(g_idx)

        end_raw_rows, meta_end = runner.run_uniform(
            "endpoint_unmasked", end_pubs, end_pub_audits, args.shot_chunk
        )
        stages_meta.append(meta_end)
        endpoint_hist = np.zeros((32, 1 << N_QUBITS), dtype=np.int64)
        for row, g_idx in zip(end_raw_rows, end_pub_setting, strict=True):
            endpoint_hist[g_idx] += row
        assert np.array_equal(endpoint_hist.sum(axis=1), quantized_shots)
        _save_json(
            output_dir / "raw_stage4_endpoint.json",
            {
                "meta": _stage_to_dict(meta_end),
                "chunk_counts": chunk_counts.tolist(),
                "endpoint_hist": endpoint_hist.tolist(),
            },
        )
        print(
            f"[stage 4/5] endpoint_unmasked done: {meta_end.total_shots:,} shots, "
            f"jobs={list(meta_end.job_ids)}, ru={meta_end.actual_ru}, "
            f"wall={meta_end.wall_seconds:.1f}s",
            flush=True,
        )

        # Stage 5 (optional): Paired TREX endpoint with software-tracked X masks (+ CZ twirl)
        if args.include_trex:
            shots_per_mask = args.shot_chunk // args.trex_masks_per_chunk
            mask_rng = np.random.default_rng(args.seed + 991)
            trex_twirl_rng = np.random.default_rng(args.seed + 1103) if use_sw_twirl else None
            trex_logical = []
            trex_cz = []
            trex_meta_rows: list[tuple[int, int]] = []
            for g_idx, n_chunks in enumerate(chunk_counts):
                n_masks = int(n_chunks) * args.trex_masks_per_chunk
                masks = mask_rng.integers(0, 1 << N_QUBITS, size=n_masks)
                for m_idx, mask_int in enumerate(masks):
                    trex_logical.append(
                        build_trex_setting_circuit(
                            manifest["settings"][g_idx],
                            int(mask_int),
                            name=f"beh2_trex_s{g_idx:02d}_m{m_idx:03d}",
                            twirl_rng=trex_twirl_rng if setting_cz[g_idx] > 0 else None,
                        )
                    )
                    trex_cz.append(setting_cz[g_idx])
                    trex_meta_rows.append((g_idx, int(mask_int)))

            trex_isa, trex_audits = transpile_and_enforce_zero_swap(
                trex_logical,
                trex_cz,
                backend,
                layout,
                snapshot,
                optimization_level=args.optimization_level,
                seed_transpiler=args.seed,
            )
            trex_raw_rows, meta_trex = runner.run_uniform(
                "endpoint_trex", trex_isa, trex_audits, shots_per_mask
            )
            stages_meta.append(meta_trex)

            trex_hist = np.zeros((32, 1 << N_QUBITS), dtype=np.int64)
            states_idx = np.arange(1 << N_QUBITS)
            for row, (g_idx, mask_int) in zip(trex_raw_rows, trex_meta_rows, strict=True):
                # Software XOR unmasking in q0-MSB convention
                unmasked = row[states_idx ^ mask_int]
                trex_hist[g_idx] += unmasked
                trex_pub_records.append(
                    dict(setting=g_idx, mask_msb=mask_int, unmasked_counts=unmasked.tolist())
                )
                trex_masks_record.append({"setting": g_idx, "mask_msb": mask_int})
            assert np.array_equal(trex_hist.sum(axis=1), quantized_shots)
            _save_json(
                output_dir / "raw_stage5_trex.json",
                {
                    "meta": _stage_to_dict(meta_trex),
                    "shots_per_mask": shots_per_mask,
                    "masks": trex_masks_record,
                    "trex_pubs": trex_pub_records,
                    "trex_hist": trex_hist.tolist(),
                },
            )
            print(
                f"[stage 5/5] endpoint_trex done: {meta_trex.total_shots:,} shots, "
                f"jobs={list(meta_trex.job_ids)}, ru={meta_trex.actual_ru}, "
                f"wall={meta_trex.wall_seconds:.1f}s",
                flush=True,
            )

    scoring = score_full_epoch(
        bank=bank,
        oa_patterns=oa_patterns,
        oa_hist=oa_hist,
        probe_hist=probe_hist,
        pilot_hist=pilot_hist,
        endpoint_hist=endpoint_hist,
        trex_hist=trex_hist,
        trex_pubs=trex_pub_records or None,
        depth_1q=args.probe_depth_1q,
        depth_2q=args.probe_depth_2q,
        cov_threshold=args.cov_threshold,
        endpoint_target_shots=args.endpoint_shots,
        reference_label=f"beh2:{snapshot['backend_name']}:{layout}:{args.seed}",
        count_virtual_phase=args.count_virtual_phase,
        extra_1q_per_2q_probe=extra_1q_long,
        depth_2q_short=depth_2q_short,
        extra_1q_per_2q_short=extra_1q_short,
        probe_2q_target=probe_2q_target,
        probe_model=probe_model,
    )

    total_actual_s = [s.actual_seconds for s in stages_meta]
    total_actual_ru = [s.actual_ru for s in stages_meta]
    record = {
        "schema": SCHEMA,
        "status": "live_hardware" if live else "offline_aer_validation",
        "checkpoint_context": context,
        "timestamp_utc": utc_now(),
        "git": git_provenance(),
        "environment": package_versions(),
        "manifest": {
            "path": str(MANIFEST_PATH.relative_to(ROOT)),
            "sha256": manifest_sha,
        },
        "config": {
            "live": live,
            "layout_mode": args.layout_mode,
            "optimization_level": args.optimization_level,
            "seed": args.seed,
            "cal_shots_per_oa_row": args.cal_shots,
            "probe_shots_per_circuit": args.probe_shots,
            "probe_twirls": int(args.probe_twirls),
            "probe_2q_target": probe_2q_target,
            "probe_model": probe_info["probe_model"],
            "extra_1q_per_2q_probe": extra_1q_long,
            "extra_1q_per_2q_short": extra_1q_short,
            "probe_depth_1q": args.probe_depth_1q,
            "probe_depth_2q": args.probe_depth_2q,
            "probe_depth_2q_short": depth_2q_short,
            "pilot_shots_per_setting": args.pilot_shots,
            "endpoint_target_shots": args.endpoint_shots,
            "shot_chunk": args.shot_chunk,
            "include_trex": args.include_trex,
            "trex_masks_per_chunk": args.trex_masks_per_chunk if args.include_trex else 0,
            "software_pauli_twirl": use_sw_twirl,
            "resumed_oa_pilot": resuming,
            "cov_threshold": args.cov_threshold,
            "count_virtual_phase": args.count_virtual_phase,
        },
        "sampler_options": sampler_opts,
        "backend_snapshot": snapshot,
        "transpilation_audit": {
            "zero_swap_verified": True,
            "oa32_summary": {
                "circuits": len(oa_audits),
                "max_depth": max(a.depth for a in oa_audits),
                "total_cz": sum(a.isa_cz for a in oa_audits),
            },
            "probes": [_audit_to_dict(a) for a in probe_audits[:4]],
            "probe_circuit_count": len(probe_audits),
            "settings": [_audit_to_dict(a) for a in setting_audits],
        },
        "usage_summary": {
            "total_shots": int(sum(s.total_shots for s in stages_meta)),
            "estimated_qpu_seconds": float(sum(s.estimated_seconds for s in stages_meta)),
            "estimated_ru": float(sum(s.estimated_seconds for s in stages_meta) / 60.0),
            "actual_qpu_seconds": complete_usage(total_actual_s),
            "actual_ru": complete_usage(total_actual_ru),
            "stages": [_stage_to_dict(s) for s in stages_meta],
        },
        "raw_data": {
            "bit_order": "q0 most significant output bit",
            "oa32_patterns": oa_patterns.tolist(),
            "oa32_hist_sha256": array_digest(oa_hist),
            "probe_hist_sha256": array_digest(probe_hist),
            "pilot_hist_sha256": array_digest(pilot_hist),
            "endpoint_hist_sha256": array_digest(endpoint_hist),
            "trex_hist_sha256": array_digest(trex_hist) if trex_hist is not None else None,
            "oa32_hist": oa_hist.tolist(),
            "probe_hist": probe_hist.tolist(),
            "pilot_hist": pilot_hist.tolist(),
            "endpoint_hist": endpoint_hist.tolist(),
            "trex_hist": trex_hist.tolist() if trex_hist is not None else None,
            "trex_masks": trex_masks_record if trex_hist is not None else None,
            "trex_pubs": trex_pub_records or None,
            "trex_pubs_sha256": sha256_bytes(json.dumps(trex_pub_records, sort_keys=True).encode())
            if trex_pub_records
            else None,
        },
        "scoring": scoring,
    }
    _save_json(output_dir / "run_record.json", record)
    return record


def run_smoke_hardware(
    *,
    backend: Any,
    args: argparse.Namespace,
    output_dir: Path,
    manifest: dict[str, Any],
    manifest_sha: str,
) -> dict[str, Any]:
    """Run a 3-circuit live smoke job (~0.2-0.4 RUs) to verify timing, endianness, & readout."""
    explicit_layout = [int(x.strip()) for x in args.layout.split(",")] if args.layout else None
    layout = select_four_pair_layout(backend, explicit_layout, layout_mode=args.layout_mode)
    snapshot = capture_backend_snapshot(backend, layout)

    # First verify ALL 32 settings transpile with zero SWAPs on this live backend!
    setting_logical = build_setting_circuits(manifest)
    setting_cz = [sum(1 for g, _ in s["gates"] if g == "CZ") for s in manifest["settings"]]
    _, setting_audits = transpile_and_enforce_zero_swap(
        setting_logical,
        setting_cz,
        backend,
        layout,
        snapshot,
        optimization_level=args.optimization_level,
        seed_transpiler=args.seed,
    )

    # 3 smoke circuits: 00000000, 11111111, and BeH2 setting index=1 (HF state)
    smoke_patterns = np.array([[0] * N_QUBITS, [1] * N_QUBITS], dtype=np.int64)
    smoke_logical = build_basis_prep_circuits(smoke_patterns, prefix="smoke") + [setting_logical[1]]
    smoke_isa, smoke_audits = transpile_and_enforce_zero_swap(
        smoke_logical,
        [0, 0, 0],
        backend,
        layout,
        snapshot,
        optimization_level=args.optimization_level,
        seed_transpiler=args.seed,
    )

    with OpenPlanExecutor(
        backend=backend,
        snapshot=snapshot,
        layout=layout,
        live=True,
        execution_mode="job",
        sim_mode="sub-model",
        seed=args.seed,
        max_pubs_per_job=args.max_pubs_per_job,
        enable_gate_twirling=False,
        enable_dd=False,
        synthetic_correlated_readout=False,
    ) as runner:
        smoke_rows, meta_smoke = runner.run_uniform(
            "smoke", smoke_isa, smoke_audits, args.smoke_shots
        )

    hf_check = assert_hf_endianness(smoke_rows[2])
    zero_hist = row_to_msb_dict(smoke_rows[0], N_QUBITS)
    one_hist = row_to_msb_dict(smoke_rows[1], N_QUBITS)
    prod_diag = diagnose_product_calibration(zero_hist, one_hist, delta=0.05)
    pkg_cal = ReadoutCalibration.from_histograms(
        f"smoke:{backend.name}:{layout}",
        seed=1,
        zero_hist=zero_hist,
        one_hist=one_hist,
        require_product=False,
    )

    shots_per_ru = None
    if meta_smoke.actual_ru and meta_smoke.actual_ru > 0:
        shots_per_ru = float(meta_smoke.total_shots / meta_smoke.actual_ru)
    elif meta_smoke.actual_seconds and meta_smoke.actual_seconds > 0:
        shots_per_ru = float(meta_smoke.total_shots / (meta_smoke.actual_seconds / 60.0))

    record = {
        "schema": SCHEMA,
        "status": "live_hardware_smoke",
        "timestamp_utc": utc_now(),
        "git": git_provenance(),
        "environment": package_versions(),
        "manifest": {"path": str(MANIFEST_PATH.relative_to(ROOT)), "sha256": manifest_sha},
        "backend_snapshot": snapshot,
        "all_32_settings_zero_swap_verified": True,
        "mean_setting_per_shot_seconds": float(
            np.mean([a.per_shot_seconds for a in setting_audits])
        ),
        "stage": _stage_to_dict(meta_smoke),
        "empirical_shots_per_ru": shots_per_ru,
        "hf_endianness_check": hf_check,
        "two_circuit_calibration": {
            "alpha": pkg_cal.alpha.tolist(),
            "beta": pkg_cal.beta.tolist(),
            "determinants": pkg_cal.determinants.tolist(),
            "product_compatible": bool(prod_diag["compatible"]),
            "flagged_pairs": [list(p) for p in prod_diag["flagged_pairs"]],
            "max_pair_covariance": float(prod_diag["max_absolute_pair_covariance"]),
        },
        "raw_histograms": {
            "zero": smoke_rows[0].tolist(),
            "one": smoke_rows[1].tolist(),
            "hf_setting_1": smoke_rows[2].tolist(),
        },
    }
    _save_json(output_dir / "smoke_record.json", record)
    return record


def print_epoch_summary(record: dict[str, Any]) -> None:
    snap = record["backend_snapshot"]
    usage = record["usage_summary"]
    sc = record["scoring"]
    tgt = sc["targets"]
    print(f"\n=== BeH2 Run Summary ({record['status']}) ===")
    print(f"Backend: {snap['backend_name']} | Layout (4 CZ pairs): {snap['layout']}")
    print(
        f"Shots: {usage['total_shots']:,} | "
        f"Est. QPU: {usage['estimated_qpu_seconds']:.1f} s ({usage['estimated_ru']:.2f} RUs)"
        + (
            f" | Actual: {usage['actual_qpu_seconds']:.1f} s ({usage['actual_ru']:.3f} RUs)"
            if usage["actual_ru"] is not None and usage["actual_qpu_seconds"] is not None
            else (" | Usage incomplete" if record["status"].startswith("live_hardware") else "")
        )
    )
    print(
        f"Targets (Ha): bank_root={tgt['bank_root_ha']:.6f}, "
        f"selected={tgt['selected_energy_ha']:.6f} "
        f"(selection err={tgt['selection_error_mha']:+.3f} mHa), "
        f"exact_ground={tgt['exact_ground_ha']:.6f}"
    )
    oa = sc["oa_calibration"]
    print(
        f"OA32 readout: max|cov|={oa['max_pair_covariance']:.5f}, "
        f"blocks={oa['discovered_groups']}, "
        f"product_diag_compatible={sc['clifford_qc_package']['product_calibration_diagnostic']['compatible']}"
    )
    sp = sc["spatial_probes"]
    extra_probe = ""
    if sp.get("contrast_2q_short") is not None:
        extra_probe = (
            f", 2Q short(d={sp.get('depth_2q_short')}) min={min(sp['contrast_2q_short']):.4f}, "
            f"model={sp.get('probe_model', 'eff1')}, target={sp.get('probe_2q_target', 'odd')}"
        )
    print(
        f"Gate probes: 1Q contrast min={min(sp['contrast_1q']):.4f}, "
        f"2Q CZ(d={sp['depth_2q']}) min={min(sp['contrast_2q']):.4f}{extra_probe}"
    )
    if sp.get("boundary_log_2q") is not None and sp.get("slope_log_2q") is not None:
        print(
            f"  2-depth fit: slope={[round(x, 5) for x in sp['slope_log_2q']]}, "
            f"boundary={[round(x, 5) for x in sp['boundary_log_2q']]}, "
            f"eff1={[round(x, 5) for x in sp['eff1_log_2q']]}"
        )
    if "trex" in sc["arms"]:
        print("TREX endpoint SE scope:", sc["arms"]["trex"].get("se_scope", "fixed_randomizations"))
    print("\nArm       | Err vs Root | Err vs Sel | Endp SE | Cal SE | Total SE | Denom | 95% Root")
    print("-" * 86)
    for arm_name, row in sc["arms"].items():
        if not row["resolved"]:
            print(f"{arm_name:<9} | UNRESOLVED (d={row['denominator']})")
            continue
        cal_se = math.hypot(row["register_cal_se_mha"], row["probe_cal_se_mha"])
        print(
            f"{arm_name:<9} | {row['error_vs_bank_root_mha']:+10.3f} | "
            f"{row['error_vs_selected_mha']:+9.3f} | {row['shot_se_mha']:7.3f} | "
            f"{cal_se:6.3f} | {row['total_se_mha']:8.3f} | {row['denominator']:5.3f} | "
            f"{'YES' if row['covers_bank_root_95'] else 'NO'}"
        )
    pmc = sc.get("probe_model_comparison")
    if pmc:
        print("\n2-Depth Probe Model Ablation (Err vs Sel ± Total SE, mHa):")
        for m_name in ("single", "slope", "eff1"):
            if m_name not in pmc:
                continue
            parts = []
            for a_name, a_row in pmc[m_name]["arms"].items():
                if a_row["resolved"]:
                    parts.append(
                        f"{a_name}={a_row['error_vs_selected_mha']:+.3f}±{a_row['total_se_mha']:.3f}"
                    )
            print(
                f"  {m_name:<6s} (log2q={[round(x, 4) for x in pmc[m_name]['clipped_log_2q']]}): "
                + ", ".join(parts)
            )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--mode",
        choices=("offline", "smoke", "hardware", "rescore"),
        default="offline",
        help="Execution mode (default: offline AerSimulator validation, 0 RUs)",
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "work" / "beh2_ibm_hardware",
        help="Directory for incremental checkpoints and final provenance JSON",
    )
    ap.add_argument(
        "--input",
        type=Path,
        help="Path to an existing run_record.json for --mode rescore",
    )
    # Backend / IBM Quantum connection options
    ap.add_argument(
        "--fake-backend",
        default="FakeKingston",
        help="Fake Heron backend for offline mode (e.g. FakeKingston, FakeMarrakesh, FakeFez)",
    )
    ap.add_argument(
        "--channel",
        default="ibm_quantum_platform",
        help="IBM Quantum Runtime channel (default: ibm_quantum_platform)",
    )
    ap.add_argument(
        "--instance",
        default=os.environ.get("IBM_QUANTUM_INSTANCE"),
        help="IBM Quantum instance name or CRN (e.g. 'clifford', or env IBM_QUANTUM_INSTANCE)",
    )
    ap.add_argument(
        "--backend",
        default=None,
        help="Specific live QPU name (omit to pick least busy operational QPU)",
    )
    ap.add_argument(
        "--execution-mode",
        choices=("batch", "job"),
        default="batch",
        help="Open Plan execution mode (batch or job; Session is forbidden on Open Plan)",
    )
    ap.add_argument(
        "--sim-mode",
        choices=("sub-model", "full-backend"),
        default="sub-model",
        help="Offline AerSimulator mode: 8q hardware sub-noise-model (fast) or full-backend",
    )
    ap.add_argument(
        "--layout",
        default=None,
        help="Optional explicit 8-qubit physical layout as comma-separated ints (4 CZ pairs)",
    )
    ap.add_argument(
        "--layout-mode",
        choices=("disjoint", "adjacent"),
        default="disjoint",
        help="Auto-layout strategy: 4 lowest-error disjoint CZ pairs or an 8-qubit chain",
    )
    ap.add_argument("--optimization-level", type=int, default=1, choices=(0, 1, 2, 3))
    ap.add_argument("--seed", type=int, default=20261217)
    # Shot budget & probe tuning (defaults sized for ~3.5-4.5 RUs on Heron Open Plan)
    ap.add_argument("--smoke-shots", type=int, default=4096)
    ap.add_argument("--cal-shots", type=int, default=4096, help="Shots per OA32 row (x32)")
    ap.add_argument("--probe-shots", type=int, default=8192, help="Shots per probe row (x4 or x6)")
    ap.add_argument(
        "--probe-twirls",
        type=int,
        default=16,
        help="Random software Pauli-twirl instances per 2Q CZ probe prep (divides --probe-shots)",
    )
    ap.add_argument("--probe-depth-1q", type=int, default=128, help="Even 1Q H repeat depth")
    ap.add_argument("--probe-depth-2q", type=int, default=64, help="Even 2Q CZ repeat depth")
    ap.add_argument(
        "--probe-depth-2q-short",
        type=int,
        default=None,
        help="Optional short even 2Q CZ depth (e.g. 2) for 2-depth boundary+slope calibration",
    )
    ap.add_argument(
        "--probe-2q-target",
        choices=("odd", "even"),
        default="odd",
        help="Pair qubit wrapped by H in 2Q CZ probes ('odd' matches all 36 BeH2 motifs)",
    )
    ap.add_argument(
        "--probe-model",
        choices=("auto", "eff1", "slope", "single"),
        default="auto",
        help="2Q attenuation estimator when 2-depth probes are present (auto=eff1 for 2-depth)",
    )
    ap.add_argument(
        "--replan",
        action="store_true",
        help="In rescore mode, refit weights with the selected probe model. Actual shots stay fixed.",
    )
    ap.add_argument("--pilot-shots", type=int, default=4096, help="Shots per pilot setting (x32)")
    ap.add_argument(
        "--endpoint-shots",
        type=int,
        default=393216,
        help="Target unmasked endpoint shots (quantized to multiples of --shot-chunk)",
    )
    ap.add_argument("--shot-chunk", type=int, default=4096, help="Uniform PUB shot size")
    ap.add_argument("--max-pubs-per-job", type=int, default=160)
    ap.add_argument(
        "--include-trex",
        action="store_true",
        help="Also run paired TREX randomized-X readout endpoint arm",
    )
    ap.add_argument("--trex-masks-per-chunk", type=int, default=2)
    ap.add_argument(
        "--software-pauli-twirl",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply exact software 2Q Pauli twirling to CZ gates in endpoint & TREX PUBs (default: on)",
    )
    ap.add_argument(
        "--resume-oa-pilot",
        action="store_true",
        help="Reuse existing raw_stage1_oa32.json and raw_stage3_pilot.json in --output-dir",
    )
    ap.add_argument("--cov-threshold", type=float, help="Override the recorded threshold on replay")
    ap.add_argument(
        "--count-virtual-phase",
        action="store_true",
        help="Include virtual S/SDG gates in 1Q gate-exposure counts (off by default on Heron)",
    )
    ap.add_argument("--enable-gate-twirling", action="store_true")
    ap.add_argument("--enable-dd", action="store_true")
    ap.add_argument(
        "--synthetic-correlated-readout",
        action="store_true",
        help="Offline stress test: inject correlated 3+3+2 readout flips on AerSimulator",
    )
    ap.add_argument(
        "--max-estimated-ru",
        type=float,
        default=5.0,
        help="Safety cap on estimated RUs for live --mode hardware (default: 5.0 RUs)",
    )
    ap.add_argument(
        "--confirm-hardware",
        action="store_true",
        help="Required explicit confirmation flag to submit a live --mode hardware epoch",
    )
    ap.add_argument(
        "--skip-preflight",
        action="store_true",
        help="Skip the mandatory offline AerSimulator preflight before live hardware",
    )
    args = ap.parse_args(argv)
    if args.replan and args.mode != "rescore":
        ap.error("--replan only applies to --mode rescore")
    if args.max_pubs_per_job < 1:
        ap.error("--max-pubs-per-job must be positive")
    if args.cov_threshold is None and args.mode != "rescore":
        args.cov_threshold = DEFAULT_COV_THRESHOLD
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest, manifest_sha, bank = load_beh2_manifest()

    if args.mode == "rescore":
        if args.input is None or not args.input.exists():
            raise SystemExit("--mode rescore requires an existing --input run_record.json")
        saved = json.loads(args.input.read_text(encoding="utf-8"))
        raw = saved["raw_data"]
        cfg = saved["config"]
        if saved["manifest"]["sha256"] != manifest_sha:
            raise ValueError("saved settings differ from the current manifest")
        for key in ("oa32_hist", "probe_hist", "pilot_hist", "endpoint_hist", "trex_hist"):
            if raw.get(key) is not None:
                hist = np.asarray(raw[key])
                if (
                    hist.dtype.kind not in "iu"
                    or array_digest(hist.astype(np.int64)) != raw[key + "_sha256"]
                ):
                    raise ValueError(f"invalid saved counts for {key}")
        if raw.get("trex_pubs_sha256") is not None and not raw.get("trex_pubs"):
            raise ValueError("missing saved TREX mask records")
        if raw.get("trex_pubs") is not None:
            pubs = raw["trex_pubs"]
            if raw.get("trex_pubs_sha256") != sha256_bytes(
                json.dumps(pubs, sort_keys=True).encode()
            ):
                raise ValueError("invalid saved TREX mask records")
        recorded_model = str(cfg.get("probe_model", "auto"))
        scoring = score_full_epoch(
            bank=bank,
            oa_patterns=np.asarray(raw["oa32_patterns"], dtype=np.int64),
            oa_hist=np.asarray(raw["oa32_hist"], dtype=np.int64),
            probe_hist=np.asarray(raw["probe_hist"], dtype=np.int64),
            pilot_hist=np.asarray(raw["pilot_hist"], dtype=np.int64),
            endpoint_hist=np.asarray(raw["endpoint_hist"], dtype=np.int64),
            trex_hist=(
                np.asarray(raw["trex_hist"], dtype=np.int64)
                if raw.get("trex_hist") is not None
                else None
            ),
            trex_pubs=raw.get("trex_pubs"),
            depth_1q=int(cfg["probe_depth_1q"]),
            depth_2q=int(cfg["probe_depth_2q"]),
            cov_threshold=float(
                args.cov_threshold
                if args.cov_threshold is not None
                else cfg.get("cov_threshold", DEFAULT_COV_THRESHOLD)
            ),
            endpoint_target_shots=int(cfg["endpoint_target_shots"]),
            reference_label=f"rescore:{args.input.name}",
            count_virtual_phase=bool(cfg.get("count_virtual_phase", False)),
            extra_1q_per_2q_probe=float(cfg.get("extra_1q_per_2q_probe", 2.0)),
            depth_2q_short=cfg.get("probe_depth_2q_short"),
            extra_1q_per_2q_short=cfg.get("extra_1q_per_2q_short"),
            probe_2q_target=str(cfg.get("probe_2q_target", "even")),
            probe_model=recorded_model if args.probe_model == "auto" else args.probe_model,
            planning_probe_model=None if args.replan else recorded_model,
        )
        rescored = dict(saved, status=f"{saved['status']}:rescored", scoring=scoring)
        mode = "replanned weights" if args.replan else "original plan"
        print(
            f"Replay ({mode}, fixed shots): planning={scoring['pilot_plan']['probe_model']}, "
            f"scoring={scoring['spatial_probes']['probe_model']}"
        )
        print_epoch_summary(rescored)
        return 0

    if args.mode == "offline":
        backend = load_fake_backend(args.fake_backend)
        record = run_epoch(
            backend=backend,
            live=False,
            args=args,
            output_dir=args.output_dir,
            manifest=manifest,
            manifest_sha=manifest_sha,
            bank=bank,
        )
        print_epoch_summary(record)
        print(f"\nSaved full provenance and scoring to: {args.output_dir / 'run_record.json'}")
        return 0

    # Live modes: connect using saved credentials or IBM_CLOUD_API_KEY / IBM_QUANTUM_TOKEN
    token = os.environ.get("IBM_CLOUD_API_KEY") or os.environ.get("IBM_QUANTUM_TOKEN")
    _, live_backend = connect_live_backend(
        channel=args.channel,
        instance=args.instance,
        backend_name=args.backend,
        token=token,
    )

    if not args.skip_preflight:
        print(f"Running offline AerSimulator preflight against {live_backend.name} calibration...")
        pre_args = argparse.Namespace(**vars(args))
        pre_args.cal_shots = min(args.cal_shots, 1024)
        pre_args.probe_shots = min(args.probe_shots, 2048)
        pre_args.pilot_shots = min(args.pilot_shots, 1024)
        pre_args.shot_chunk = min(args.shot_chunk, 1024)
        pre_args.endpoint_shots = max(32 * pre_args.shot_chunk, min(args.endpoint_shots, 65536))
        pre_rec = run_epoch(
            backend=live_backend,
            live=False,
            args=pre_args,
            output_dir=args.output_dir / "preflight_aer",
            manifest=manifest,
            manifest_sha=manifest_sha,
            bank=bank,
        )
        print("Offline AerSimulator preflight PASSED:")
        print_epoch_summary(pre_rec)

    if args.mode == "smoke":
        smoke_rec = run_smoke_hardware(
            backend=live_backend,
            args=args,
            output_dir=args.output_dir,
            manifest=manifest,
            manifest_sha=manifest_sha,
        )
        print(json.dumps(smoke_rec["stage"], indent=2))
        print(f"Empirical shots/RU: {smoke_rec['empirical_shots_per_ru']}")
        print(f"Saved smoke provenance to: {args.output_dir / 'smoke_record.json'}")
        return 0

    if not args.confirm_hardware:
        raise SystemExit(
            "Refusing live --mode hardware submission without --confirm-hardware. "
            "Review the preflight summary above and re-run with --confirm-hardware."
        )

    record = run_epoch(
        backend=live_backend,
        live=True,
        args=args,
        output_dir=args.output_dir,
        manifest=manifest,
        manifest_sha=manifest_sha,
        bank=bank,
    )
    print_epoch_summary(record)
    print(f"\nSaved live hardware provenance to: {args.output_dir / 'run_record.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
