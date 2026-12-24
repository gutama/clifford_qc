"""Build the frozen seven-direction basis for equilibrium water, by the recipe of the stretched one.

The recipe first rebuilds stretched water and must reproduce its frozen record: same determinant supports,
packet energy and bank root. Needs the `chemistry` extra (PySCF, OpenFermion).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix

from benchmarks import run_prd_case_paper_suite as suite
from benchmarks.check_h2o_naive_baseline import exact_bank, pauli_operator
from benchmarks.run_preconditioned_expansion import expand, select_shift
from benchmarks.sector_pilot import blocks

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "benchmarks/configs/prd_case_finite_shot_bases.json"
SUITE = ROOT / "benchmarks/configs/prd_case_paper_suite.json"
OUTPUT = ROOT / "benchmarks/configs/h2o_equilibrium_basis.json"
M, K = 7, 16


def digest(document: Any) -> str:
    return hashlib.sha256(json.dumps(document, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def generate(system: str) -> dict[str, Any]:
    spec = json.loads(SUITE.read_bytes())
    grid = spec["exact_tier"]["shift_grid"] if "exact_tier" in spec else find(spec, "shift_grid")
    builder = next(s for s in spec["systems"] if s["id"] == system)["builder"]
    model, construction = suite.build_system_from_spec(system, builder)
    terms = sorted((int(w), float(c.real), float(c.imag)) for w, c in model.hamiltonian.terms.items())
    n = model.n
    basis = np.sort(blocks(n)[0])
    h = csr_matrix(pauli_operator(n, [(w, complex(a, b)) for w, a, b in terms])[np.ix_(basis, basis)])
    electrons = model.metadata["n_electrons"]
    hf = sum(1 << (n - 1 - q) for q in range(electrons))
    start = (basis == hf).astype(complex)
    diagonal = h.diagonal().real
    sweep = select_shift(h.dot, start, M, diagonal, grid)
    run = expand(h.dot, start, M, diagonal=diagonal, mu=sweep["selected_mu"], packet_K=K)
    assert run["M"] == M
    packets = [dict(masks=[int(basis[i]) for i in s], real_coefficients=[float(x.real) for x in c])
               for s, c in zip(run["packet_supports"], run["packet_coefficients"], strict=True)]
    out = dict(construction=json.loads(json.dumps(construction)), hamiltonian_terms=[list(x) for x in terms],
               n_electrons=electrons, n_qubits=n, packets=packets, reference_identity=f"model_reference:mask={hf}",
               reference_occupied=list(range(electrons)), selected_mu=sweep["selected_mu"],
               source_exact_packet_energy=run["energy"], spin_ordering="interleaved", sz=0.)
    out["hamiltonian_sha256"] = digest(out["hamiltonian_terms"])
    out["basis_sha256"] = digest(out)
    return out


def find(node: Any, key: str) -> Any:
    if isinstance(node, dict):
        if key in node:
            return node[key]
        node = list(node.values())
    if isinstance(node, list):
        for x in node:
            y = find(x, key)
            if y is not None:
                return y
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", type=Path, default=OUTPUT)
    args = ap.parse_args()
    old = json.loads(FROZEN.read_bytes())["systems"]["h2o_qsci_stretched"]
    new = generate("h2o_qsci_stretched")
    assert new["selected_mu"] == old["selected_mu"]
    gap = abs(new["source_exact_packet_energy"] - old["source_exact_packet_energy"])
    same = [sorted(a["masks"]) == sorted(b["masks"]) for a, b in zip(new["packets"], old["packets"], strict=True)]
    print(f"stretched check: packet energy differs by {gap:.1e} Ha, same supports {same}")
    if gap > 1e-8:
        raise ArithmeticError("the recipe does not reproduce stretched water")
    system = generate("h2o_qsci_equilibrium")
    args.output.write_text(json.dumps(dict(schema="clifford_qc.h2o_equilibrium_basis.v1", M=M, packet_K=K,
                                           systems=dict(h2o_qsci_equilibrium=system)),
                                      sort_keys=True, separators=(",", ":")) + "\n")
    record = dict(system=dict(source=str(args.output.resolve().relative_to(ROOT)), id="h2o_qsci_equilibrium"))
    s, _, root, ground, hf = exact_bank(record)
    print(f"equilibrium: mu {system['selected_mu']}, {len(system['hamiltonian_terms'])} terms, HF index {hf}, "
          f"root {root:.9f}, ground {ground:.9f}, gap {1000 * (root - ground):.4f} mHa, condition {np.linalg.cond(s):.2f}")


if __name__ == "__main__":
    main()
