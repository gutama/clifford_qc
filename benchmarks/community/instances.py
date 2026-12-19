"""Pinned inputs for arXiv:2601.10813v1 and HamLib v1.1."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
from pathlib import Path

import numpy as np

from clifford_qc.ir import PauliSum

BENCHMARK_REV = "2ff880b07b241e95bb9db5681f054dd68252e45e"
LI_REV = "9a08b9de0af9a28b70fffaf9c88318a28ef256b8"
FILES = {
    "N2/N2_PES_H1.npz": "1c4a31181e18e06a6191704f9cf19b58b8717959927386fc86d5807b710fe1f0",
    "FeS/FeS_PES_H.npz": "3861a086ef5f6254430b56e78056ccbaf0c587c167470916d67533d9285c24e8",
    "U2/U2_PES_H.npz": "d3dce15c1f661e2c3c83fba7cc3bf026f9985aeb6b2cb14d4c1c4211299b1cad",
}
LI_SHA = "95d8786af06eeea2107e19ffd98c66a6ca97fc8c9864175a4f6d64512b6f2df9"
H2_SHA = "91b56636b915f939602107b86970711a9a058161a08ea27bda5eb1d3b2416a95"
TABLE_1 = {
    (4, 4): (-116.154749, 1.538e-8),
    (6, 6): (-116.156259, 3.357e-5),
    (8, 6): (-116.158572, 2.764e-4),
}


@dataclass(frozen=True)
class Instance:
    name: str
    operator: PauliSum
    electrons: int
    spin: int  # S, using highest-weight M_S = S
    reference: float
    metadata: dict


def verified(path: Path, digest: str) -> bytes:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"unexpected SHA-256 for {path.name}")
    return data


def diatomics(root: Path):
    """Read only digest-pinned PennyLane archives. Never unpickle an arbitrary path."""
    for filename, digest in FILES.items():
        name = filename.split("/")[0]
        n = 8 if name == "N2" else 12
        with np.load(io.BytesIO(verified(root / filename, digest)), allow_pickle=True) as data:
            labels, energies, points = data["labels"], data["casci_energies"], data["Hs"]
        for r in sorted(set(labels)):
            indices = np.flatnonzero(labels == r).tolist()
            index = indices[0]
            terms = {}
            for term in points[index]:
                for word, c in term.pauli_rep.items():
                    code = sum("IXYZ".index(axis) << (2 * int(q)) for q, axis in word.items())
                    terms[code] = terms.get(code, 0j) + complex(c)
            if np.ptp(energies[indices]) > 1e-8:
                raise ValueError("conflicting references at repeated geometry")
            yield Instance(
                f"{name}-{r:.3f}",
                PauliSum(n, terms),
                n // 2,
                2 if name == "FeS" else 0,
                float(energies[index]),
                dict(
                    file=filename,
                    index=index,
                    other_indices=indices[1:],
                    bond_angstrom=float(r),
                    revision=BENCHMARK_REV,
                    sha256=digest,
                ),
            )


def clusters(path: Path):
    """Reconstruct three frozen orbital windows and a converged RHF sensitivity control."""
    from pyscf import ao2mo, fci, mcscf
    from pyscf.tools import fcidump
    from clifford_qc.models.fcidump import FCIDump, model_from_fcidump

    verified(path, LI_SHA)
    mf = fcidump.to_scf(str(path))
    mf.verbose = 0
    mf.max_cycle = 50
    mf.kernel()
    for gauge in ("cycle50", "newton"):
        if gauge == "newton":
            mf = mf.newton()
            mf.max_cycle = 100
            mf.conv_tol = 1e-13
            mf.kernel()
            if not mf.converged:
                raise ValueError("RHF sensitivity control did not converge")
        for (e, o), (table, published_error) in TABLE_1.items():
            cas = mcscf.CASCI(mf, o, e)
            cas.fcisolver = fci.direct_spin0.FCI(mf.mol)
            ref = float(cas.kernel()[0])
            if not cas.converged:
                raise ValueError("singlet CASCI did not converge")
            h1, core = cas.get_h1eff()
            h2 = ao2mo.restore(1, cas.get_h2eff(), o)
            data = FCIDump(o, e, 0, h1, h2, float(core), (1,) * o, 1, "fe2s2", LI_SHA)
            operator = model_from_fcidump(data).hamiltonian
            yield Instance(
                f"Fe2S2-{e}e{o}o-{gauge}",
                operator,
                e,
                0,
                ref,
                dict(
                    revision=LI_REV,
                    sha256=LI_SHA,
                    gauge=gauge,
                    scf_converged=bool(mf.converged),
                    rhf_ha=float(mf.e_tot),
                    first_orbital_zero_based=int(cas.ncore),
                    table1_casci_ha=table,
                    table1_adapt_gcim_error_ha=published_error,
                    delta_table1_mha=1000 * (ref - table),
                ),
            )


def hamlib_h2(path: Path):
    from clifford_qc.bridges.hamlib import load_hamlib
    from clifford_qc.measurement.grouping import qwc_groups
    from clifford_qc.dense_reference import to_matrix

    verified(path, H2_SHA)
    records = []
    for n in (4, 6, 8):
        spectra = []
        for encoding in ("JW", "BK", "parity"):
            source = load_hamlib(path, f"ham_{encoding}-{n}", version="v1.1", encoding=encoding)
            op = source.operator
            spectrum = np.linalg.eigvalsh(to_matrix(op.to_mv()))
            spectra.append(spectrum)
            groups = qwc_groups([w for w, c in op.items() if w.code])
            records.append(
                dict(
                    file="chemistry/electronic/standard/H2.hdf5",
                    version=source.version,
                    encoding=encoding,
                    key=source.key,
                    dataset_sha256=source.dataset_sha256,
                    n=n,
                    terms=len(op.terms),
                    qwc=len(groups),
                    full_space_min_ha=float(spectrum[0]),
                )
            )
        if np.max(np.ptp(spectra, axis=0)) > 1e-9:
            raise ValueError("HamLib encodings disagree")
    return records
