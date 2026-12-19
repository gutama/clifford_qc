"""Read a HamLib OpenFermion QubitOperator dataset, without eval or pickle."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..capabilities import require
from ..ir import PauliSum

require("hamlib", feature=__name__)
import h5py


@dataclass(frozen=True)
class HamLibInstance:
    operator: PauliSum
    version: str
    key: str
    encoding: str
    filename: str
    dataset_sha256: str


def _parse(text: str, width: int | None) -> PauliSum:
    terms: dict[int, complex] = {}
    used = 0
    if text.strip() != "0":
        if not text.strip().endswith("]"):
            raise ValueError("truncated operator")
        for term in re.split(r"\]\s*\+\s*", text.strip()[:-1]):
            coefficient, sep, factors = term.partition("[")
            if not sep:
                raise ValueError("expected OpenFermion QubitOperator text")
            c = complex(coefficient.strip())
            if not np.isfinite(c) or c.imag:
                raise ValueError("expected finite real Pauli coefficients")
            code = 0
            for factor in factors.split():
                if not re.fullmatch(r"[XYZ][0-9]+", factor):
                    raise ValueError("invalid qubit factor")
                q = int(factor[1:])
                if q >= (width if width is not None else 100000) or code & (3 << (2 * q)):
                    raise ValueError("out-of-range or repeated wire")
                code |= "IXYZ".index(factor[0]) << (2 * q)
                used = max(used, q + 1)
            terms[code] = terms.get(code, 0j) + c
    n = used if width is None else width
    if n <= 0:
        raise ValueError("provide n_qubits for an identity-only dataset")
    return PauliSum(n, terms)


def load_hamlib(
    path: str | Path, key: str, *, version: str, encoding: str, n_qubits: int | None = None
) -> HamLibInstance:
    """Load a named scalar dataset. Supply release and encoding for citation.

    v1.0 lacks the v1.1 width attribute. Supply n_qubits for idle high wires.
    The digest covers the unmodified dataset bytes, not HDF5 container metadata.
    """
    if not version.strip() or not encoding.strip() or not key.strip():
        raise ValueError("version, encoding and key are required")
    with h5py.File(path, "r") as source:
        dataset = source[key]
        if not isinstance(dataset, h5py.Dataset) or dataset.shape != ():
            raise ValueError("expected a scalar string dataset")
        raw = dataset[()]
        if not isinstance(raw, bytes):
            raise ValueError("expected UTF-8 qubit operator bytes")
        if "nqubits" in dataset.attrs:
            width = int(dataset.attrs["nqubits"])
            if n_qubits is not None and n_qubits != width:
                raise ValueError("n_qubits conflicts with dataset")
            n_qubits = width
        operator = _parse(raw.decode("utf-8"), n_qubits)
        if "terms" in dataset.attrs and len(operator.terms) != int(dataset.attrs["terms"]):
            raise ValueError("term count conflicts with dataset")
        if "one_norm" in dataset.attrs and not np.isclose(
            sum(map(abs, operator.terms.values())), dataset.attrs["one_norm"], rtol=1e-9, atol=1e-12
        ):
            raise ValueError("one-norm conflicts with dataset")
        return HamLibInstance(
            operator,
            version,
            dataset.name,
            encoding,
            Path(path).name,
            hashlib.sha256(raw).hexdigest(),
        )
