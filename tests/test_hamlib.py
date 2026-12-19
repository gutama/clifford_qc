import hashlib
import pytest

h5py = pytest.importorskip("h5py")
from clifford_qc.bridges.hamlib import load_hamlib


def test_hamlib_metadata_and_idle_wires(tmp_path):
    path = tmp_path / "H2.hdf5"
    raw = b"(-1+0j) [] +\n1e-3 [X0 Y2] +\n-2 [Z1]"
    with h5py.File(path, "w") as f:
        f["nested/ham_JW-4"] = raw
        f["nested/ham_JW-4"].attrs.update(nqubits=4, terms=3, one_norm=3.001)
    x = load_hamlib(path, "nested/ham_JW-4", version="v1.1", encoding="JW")
    assert x.operator.to_labels() == {"IIII": -1, "XIYI": 0.001, "IZII": -2}
    assert x.key == "/nested/ham_JW-4" and x.version == "v1.1" and x.encoding == "JW"
    assert x.dataset_sha256 == hashlib.sha256(raw).hexdigest()
    with pytest.raises(ValueError):
        load_hamlib(path, x.key, version=x.version, encoding=x.encoding, n_qubits=3)


@pytest.mark.parametrize(
    "text", ["1 [0^ 1]", "1 [X0 X0]", "nan []", "1j [X0]", "1 [Z0", "1 [Z0] junk"]
)
def test_reject_invalid_qubit_data(tmp_path, text):
    path = tmp_path / "bad.h5"
    with h5py.File(path, "w") as f:
        f["data"] = text
    with pytest.raises(ValueError):
        load_hamlib(path, "data", version="v1.0", encoding="JW", n_qubits=2)
