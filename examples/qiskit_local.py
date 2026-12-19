"""Run an IBM Runtime rehearsal without a cloud account."""

from clifford_qc.bridges.qiskit_local import rehearse

if __name__ == "__main__":
    print(rehearse())
