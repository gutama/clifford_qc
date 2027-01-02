"""Benchmark model builders: spin chains, materials clusters, chemistry.

``spin`` and ``lattice`` need nothing beyond numpy. ``chemistry`` needs the
``chemistry`` extra (OpenFermion + PySCF) and is therefore imported by name
rather than re-exported here, so ``from clifford_qc.models import hubbard``
works in a bare install.
"""

from typing import TYPE_CHECKING

from .lattice import (anderson_impurity, extended_hubbard, honeycomb_links,
                      hubbard, kanamori, kitaev_honeycomb, reference_sector,
                      spin_orbital)
from .effective import (EFFECTIVE_HAMILTONIAN_SCHEMA, effective_hamiltonian,
                        load_effective_hamiltonian)
from .fcidump import FCIDump, fcidump_model, model_from_fcidump, read_fcidump
from .orbital import (OrbitalBasis, as_basis, givens_network, givens_rotation,
                      momentum_basis, natural_orbital_basis,
                      orbital_rotation_program, rotate_model, rotate_one_body,
                      site_basis, wavelet_basis)
from .metadata import (ANDERSON_IMPURITY, FERMIONIC_KINDS, FERMIONIC_LATTICE,
                       FERMIONIC_ORBITAL_BASIS, MODEL_KINDS,
                       MODEL_METADATA_SCHEMA, MOLECULAR, SPIN_KINDS,
                       SPIN_LATTICE, SPIN_ORDERINGS, model_metadata,
                       sector_parity_matches, spin_convention,
                       validate_model_metadata)
from .observables import (double_occupancy, link_correlations, magnetization,
                          occupation, spin_correlation, spin_operators,
                          structure_factor, total_spin_squared)
from .spin import Model, random_ising, tfim, xxz

__all__ = [
    "Model", "tfim", "xxz", "random_ising",
    "hubbard", "extended_hubbard", "kanamori", "anderson_impurity",
    "kitaev_honeycomb", "honeycomb_links", "spin_orbital", "reference_sector",
    "EFFECTIVE_HAMILTONIAN_SCHEMA", "effective_hamiltonian",
    "load_effective_hamiltonian",
    "FCIDump", "fcidump_model", "model_from_fcidump", "read_fcidump",
    "occupation", "double_occupancy", "magnetization", "spin_correlation",
    "spin_operators", "structure_factor", "link_correlations",
    "total_spin_squared",
    "OrbitalBasis", "as_basis", "site_basis", "momentum_basis",
    "wavelet_basis", "natural_orbital_basis", "rotate_one_body",
    "rotate_model", "givens_rotation", "givens_network",
    "orbital_rotation_program",
    "ORBITAL_SELECTION_SCHEMA", "OrbitalCandidateEvaluation", "OrbitalCostModel",
    "OrbitalSelectionResult", "canonical_orbital_basis", "default_orbital_candidates",
    "edmiston_ruedenberg_basis", "fast_model_from_fcidump", "foster_boys_basis",
    "molecular_orbital_candidates", "mp2_natural_orbital_basis",
    "natural_orbital_basis_from_rdm1", "pilot_ci_natural_orbital_basis",
    "rotate_fcidump", "run_adaptive_orbital_acase", "select_orbital_basis",
    "MODEL_METADATA_SCHEMA", "MODEL_KINDS", "FERMIONIC_KINDS", "SPIN_KINDS",
    "SPIN_ORDERINGS",
    # The individual kinds too: a consumer that can only compare against the
    # set still has to write the string literal to name one member of it, which
    # is the grep-the-vocabulary problem this module exists to end.
    "FERMIONIC_LATTICE", "FERMIONIC_ORBITAL_BASIS", "ANDERSON_IMPURITY",
    "MOLECULAR", "SPIN_LATTICE",
    "model_metadata", "validate_model_metadata", "spin_convention",
    "sector_parity_matches",
]


# Orbital selection uses subspace solvers. Keep model construction, including
# the optional chemistry pools, independent of that layer until requested.
if TYPE_CHECKING:
    from .orbital_selection import (
        ORBITAL_SELECTION_SCHEMA, OrbitalCandidateEvaluation, OrbitalCostModel,
        OrbitalSelectionResult, canonical_orbital_basis, default_orbital_candidates,
        edmiston_ruedenberg_basis, fast_model_from_fcidump, foster_boys_basis,
        molecular_orbital_candidates, mp2_natural_orbital_basis,
        natural_orbital_basis_from_rdm1, pilot_ci_natural_orbital_basis,
        rotate_fcidump, run_adaptive_orbital_acase, select_orbital_basis,
    )


def __getattr__(name: str):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from . import orbital_selection
    value = getattr(orbital_selection, name)
    globals()[name] = value
    return value
