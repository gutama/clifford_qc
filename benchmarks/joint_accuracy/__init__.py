"""Joint accuracy, fidelity, conditioning, measurement, and classical-cost benchmarks."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .metrics import (
        DEFAULT_READOUT_ALPHA,
        DEFAULT_READOUT_BETA,
        JOINT_BENCHMARK_SCHEMA,
        TARGETS_MHA,
        JointInstance,
        ReadoutNoiseSpec,
        evaluate_instance,
        singlet_operator_pool,
    )

__all__ = [
    "DEFAULT_READOUT_ALPHA",
    "DEFAULT_READOUT_BETA",
    "JOINT_BENCHMARK_SCHEMA",
    "TARGETS_MHA",
    "JointInstance",
    "ReadoutNoiseSpec",
    "evaluate_instance",
    "singlet_operator_pool",
]


def __getattr__(name: str):
    # Keep the archive renderer usable without the live benchmark dependencies.
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from . import metrics
    value = getattr(metrics, name)
    globals()[name] = value
    return value
