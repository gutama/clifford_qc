"""Finite-shot measurement layer: shared word cache, global commutator bank,
simultaneous confidence bounds, and shot-allocation policies."""

from .cache import WordCache, GroupedWordCache
from .bank import CommutatorBank
from .confidence import (simultaneous_z_radius, jeffreys_mean_var,
                         empirical_bernstein_radius, candidate_radius)
from .allocation import (
    GroupVarianceOptimal, UniformFixed, UniformDoubling,
    VarianceProportional, variance_optimal_group_plan,
)
from .grouping import qwc_basis_cover, qubit_wise_commute, qwc_groups, shared_basis
from .block_commuting import (
    block_commuting_groups,
    block_commuting_partition,
    block_ranges,
    block_wise_commute,
)
from .regrouping import (
    Regrouping,
    block_orders,
    counting_bound,
    dsatur_partition,
    isotropic_cover,
    iterated_greedy,
    permuted_codes,
    qwc_forcing_bound,
    reduce_settings,
    search_block_order,
    span_recover,
)
from .cost import (
    DeviceCard,
    SettingResources,
    break_even_surface,
    cost_schedule,
    estimator_information,
    inflate_shots_for_fidelity,
    setting_duration_us,
    setting_fidelity,
)
from .compiled import CompiledMeasurementSampler, CompiledSetting
from .planning import CompiledMeasurementPlan, compile_block_measurement_plan
from .weighted_planning import (
    GROUPING_STRATEGIES,
    GroupingMetrics,
    NoiseGatePolicy,
    WEIGHT_AGGREGATIONS,
    compare_block_rungs,
    evaluate_plan_variance,
    plan_measurement,
    ritz_sensitivity_weights,
    sorted_insertion_partition,
    word_weights,
)
from .cliques import (
    CliqueMeasurementPlan, CompiledClique, anticommuting_clique_cover,
    compile_anticommuting_clique, compile_clique_measurement_plan,
)
from .calibrated_readout import (
    ReadoutCalibration, ReadoutMoments, CoefficientSplit, BiasSplitRisk, SplitDiagnostics,
    ReadoutPlan, ReadoutEvaluation,
    readout_moments, optimize_coefficient_split, plan_readout_measurement,
    assigned_readout_estimates, evaluate_readout_plan, depolarizing_gate_bias, recount_readout_plan,
    diagnose_product_calibration,
)
from .varsi import (
    VARSI_VARIANTS,
    CandidateSelectionResult,
    CovarianceProvider,
    DeterminantCovariance,
    EmpiricalCovariance,
    ExactMVCovariance,
    HistogramCovariance,
    IdentityCovariance,
    RepackingResult,
    SparseDictionaryCovariance,
    StatevectorCovariance,
    SymplecticGroup,
    VarSIResult,
    adhoc_repack,
    evaluate_grouping_objective,
    posthoc_repack,
    ratio_influence_coefficients,
    select_grouping_candidate,
    varsi_greedy_partition,
    varsi_ordered_partition,
    varsi_partition,
    varsi_refine_partition,
)
from .sector_optimization import (
    CalibratedGroupSelectionResult,
    CandidateGroupScore,
    ColumnPriceResult,
    GroupPricingContext,
    SCCGResult,
    SectorQPState,
    ambient_rhs,
    build_ambient_constraint_matrix,
    build_reader_aggregation,
    loss_diagonal_matrix,
    orthonormal_range_basis,
    price_candidate_group,
    price_offlist_column,
    run_sccg_expansion,
    safe_screen_offlist,
    sector_basis,
    sector_restriction_matrix,
    select_calibrated_groups,
    single_loss_states,
    solve_sector_qp,
    two_loss_states,
    word_bitmasks,
)
from .adaptive_planner import (
    DEFAULT_DRIFT_PRIOR,
    DEFAULT_GAP_FLOOR,
    DEFAULT_LOSS_PRIOR,
    AdaptiveEndpointPlan,
    CalibrationSplitDiagnostics,
    DecoupledBasisPlan,
    PilotEstimate,
    SubspaceGLSPilot,
    adaptive_ridge,
    design_decoupled_bases,
    direction_transition_targets,
    electron_loss_jacobian,
    optimal_calibration_fraction,
    plan_adaptive_endpoint,
    proportional_integer_counts,
    readout_block_jacobian,
    readout_drift_jacobian,
    titterington_optimal_shares,
    walsh_transform,
)

from .propagated import (
    AssignmentBlock,
    Moment,
    PropagatedCovariance,
    PropagatedPlan,
    SettingForecast,
    calibrated_scores,
    plan_propagated_measurement,
)

__all__ = ["WordCache", "GroupedWordCache", "CommutatorBank", "simultaneous_z_radius",
           "jeffreys_mean_var", "empirical_bernstein_radius", "candidate_radius",
           "UniformFixed", "UniformDoubling", "VarianceProportional",
           "GroupVarianceOptimal", "variance_optimal_group_plan",
           "qubit_wise_commute", "qwc_groups", "qwc_basis_cover", "shared_basis",
           "DeviceCard", "SettingResources", "break_even_surface",
           "cost_schedule", "estimator_information", "inflate_shots_for_fidelity",
           "setting_duration_us", "setting_fidelity"]
__all__ += ["CompiledSetting", "CompiledMeasurementSampler"]
__all__ += ["ReadoutCalibration", "ReadoutMoments", "CoefficientSplit", "BiasSplitRisk",
            "SplitDiagnostics", "ReadoutPlan",
            "ReadoutEvaluation", "readout_moments", "optimize_coefficient_split",
            "plan_readout_measurement", "assigned_readout_estimates", "evaluate_readout_plan",
            "depolarizing_gate_bias", "recount_readout_plan", "diagnose_product_calibration"]
__all__ += ["CompiledMeasurementPlan", "compile_block_measurement_plan"]
__all__ += ["GROUPING_STRATEGIES", "GroupingMetrics", "NoiseGatePolicy",
            "WEIGHT_AGGREGATIONS", "compare_block_rungs", "evaluate_plan_variance",
            "plan_measurement", "ritz_sensitivity_weights",
            "sorted_insertion_partition", "word_weights"]
__all__ += ["CliqueMeasurementPlan", "CompiledClique", "anticommuting_clique_cover",
            "compile_anticommuting_clique", "compile_clique_measurement_plan"]
__all__ += ["block_wise_commute", "block_commuting_partition",
            "block_commuting_groups", "block_ranges"]
__all__ += ["Regrouping", "block_orders", "counting_bound", "dsatur_partition",
            "isotropic_cover", "iterated_greedy", "permuted_codes",
            "qwc_forcing_bound", "reduce_settings", "search_block_order",
            "span_recover"]
__all__ += ["VARSI_VARIANTS", "CandidateSelectionResult", "CovarianceProvider",
            "DeterminantCovariance", "EmpiricalCovariance", "ExactMVCovariance",
            "HistogramCovariance", "IdentityCovariance", "RepackingResult",
            "SparseDictionaryCovariance", "StatevectorCovariance", "SymplecticGroup",
            "VarSIResult", "adhoc_repack", "evaluate_grouping_objective",
            "posthoc_repack", "ratio_influence_coefficients", "select_grouping_candidate",
            "varsi_greedy_partition", "varsi_ordered_partition", "varsi_partition",
            "varsi_refine_partition"]
__all__ += ["CalibratedGroupSelectionResult", "CandidateGroupScore", "ColumnPriceResult",
            "GroupPricingContext", "SCCGResult", "SectorQPState", "ambient_rhs",
            "build_ambient_constraint_matrix", "build_reader_aggregation",
            "loss_diagonal_matrix", "orthonormal_range_basis", "price_candidate_group",
            "price_offlist_column", "run_sccg_expansion", "safe_screen_offlist",
            "sector_basis", "sector_restriction_matrix", "select_calibrated_groups",
            "single_loss_states", "solve_sector_qp", "two_loss_states", "word_bitmasks"]
__all__ += ["DEFAULT_DRIFT_PRIOR", "DEFAULT_GAP_FLOOR", "DEFAULT_LOSS_PRIOR",
            "AdaptiveEndpointPlan", "CalibrationSplitDiagnostics", "DecoupledBasisPlan",
            "PilotEstimate", "SubspaceGLSPilot", "adaptive_ridge", "design_decoupled_bases",
            "direction_transition_targets", "electron_loss_jacobian",
            "optimal_calibration_fraction", "plan_adaptive_endpoint",
            "proportional_integer_counts", "readout_block_jacobian",
            "readout_drift_jacobian", "titterington_optimal_shares", "walsh_transform"]
__all__ += ["AssignmentBlock", "Moment", "PropagatedCovariance", "PropagatedPlan",
            "SettingForecast", "calibrated_scores", "plan_propagated_measurement"]
