# Documentation guide

This guide connects the package's current interfaces to the contracts, research
results and reproduction instructions that describe them. The project is research
software: an implemented interface, a passing test, a reproduced record and a
scientific advantage are different claims.

## Start here

| Need | Primary document |
| --- | --- |
| Install, try examples and choose a solver | [Project README](../README.md) |
| Understand layers, execution paths and responsibilities | [Architecture](../ARCHITECTURE.md) |
| Check Pauli, state, sector and numerical conventions | [Conventions](../CONVENTIONS.md) |
| Prepare and solve a molecular problem | [Molecular pipeline](../molecular/PIPELINE.md); [simulation suite](../molecular/README.md) |
| Inspect the current restart scope and compatibility | [Restart roadmap](restart/README.md), [contract](restart/CONTRACT.md), [compatibility](restart/COMPATIBILITY.md) |
| Reproduce a committed result | [Reproduction ledger](../REPRODUCING.md), starting with the campaign links below |

The README is the entry point, not a complete API or evidence specification.
The architecture describes design boundaries; conventions define mathematical
semantics; workflow guides give usage and scope. For a particular experimental
claim, use its declaration, result record and checker together.

## Workflows and contracts

| Task | Guide | Boundary |
| --- | --- | --- |
| Reuse exact molecular inputs | [Molecular pipeline](../molecular/PIPELINE.md) | Preparation, solve and optional validation are separate; storage choices do not bound total RSS. |
| Use the shared result and export | [Unified workflow](restart/UNIFIED_WORKFLOW.md) | Opt-in wrapper; provider preparation, independent validation and persistent storage remain caller responsibilities. |
| Recover roots with sector actions | [Sector actions](restart/SECTOR_ACTIONS.md) | Bounded numerical recovery and residuals do not by themselves identify the ground root. |
| Sample projections and ratios | [Sampled ratio](restart/SAMPLED_RATIO.md), [cross-domain validation](restart/CROSS_DOMAIN_RATIO.md) | Independent pilot/evaluation stages, denominator checks and declared input scope matter. |
| Evaluate pilot-selected Ritz directions independently | [Frozen directions](restart/FROZEN_DIRECTIONS.md) | Fresh conditional quotient inference; selection gaps remain and are reported separately. |
| Challenge a joint-screened direction without a reference anchor | [Paired direction contrasts](restart/DIRECTION_CONTRASTS.md) | Independent shared-histogram covariance and heuristic selection; fresh final quotient, separate simultaneous contrast bounds. |
| Calibrate readout and optimize independent endpoints | [Calibrated readout](restart/CALIBRATED_READOUT.md) | Product assignment with finite calibration uncertainty, shared covariance, fixed/anytime bounds and signed overlapping coefficients; gate/model bias explicit. |
| Trade shot variance against declared gate bias | [Bias-aware splitting](restart/BIAS_AWARE_SPLITTING.md) | Opt-in `bias_weight > 0` convex ADMM/active-set solver with Fenchel dual gap; requires explicit per-setting gate envelopes and does not correct gate bias. |
| Run the automatic sampled default or reproduce the legacy result | [Auto sampled](restart/AUTO_SAMPLED.md) | Pre-shot policy guards, noise declarations, independent quotient scope, full physical ledger; exact and explicit adaptive contracts unchanged. |
| Compile graph readouts | [Graph readouts](restart/GRAPH_READOUTS.md) | Logical circuit results are distinct from matched-accuracy shot costs or measured hardware gains. |
| Plan weighted and noise-gated measurements | [Weighted measurement](restart/WEIGHTED_MEASUREMENT.md) | Variance-first `R_hat` and GALIC 2Q-gate budgets are software/accounting diagnostics, not hardware or matched-accuracy claims. |
| Accelerate Pauli algebra and bank collation beyond 31 qubits | [SoA Pauli kernel](restart/SOA_KERNEL.md) | Opt-in `PauliSoA` / `GlobalSoABank` (width-selected and multiword `n > 32`, zero `lru_cache`, optional CuPy/PyTorch CUDA); hardware-dependent engineering speedups, not a quantum cost claim. |
| Report sampled second moments and real-time responses | [Phase 15/16 completion](restart/PHASE15_16_COMPLETION.md), [completion contract](restart/PHASE15_16_COMPLETION_CONTRACT.md) | The sampled and polynomial workflows have declared input, uncertainty, truncation and conditioning limits. |
| Record, resume and validate executions | [Runner and artifacts](restart/RUNNER_ARTIFACTS.md), [replay verification](restart/REPLAY_VERIFICATION.md) | Immutable receipts and recorded numerical replay do not imply byte-identical strict replay. |
| Choose a phase convention | [Deterministic phase pivot](deterministic_phase_pivot.md) | The tolerance-based convention is opt-in and changes the representative, not the state ray. |
| Select orbital bases, evaluate tail bounds, and run joint benchmarks | [Extensions guide](extensions.md), [joint benchmark results](../benchmarks/joint_accuracy/results.md) | Oracle-free orbital preprocessing; exact-oracle tail bound diagnostic; joint accuracy, fidelity, rank, conditioning, shot, and classical-cost benchmark. |

## Research evidence and reproduction

Each declaration fixes the relevant comparison and cost boundary; the linked
result or workflow gives its conclusions and limitations. The
[reproduction ledger](../REPRODUCING.md) holds detailed commands, pinned
environments, provenance and checker scopes. Consult the specific sections
before attempting a replay. The [independent-check priorities](restart/INDEPENDENT_CHECK_PRIORITIES.md)
identify what is checked independently and what remains outside those checks.

| Research question | Declaration or protocol | Result and interpretation |
| --- | --- | --- |
| Do sampled ratios reduce cost across declared inputs? | [Original protocol](restart/SAMPLED_RATIO.md), [cross-domain protocol](restart/CROSS_DOMAIN_RATIO.md) | Both all-input 20% cost hypotheses closed negative; a TFIM-only saving is not a molecular or ground-state-accuracy claim. |
| Does noise-aware selection improve held-out equal-shot performance? | [Noise-aware selection](restart/NOISE_AWARE_SELECTION.md) | The declared held-out criterion closed negative. |
| Do intervals on measured Ritz values reach their nominal coverage? | [Interval-coverage declaration and result](restart/INTERVAL_COVERAGE.md) | No construction was calibrated for every estimator on three four-qubit banks; the basic bootstrap came closest on thresholded solves. Small systems and ideal shots only. |
| Does targeting shots at the Ritz value save shots, and is a stopped interval valid? | [Target-aware acquisition declaration and result](restart/TARGET_ACQUISITION.md) | Never dearer at matched error and 1.4 to 2.7 times cheaper in five of eight cells. The stopped interval over-covered on three four-qubit banks and under-covered on the held-out six-qubit bank. Small systems and ideal shots only. |
| Does a bootstrap interval at the acquisition stop restore coverage? | [Bootstrap interval at the acquisition stop](restart/BOOTSTRAP_STOP.md) (criteria fixed before a fresh-seed run, not a Git-provable declaration) | Yes on the declared study's four spin banks: 99% to 100% coverage on the held-out six-qubit bank, where the delta interval covered 84.5% to 93.5%. Median width 1.2 to 2.0 times the delta interval there and up to 7.2 times on another bank. Stopping only when the bootstrap also meets the target cost up to 3.2 times the shots and was not adopted. |
| Does refitted symmetry correction retain molecular interval coverage? | [Preregistered molecular interval coverage](restart/MOLECULAR_INTERVAL_COVERAGE.md) | LiH/H4, fixed shots, 256 paired outer replicas: no rejection of 95% corrected-spread coverage, median width 22–46% smaller and point RMSE 18–50% lower. 68% spread coverage descriptively below nominal in all cells. |
| Does adaptive symmetry-corrected acquisition stopping work on molecules? | [Preregistered molecular adaptive stopping](restart/MOLECULAR_ADAPTIVE_STOP.md) | 256 acquisitions on LiH/H4; all meet the 1.6 mHa estimated-SE target. Primary 95% CV schedule-spread coverage 62/64 and 61/64; neither rejects nominal coverage. Mean shot savings 16.4% and 34.7%; H4 RMSE rises 12.4%. Stable rank, ideal shots only, not an anytime-valid interval. |
| Does the SE stop retain precision when molecular rank changes? | [Preregistered stretched molecular rank stress](restart/STRETCHED_MOLECULAR_STOP.md) | Negative for precision: ten-/twelve-qubit LiH/BeH2, rank changes in 55/128; all meet the 1.6 mHa estimated-SE target but 39/128 miss it in absolute error (all 24 reduced-rank stops). Neither CV 95% spread primary cell rejects coverage; LiH CV median width 531.6 mHa. Engineered stress, ideal shots only. |
| Can an opt-in rank/margin or bootstrap-width guard address false precision stops? | [Preregistered rank-aware stopping comparison](restart/RANK_AWARE_STOP.md) | Both rank/margin feasibility cells pass: 31/32 true stops vs 25/32 for SE-only, no reduced-rank stops; 77–87% fewer mean shots than fixed budget. Width-only 32/32 true stops at higher shot/solve cost. Small engineered stress, not a guarantee. |
| Do weighted $k$-commuting grouping, Ritz replanning, and GALIC noise gating improve density-free adaptive precision? | [Preregistered weighted precision study](restart/WEIGHTED_PRECISION.md) | 1,408 acquisitions (3.14B shots; 0 failures; 4 `beh2_8q` width-guard exhaustions). P1a passes 8/9 cells (2.5–13.6× fewer mean shots vs. LDF; discrete-grid tie on `lih_8q` $k=8$). Paid-pilot `ritz_si_fc` cuts `beh2_8q` another 2.5×, while `lih_8q` `si_qwc` beats FC 2.5× via state covariance. P2 passes (`16/16` true stops on stretched 10q LiH; `si_k2` cuts mean shots 30% vs. `ldf_qwc`). P3 passes 6/6 pure-2Q noise cells (tight GALIC cuts bias 5.3–13.4×); unmitigated readout flip (`sc_card_full`) dominates all arms (`+62` to `+135 mHa`). |
| Can symmetry shifts cut the shots a measured Ritz value needs? | [Symmetry-shift control variates](restart/SYMMETRY_SHIFTS.md) (exploratory, not declared) | 1.4 to 7 times lower mean-squared error at fixed shots on three spin-adapted molecular banks. With targeting on a six-qubit bank, 9 to 13 times fewer shots to a standard-error target, with the stopped interval covering. On H4, 10.5 times fewer shots with targeting alone and 12.6 times with the correction too (40 replicas). Needs generators that conserve the charge; none of the declared spin banks does. |
| Can observables or projected quantities remain stable under noise? | [Observable-noise investigation](restart/OBSERVABLE_NOISE.md) | Exploratory bounded study; stability of an observable or overlap does not establish stable Ritz energies. |
| Does independent frozen-direction evaluation resolve span bias? | [Frozen direction matched screen](restart/FROZEN_DIRECTIONS.md) | 640 attempts; lower-budget natural BeH2 joint selection gap 23.9 mHa versus 0.74 mHa for the validation-selected portfolio. The portfolio does not win at matched budget; joint is strongest at the higher budget. |
| Do anchor-free paired contrasts rescue excluded directions? | [Discarded-direction contrast screen](restart/DIRECTION_CONTRASTS.md) | 1,120 attempts; under-correlated BeH2 at 1.4M shots: joint median gap 49.93 mHa versus 0.36 mHa paired, 23/24 beneficial switches. No rigorous negative contrast and no uniform matched-cost win over direct raw. |
| Does calibrated mitigation and protected allocation improve matched-cost endpoints under noise? | [Calibrated readout screen](restart/CALIBRATED_READOUT.md) | 1,500 attempts; 10% protected/split improves all six ideal median errors; asymmetric assignment mitigation cuts compact LiH/BeH2 errors to <1 mHa. Gate bias remains and variance-only splitting is not universally best; model-mismatch cell flagged. |
| Does the automatic sampled policy dispatch safely and improve at matched budget? | [Auto integration screen](restart/AUTO_SAMPLED.md) | 288 workflow arms; declared auto improves 7/8 median bank discrepancies, gates split on known zero bias, 95/95 declared bounded fixed quotients covered. Unknown noise stays unmitigated; legacy remains available. |
| On stretched H2O, does direction selection or measurement fail, and does plain QWC compete? | [H2O naive-baseline screen](restart/H2O_NAIVE_BASELINE.md) | 32 families at 1M shots per arm: 0/32 pilot directions within 1.6 mHa of the bank root (median selection error 97 mHa, full rank kept). At the same direction, the covariance-aware endpoint beats plain uniform QWC in 30/32 (median endpoint error 16.5 vs 114 mHa; SE 6.5x smaller). Rescue has no alternative candidates here. Ideal shots only. |
| Can covariance-aware acquisition improve the stretched-H2O pilot direction at equal cost? | [H2O two-stage direction pilot](restart/H2O_DIRECTION_PILOT.md) | 32 paired families at 499,968 ideal pilot shots per arm. Median direction error is 92.38 mHa uniform, 71.67 endpoint-targeted, and 69.87 direction-targeted (primary 22/32, p = 0.050). The declared equal-weight stage combination limits the targeted arms; an exploratory shot-weighted re-analysis of the same draws gives 15.28 and 12.68 mHa. The half-pilot portfolio meets the declared contrast criterion (12/32) but is not the next priority. |
| Does a shot-weighted targeted pilot replicate on fresh seeds and carry through to a held-out energy? | [H2O pooled two-stage pilot](restart/H2O_POOLED_PILOT.md) | Preregistered, 32 families at 1M shots per arm. Direction-targeted shot-weighted pooling: median selection error 13.43 vs 92.65 mHa uniform and held-out bank error 23.34 vs 92.46 mHa (32/32 each, p = 4.7e-10); outcome adopt. The comparison detected no advantage for either targeting rule. Endpoint error (14.3 mHa) is comparable to selection error. Every median bank error exceeds 1.6 mHa. Ideal shots only. |
| Does pooling improve variance calibration, and do independent half pilots improve the direction? | [H₂O covariance, contrasts, budgets and noise](restart/H2O_POOLED_CONTRAST.md) | Pooling with adaptive shrinkage lowers the variance ratio from 2.67× to 1.43×. The contrast screen failed. At 16M ideal shots the pooled control reached the bank threshold in 8/8 trials. Includes simulated asymmetric assignment and gate errors at 4M. |
| Does gate calibration remove the frozen-direction shift? | [H₂O gate mitigation](restart/H2O_GATE_MITIGATION.md) | The matched 4M-shot simulation passed the bias and variance screen on eight known pilots. Median bias fell to 0.68 mHa. Median absolute bank error remained 4.07 mHa. |
| Does gate correction help selection and transfer across locations? | [H₂O pilot correction and drift](restart/H2O_GATE_TRANSFER.md) | Pilot correction failed at both budgets. Endpoint-only correction at 16M reached the bank target in 2/8 stable families and 0/8 with a 20% increase in gate errors. |
| Does refreshing the full calibration map handle drift? | [H₂O spatial refresh](restart/H2O_SPATIAL_REFRESH.md) | Median absolute bias stayed at or below 0.50 mHa. Falling rates yielded 4/8 paired wins. Only rising rates reached 6/8 bank hits. |
| How much can endpoint reallocation and coefficient refits save? | [H₂O endpoint variance](restart/H2O_ENDPOINT_VARIANCE.md) | Reallocation alone cut shot variance by about 5%. Three refits brought the reduction to about 16%. Only 3/8 bank estimates met the accuracy target per channel. |
| Do corrections transfer across molecules and unknown readout layouts? | [Mixed-input calibration and shot cost](restart/MIXED_CHANNEL.md) | Tests joint inversion, randomized readout, twirled ZZ and interval coverage on four banks. |
| Can the existing shots correct both faults? | [Joint assignment and spectator probes](restart/WATER_JOINT.md) | Compares both planners after pair inversion and simultaneous spectator calibration on fresh water families. |
| What happens when the error model misses correlations? | [Water readout and gate crosstalk](restart/WATER_CROSSTALK.md) | Tests correlated bit assignments and CZ spectator flips separately and together with fixed marginal readout rates. |
| Does water planning tolerate calibration mismatch? | [Forward planning confirmation](restart/WATER_PLANNER.md) | Compares empirical and model planning in 32 fresh families, with separate criteria for conditional precision and measured bank hits. |
| Which allocation survived independent confirmation? | [Ordinary endpoint and calibration](restart/ORDINARY_SEQUENCE.md) | The 3.92M pilot passed on water and H₄. LiH retains 7.84M. The study also tests a charged census, repeated reads and water precision. |
| Can pilot shots move to the endpoint under leakage? | [Diagonal protection and shot allocation](restart/DIAGONAL_BUDGET.md) | Halving the pilot lowered loss on clean water and H₄. The guard conserved the mixed observable. At 1% leakage both missed the ideal bank. |
| Does spin projection improve pilot selection? | [Three-molecule pilot and leakage tests](restart/SECTOR_PILOT.md) | Better selections in 24/24 pairs. Adjacent protection exceeded the variance limit. Water still missed the bank target. |
| Which basis and coefficient constraints reduce shot noise? | [H₂O basis and sector comparison](restart/H2O_BASIS_CONSTRAINTS.md) | On eight fixed pilots, spin-sector equality reduced graph shot variance by about 81%. Accuracy still missed the screen. A wrong particle count can invalidate the estimator. |
| Does scalable regularized covariance-optimal coefficient splitting reduce held-out H2O endpoint error at matched budget? | [H2O scalable covariance-split endpoint](restart/H2O_SPLIT_ENDPOINT.md) | Preregistered, 32 fresh families at 1M shots per arm on the full 16,811-word bank (stage-one-only covariance). Existing default ridge (`0.001`) overfits 186-shot covariances (14.44 vs 14.05 mHa assigned, 34.8x obs/pred variance). Primary regularized split (`ridge = 0.10`) cuts median held-out endpoint error 57.5% to 5.97 mHa (23/32 wins, p = 0.020, 5.53x implied shot efficiency, 32/32 covered; outcome `adopt_regularized`) and cuts bank error to 12.96 mHa (pilot-selection-limited at 12.84 mHa). Ideal shots only. |
| Do residual packets improve the classical work/accuracy tradeoff? | [Packet budget declaration](../benchmarks/PACKET_BUDGET_CONVERGENCE_DECLARATION.md) | [Budget report](../benchmarks/results/packet_budget_convergence.md): mixed compactness and substantial action cost; the packet performance line is closed. |
| What do sparse growth and caching change? | [Sparse packet declaration](../benchmarks/SPARSE_PACKET_WORK_DECLARATION.md), [cache declaration](../benchmarks/EXACT_PROJECTION_CACHE_DECLARATION.md) | [Sparse report](../benchmarks/results/sparse_packet_work.md) and [cache report](../benchmarks/results/exact_projection_cache.md) separate timing, memory, accuracy and held-out limitations. |
| How does a small molecular residual-growth comparison behave? | [H2O declaration](../benchmarks/H2O_RESIDUAL_COMPARISON_DECLARATION.md), [reuse declaration](../benchmarks/PACKET_WORK_REUSE_DECLARATION.md) | [H2O report](../benchmarks/results/h2o_residual_comparison.md) and [reuse report](../benchmarks/results/packet_work_reuse.md) are small-sector classical evidence. |

For other campaigns, use the [reproduction ledger](../REPRODUCING.md),
[benchmark declarations](../benchmarks/) and [result reports](../benchmarks/results/).
The [phase status](../PHASE_STATUS.json) tracks the research phases; the
[research plan](../PLAN.md) is a short index of the research question, current
state, manuscripts and the planned Paper B, and its detailed sections, phase
ledger included, are under [`docs/plan/`](plan/). It is not a current user
guide. The separate [interoperability roadmap](../simple_plan.md) uses
its own phase numbering. The original [restart blueprint](restart/blueprint_2026-10-24.md)
and frozen research declarations retain their historical context and should
not be silently rewritten to match a later result.

## Papers and citations

| Material | Scope |
| --- | --- |
| [Architecture paper](../paper_architecture/README.md) | Software architecture and evidence; [arXiv:2609.23059](https://arxiv.org/abs/2609.23059). |
| [Compactness paper](../paper_compactness/README.md) | Draft analysis of residual-packet compactness and classical costs. |
| [Measurement/ADAPT manuscript](../paper/README.md) | Measurement and adaptive-selection research. |
| [A-CASE source snapshot](../paper_acase/README.md) | Historical paper source and its own provenance boundary. |
| [DA-CASE manuscript](../paper_dacase/README.md) | Separate manuscript and validation scope. |
| [Weighted measurement & precision manuscript](../paper_weighted_precision/README.md) | Short methods paper backed by the preregistered 1,408-acquisition Commit 2 record; [arXiv:2611.39733](https://arxiv.org/abs/2611.39733). |
| [Calibrated finite-shot subspace manuscript](../paper_calibrated_subspace/README.md) | Methods draft backed by the preregistered four-bank mixed-input study (`MIXED_CHANNEL.md`) and post hoc fixed-graph shared calibration-covariance replay; simulated archived marginals only. |
| [Citation metadata](../CITATION.cff) | Software and research citations. |

Identify the method and software commit when reporting a result. Paper versions,
frozen inputs, code revisions and current implementations need not coincide.
