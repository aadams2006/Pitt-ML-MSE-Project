# Stage 5: OOF robustness, uncertainty and sensitivity

Completed November 28, 2026. Evaluation is complete; generalization and nominal interval coverage are **not established**. No holdout-driven retuning was performed. Stage 6 has not started.

## Scope and reproducibility

Run: `20261128T205052Z_AB_stage05_robustness`; 140 procedure fits plus recorded inner candidate fits, approximately 203 seconds on this CPU environment. Frozen protocol: [protocol.json](protocol.json). Raw predictions, calibration memberships, fit histories/checkpoints, source hashes and environment are in the timestamped run. Existing matching OOF predictions were reused exactly and their origins recorded. Seed-42 reconstructions used for sensitivity were checked against saved predictions.

Primary cohort: 126 experimental readings in 36 solvent-by-concentration conditions. Five grouped outer folds, three leave-solvent-out folds, and numeric bottom/top 20% concentration holdouts; point seeds 11/42/73. Conditions, not readings, define split boundaries. Unknown experimental batches remain an unquantified dependence risk. Synthetic samples do not enter training or evaluation.

Task A predicts bonded/mobile thickness from recipe inputs without any measured thickness at inference. Task B predicts components conditional on supplied total thickness and other historical inputs; it is not a recipe-only result. A compares the fixed clipped NN against the frozen nested analytical/tree selection procedure. B compares the original row-weighted bounded NN against its matched-training RF. No curvature/LLD/velocity loss is enabled; these results do not validate an LLD mechanism or an optimally tuned universal PINN.

## Point accuracy and distribution shift

Numbers below average condition RMSE across three seeds, in nm. LOSO pooled scores are descriptive summaries of these three solvents, not a population inference.

| task | procedure | target | grouped_cv | leave_one_solvent_out | ood_high_concentration | ood_low_concentration |
| --- | --- | --- | --- | --- | --- | --- |
| A | clipped_recipe_nn | bonded_nm | 0.0935 | 0.3693 | 0.2680 | 0.1052 |
| A | clipped_recipe_nn | mobile_nm | 0.7664 | 2.8357 | 3.9883 | 0.3011 |
| A | clipped_recipe_nn | total_nm | 0.7538 | 2.8971 | 3.9058 | 0.2408 |
| A | simple_selected | bonded_nm | 0.1081 | 0.1786 | 0.1708 | 0.1354 |
| A | simple_selected | mobile_nm | 0.3221 | 12.1292 | 2.7408 | 0.1418 |
| A | simple_selected | total_nm | 0.3073 | 12.1409 | 2.7539 | 0.1450 |
| B | historical_bounded_nn | bonded_nm | 0.1065 | 1.0318 | 0.4240 | 0.1476 |
| B | historical_bounded_nn | mobile_nm | 0.1065 | 1.0318 | 0.4240 | 0.1476 |
| B | historical_rf | bonded_nm | 0.1018 | 0.2717 | 0.1814 | 0.1048 |
| B | historical_rf | mobile_nm | 0.1018 | 0.2717 | 0.1814 | 0.1048 |

### Each held-out solvent

| task | procedure | target | ethyl_acetate | hexane | toluene |
| --- | --- | --- | --- | --- | --- |
| A | clipped_recipe_nn | bonded_nm | 0.5218 | 0.3399 | 0.1640 |
| A | clipped_recipe_nn | mobile_nm | 0.9781 | 3.6724 | 2.2553 |
| A | clipped_recipe_nn | total_nm | 1.4196 | 3.6514 | 2.3318 |
| A | simple_selected | bonded_nm | 0.2614 | 0.1544 | 0.1172 |
| A | simple_selected | mobile_nm | 0.8577 | 4.1442 | 21.3516 |
| A | simple_selected | total_nm | 0.9740 | 4.0606 | 21.3926 |
| B | historical_bounded_nn | bonded_nm | 0.3964 | 1.4941 | 0.2553 |
| B | historical_bounded_nn | mobile_nm | 0.3964 | 1.4941 | 0.2553 |
| B | historical_rf | bonded_nm | 0.2966 | 0.3260 | 0.1227 |
| B | historical_rf | mobile_nm | 0.2966 | 0.3260 | 0.1227 |

Errors increase sharply beyond supported conditions. The simple A procedure has better grouped mobile/total accuracy but can fail severely in solvent transfer; the NN also degrades substantially under shift. B RF is more robust than B NN in the tested shifts. These rankings do not justify selecting or tuning anew using these test results. Full per-seed, per-fold, per-solvent RMSE/MAE and final-output bound violations are in `stage_05/robustness_metrics.csv`; largest individual failures are in `largest_errors.csv`.

The similarly named CSV inside the raw run retains inherited `raw_prediction` diagnostic conventions from earlier phases. Use the Stage 5 analysis CSV for consistent final-output physical violation comparisons. Nonnegative clipping and B bounds do not establish physical mechanism validity. Historical B RF violates the supplied-total bound in 4.8–7.1% of LOSO readings across seeds, with a maximum violation of 0.0917 nm (negative derived mobile thickness). Its better RMSE therefore does not imply universal physical validity; raw RF outputs are retained rather than retroactively clipped.

## Split-conformal intervals

For each outer split, 35% of development conditions form calibration; proper training and internal neural validation exclude all calibration/test conditions. One fixed seed (42) is used. Calibration scores are maximum absolute residual across readings in each condition, separately for each target. The radius is order ceil((G+1)*0.8), or infinity when unavailable. Intervals are centered on the independently calibrated model, not the three-seed point predictor. A intervals intersect nonnegative thickness; B intervals intersect [0, supplied measured total]. Empty intersections remain empty and count uncovered. Bounds do not remove uncertainty in the supplied total.

| task | procedure | target | group_simultaneous_coverage_80 | mean_width_nm |
| --- | --- | --- | --- | --- |
| A | clipped_recipe_nn | bonded_nm | 0.8056 | 0.4425 |
| A | clipped_recipe_nn | mobile_nm | 0.7778 | 2.3812 |
| A | clipped_recipe_nn | total_nm | 0.7778 | 2.5016 |
| A | simple_selected | bonded_nm | 0.8056 | 0.3488 |
| A | simple_selected | mobile_nm | 0.7222 | 0.6548 |
| A | simple_selected | total_nm | 0.6667 | 0.7572 |
| B | historical_bounded_nn | bonded_nm | 0.7778 | 0.6747 |
| B | historical_bounded_nn | mobile_nm | 0.7778 | 0.6747 |
| B | historical_rf | bonded_nm | 0.6667 | 0.3530 |
| B | historical_rf | mobile_nm | 0.6667 | 0.3530 |

The nominal 80% intervals under-cover several grouped-OOF outcomes, reaching only 66.7% condition coverage. Do not claim calibrated 80% reliability. Coverage/width by protocol, fold and solvent, including infinite radii/width and empty intervals, are in `interval_coverage_width.csv`. Each target is calibrated separately; no joint bonded/mobile/total guarantee is asserted. Exchangeability is questionable even within grouped CV and unsupported across held-out solvents or concentrations. Do not adjust alpha after seeing these results.

## Paired descriptive uncertainty

Each condition's reading MSE is averaged across seeds before 2,000 paired bootstrap resamples. Pooled grouped/edge splits retain the observed solvent mix; LOSO has only within-held-solvent ranges. Seeds and folds are not independent replication units. The table uses sqrt(mean seed-averaged condition MSE), which differs from the mean seed RMSE above. Negative difference favors model A.

| task | target | model_a | model_b | rmse_difference_nm | descriptive_p025_nm | descriptive_p975_nm |
| --- | --- | --- | --- | --- | --- | --- |
| A | bonded_nm | clipped_recipe_nn | simple_selected | -0.0146 | -0.0394 | 0.0096 |
| A | mobile_nm | clipped_recipe_nn | simple_selected | 0.4518 | 0.0370 | 0.7959 |
| A | total_nm | clipped_recipe_nn | simple_selected | 0.4534 | 0.0484 | 0.7865 |
| B | bonded_nm | historical_rf | historical_bounded_nn | -0.0053 | -0.0290 | 0.0174 |
| B | mobile_nm | historical_rf | historical_bounded_nn | -0.0053 | -0.0290 | 0.0174 |

These are descriptive 2.5/97.5 percentile ranges conditional on fitted folds, not definitive significance tests or uncertainty over future solvents, unknown batches or model refitting. Draw indices and condition errors are saved in `bootstrap_draws/` for independent reconstruction.

## Summary-record inclusion sensitivity

Fifteen valid summaries expand the cohort to 141 records/40 conditions; four conditions occur only in summaries. A new common five-fold group partition of this expanded cohort is used for BOTH arms. Training with/without summaries is compared on identical original primary test records; each of the 126 appears once. Seed 42 only. Internal model selection stays training-only. Therefore compare the paired arms below, not either arm against the differently partitioned primary grouped score.

| task | procedure | target | condition_rmse_nm_without | condition_rmse_nm_with | change_percent |
| --- | --- | --- | --- | --- | --- |
| A | clipped_recipe_nn | bonded_nm | 0.0911 | 0.0976 | 7.1937 |
| A | clipped_recipe_nn | mobile_nm | 0.5221 | 0.8012 | 53.4553 |
| A | clipped_recipe_nn | total_nm | 0.5022 | 0.7871 | 56.7272 |
| A | simple_selected | bonded_nm | 0.1091 | 0.1173 | 7.5093 |
| A | simple_selected | mobile_nm | 0.3135 | 0.2553 | -18.5790 |
| A | simple_selected | total_nm | 0.3066 | 0.2716 | -11.4127 |
| B | historical_bounded_nn | bonded_nm | 0.1548 | 0.1551 | 0.2143 |
| B | historical_bounded_nn | mobile_nm | 0.1548 | 0.1551 | 0.2143 |
| B | historical_rf | bonded_nm | 0.1069 | 0.1079 | 0.9672 |
| B | historical_rf | mobile_nm | 0.1069 | 0.1079 | 0.9672 |

Recipe NN mobile error rises approximately 53%; analytical mobile error improves approximately 19%. This sensitivity prevents strong recipe-model robustness claims. B errors change much less in this particular check. The physically invalid `toluene:44` remains excluded, with original values retained; no correction or fabricated replicate identity was introduced.

## Input perturbation sensitivity

100 draws per test reading reuse paired within-condition total/uncoated residuals from training replicates only. Singleton groups cannot supply residuals. Same-solvent residual pools are used when available; solvent holdouts borrow a pooled training-solvent distribution and are flagged. Inputs are projected to valid numerical ranges, with clipping frequency recorded. Targets stay unchanged. This is an empirical perturbation diagnostic, not measured instrument precision, new data or a coverage guarantee. Recipe-only A predictions are invariant up to float32 rounding. Task B sensitivity is conditional on the proxy noise assumptions. Full shifts/SDs and source-record lineage are saved; no concentration/property uncertainty is fabricated. Across evaluated contexts, maximum prediction shifts are 0.775 nm for B NN and 0.547 nm for B RF; the largest context-level median prediction SDs are 0.155 and 0.133 nm, respectively. These are maxima of diagnostics, not representative measurement error estimates.

## Validation and limitations

Ten new Stage 5 tests check split isolation, actual fit/calibration membership, quantiles, physical intersections, complete OOF coverage, summary pairing, input-noise provenance, exact reuse, metrics and bootstrap reconstruction. Historical PINN (12) and near-term (13) tests also pass. The full publication suite retains four older provenance/hash failures present in the incoming checkout: old manifests disagree with current earlier-stage sources and roadmap. Stage 5's initial manifest proves those files were not changed by this phase. LF/CRLF conversion alone does not reconcile the mismatches; do not rewrite old manifests or claim the entire suite passes. This provenance debt must be resolved against earlier commits before publication reproducibility is certified.

An initial new interval test was too strict for float32 arithmetic (observed discrepancy 1.14e-7 nm). Reconstruction now allows 2e-6 nm absolute/3e-7 relative tolerance only for interval endpoints/widths; saved predictions and coverage flags were not changed. Calibration scores/radii and lineage retain their stricter checks. Initial and final test logs are retained.

## Deliverables and next session

- [Applicability limits](applicability.md)
- [Synthetic-data decision](synthetic_use_decision.md)
- [Handoff and exact commands](HANDOFF.md)
- Figures: `figures/oof_and_shift_rmse` and `figures/group_coverage`, PNG/PDF.
- `analysis_manifest.json` records statistical output hashes; `completion_manifest.json` records the final report/source snapshot.

Stage 6 should build manuscript figures and narrative from these frozen outputs, retain failed generalization/coverage findings, and resolve the inherited provenance mismatch. It must not silently retune on the reported outer tests.
