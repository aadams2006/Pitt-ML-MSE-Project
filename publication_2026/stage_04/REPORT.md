# Stage 4: constrained neural models and validation-selected curvature

Completed November 28, 2026. Run `20261128T153433Z_AB_stage04_neural`. [Handoff](HANDOFF.md), [operational configurations](candidate_deployment_configs.json), [all run artifacts](../runs/20261128T153433Z_AB_stage04_neural/).

## Outcome

The declared tuning and ablation study is complete. “Best” means best internal validation score within the four tested curvature weights and fixed [16,16] tanh architecture; it is **not a claim of a global optimum**. All runs use existing measured data only. No architecture/LR expansion or post-test retuning was performed.

For conditional bonded inference (Task B), validation-selected curvature has mean grouped-CV condition RMSE **0.288257 nm**, versus **0.290194 nm** for balanced bound-only, **0.106119 nm** for the archived row-weighted PINN and **0.101755 nm** for archived RF. Selected minus bound-only error is -0.001937 nm; a positive value is worse. This is the direct smoothness comparison under the new training policy, not proof of physical correctness.

For recipe-only forecasting (Task A), selected curvature gives bonded/mobile/derived-total condition RMSE **0.093773 / 0.845358 / 0.830183 nm**. Selected minus bound-only mobile error is -0.003299 nm. Compare to the matched-training RF below and keep the stronger existing analytical references visible. A physically admissible output is not automatically more accurate.

Separate all-data deployment checkpoints were produced using a fixed internal grouped split (20% validation, seed 2026) to choose the curvature weight and epoch budget, then refitting all 126 rows at that frozen budget with seed 42. These checkpoints have no independent deployment-fit test score. They must not replace the out-of-fold predictions in reported validation.

## Promotion decision and observed failure

**Do not replace the existing conditional PINN with the balanced candidate.** In Task B, seed 73 / fold 3 selected epoch 1 and stopped at epoch 151; its condition RMSE is about 1.3655 nm despite a small internal validation loss. This single failure materially raises the three-seed average. It is retained in every table and is not dropped as an outlier. The selected checkpoint is reproduced by the saved history and reload test. This is evidence of training/checkpoint instability under the declared weighting policy, not evidence that the bounded architecture alone guarantees generalization. No test-informed warm-up or patience change was introduced after observing the failure.

For A, `unbounded_clipped` is a strong accuracy/admissibility control and has lower grouped-CV mobile error than the softplus route. Keep it as an exploratory neural finalist alongside the existing simple analytical selector for Stage 5, pending neural solvent/endpoint stress tests. For B retain the historical RF and historical bounded NN as the two simple references; the existing row-weighted PINN remains preserved for its curvature ablation. Do not expand the grid based on these outer scores.

The exported all-data models in `candidate_deployment_configs.json` are **experimental candidates only**, not replacements for stronger measured benchmarks. The current conditional default and all historical checkpoints remain untouched. Choosing a method for subsequent validation from inspected outer results does not create new independent validation evidence.

## Tuning policy and task separation

- Four weights only: 0, 0.0001, 0.001, 0.01. Zero is a valid selected configuration. Search seed 42; final comparisons seeds 11/42/73. Selected and zero-weight runs reuse a fit when identical.
- Fixed 16/16 tanh layers, Adam learning rate .001, weight decay .0001, at most 1500 epochs, patience 150, gradient clipping 10. Checkpoints update only for validation improvement exceeding 1e-7. Configurations and epochs are selected with grouped validation inside each outer development set; test labels never fit preprocessing, checkpoints or hyperparameters.
- Frozen five grouped outer folds and archived train/validation allocation. Training remains on the train subset even after selection so the ablations match the historical budget. No validation rows are silently added to a final evaluation fit. The separate deployment refit is explicitly exempt from being reported as an outer-test model.
- Condition-balanced data loss and checkpoint/weight selection use inverse readings per condition, normalized to mean one. Input scaling is fitted to training rows only, unweighted as in the historical conditional code. Curvature retains the row-average penalty. B retains the historical training-target scale to isolate the data/checkpoint weighting intervention.
- A uses log1p concentration plus four solvent descriptors. It has two outputs, normalized by training-only condition-weighted component standard deviations. Softplus heads enforce nonnegative bonded/mobile; total is their sum. An otherwise identical unbounded network and post-hoc component clipping are controls. Neither bounds, features nor normalization uses measured total or uncoated thickness.
- B reuses the historical conditional architecture, with **natural log concentration** (not log1p), uncoated thickness, total thickness and three solvent indicators. Its bound is total*sigmoid. The archived code and checkpoints remain unchanged. This corrects any earlier prose shorthand calling the historical transform log1p; the current implementation follows the actual code.
- A curvature penalizes the squared second derivative of each normalized output versus standardized concentration. B retains the historical diagonal-Hessian regularizer over standardized concentration, uncoated and total, including differentiation of the total-thickness envelope. This is empirical regularization, not a validated fluid-mechanics equation.
- Both tasks compare unbounded, clipped-unbounded, bound-only and validation-selected bound-plus-curvature models. B additionally reuses all three neural ablations and RF/GB predictions from the historical campaign, and adds clipped RF. A adds a condition-balanced RF fitted on exactly the neural training subset. The older A references use full outer development and are labeled accordingly.

## Task A measured grouped-CV results

Condition RMSE in nm, averaged across final seeds. The two full-development references have a larger training allocation; use matched_train_rf for the comparable allocation. No across-task leaderboard is meaningful.

| procedure | bonded_nm | mobile_nm | total_nm |
| --- | --- | --- | --- |
| bounded_selected | 0.093773 | 0.845358 | 0.830183 |
| bounded_zero | 0.093411 | 0.848656 | 0.833847 |
| matched_train_rf | 0.105298 | 1.325439 | 1.312724 |
| reference_rf_full_development | 0.104820 | 0.905344 | 0.889366 |
| reference_simple_full_development | 0.108075 | 0.322110 | 0.307253 |
| unbounded | 0.093484 | 0.777809 | 0.764941 |
| unbounded_clipped | 0.093484 | 0.766442 | 0.753775 |

## Task B measured grouped-CV results

Bonded condition RMSE, mean and sample SD across seeds. Mobile errors have equal magnitude because total is an input. Seed SD is optimization variability, not a confidence interval. Total reconstruction is not scored as a prediction for B.

| procedure | mean | std |
| --- | --- | --- |
| bounded_selected | 0.288257 | 0.312892 |
| bounded_zero | 0.290194 | 0.311463 |
| historical_bounded_nn | 0.106482 | 0.013845 |
| historical_constant_fraction | 0.509375 | 0.000000 |
| historical_gradient_boosting | 0.109670 | 0.000707 |
| historical_pinn | 0.106119 | 0.013305 |
| historical_random_forest | 0.101755 | 0.000946 |
| historical_rf_clipped | 0.101755 | 0.000946 |
| historical_standard_nn | 0.122985 | 0.018381 |
| unbounded | 0.127095 | 0.023439 |
| unbounded_clipped | 0.126444 | 0.023925 |

## Selected weights by outer fold

| task | fold | selected_weight |
| --- | --- | --- |
| A | 1 | 0.010000 |
| B | 1 | 0.000000 |
| A | 2 | 0.010000 |
| B | 2 | 0.000000 |
| A | 3 | 0.000000 |
| B | 3 | 0.010000 |
| A | 4 | 0.010000 |
| B | 4 | 0.000000 |
| A | 5 | 0.010000 |
| B | 5 | 0.010000 |

These are fold-specific validation choices; no solvent-specific winner was chosen after viewing outer outcomes. `candidate_deployment_configs.json` instead describes the separate all-data deployment fit, whose validation split differs and may select a different weight.

## Physics and weighting ablations

Mean paired change in condition RMSE across seeds; negative favors the new procedure. Full per-seed values are in `physics_ablation_table.csv`, and condition-level squared-error differences are in `paired_physics_ablations.csv`.

| task | new | reference | target | delta_condition_rmse_nm |
| --- | --- | --- | --- | --- |
| A | bounded_selected | bounded_zero | bonded_nm | 0.000361 |
| A | bounded_selected | bounded_zero | mobile_nm | -0.003299 |
| A | bounded_selected | bounded_zero | total_nm | -0.003663 |
| A | bounded_zero | unbounded | bonded_nm | -0.000073 |
| A | bounded_zero | unbounded | mobile_nm | 0.070847 |
| A | bounded_zero | unbounded | total_nm | 0.068905 |
| A | bounded_zero | unbounded_clipped | bonded_nm | -0.000073 |
| A | bounded_zero | unbounded_clipped | mobile_nm | 0.082214 |
| A | bounded_zero | unbounded_clipped | total_nm | 0.080072 |
| A | unbounded_clipped | unbounded | bonded_nm | 0.000000 |
| A | unbounded_clipped | unbounded | mobile_nm | -0.011367 |
| A | unbounded_clipped | unbounded | total_nm | -0.011166 |
| B | bounded_selected | bounded_zero | bonded_nm | -0.001937 |
| B | bounded_selected | bounded_zero | mobile_nm | -0.001937 |
| B | bounded_selected | historical_pinn | bonded_nm | 0.182138 |
| B | bounded_selected | historical_pinn | mobile_nm | 0.182138 |
| B | bounded_zero | historical_bounded_nn | bonded_nm | 0.183712 |
| B | bounded_zero | historical_bounded_nn | mobile_nm | 0.183712 |
| B | bounded_zero | unbounded | bonded_nm | 0.163099 |
| B | bounded_zero | unbounded | mobile_nm | 0.163099 |
| B | bounded_zero | unbounded_clipped | bonded_nm | 0.163750 |
| B | bounded_zero | unbounded_clipped | mobile_nm | 0.163750 |
| B | historical_pinn | historical_bounded_nn | bonded_nm | -0.000363 |
| B | historical_pinn | historical_bounded_nn | mobile_nm | -0.000363 |
| B | historical_rf_clipped | historical_random_forest | bonded_nm | 0.000000 |
| B | historical_rf_clipped | historical_random_forest | mobile_nm | 0.000000 |
| B | unbounded_clipped | unbounded | bonded_nm | -0.000651 |
| B | unbounded_clipped | unbounded | mobile_nm | -0.000651 |

The balanced bound-only versus historical bound-only comparison changes data weighting and checkpoint weighting together; it does not isolate those two changes independently. Selected versus historical PINN also changes the selected regularization weight. Clipped RF isolates simple admissibility postprocessing without retraining. Interpret these interventions according to what actually differs.

## Solvent-resolved errors

| task | procedure | target | ethyl_acetate | hexane | toluene |
| --- | --- | --- | --- | --- | --- |
| A | bounded_selected | bonded_nm | 0.102922 | 0.091868 | 0.088433 |
| A | bounded_selected | mobile_nm | 0.563709 | 1.172018 | 0.270659 |
| A | bounded_selected | total_nm | 0.537387 | 1.150630 | 0.293329 |
| A | bounded_zero | bonded_nm | 0.101917 | 0.091920 | 0.088064 |
| A | bounded_zero | mobile_nm | 0.585211 | 1.172743 | 0.260098 |
| A | bounded_zero | total_nm | 0.560468 | 1.151726 | 0.283103 |
| B | bounded_selected | bonded_nm | 0.117544 | 0.397651 | 0.092815 |
| B | bounded_selected | mobile_nm | 0.117544 | 0.397651 | 0.092815 |
| B | bounded_zero | bonded_nm | 0.117222 | 0.400508 | 0.094763 |
| B | bounded_zero | mobile_nm | 0.117222 | 0.400508 | 0.094763 |

## Domain checks and physical validity

The saved sweep diagnostics cover 270 task/fold/procedure/seed/solvent paths, each with 40 geometric concentration points restricted to the corresponding outer-training solvent range. Every path is finite: True. The maximum constrained-path bound violation is 0 nm. Raw and postprocessing violation rates on held-out observations are both saved.

For B, total and uncoated inputs are jointly interpolated between adjacent training-condition means along log concentration. These constructed paths remain within the observed training ranges and avoid arbitrary Cartesian combinations, but they are not new experiments or guaranteed physically realized films. A sweeps never consume measured thickness. No off-support sweep is presented as validation. Neural unseen-solvent and endpoint holdouts were not run in this stage and remain Stage 5 validation work.

Hard guarantees are nonnegative components for A and 0 <= bonded <= supplied valid total for B. The identity total=bonded+mobile is bookkeeping, not an independently measured conservation law. Smoothness is empirical. Solution-property estimates remain assumptions, `LLD Applicable=0`, speed is constant, and hydrodynamic/velocity/monotonicity losses remain off. There is no mechanistic PINN validation claim.

`loss_diagnostics.csv` separates checkpoint data loss, unweighted curvature and weighted curvature. For zero-weight histories, the per-epoch curvature field is zero because that loss was not evaluated in the training objective; the checkpoint curvature diagnostic is still computed and recorded. Do not interpret the disabled training-loss field as proof that the fitted function has zero curvature.

## Checkpoints, reproducibility and limits

Each new fit stores a portable PyTorch state dict, preprocessing, target scales, effective task, train/validation IDs, selected epoch, config and full loss history. Use `NeuralFit.load` from `publication_2026.neural_stage4` to restore it. The shared `cfg` inside A checkpoints contains the legacy conditional template for common training options; the **task-A whitelist in the loader**, not that template's feature list, determines actual inputs. `candidate_deployment_configs.json` explicitly lists operational inputs and transforms for each task, and the feature-poisoning tests verify A never reads measured thickness.

29 validation fits reached the 1500-epoch ceiling, and 24 selected the final allowed epoch. This bounded budget does not establish convergence or rule out better settings outside the declared search.

The run contains 112 new neural fits, plus matched-training RF controls, and took 447.84 seconds on CPU including deployment fits and artifact writing. Human labor hours were not tracked. No GPU or package upgrades were required. Input/source/artifact hashes and separate deployment provenance are saved. Historical source, datasets, models and results were preserved.

Outer results were already inspected in earlier stages. These are exploratory/development comparisons under a fixed protocol, not newly untouched confirmation. Unknown batch IDs, small condition counts and three solvents remain limitations. Formal uncertainty, calibrated intervals and stress-test claims require the next stage. Best internal validation performance does not guarantee publication readiness or global optimality.
