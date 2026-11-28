# Stage 4 handoff — complete locally

Completed November 28, 2026. Read [REPORT.md](REPORT.md), [search_space.json](search_space.json), [candidate deployment configurations](candidate_deployment_configs.json), then Stage 5 in the original roadmap. Stage 5 has not been executed.

## Scope and authoritative run

`publication_2026/runs/20261128T153433Z_AB_stage04_neural/`

Input baseline: `publication_2026/runs/20261127T154337Z_AB_stage02_regenerated/`. Source HEAD: `085620e72e114836ff3b90ba41e1bd55e6c12810` (the user committed Stage 3 before this session). All preexisting data, code, models, results and prior handoffs are preserved; only the rolling `publication_2026/STATUS.md` was intentionally updated.

Completed 112 neural fits plus 30 matched-training RF component fits. New neural code is isolated in `publication_2026/neural_stage4.py` and `stage4.py`; the original `PINN/core.py` architecture and training API are unchanged. No additional measurements, synthetic training or assumed physical-property inputs were introduced.

## What was tested

- Separate recipe-only A network: fixed [16,16] tanh backbone, two softplus heads, training-only component scaling; total derived by addition. Matched unbounded and post-hoc clipping controls use the same inputs/splits/architecture/seeds. A never consumes measured total or uncoated thickness.
- Conditional B network: original total*sigmoid architecture with condition-balanced training data loss and checkpoint selection; the original unweighted input scaler and training-target scale are preserved for comparison. The actual historical concentration transform is natural log, not log1p. A uses log1p.
- Curvature weights {0, 0.0001, 0.001, 0.01}, selection seed 42, frozen internal grouped validation, five grouped outer folds, final seeds 11/42/73. No outer-test-driven changes or expanded architecture/LR grid.
- A concentration curvature is on normalized heads in standardized coordinates. B retains historical concentration/uncoated/total diagonal-Hessian curvature. Smoothness remains empirical, not mechanistic physics.
- Historical B row-weighted neural/RF/GB results reused exactly; clipped RF added as an admissibility control. A receives RF controls with the same smaller training allocation, separately labeled from full-development Stage 2/3 references.
- Forty-point concentration sweeps for each training-supported solvent range. Conditional total/uncoated are interpolated jointly between adjacent training condition means; these are constructed plausible paths, not additional experiments. No neural solvent/end-concentration holdout validation was performed in Stage 4.
- Separate all-data candidate fits: fixed 20% grouped internal validation (split seed 2026) selects weight and epoch with seed 42, then all 126 rows are fit for that frozen epoch budget. These are experimental deployment artifacts, not new held-out evidence and not recommended replacements for better references.

## Results and promotion decision

**Keep the existing conditional PINN/reference models.** The balanced conditional candidate is unstable and must not replace them. Selected-curvature mean condition RMSE is 0.288257 nm versus historical PINN 0.106119 and RF 0.101755. Seed 73 / fold 3 selected epoch 1, stopped at 151 and produced fold RMSE around 1.3655 nm. The largest error includes hexane:59 (observed bonded 0.51, predicted about 4.285 nm, supplied total 13.18). The prediction obeys the bound but is inaccurate. `conditional_failure_predictions.csv` and `conditional_failure_support.csv` preserve this diagnosis. No failed seed was excluded, and no test-informed patience/warm-up change was made.

Recipe-only selected softplus heads give bonded/mobile/total RMSE 0.093773 / 0.845358 / 0.830183 nm. Clipped unbounded heads give 0.093484 / 0.766442 / 0.753775. The matched-training RF mobile error is 1.325439 nm, while the stronger existing full-development analytical selector has 0.322110 nm. Smoothness provides only a small mobile improvement over bound-only (0.848656), not a decisive gain. The fixed simple curves and historical comparison failures remain visible.

For Stage 5, retain at most two exploratory A procedures: **clipped recipe NN** and the existing **simple analytical selector**. Validate neural transfer/endpoints before making robustness claims. For B retain **historical RF** and **historical bounded NN** as simple references; preserve historical PINN for its empirical curvature ablation. This is a shortlist for subsequent validation, not independent confirmation of a winner.

Outer-fold selected weights: A = [0.01, 0.01, 0, 0.01, 0.01]; B = [0, 0, 0.01, 0, 0.01]. Separate deployment selection chose 0.01 for both tasks, with 523 A epochs and 1123 B epochs. Different internal splits can select different settings. These exported bounded candidates are explicitly **not promoted**, especially B. No global optimality claim is warranted.

## Artifact map

- `search_space.json`, `inputs.json`, `splits.csv`: frozen policy, source/input hashes and record-ID partitions.
- `models/<fit_id>/checkpoint.pt`, `fit_record.json`, `history.csv`: every fit's weights, preprocessing, target scale, train/validation IDs and weights, selected epoch, data/curvature/validation traces.
- `fits.json`, `candidate_scores.csv`, `selected_configs_by_fold.json`, `validation_predictions.csv`: selection and fit evidence. The validation prediction table contains outer-model validation predictions; deployment-selection metrics/memberships are in its fit records and independently reconstructed from checkpoints by tests.
- `predictions.csv`, `metrics.csv`: all held-out records, seed/task/procedure labels, raw and constrained predictions, physical violation rates and paired A totals.
- `supported_sweeps.csv`, `domain_diagnostics.csv`: in-range behavior, finite values and violations. No extrapolation-validation claim.
- `deployment_configs.json`: experimental full-data artifacts, separate from scored models.
- `run_record.json`, `environment.json`: all source/artifact hashes, versions and measured runtime.
- This stage directory: report, physics ablation table and paired condition differences, raw/post-output validity, per-seed/per-solvent comparison metrics, loss diagnostics, candidate operational configs, failure diagnosis, PNG/PDF figures and manifests.
- `source_snapshot/` plus `source_snapshot_manifest.json`: exact implementation and test copies for future recovery. Do not silently edit archived source/results.

## Reproduction and inference

Use the recorded Windows Python 3.12 environment; no packages were upgraded. Run from repository root:

```powershell
python -m unittest discover -s publication_2026/tests -v
python -m publication_2026.report_stage4
# Optional full reproduction only; creates a new timestamped run.
python -m publication_2026.stage4
```

Test suite pointers resolve the `latest_run.txt` files; this handoff pins the completed run above. The report generator reads saved outputs and does not train. Neural reproduction takes several minutes on one CPU thread and must remain additive.

Restore a new checkpoint using the new loader, not the original PINN checkpoint loader:

```python
from pathlib import Path
import json
import pandas as pd
from publication_2026.neural_stage4 import NeuralFit

run = Path("publication_2026/runs/20261128T153433Z_AB_stage04_neural")
config = json.loads((run / "deployment_configs.json").read_text())[0]  # A experimental candidate
model = NeuralFit.load(run / config["checkpoint"])
# Provide valid, finite inputs with the units and columns in candidate_deployment_configs.json.
# A needs only its five recipe columns; B additionally needs valid measured total/uncoated.
# predictions = model.predict(input_dataframe)
```

A returns bonded/mobile columns; derive total by addition. B returns bonded; derive mobile from supplied valid total. Apply nonnegative component clipping when using an **unbounded A** checkpoint for the clipped-NN procedure. Do not apply the original conditional loader to A's two-head checkpoint. The shared checkpoint `cfg` includes the historical training template; `task` dispatch and the explicit whitelist determine operational inputs. The deployment-config file states the actual feature contract, and poisoning tests confirm A does not read measured thickness.

## Verification

44 tests pass: 12 historical PINN, 13 near-term and 19 publication tests (including 8 new Stage 4 tests). Logs are retained. Checks cover all source/input/artifact hashes; preservation of preexisting files; train/validation/test isolation; training-only scaling and normalized condition weights; saved checkpoint fidelity and exact selection policy; A input poisoning; differentiable finite curvature; conditional bounds; clipped controls; independent metric reconstruction; supported-range sweeps; and no mixing of deployment fits with held-out scores.

The initial Stage 4 test run exposed two **test-harness** issues: it tried to load a combined total fit ID as a single checkpoint path, and compared float32 curvature products using a tolerance slightly tighter than float32 rounding (maximum discrepancy below 1e-9). The harness now checks component checkpoint IDs and uses rtol=3e-7 for that product. `tests_initial.log` is preserved. Neither model code nor saved predictions were changed to make the tests pass.

Figures were visually inspected. Both tasks' bounded models satisfy the declared constraints on the evaluated records and supported paths. That does not establish accuracy, monotonicity, mechanistic LLD validity, or real-film realizability of constructed sweeps.

Measured runtime was 447.84 seconds for the full experiment, including deployment fits and writing artifacts; human labor was not recorded. Some fits reached the epoch ceiling, so convergence/global optimality is not claimed. Hydrodynamic, velocity-curvature and monotonicity weights remain zero because the new property columns are estimates and velocity is constant.

## Repository state and next step

Stage 3 is committed at 085620e. Stage 4 files and the updated status are saved locally but **uncommitted**: the current execution profile still declares `.git` read-only and disables escalation. That restriction was not bypassed. Once using a terminal with normal Git metadata permissions:

```powershell
git add publication_2026
git diff --cached --stat
git commit -m "Complete stage 4 constrained neural tuning and ablations"
```

No public push is implied. Stage 5 should prioritize calibration/robustness of the two shortlisted A/B procedures, neural concentration/solvent stress checks and disclosure of the conditional checkpoint failure. Reuse existing runs. Do not spend the remaining time before December 4 on an unrestricted architecture search or claim the new balanced conditional model improved accuracy.
