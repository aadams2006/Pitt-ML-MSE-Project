# Stage 5 handoff

Completed November 28, 2026. Read REPORT.md, applicability.md, synthetic_use_decision.md and protocol.json before continuing. Stage 6 has not started.

## Frozen evidence

- Incoming main commit: d5fda3d165f42562aa11749a1509373dbd3aa44f (Stage 4 committed).
- Run: publication_2026/runs/20261128T205052Z_AB_stage05_robustness.
- Stage 5 entry points: robustness_stage5.py (adapters), stage5.py (fits/evaluation), analyze_stage5.py (statistics), report_stage5.py (rendering).
- Primary 126 readings/36 conditions; task A recipe-only, task B conditional on measured total. Point seeds 11,42,73; interval/sensitivity seed42.
- Five grouped folds, three solvent holdouts, numeric low/high concentration holdouts. New proper-training/calibration fits; 2,000 paired condition bootstraps; paired summary inclusion; 100 training-residual perturbations per reading. Legacy synthetic data excluded for unverified parents.
- Preserve all earlier runs, including unsuccessful models. Do not regenerate or replace saved OOF values when drafting the manuscript.

## Results and decisions

Recipe simple model leads grouped mobile accuracy, but fails severely in solvent transfer. Recipe NN also fails to generalize broadly. Conditional RF is more robust than the historical bounded NN on these shifts. Nominal 80% intervals reach only 66.7% condition coverage for some grouped targets; no reliable coverage or generalization guarantee. Summary inclusion increases recipe-NN mobile RMSE by about 53% on the paired sensitivity partition. No post-test tuning or synthetic augmentation was performed.

## Validation and provenance debt

All ten Stage 5 tests pass, plus historical PINN 12 and near-term 13. Earlier publication numerical/fit-isolation tests pass; four earlier hash/preservation tests fail against manifests already inconsistent with the incoming checkout. Original initial run log: tests.log. Stage 5 final tests: stage5_tests_final.log. Full final suite: publication_tests_final.log. Do not state that the whole repository test suite is green.

The initial_manifest.json captures incoming bytes; all pre-existing files except the intentionally updated publication_2026/STATUS.md must still match. Older source/roadmap mismatches are not repaired by LF/CRLF normalization. Stage 6 should investigate original commits/source snapshots and document the reconciliation rather than rewriting historical hashes. This limits retrospective source certification even though predictions/metrics can be independently reconstructed.

The initial interval reconstruction test exposed float32 endpoint rounding (1.14e-7 nm); only endpoint/width assertion tolerance changed to 2e-6 nm absolute and 3e-7 relative. Radius, calibration isolation and saved coverage checks remain strict; no raw output was edited.

## Reproduce analysis without training

From repository root, using the existing Python environment:

```powershell
C:\Python312\python.exe -m publication_2026.analyze_stage5
C:\Python312\python.exe -m publication_2026.report_stage5
C:\Python312\python.exe -m unittest discover -s publication_2026/tests -p 'test_stage5*.py' -v
```

`python -m publication_2026.stage5` launches a new timestamped evaluation and changes latest_run.txt. Do not run it just to read results. Existing fitted comparisons are frozen. The completion manifest describes this delivered snapshot; regenerating files requires a new manifest rather than claiming byte identity.

## Git status and commit handoff

The active permission profile grants read-only access to `.git`. The attempted `git switch -c codex/stage-05-oof-validation` failed creating its lock; no branch or commit was created. All work remains local on main. No permissions were bypassed. In a Git-writable session, inspect the diff and then execute these narrow commands (no push implied):

```powershell
git status --short
git diff --check
git add -- publication_2026/STATUS.md publication_2026/robustness_stage5.py publication_2026/stage5.py publication_2026/analyze_stage5.py publication_2026/report_stage5.py publication_2026/tests/test_stage5.py publication_2026/tests/test_stage5_analysis.py publication_2026/stage_05 publication_2026/runs/20261128T205052Z_AB_stage05_robustness
git diff --cached --stat
git commit -m "Complete stage 5 grouped OOF robustness and uncertainty evaluation"
git status --short
```

## Next-stage boundary

Stage 6 may assemble manuscript-quality tables/figures from these outputs, reconcile inherited provenance, and explain condition/reading dependence, conditional inputs, undercoverage and failed shift tests. It must not claim Stage 5 selected an optimal model or use these outer results to tune further without explicitly defining a new exploratory analysis. No new experimental data is expected.
