# Final publication handoff — November 29, 2026

## Completion and entry points

Stages 1-7 have been carried through locally to a PI-reviewable paper package. Stage 5 was committed at 4cbe101; the incoming main head for manuscript work is ec527e2. Stage 6-7 additions remain uncommitted because the active permission profile makes .git read-only. No submission, upload, deployment or model promotion was performed.

- [Paper draft PDF](manuscript/paper_draft.pdf), [LaTeX](manuscript/paper_draft.tex), [Markdown](manuscript/paper_draft.md)
- [Supplement PDF](manuscript/supplement.pdf), [LaTeX](manuscript/supplement.tex)
- [Portable review package](manuscript/review_package.zip)
- [Claim-to-evidence ledger](claims.md), [figure/table catalog](stage_06/evidence_catalog.json), [captions](stage_06/captions.md)
- [Reproduction guide](stage_07/REPRODUCE.md), [data dictionary](stage_07/DATA_DICTIONARY.md), [frozen procedures](stage_07/selected_model_procedures.json)
- [Reference verification](manuscript/reference_verification.md), [PI review items](stage_07/PI_REVIEW.md)
- [Source reconciliation](stage_07/provenance_reconciliation.json), [representative refit](stage_07/smoke_result.json), [validation summary](stage_07/validation_summary.json)

The package contains eight figures (five main, three supplemental), nine tables (five main, four supplemental), nine numbered equations and sixteen references. Figure exports are vector PDF and 300-dpi PNG with exact plotting CSVs. The old root research_paper.tex and all incoming model/data/result files are preserved. Only STATUS.md was intentionally changed among previously tracked files; its incoming bytes are also archived in stage_07/previous_STATUS.md.

## Strongest defensible findings

- The measured primary cohort is 126 readings/36 conditions, not 3,000 independent experimental samples.
- Recipe-only simple selection gives grouped mobile/total condition RMSE 0.322/0.307 nm versus 0.766/0.754 nm for clipped NN. The separate fixed local-linear mobile baseline is stronger at 0.229 nm in its archived single-seed comparison; it is not silently substituted for the Stage 5 calibrated selector.
- Conditional RF/bounded NN give bonded RMSE 0.102/0.106 nm, requiring supplied measured total. No cross-task leaderboard is valid.
- Solvent/concentration shifts cause large errors. RF solvent-holdout outputs violate supplied-total bounds for 4.8-7.1% of readings; bounds/curvature do not establish a governing coating law.
- Some nominal 80% intervals cover only 66.7% of held-out conditions. Summary inclusion increases recipe-NN mobile error by about 53.5% on paired sensitivity partitions.

## Verification and remaining qualifications

Final publication suite: **36 tests, 32 passed, four inherited provenance failures**. All seven new manuscript tests passed.

The independent manuscript tests reconstruct numerical claims, check citations/labels/source hashes, and verify preservation and a representative refit. See validation_summary.json and retained logs for exact counts, including the known historical failures. The successful smoke refit is publication_2026/runs/20261129T025524Z_A_stage07_smoke: same epoch 1356, maximum prediction difference 4.44e-16 nm for both checkpoint replay and refit. The earlier interrupted smoke directory is explicitly marked INCOMPLETE and is not manuscript evidence.

Eight historical source entries across Stages 2-4 remain unmatched to available Git versions; four earlier publication provenance tests remain unresolved. Historical hashes were not rewritten. This limits retrospective source certification even though numerical outputs and the representative current-code fit can be checked. Unknown batches, metrology/operational definitions, estimated solution properties, exploratory finalist selection and absence of external data remain explicit manuscript limitations.

No TeX engine was installed. Review PDFs were rendered locally from the same structured source using Matplotlib; LaTeX sources are supplied but not claimed compiled. The isolated renderer and revised subprocess-free smoke check completed after initial automatic-review telemetry blocks. No security settings were changed. See stage_07/render_network_audit.md. TeX compilation and journal-specific formatting remain a final portability/venue check.

## Time, scope and next priorities

The roadmap allocated five hours for Stage 6 and seven hours for Stage 7. This execution did not measure the user's hands-on hours; wall time includes tool waits and session interruption and is not a labor estimate. The representative CPU refit took about 23 seconds. No new sweep, augmentation, additional experimental collection or full-data deployment training was added.

Before December 4, prioritize PI review of scientific framing and existing metadata, author/contribution/funding decisions, data-release permissions and target venue. Resolve inherited source certification if original run-time sources can be recovered. Preserve failed transfer/coverage evidence. After funding ends, remaining work is manuscript revision, archival packaging/DOI and venue formatting; any new model search must be separately labeled exploratory rather than retuning these reported outer tests. No additional experiments are assumed.

## Commit handoff (Git-writable session)

The attempted branch creation failed to create .git/refs/heads/codex/stages-06-07-manuscript.lock. Work remains local on main, without a new commit. Inspect these new paths, then commit; pushing is a separate action:

```powershell
git status --short
git diff --check
git add -- publication_2026/STATUS.md publication_2026/FINAL_HANDOFF.md publication_2026/claims.md publication_2026/stage6.py publication_2026/manuscript_content.py publication_2026/render_manuscript.py publication_2026/stage7_docs.py publication_2026/inference_example.py publication_2026/smoke_stage7.py publication_2026/tests/test_manuscript.py publication_2026/figures publication_2026/tables publication_2026/manuscript publication_2026/stage_06 publication_2026/stage_07 publication_2026/runs/20261129T025041Z_A_stage07_smoke publication_2026/runs/20261129T025524Z_A_stage07_smoke
git diff --cached --stat
git commit -m "Complete stages 6 and 7 manuscript evidence and reproducibility package"
git status --short
```
