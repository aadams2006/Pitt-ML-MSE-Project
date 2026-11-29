# Reproduction guide

Run commands from repository root. Use Python 3.12 and the pinned core packages in requirements-core.txt. environment_full.json and requirements-environment-snapshot.txt record the available environment; the full snapshot is evidence, not a portable cross-platform lock. CPU PyTorch is sufficient. Do not run legacy fixed-output scripts against historical folders.

## Rebuild manuscript evidence without training

```powershell
python -m publication_2026.stage6
python -m publication_2026.manuscript_content
python -m publication_2026.render_manuscript
python -m unittest discover -s publication_2026/tests -p 'test_manuscript.py' -v
```

Only new publication figures/tables/manuscript outputs are regenerated. Stage 2-5 results are inputs. The PDF renderer uses installed Matplotlib (Agg), local figures and local fonts, not TeX; paper_draft.tex and supplement.tex are editable LaTeX source. In a TeX-equipped environment, run pdflatex twice from publication_2026/manuscript to resolve citations. Bibliography entries are embedded; references.bib is also supplied. The review PDF is not a claim that LaTeX compiled here.

## Representative end-to-end model check

```powershell
python -m publication_2026.smoke_stage7
```

This creates a new timestamped A_stage07_smoke directory. It reconstructs Task A fold 1 / seed 42 from the original train/validation IDs, checks checkpoint inference, refits with the frozen zero-curvature unbounded policy, clips outputs, compares held-out predictions and writes metrics/history. Tolerances: absolute 2e-6 nm and relative 3e-6. It does not certify every historical fit. See smoke_result.json and validation status for whether this execution completed in the current environment.

## Explicit inference

Use the original Stage 4 checkpoint path recorded by smoke_result.json (or a named Stage 4-format checkpoint selected from its run manifest), together with the example input CSV produced by smoke reproduction:

```powershell
python -m publication_2026.inference_example --checkpoint PATH_TO_CHECKPOINT --input PATH_TO_INPUT_CSV --output NEW_OUTPUT_CSV
```

The output must not exist. A needs only concentration and four descriptors; it never reads measured thickness. B needs the six archived features including supplied total/uncoated. Positive concentrations and finite inputs are required. This example validates software usage, not applicability outside observed solvents/ranges. A raw flag exists only for reproducing unclipped ablations; the Stage 5 A finalist uses clipping.

## Integrity and determinism

CSV metric reconstruction and membership checks should be deterministic at numerical tolerance. Neural refits may vary by hardware/library despite fixed seeds. PDF bytes may differ because font embedding or metadata changes. Figure CSV inputs and code hashes support numerical traceability; byte equality is required for preserved historical evidence. Four pre-existing historical provenance tests failed in Stage 5; source reconciliation did not recover eight earlier source entries. Do not replace their hashes with current hashes to hide this discrepancy.

## Environment restrictions

The active permission profile makes .git read-only. Commit commands are provided in FINAL_HANDOFF.md for an authorized Git-writable session; no push is implied. Automatic approval review also detected an unexpected Visual Studio telemetry endpoint during rendering/refit processes. No networking/SSL/approval controls were bypassed. See render_network_audit.md and final validation status for completed versus blocked steps.
