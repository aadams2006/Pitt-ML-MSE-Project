# Stage 6 handoff

Eight figures (five main, three supplemental) and nine tables (five main, four supplemental) are generated from saved measured-data evaluations. See evidence_catalog.json, figure_manifest.json, captions.md and ../claims.md. Figures are vector PDF and 300-dpi PNG with exact CSV plotting inputs. Generator: ../stage6.py. Source provenance is bound by hashes; no new model selection was performed.

The main figures cover cohort/coverage, A parity/residuals, matched-allocation A comparisons, separate B bounds/curvature, and stress accuracy/intervals. Supplementary figures show per-solvent A errors, historical one-fold learning curves and constructed B paths (zero selected curvature in fold 1, so paths overlap).

Keep task input contracts and training allocations visible. No seed SD is a confidence interval. Do not treat synthetic rows as independent measurements. Stage 7 uses these frozen comparisons to assemble the draft, not to select another winner. Existing results and the root manuscript remain unchanged.
