# Publication preparation status

Current feedback revision: [paper with supplement](manuscript_revision_20261129_v2/paper_with_supplement.html), [combined source package](manuscript_revision_20261129_v2/paper_and_supplement.zip), and [change record](manuscript_revision_20261129_v2/CHANGES.md). References, affiliation, figure scales/legend and table precision are corrected. The reported Vertrel wash is marked provisional; funding, contributions, competing interests and data-release statements retain the requested PI-review placeholders. Prior drafts and numerical results are preserved.

Latest manuscript revision (November 29): [expanded paper in conventional layout](manuscript_revision_20261129/paper_draft.html), [review package](manuscript_revision_20261129/review_package.zip), and [revision notes](manuscript_revision_20261129/REVISION_NOTES.md). This revision restores earlier synthetic-data, ensemble, Bayesian-optimization and analytical work; it preserves the first draft below. Complete offline HTML and editable LaTeX are available. Revised PDF generation remains blocked by automatic approval review of unsolicited telemetry; no complete revised PDF is claimed.

Updated November 29, 2026. **Stages 1-7 analyses and PI-review draft are complete locally.** Stage 5 is committed at 4cbe101; incoming main is ec527e2. Stages 6-7 await a Git-writable session to commit. Submission readiness remains subject to scientific review and the limitations below.

- [Final handoff](FINAL_HANDOFF.md)
- [Paper draft](manuscript/paper_draft.pdf) and [supplement](manuscript/supplement.pdf)
- [Stage 6 evidence](stage_06/HANDOFF.md) and [Stage 7 handoff](stage_07/HANDOFF.md)
- [Stage 5 report](stage_05/REPORT.md), [Stage 4 report](stage_04/REPORT.md), [Stage 3 report](stage_03/REPORT.md)
- [Reproduction](stage_07/REPRODUCE.md), [validation summary](stage_07/validation_summary.json), [claims](claims.md)
- [Original roadmap](../PUBLICATION_ROADMAP_2026-12-04.md), preserved

Stage 6 supplies eight figures and nine tables from saved measured-data predictions, exact plotting CSVs and source hashes. Stage 7 supplies a new manuscript/supplement in PDF, LaTeX and Markdown, nine equations, sixteen verified references, environment/version records, data dictionary, inference example and a successful representative refit. No new tuning, augmentation, full-data deployment fit or model promotion occurred. The prior root manuscript and all incoming code/data/results are preserved; prior STATUS.md bytes are archived in stage_07.

The representative refit and checkpoint replay reproduce archived predictions within 4.44e-16 nm, with the same epoch 1356. This is not certification of every historical fit. Four older publication checksum tests remain unresolved; eight historical source entries could not be recovered from available Git versions. Exact current test counts are in validation_summary.json. Do not repeat the prior session's unconditional “all tests pass” statement for this checkout.

The paper explicitly reports shift failures, 66.7% condition coverage for some nominal 80% intervals, summary sensitivity and RF physical violations. Task A recipe prediction is separate from Task B conditional inference. The balanced conditional neural candidate remains unpromoted. Fluid-property estimates do not justify activating hydrodynamic losses.

Review PDFs were rendered from structured source with Matplotlib because no TeX engine is available; LaTeX compilation is still a portability check. Initial automatic-review telemetry blocks were resolved through inspected narrower local code paths without security changes. Git metadata remains read-only, preventing the requested commit.

Roadmap allocation: Stage 6 five hours; Stage 7 seven hours. User hands-on hours were not measured. Remaining priority is PI scientific/authorship/venue review, inherited provenance reconciliation and submission formatting, with no additional experimental data assumed.
