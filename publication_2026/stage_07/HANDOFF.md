# Stage 7 handoff

The new manuscript is in ../manuscript/paper_draft.pdf, with editable LaTeX, Markdown and structured JSON. Supplementary information is separate. The root research_paper.tex is preserved. Sixteen verified references support the coating background, validation, learning algorithms and uncertainty methodology; reference_verification.md records retrieval scope and limitations.

The review PDFs use an offline Matplotlib renderer, not a TeX compilation. Source uses relative figure paths and embedded bibliography entries; a BibTeX file is also supplied. TeX compilation remains a portability check for a TeX-equipped environment, not an undisclosed successful build here. Review-page PNGs permit visual inspection.

Eight figures, nine tables and nine equations separate tasks, allocations and validation populations. Figure/table source CSVs and hashes are in stage_06. claims.md links statements to evidence. Core versions, full environment snapshot, data dictionary, run manifest and selected_model_procedures.json accompany REPRODUCE.md and the explicit-checkpoint inference example.

The successful representative run is identified by smoke_result.json. It replays and refits one Task A fold/seed, reproducing predictions within 4.44e-16 nm and selecting the same epoch (1356). This does not certify every historical fit. Initial blocked smoke artifacts are labeled INCOMPLETE and excluded from evidence. PDF/refit automatic-review interruptions were resolved by inspected, narrower local code paths without changing security settings; see render_network_audit.md.

Historical provenance remains a scientific/reproducibility limitation: eight earlier source entries are unmatched, and the four prior publication checksum tests are not fixed by rewriting manifests. Consult final validation results and ../FINAL_HANDOFF.md. PI review is still needed for metrology/operational definitions, authorship, funding and venue. No submission or model promotion occurred.
