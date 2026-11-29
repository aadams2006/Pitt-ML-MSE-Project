# Manuscript revision — November 29, 2026

## Current draft

**Machine Learning and Physically Constrained Neural Networks for PDMS Thin-Film Thickness Prediction**

- [Main paper, offline print-ready HTML](paper_draft.html), [editable LaTeX](paper_draft.tex), [Markdown](paper_draft.md)
- [Supplement, offline HTML](supplement.html)
- [Review package](review_package.zip)

This revision expands the scientific narrative rather than changing models or rerunning experiments. The original root manuscript and the first Stage 6–7 manuscript package remain unchanged. The author line retains Alexander Adams from the original paper; coauthors, contributions and ordering still require confirmation.

## Restored coverage

| Earlier work | Revised location | Evidence and interpretation |
| --- | --- | --- |
| Direct experimental hexane models | §2.1 | Original 58-reading study; exploratory comparisons, not a stable algorithm ranking |
| CTGAN exploration | §2.1 | Original manuscript; describes the unsuccessful local trial without inventing quantitative generator comparisons |
| Bootstrap and Cholesky-correlated synthesis | §2.1 | Original method, 1,000-row hexane and 3,000-row combined corpora, physical-audit limitations |
| Solvent descriptors and units | §§2.1–2.2 | Seven-input historical formulation and subsequent g/L audit |
| Linear regression, KNN, BPNN, RF and GB | §§3.1, 4.1 | Saved benchmark metrics; distinguishes the four initial families from later GB |
| Sequential holdout and descriptor expansion | §§3.1, 4.1 | Saved original and optimized holdout summaries |
| Fixed/adaptive blending and ridge stacking | §§3.1, 4.1 | Saved ensemble OOF metrics |
| Bayesian RF optimization | §§3.1, 4.1 | 32-evaluation searches, search domains, selected parameters and distinct search/OOF scores |
| Mobile-target RF | §§3.1, 4.1 | 2,887-row population, target identity and measured-total feature dependency |
| Landau–Levich mobile comparison | §4.2 | Source-linked metrics for all three solvents; source-related RF agreement is not an external test |
| Solvent-specific amplitude/shape analysis | §4.2 | Preserved near-term manuscript results; descriptive slopes and training-only fitted comparators |
| Importance and residual interpretation | §5 | Restored qualitative findings with correlated-feature and synthetic-data qualifications |
| Later grouped validation, PINN ablations and OOF stress tests | §§3.2–3.6, 4.3–4.6 | Existing Stage 6–7 numerical evidence retained |

Three tables and two figures were added from archived numerical files. Main figures/tables are renumbered in order of appearance. The complete package has 10 figures (7 main, 3 supplemental), 12 tables (8 main, 4 supplemental), 9 numbered equations and 18 references. The historical mobile-model MAE is 0.020013 nm according to its saved optimization record.

## Layout reference

The three supplied PDFs were read: `gqzkdyycxtvt.pdf` (ICLR 2025), `dhxrkcgkvnkt.pdf` (ICML 2025), and `bjdwqfdkyftc.pdf` (NeurIPS 2026). They do not specify one common layout: ICML is two-column; ICLR and NeurIPS are single-column. This draft uses the NeurIPS-style single-column geometry, Times New Roman, 10-point body text with 11-point leading, a centered title between rules, an inset abstract, numbered headings, table captions above and figure captions below. No page limit was imposed. This is a layout adaptation, not a claim of official conference-template compliance or conference submission.

## Build and validation

The complete deliverables are offline HTML, Markdown and editable LaTeX. Open the HTML in a browser to read or print it to PDF at 100% scale, US Letter, with browser headers/footers disabled. All figures are embedded; no scripts, web fonts or network assets are loaded. Print CSS specifies the paper margins. Browser pagination may differ from TeX.

Editable LaTeX is supplied for XeLaTeX/LuaLaTeX with Times New Roman installed. Automatic approval review blocked both the attempted Tectonic build and repeated local PDF-renderer attempts because of unsolicited connections to an untrusted Visual Studio telemetry endpoint. The inspected renderer contains no network or subprocess calls, but a subsequent attempt without shell startup profiles was also blocked. No complete revised PDF or successful TeX compilation is claimed. Partial PDF files are isolated under `incomplete_build` and excluded from the review ZIP. No approval, proxy, telemetry or security settings were disabled. The successful fallback generates HTML using only Python's standard library and makes no external calls.

Rebuild from repository root:

```powershell
C:\Python312\python.exe publication_2026/revise_manuscript.py
C:\Python312\python.exe publication_2026/render_revision_html.py
C:\Python312\python.exe publication_2026/validate_revision.py
```

The revision validation checks historical source hashes, table values, citation keys, sequential figure/table labels, HTML completeness and embedded assets, relative TeX asset paths and preservation of original tracked data/code. See `validation.json`. The first partial PDF page was visually inspected for title/body typography; full rendered-page review remains pending. Model tests from the preceding phase are not represented as rerun for this editorial revision; the four inherited provenance failures remain unresolved.

## Version control

Git metadata remains read-only in this session; the work is saved locally and has not been committed. In a Git-writable session, include these additions in the Stage 6–7 commit described in `../FINAL_HANDOFF.md`:

```powershell
git add -- publication_2026/revise_manuscript.py publication_2026/render_revised_manuscript.py publication_2026/render_revision_html.py publication_2026/validate_revision.py publication_2026/manuscript_revision_20261129 publication_2026/STATUS.md
git diff --cached --stat
```

The ZIP is a portable review/source package. Recreating historical training runs still requires the full repository and its datasets; the ZIP does not imply independent verification of every historical fit.
