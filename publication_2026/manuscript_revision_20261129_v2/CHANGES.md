# Feedback corrections — November 29, 2026

[Paper with supplement, one offline document](paper_with_supplement.html) · [Combined LaTeX source](paper_with_supplement.tex) · [Supplement alone](supplement.html)

## Completed

- Affiliation now includes **Department of Mechanical Engineering and Materials Science, University of Pittsburgh**.
- The main paper and full supplement are delivered together. Supplementary Tables S2–S4 retain bootstrap ranges, summary sensitivity and the local-linear baseline; no supplementary result was dropped.
- References are ordered by first appearance in the main text, followed by any new citations in the supplement. Multiple citations are sorted numerically. The extra period after `et al.` is removed in HTML, Markdown and LaTeX.
- Raissi, Lei and Barber references now identify their published journal versions. Landau–Levich and Derjaguin are cited alongside Wilson. There are now 20 references.
- Figure 4: the legend has reserved space above the panels.
- Figure 5: error axes start at zero, avoiding magnification of small differences.
- Figure 6b: unconnected annotated differences appear on a symmetric ±0.1 nm axis. This scale is contextual, not a claimed experimental noise level.
- Figure 7: categorical contexts use offset dots without connecting lines.
- Table 1 describes concentration in g/L, without the irrelevant thickness-unit statement.
- Table 3 R² uses four decimal places, including trailing zeros such as 0.9720. Table 4 R² uses six decimal places throughout, preserving near-unity differences instead of printing 1. Numerical CSV values are unchanged.

## Author information still required

The author subsequently recalled that coating and initial thickness measurement were followed by a wash using a solvent believed to be called "Vertrel". This recollection is now included in Section 2.2, explicitly marked provisional. The thickness instrument, product/grade, wash conditions, substrate preparation and drying details still require PI confirmation.

As explicitly requested by the author, data release, author contributions and competing interests retain clearly labeled PI-review placeholders. Funding also retains a placeholder: the author recalled a name sounding like "Sigid" and possible NSF support, but neither identity nor grant support is confirmed, so neither is credited in the manuscript. No instrument, detailed protocol, funding source, “no conflicts” declaration or redistribution permission was invented. These placeholders are intentional; the manuscript is not certified submission-ready.

## Citation verification

| Work | Verified publication | DOI / source |
| --- | --- | --- |
| Raissi, Perdikaris, Karniadakis | *Journal of Computational Physics* 378, 686–707 (2019) | 10.1016/j.jcp.2018.10.045 |
| Lei, G’Sell, Rinaldo, Tibshirani, Wasserman | *Journal of the American Statistical Association* 113(523), 1094–1111 (2018) | 10.1080/01621459.2017.1307116 |
| Barber, Candès, Ramdas, Tibshirani | *The Annals of Statistics* 51(2), 816–845 (2023) | 10.1214/23-AOS2276 |
| Landau and Levich | *Acta Physicochimica U.R.S.S.* 17, 42–54 (1942) | Original facsimile: https://iypt.ru/wp-content/uploads/2021/09/Dragging-of-a-Liquid-by-a-Moving-Plate-1.pdf |
| Derjaguin | *Progress in Surface Science* 43(1–4), 134–137 (1993), historical reprint | 10.1016/0079-6816(93)90022-N |

Publisher-indexed bibliographic records verified the journal replacements and Derjaguin reprint; some direct publisher opens returned access errors. The Landau–Levich facsimile was opened. Its original page numbers are 42–54; 141–153 is later anthology pagination. The Derjaguin entry explicitly cites the verified reprint rather than misassigning its DOI to an original 1940s record.

## Reproduction and preservation

From the repository root:

```powershell
C:\Python312\python.exe publication_2026/manuscript_feedback.py
C:\Python312\python.exe publication_2026/feedback_figures.py
C:\Python312\python.exe publication_2026/render_revision_html.py publication_2026/manuscript_revision_20261129_v2
C:\Python312\python.exe publication_2026/validate_feedback.py
```

The v1 manuscript remains unchanged. The optional directory argument added to the HTML renderer preserves its earlier default behavior. No model, prediction, dataset, split, plotting-data CSV or numerical table CSV was modified. Corrected figures were visually inspected. Checks and artifact hashes are in `validation.json` and `package_manifest.json`.

Delivery remains offline HTML plus LaTeX and figures; the previously blocked PDF build was not retried. The combined HTML embeds its figures and can be printed locally to US Letter with browser headers/footers disabled. LaTeX remains uncompiled in this session. The four inherited model-provenance failures remain outside this editorial correction and were not relabeled as resolved.
