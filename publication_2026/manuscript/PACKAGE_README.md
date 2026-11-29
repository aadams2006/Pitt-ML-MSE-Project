# Manuscript review package

Start with paper_draft.pdf and supplement.pdf. The editable sources are paper_draft.tex / supplement.tex and Markdown; paper_source.json / supplement_source.json are the renderer inputs. Sixteen references are supplied in numbered bibliography form and references.bib, with a verification ledger.

The review ZIP preserves manuscript/, figures/, tables/ and relevant handoff directories. Extract before opening LaTeX. Relative figure paths work from manuscript/. Run pdflatex twice in a TeX-equipped environment to resolve references; compilation was not available in the originating environment. The supplied PDFs were made using the recorded Matplotlib renderer.

The ZIP is a portable review/figure package, not a standalone training repository. Full scientific reproduction requires the parent Pitt-ML-MSE-Project checkout and frozen source datasets/models identified in stage_07/run_manifest.json. No data/model file is fetched automatically. Follow the reproduction guide and preserve all historic outputs.
