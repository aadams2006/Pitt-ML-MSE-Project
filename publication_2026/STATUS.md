# Publication preparation status

Updated November 28, 2026. **Stages 1–4 analyses complete locally. Stage 3 is committed at 085620e; Stage 4 is uncommitted. Stages 5–7 have not started.**

- [Stage 1 evidence handoff](stage_01/HANDOFF.md)
- [Stage 2 regenerated baselines](stage_02/REPORT.md)
- [Stage 3 nested-search report](stage_03/REPORT.md)
- [Stage 4 neural tuning report](stage_04/REPORT.md) and [next-session handoff](stage_04/HANDOFF.md)
- [Original roadmap](../PUBLICATION_ROADMAP_2026-12-04.md), unchanged

Stage 4 completed 112 neural fits plus matched-training RF controls using existing measured data only. It added a separate recipe-only network, tested four curvature weights with grouped validation and three final seeds, compared bounds against clipping, and saved checkpoints, complete loss traces, predictions, ablations and supported-range diagnostics. All 44 tests pass. Existing source, data, models and results remain preserved.

The balanced conditional PINN is **not promoted**: a retained seed/fold failure makes it worse overall than the existing row-weighted PINN/RF. Recipe-only clipped NN is promising relative to matched-training RF but does not replace the strong analytical reference or demonstrate solvent transfer. Exported all-data bounded checkpoints are experimental candidates, not universally optimal replacements. Fluid-property estimates do not justify enabling the inactive physics losses.

The initial cloud-only Stage 1–2 commit was unavailable, so those prerequisites were regenerated with explicit provenance before Stage 3. The user subsequently committed that work. Stage 4 changes remain local because the active environment grants only read access to `.git`. See the handoff for local commit commands when Git metadata is writable.
