# Synthetic-data use decision

**Exclude legacy synthetic rows from confirmatory training and evaluation.** The 3,000-row legacy dataset has no verifiable row-level parent IDs linking generated observations to experimental source conditions. See `synthetic_audit.json` and `PINN/datasets/provenance.json` for the source hash, schema and existing provenance statement.

Without those links, disjoint experimental parent conditions cannot be demonstrated across outer training/calibration/test splits. Synthetic rows must not count as independent evidence or improve apparent sample size. This is a provenance decision, not an experiment proving that augmentation is ineffective.

No new augmentation was performed. A future training-only generator would need to be fitted separately within every inner/proper training split and evaluated only on measured held-out data under a prospectively specified protocol. That is outside the frozen Stage 5 comparison. No additional experimental data is assumed.
