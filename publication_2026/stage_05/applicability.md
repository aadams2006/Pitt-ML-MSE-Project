# Applicability statement

Supported claim: retrospective condition-grouped prediction on the existing experimental solvent/concentration cohort, with no independent batch validation. Task A is recipe-only; Task B requires measured total and is conditional component inference.

Unsupported claims: reliable unseen-solvent transfer; validated concentration extrapolation; guaranteed 80% interval coverage; batch-independent generalization; instrument-level uncertainty; causal or mechanistic LLD validation; synthetic-data efficacy; universal optimality of the PINN.

Use the per-solvent and low/high holdout results when communicating failure boundaries. All three solvents must be shown. The fixed speed and estimated solution properties do not identify hydrodynamic behavior. Nonnegative or mass-consistent outputs are necessary physical checks, not sufficient physical validation. Summary inclusion affects recipe conclusions; preserve the primary exclusion policy and report both sensitivity arms.

No deployment recommendation follows from this phase. Preserve the original fixed models and evaluation splits for Stage 6.
