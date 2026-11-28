"""Render Stage 5 reports from saved evaluations; no fitting or selection."""
from pathlib import Path
import json,hashlib
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from publication_2026.common import ROOT,sha,dump
D=ROOT/'publication_2026/stage_05';run=ROOT/(D/'latest_run.txt').read_text().strip()
def table(df):
 def fmt(x):return f'{x:.4f}' if isinstance(x,float) else str(x)
 return '| '+' | '.join(df.columns)+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(map(fmt,row))+' |' for row in df.itertuples(index=False,name=None))
m=pd.read_csv(D/'robustness_metrics.csv');iv=pd.read_csv(D/'interval_coverage_width.csv');b=pd.read_csv(D/'paired_error_ranges.csv');s=pd.read_csv(D/'summary_inclusion_effect.csv');m0=m[(m.fold=='all')&(m.solvent=='all')]
pivot=m0.groupby(['task','procedure','target','protocol']).condition_rmse_nm.mean().unstack().reset_index()
loso=m[(m.protocol=='leave_one_solvent_out')&(m.fold=='all')&(m.solvent!='all')].groupby(['task','procedure','target','solvent']).condition_rmse_nm.mean().unstack().reset_index()
cov=iv[(iv.protocol=='grouped_cv')&(iv.fold=='all')&(iv.solvent=='all')][['task','procedure','target','group_simultaneous_coverage_80','mean_width_nm']]
paired=b[(b.protocol=='grouped_cv')&(b.solvent=='all')][['task','target','model_a','model_b','rmse_difference_nm','descriptive_p025_nm','descriptive_p975_nm']]
summary=s[s.solvent=='all'][['task','procedure','target','condition_rmse_nm_without','condition_rmse_nm_with','change_percent']]
figs=D/'figures';figs.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':9,'savefig.dpi':200})
fig,axes=plt.subplots(1,2,figsize=(11,4.5))
for ax,task,target in zip(axes,['A','B'],['mobile_nm','bonded_nm']):
 q=m0[(m0.task==task)&(m0.target==target)].groupby(['protocol','procedure']).condition_rmse_nm.mean().unstack();q.plot.bar(ax=ax);ax.set_title(f'Task {task}: {target.replace("_nm", "")}');ax.set_ylabel('Condition RMSE (nm)');ax.set_xlabel('');ax.tick_params(axis='x',rotation=25);ax.set_yscale('log');ax.grid(axis='y',alpha=.2)
fig.tight_layout();fig.savefig(figs/'oof_and_shift_rmse.png');fig.savefig(figs/'oof_and_shift_rmse.pdf');plt.close(fig)
fig,ax=plt.subplots(figsize=(9,4));labels=cov.task+' '+cov.procedure+' '+cov.target.str.replace('_nm','');ax.barh(labels,cov.group_simultaneous_coverage_80);ax.axvline(.8,color='black',linestyle='--',label='Nominal 80%');ax.set_xlim(0,1);ax.set_xlabel('Fraction of conditions with every reading covered');ax.legend();fig.tight_layout();fig.savefig(figs/'group_coverage.png');fig.savefig(figs/'group_coverage.pdf');plt.close(fig)
report='''# Stage 5: OOF robustness, uncertainty and sensitivity

Completed November 28, 2026. Evaluation is complete; generalization and nominal interval coverage are **not established**. No holdout-driven retuning was performed. Stage 6 has not started.

## Scope and reproducibility

Run: `20261128T205052Z_AB_stage05_robustness`; 140 procedure fits plus recorded inner candidate fits, approximately 203 seconds on this CPU environment. Frozen protocol: [protocol.json](protocol.json). Raw predictions, calibration memberships, fit histories/checkpoints, source hashes and environment are in the timestamped run. Existing matching OOF predictions were reused exactly and their origins recorded. Seed-42 reconstructions used for sensitivity were checked against saved predictions.

Primary cohort: 126 experimental readings in 36 solvent-by-concentration conditions. Five grouped outer folds, three leave-solvent-out folds, and numeric bottom/top 20% concentration holdouts; point seeds 11/42/73. Conditions, not readings, define split boundaries. Unknown experimental batches remain an unquantified dependence risk. Synthetic samples do not enter training or evaluation.

Task A predicts bonded/mobile thickness from recipe inputs without any measured thickness at inference. Task B predicts components conditional on supplied total thickness and other historical inputs; it is not a recipe-only result. A compares the fixed clipped NN against the frozen nested analytical/tree selection procedure. B compares the original row-weighted bounded NN against its matched-training RF. No curvature/LLD/velocity loss is enabled; these results do not validate an LLD mechanism or an optimally tuned universal PINN.

## Point accuracy and distribution shift

Numbers below average condition RMSE across three seeds, in nm. LOSO pooled scores are descriptive summaries of these three solvents, not a population inference.

'''+table(pivot)+ '\n\n### Each held-out solvent\n\n'+table(loso)+'''

Errors increase sharply beyond supported conditions. The simple A procedure has better grouped mobile/total accuracy but can fail severely in solvent transfer; the NN also degrades substantially under shift. B RF is more robust than B NN in the tested shifts. These rankings do not justify selecting or tuning anew using these test results. Full per-seed, per-fold, per-solvent RMSE/MAE and final-output bound violations are in `stage_05/robustness_metrics.csv`; largest individual failures are in `largest_errors.csv`.

The similarly named CSV inside the raw run retains inherited `raw_prediction` diagnostic conventions from earlier phases. Use the Stage 5 analysis CSV for consistent final-output physical violation comparisons. Nonnegative clipping and B bounds do not establish physical mechanism validity. Historical B RF violates the supplied-total bound in 4.8–7.1% of LOSO readings across seeds, with a maximum violation of 0.0917 nm (negative derived mobile thickness). Its better RMSE therefore does not imply universal physical validity; raw RF outputs are retained rather than retroactively clipped.

## Split-conformal intervals

For each outer split, 35% of development conditions form calibration; proper training and internal neural validation exclude all calibration/test conditions. One fixed seed (42) is used. Calibration scores are maximum absolute residual across readings in each condition, separately for each target. The radius is order ceil((G+1)*0.8), or infinity when unavailable. Intervals are centered on the independently calibrated model, not the three-seed point predictor. A intervals intersect nonnegative thickness; B intervals intersect [0, supplied measured total]. Empty intersections remain empty and count uncovered. Bounds do not remove uncertainty in the supplied total.

'''+table(cov)+'''

The nominal 80% intervals under-cover several grouped-OOF outcomes, reaching only 66.7% condition coverage. Do not claim calibrated 80% reliability. Coverage/width by protocol, fold and solvent, including infinite radii/width and empty intervals, are in `interval_coverage_width.csv`. Each target is calibrated separately; no joint bonded/mobile/total guarantee is asserted. Exchangeability is questionable even within grouped CV and unsupported across held-out solvents or concentrations. Do not adjust alpha after seeing these results.

## Paired descriptive uncertainty

Each condition's reading MSE is averaged across seeds before 2,000 paired bootstrap resamples. Pooled grouped/edge splits retain the observed solvent mix; LOSO has only within-held-solvent ranges. Seeds and folds are not independent replication units. The table uses sqrt(mean seed-averaged condition MSE), which differs from the mean seed RMSE above. Negative difference favors model A.

'''+table(paired)+'''

These are descriptive 2.5/97.5 percentile ranges conditional on fitted folds, not definitive significance tests or uncertainty over future solvents, unknown batches or model refitting. Draw indices and condition errors are saved in `bootstrap_draws/` for independent reconstruction.

## Summary-record inclusion sensitivity

Fifteen valid summaries expand the cohort to 141 records/40 conditions; four conditions occur only in summaries. A new common five-fold group partition of this expanded cohort is used for BOTH arms. Training with/without summaries is compared on identical original primary test records; each of the 126 appears once. Seed 42 only. Internal model selection stays training-only. Therefore compare the paired arms below, not either arm against the differently partitioned primary grouped score.

'''+table(summary)+'''

Recipe NN mobile error rises approximately 53%; analytical mobile error improves approximately 19%. This sensitivity prevents strong recipe-model robustness claims. B errors change much less in this particular check. The physically invalid `toluene:44` remains excluded, with original values retained; no correction or fabricated replicate identity was introduced.

## Input perturbation sensitivity

100 draws per test reading reuse paired within-condition total/uncoated residuals from training replicates only. Singleton groups cannot supply residuals. Same-solvent residual pools are used when available; solvent holdouts borrow a pooled training-solvent distribution and are flagged. Inputs are projected to valid numerical ranges, with clipping frequency recorded. Targets stay unchanged. This is an empirical perturbation diagnostic, not measured instrument precision, new data or a coverage guarantee. Recipe-only A predictions are invariant up to float32 rounding. Task B sensitivity is conditional on the proxy noise assumptions. Full shifts/SDs and source-record lineage are saved; no concentration/property uncertainty is fabricated. Across evaluated contexts, maximum prediction shifts are 0.775 nm for B NN and 0.547 nm for B RF; the largest context-level median prediction SDs are 0.155 and 0.133 nm, respectively. These are maxima of diagnostics, not representative measurement error estimates.

## Validation and limitations

Ten new Stage 5 tests check split isolation, actual fit/calibration membership, quantiles, physical intersections, complete OOF coverage, summary pairing, input-noise provenance, exact reuse, metrics and bootstrap reconstruction. Historical PINN (12) and near-term (13) tests also pass. The full publication suite retains four older provenance/hash failures present in the incoming checkout: old manifests disagree with current earlier-stage sources and roadmap. Stage 5's initial manifest proves those files were not changed by this phase. LF/CRLF conversion alone does not reconcile the mismatches; do not rewrite old manifests or claim the entire suite passes. This provenance debt must be resolved against earlier commits before publication reproducibility is certified.

An initial new interval test was too strict for float32 arithmetic (observed discrepancy 1.14e-7 nm). Reconstruction now allows 2e-6 nm absolute/3e-7 relative tolerance only for interval endpoints/widths; saved predictions and coverage flags were not changed. Calibration scores/radii and lineage retain their stricter checks. Initial and final test logs are retained.

## Deliverables and next session

- [Applicability limits](applicability.md)
- [Synthetic-data decision](synthetic_use_decision.md)
- [Handoff and exact commands](HANDOFF.md)
- Figures: `figures/oof_and_shift_rmse` and `figures/group_coverage`, PNG/PDF.
- `analysis_manifest.json` records statistical output hashes; `completion_manifest.json` records the final report/source snapshot.

Stage 6 should build manuscript figures and narrative from these frozen outputs, retain failed generalization/coverage findings, and resolve the inherited provenance mismatch. It must not silently retune on the reported outer tests.
'''
(D/'REPORT.md').write_text(report,encoding='utf-8')
(D/'applicability.md').write_text('''# Applicability statement

Supported claim: retrospective condition-grouped prediction on the existing experimental solvent/concentration cohort, with no independent batch validation. Task A is recipe-only; Task B requires measured total and is conditional component inference.

Unsupported claims: reliable unseen-solvent transfer; validated concentration extrapolation; guaranteed 80% interval coverage; batch-independent generalization; instrument-level uncertainty; causal or mechanistic LLD validation; synthetic-data efficacy; universal optimality of the PINN.

Use the per-solvent and low/high holdout results when communicating failure boundaries. All three solvents must be shown. The fixed speed and estimated solution properties do not identify hydrodynamic behavior. Nonnegative or mass-consistent outputs are necessary physical checks, not sufficient physical validation. Summary inclusion affects recipe conclusions; preserve the primary exclusion policy and report both sensitivity arms.

No deployment recommendation follows from this phase. Preserve the original fixed models and evaluation splits for Stage 6.
''',encoding='utf-8')
(D/'synthetic_use_decision.md').write_text('''# Synthetic-data use decision

**Exclude legacy synthetic rows from confirmatory training and evaluation.** The 3,000-row legacy dataset has no verifiable row-level parent IDs linking generated observations to experimental source conditions. See `synthetic_audit.json` and `PINN/datasets/provenance.json` for the source hash, schema and existing provenance statement.

Without those links, disjoint experimental parent conditions cannot be demonstrated across outer training/calibration/test splits. Synthetic rows must not count as independent evidence or improve apparent sample size. This is a provenance decision, not an experiment proving that augmentation is ineffective.

No new augmentation was performed. A future training-only generator would need to be fitted separately within every inner/proper training split and evaluated only on measured held-out data under a prospectively specified protocol. That is outside the frozen Stage 5 comparison. No additional experimental data is assumed.
''',encoding='utf-8')
print('Reports and figures saved')
