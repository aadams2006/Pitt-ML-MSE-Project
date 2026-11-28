"""Generate Stage 4 ablations, reports and figures without retraining."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from publication_2026.common import ROOT,sha,dump,summarize

def table(d,index=False):
 if index:d=d.reset_index()
 def fmt(v):return f'{v:.6f}' if isinstance(v,(float,np.floating)) else str(v)
 return '| '+' | '.join(map(str,d.columns))+' |\n| '+' | '.join(['---']*len(d.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(v) for v in row)+' |' for row in d.itertuples(index=False,name=None))

def run():
 stage=ROOT/'publication_2026/stage_04';r=ROOT/(stage/'latest_run.txt').read_text().strip();base=ROOT/(ROOT/'publication_2026/stage_02/latest_run.txt').read_text().strip();s3=ROOT/(ROOT/'publication_2026/stage_03/latest_run.txt').read_text().strip()
 p=pd.read_csv(r/'predictions.csv',dtype={'fold':str});m=pd.read_csv(r/'metrics.csv');fits=json.loads((r/'fits.json').read_text());selections=json.loads((r/'selected_configs_by_fold.json').read_text());deployment=json.loads((r/'deployment_configs.json').read_text());record=json.loads((r/'run_record.json').read_text())
 refs=pd.read_csv(base/'predictions.csv',dtype={'fold':str});refs=refs[(refs.task=='A')&(refs.protocol=='grouped_cv')&(refs.procedure=='rf_balanced_pooled')].copy();refs.procedure='reference_rf_full_development'
 sr=pd.read_csv(s3/'predictions.csv',dtype={'fold':str});sr=sr[(sr.task=='A')&(sr.protocol=='grouped_cv')&(sr.procedure=='simple_selected')].copy();sr.procedure='reference_simple_full_development'
 comparison=summarize(pd.concat([p,refs,sr],ignore_index=True));comparison.to_csv(stage/'comparison_metrics.csv',index=False)
 summary=comparison.groupby(['task','procedure','target','solvent']).condition_rmse_nm.agg(['mean','std']).reset_index();summary.to_csv(stage/'seed_summary.csv',index=False)
 ablations=[]
 pairs=[('bounded_selected','bounded_zero'),('bounded_zero','unbounded'),('unbounded_clipped','unbounded'),('bounded_zero','unbounded_clipped')]
 pairsB=[('bounded_zero','historical_bounded_nn'),('bounded_selected','historical_pinn'),('historical_rf_clipped','historical_random_forest'),('historical_pinn','historical_bounded_nn')]
 for task in ['A','B']:
  for new,reference in pairs+(pairsB if task=='B' else []):
   a=p[(p.task==task)&(p.procedure==new)];b=p[(p.task==task)&(p.procedure==reference)]
   keys=['seed','target','record_id','group_id','solvent'];j=a.merge(b,on=keys,suffixes=('_new','_ref'),validate='one_to_one')
   j['delta_squared_error']=(j.actual_new-j.prediction_new)**2-(j.actual_ref-j.prediction_ref)**2
   g=j.groupby(['seed','target','group_id','solvent']).delta_squared_error.mean().reset_index();g['task']=task;g['new']=new;g['reference']=reference;ablations.append(g)
 paired=pd.concat(ablations,ignore_index=True);paired.to_csv(stage/'paired_physics_ablations.csv',index=False)
 effects=[]
 for (task,new,reference,seed,target),g in paired.groupby(['task','new','reference','seed','target']):
  a=m[(m.task==task)&(m.procedure==new)&(m.seed==seed)&(m.target==target)&(m.solvent=='all')].iloc[0];b=m[(m.task==task)&(m.procedure==reference)&(m.seed==seed)&(m.target==target)&(m.solvent=='all')].iloc[0]
  effects.append(dict(task=task,new=new,reference=reference,seed=seed,target=target,delta_condition_rmse_nm=a.condition_rmse_nm-b.condition_rmse_nm,delta_condition_mse=float(g.delta_squared_error.mean())))
 effect=pd.DataFrame(effects);effect.to_csv(stage/'physics_ablation_table.csv',index=False)
 violations=[]
 for (task,procedure,target,seed),g in p.groupby(['task','procedure','target','seed']):
  magnitude=np.maximum(0,-g.prediction)
  if task=='B':magnitude=np.maximum(magnitude,g.prediction-g.total_observed)
  violations.append(dict(task=task,procedure=procedure,target=target,seed=seed,post_violation_fraction=float(np.mean(magnitude>1e-6)),post_max_violation_nm=float(magnitude.max())))
 pd.DataFrame(violations).to_csv(stage/'output_validity.csv',index=False)
 chosen=pd.DataFrame([{k:v for k,v in s.items() if k!='scores'} for s in selections]);chosen.to_csv(stage/'selected_weights.csv',index=False)
 diagnostics=pd.DataFrame([{k:f[k] for k in ['task','fold','seed','bounded','curvature_weight','selected_epoch','selected_training_data_loss','selected_training_curvature_loss','selected_training_weighted_curvature_loss','scope']} for f in fits]);diagnostics.to_csv(stage/'loss_diagnostics.csv',index=False)
 # Explicit operational configuration separate from the shared legacy template inside checkpoints.
 effective=[]
 for c in deployment:
  f=next(f for f in fits if f['scope']=='deployment_full' and f['task']==c['task'])
  effective.append(dict(task=c['task'],checkpoint=c['checkpoint'],curvature_weight=c['selected_weight'],epochs=c['selected_epoch'],architecture=[16,16],activation='tanh',seed=42,
   input_columns=['concentration_g_l','polarity','viscosity_cp','boiling_point_k','surface_tension_mn_m'] if c['task']=='A' else f['cfg']['features'],concentration_transform='log1p' if c['task']=='A' else 'natural log',
   output='two softplus heads times training scales; total=sum' if c['task']=='A' else 'measured total times sigmoid; mobile=total-bonded',
   disabled_physics=['hydrodynamics','velocity curvature','monotonic signs'],promotion_status='experimental_only_not_a_replacement_for_the_existing_reference',note='Selected only among the declared weights on internal deployment validation; not the best overall method or a global optimum.'))
 dump(stage/'candidate_deployment_configs.json',effective)
 a=summary[(summary.task=='A')&(summary.solvent=='all')].pivot(index='procedure',columns='target',values='mean')
 b=summary[(summary.task=='B')&(summary.solvent=='all')&(summary.target=='bonded_nm')][['procedure','mean','std']]
 eff=effect.groupby(['task','new','reference','target']).delta_condition_rmse_nm.mean().reset_index()
 per=summary[summary.procedure.isin(['bounded_zero','bounded_selected'])&(summary.solvent!='all')].pivot(index=['task','procedure','target'],columns='solvent',values='mean')
 domain=pd.read_csv(r/'domain_diagnostics.csv');constrained=domain[domain.procedure!='unbounded']
 def mean(task,proc,target):return float(summary[(summary.task==task)&(summary.procedure==proc)&(summary.target==target)&(summary.solvent=='all')]['mean'].iloc[0])
 bdelta=mean('B','bounded_selected','bonded_nm')-mean('B','bounded_zero','bonded_nm');adelta=mean('A','bounded_selected','mobile_nm')-mean('A','bounded_zero','mobile_nm')
 report=f'''# Stage 4: constrained neural models and validation-selected curvature

Completed November 28, 2026. Run `{r.name}`. [Handoff](HANDOFF.md), [operational configurations](candidate_deployment_configs.json), [all run artifacts](../runs/{r.name}/).

## Outcome

The declared tuning and ablation study is complete. “Best” means best internal validation score within the four tested curvature weights and fixed [16,16] tanh architecture; it is **not a claim of a global optimum**. All runs use existing measured data only. No architecture/LR expansion or post-test retuning was performed.

For conditional bonded inference (Task B), validation-selected curvature has mean grouped-CV condition RMSE **{mean('B','bounded_selected','bonded_nm'):.6f} nm**, versus **{mean('B','bounded_zero','bonded_nm'):.6f} nm** for balanced bound-only, **{mean('B','historical_pinn','bonded_nm'):.6f} nm** for the archived row-weighted PINN and **{mean('B','historical_random_forest','bonded_nm'):.6f} nm** for archived RF. Selected minus bound-only error is {bdelta:+.6f} nm; a positive value is worse. This is the direct smoothness comparison under the new training policy, not proof of physical correctness.

For recipe-only forecasting (Task A), selected curvature gives bonded/mobile/derived-total condition RMSE **{mean('A','bounded_selected','bonded_nm'):.6f} / {mean('A','bounded_selected','mobile_nm'):.6f} / {mean('A','bounded_selected','total_nm'):.6f} nm**. Selected minus bound-only mobile error is {adelta:+.6f} nm. Compare to the matched-training RF below and keep the stronger existing analytical references visible. A physically admissible output is not automatically more accurate.

Separate all-data deployment checkpoints were produced using a fixed internal grouped split (20% validation, seed 2026) to choose the curvature weight and epoch budget, then refitting all 126 rows at that frozen budget with seed 42. These checkpoints have no independent deployment-fit test score. They must not replace the out-of-fold predictions in reported validation.

## Promotion decision and observed failure

**Do not replace the existing conditional PINN with the balanced candidate.** In Task B, seed 73 / fold 3 selected epoch 1 and stopped at epoch 151; its condition RMSE is about 1.3655 nm despite a small internal validation loss. This single failure materially raises the three-seed average. It is retained in every table and is not dropped as an outlier. The selected checkpoint is reproduced by the saved history and reload test. This is evidence of training/checkpoint instability under the declared weighting policy, not evidence that the bounded architecture alone guarantees generalization. No test-informed warm-up or patience change was introduced after observing the failure.

For A, `unbounded_clipped` is a strong accuracy/admissibility control and has lower grouped-CV mobile error than the softplus route. Keep it as an exploratory neural finalist alongside the existing simple analytical selector for Stage 5, pending neural solvent/endpoint stress tests. For B retain the historical RF and historical bounded NN as the two simple references; the existing row-weighted PINN remains preserved for its curvature ablation. Do not expand the grid based on these outer scores.

The exported all-data models in `candidate_deployment_configs.json` are **experimental candidates only**, not replacements for stronger measured benchmarks. The current conditional default and all historical checkpoints remain untouched. Choosing a method for subsequent validation from inspected outer results does not create new independent validation evidence.

## Tuning policy and task separation

- Four weights only: 0, 0.0001, 0.001, 0.01. Zero is a valid selected configuration. Search seed 42; final comparisons seeds 11/42/73. Selected and zero-weight runs reuse a fit when identical.
- Fixed 16/16 tanh layers, Adam learning rate .001, weight decay .0001, at most 1500 epochs, patience 150, gradient clipping 10. Checkpoints update only for validation improvement exceeding 1e-7. Configurations and epochs are selected with grouped validation inside each outer development set; test labels never fit preprocessing, checkpoints or hyperparameters.
- Frozen five grouped outer folds and archived train/validation allocation. Training remains on the train subset even after selection so the ablations match the historical budget. No validation rows are silently added to a final evaluation fit. The separate deployment refit is explicitly exempt from being reported as an outer-test model.
- Condition-balanced data loss and checkpoint/weight selection use inverse readings per condition, normalized to mean one. Input scaling is fitted to training rows only, unweighted as in the historical conditional code. Curvature retains the row-average penalty. B retains the historical training-target scale to isolate the data/checkpoint weighting intervention.
- A uses log1p concentration plus four solvent descriptors. It has two outputs, normalized by training-only condition-weighted component standard deviations. Softplus heads enforce nonnegative bonded/mobile; total is their sum. An otherwise identical unbounded network and post-hoc component clipping are controls. Neither bounds, features nor normalization uses measured total or uncoated thickness.
- B reuses the historical conditional architecture, with **natural log concentration** (not log1p), uncoated thickness, total thickness and three solvent indicators. Its bound is total*sigmoid. The archived code and checkpoints remain unchanged. This corrects any earlier prose shorthand calling the historical transform log1p; the current implementation follows the actual code.
- A curvature penalizes the squared second derivative of each normalized output versus standardized concentration. B retains the historical diagonal-Hessian regularizer over standardized concentration, uncoated and total, including differentiation of the total-thickness envelope. This is empirical regularization, not a validated fluid-mechanics equation.
- Both tasks compare unbounded, clipped-unbounded, bound-only and validation-selected bound-plus-curvature models. B additionally reuses all three neural ablations and RF/GB predictions from the historical campaign, and adds clipped RF. A adds a condition-balanced RF fitted on exactly the neural training subset. The older A references use full outer development and are labeled accordingly.

## Task A measured grouped-CV results

Condition RMSE in nm, averaged across final seeds. The two full-development references have a larger training allocation; use matched_train_rf for the comparable allocation. No across-task leaderboard is meaningful.

{table(a,True)}

## Task B measured grouped-CV results

Bonded condition RMSE, mean and sample SD across seeds. Mobile errors have equal magnitude because total is an input. Seed SD is optimization variability, not a confidence interval. Total reconstruction is not scored as a prediction for B.

{table(b)}

## Selected weights by outer fold

{table(chosen)}

These are fold-specific validation choices; no solvent-specific winner was chosen after viewing outer outcomes. `candidate_deployment_configs.json` instead describes the separate all-data deployment fit, whose validation split differs and may select a different weight.

## Physics and weighting ablations

Mean paired change in condition RMSE across seeds; negative favors the new procedure. Full per-seed values are in `physics_ablation_table.csv`, and condition-level squared-error differences are in `paired_physics_ablations.csv`.

{table(eff)}

The balanced bound-only versus historical bound-only comparison changes data weighting and checkpoint weighting together; it does not isolate those two changes independently. Selected versus historical PINN also changes the selected regularization weight. Clipped RF isolates simple admissibility postprocessing without retraining. Interpret these interventions according to what actually differs.

## Solvent-resolved errors

{table(per,True)}

## Domain checks and physical validity

The saved sweep diagnostics cover {len(domain)} task/fold/procedure/seed/solvent paths, each with 40 geometric concentration points restricted to the corresponding outer-training solvent range. Every path is finite: {bool(domain.finite.all())}. The maximum constrained-path bound violation is {constrained.max_violation_nm.max():.9g} nm. Raw and postprocessing violation rates on held-out observations are both saved.

For B, total and uncoated inputs are jointly interpolated between adjacent training-condition means along log concentration. These constructed paths remain within the observed training ranges and avoid arbitrary Cartesian combinations, but they are not new experiments or guaranteed physically realized films. A sweeps never consume measured thickness. No off-support sweep is presented as validation. Neural unseen-solvent and endpoint holdouts were not run in this stage and remain Stage 5 validation work.

Hard guarantees are nonnegative components for A and 0 <= bonded <= supplied valid total for B. The identity total=bonded+mobile is bookkeeping, not an independently measured conservation law. Smoothness is empirical. Solution-property estimates remain assumptions, `LLD Applicable=0`, speed is constant, and hydrodynamic/velocity/monotonicity losses remain off. There is no mechanistic PINN validation claim.

`loss_diagnostics.csv` separates checkpoint data loss, unweighted curvature and weighted curvature. For zero-weight histories, the per-epoch curvature field is zero because that loss was not evaluated in the training objective; the checkpoint curvature diagnostic is still computed and recorded. Do not interpret the disabled training-loss field as proof that the fitted function has zero curvature.

## Checkpoints, reproducibility and limits

Each new fit stores a portable PyTorch state dict, preprocessing, target scales, effective task, train/validation IDs, selected epoch, config and full loss history. Use `NeuralFit.load` from `publication_2026.neural_stage4` to restore it. The shared `cfg` inside A checkpoints contains the legacy conditional template for common training options; the **task-A whitelist in the loader**, not that template's feature list, determines actual inputs. `candidate_deployment_configs.json` explicitly lists operational inputs and transforms for each task, and the feature-poisoning tests verify A never reads measured thickness.

{sum(f['epochs_run']==1500 for f in fits if f['scope']!='deployment_full')} validation fits reached the 1500-epoch ceiling, and {sum(f['selected_epoch']==1500 for f in fits if f['scope']!='deployment_full')} selected the final allowed epoch. This bounded budget does not establish convergence or rule out better settings outside the declared search.

The run contains {record['fit_count']} new neural fits, plus matched-training RF controls, and took {record['elapsed_seconds']:.2f} seconds on CPU including deployment fits and artifact writing. Human labor hours were not tracked. No GPU or package upgrades were required. Input/source/artifact hashes and separate deployment provenance are saved. Historical source, datasets, models and results were preserved.

Outer results were already inspected in earlier stages. These are exploratory/development comparisons under a fixed protocol, not newly untouched confirmation. Unknown batch IDs, small condition counts and three solvents remain limitations. Formal uncertainty, calibrated intervals and stress-test claims require the next stage. Best internal validation performance does not guarantee publication readiness or global optimality.
'''
 (stage/'REPORT.md').write_text(report,encoding='utf-8')
 figs=stage/'figures';figs.mkdir(exist_ok=True)
 fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
 for ax,task,target in zip(axes,['A','B'],['mobile_nm','bonded_nm']):
  names=['unbounded','unbounded_clipped','bounded_zero','bounded_selected']+(['matched_train_rf'] if task=='A' else ['historical_bounded_nn','historical_pinn','historical_random_forest','historical_rf_clipped'])
  z=summary[(summary.task==task)&(summary.target==target)&(summary.solvent=='all')].set_index('procedure').loc[names]
  ax.barh(z.index,z['mean'],xerr=z['std'].fillna(0),color='#003594' if task=='A' else '#947500');ax.invert_yaxis();ax.set_xlabel('Condition RMSE (nm); seed SD');ax.set_title('A: recipe-only mobile' if task=='A' else 'B: conditional bonded');ax.grid(axis='x',alpha=.2)
 for suffix in ['png','pdf']:fig.savefig(figs/f'neural_ablations.{suffix}',dpi=180)
 plt.close(fig)
 sw=pd.read_csv(r/'supported_sweeps.csv');fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
 for i,task in enumerate(['A','B']):
  for j,solvent in enumerate(sorted(sw.solvent.unique())):
   g=sw[(sw.task==task)&(sw.fold==1)&(sw.seed==42)&(sw.solvent==solvent)]
   for procedure,z in g.groupby('procedure'):axes[i,j].plot(z.concentration_g_l,z.mobile_prediction,label=procedure)
   axes[i,j].set_xscale('log');axes[i,j].set_title(task+': '+solvent);axes[i,j].set_xlabel('Concentration (g/L)');axes[i,j].set_ylabel('Mobile prediction (nm)');axes[i,j].grid(alpha=.2)
 axes[0,0].legend(fontsize=7);fig.suptitle('Fold 1 / seed 42 training-supported paths; constructed diagnostics')
 for suffix in ['png','pdf']:fig.savefig(figs/f'supported_sweeps.{suffix}',dpi=180)
 plt.close(fig)
 dump(stage/'report_manifest.json',dict(source=Path(__file__).relative_to(ROOT).as_posix(),source_sha256=sha(__file__),run=r.relative_to(ROOT).as_posix(),artifacts={p.relative_to(stage).as_posix():sha(p) for p in [stage/'REPORT.md',stage/'candidate_deployment_configs.json',stage/'physics_ablation_table.csv',stage/'paired_physics_ablations.csv',stage/'output_validity.csv',stage/'comparison_metrics.csv',stage/'seed_summary.csv',stage/'selected_weights.csv',stage/'loss_diagnostics.csv']+list(figs.iterdir())}))
 print(stage/'REPORT.md');print(b.to_string(index=False));print('A',a.to_string())
if __name__=='__main__':run()
