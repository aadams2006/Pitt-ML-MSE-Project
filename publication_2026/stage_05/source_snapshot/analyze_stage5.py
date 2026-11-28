"""Read-only analysis of saved Stage 5 predictions: no model fitting."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from publication_2026.common import ROOT,sha,dump,metric

def analyze():
 stage=ROOT/'publication_2026/stage_05';out=ROOT/(stage/'latest_run.txt').read_text().strip();p=pd.read_csv(out/'point_predictions.csv',dtype={'fold':str});ip=pd.read_csv(out/'interval_predictions.csv',dtype={'fold':str})
 # Final-output validity, unlike inherited raw fields whose availability differs by source.
 metrics=[]
 for key,g in p.groupby(['task','protocol','procedure','target','seed']):
  for fold,part in [('all',g)]+list(g.groupby('fold')):
   for solvent,z in [('all',part)]+list(part.groupby('solvent')):
    v=np.maximum(0,-z.prediction)
    if key[0]=='B':v=np.maximum(v,z.prediction-z.total_observed)
    metrics.append(dict(zip(['task','protocol','procedure','target','seed'],key),fold=fold,solvent=solvent,**metric(z),violation_fraction=float(np.mean(v>1e-6)),max_violation_nm=float(max(0,v.max()))))
 pd.DataFrame(metrics).to_csv(stage/'robustness_metrics.csv',index=False)
 coverage=[]
 for key,g in ip.groupby(['task','protocol','procedure','target']):
  for fold,part in [('all',g)]+list(g.groupby('fold')):
   for solvent,z in [('all',part)]+list(part.groupby('solvent')):
    cov=z.groupby('group_id').covered.all()
    coverage.append(dict(zip(['task','protocol','procedure','target'],key),fold=fold,solvent=solvent,rows=len(z),conditions=len(cov),row_coverage_80=float(z.covered.mean()),group_simultaneous_coverage_80=float(cov.mean()),mean_width_nm=float(z.width_nm.mean()),median_width_nm=float(z.width_nm.median()),infinite_radius_fraction=float(np.isinf(z.radius_nm).mean()),infinite_width_fraction=float(np.isinf(z.width_nm).mean()),empty_interval_fraction=float(z.empty_intersection.mean()),calibration_groups_min=int(z.calibration_groups.min()),calibration_groups_max=int(z.calibration_groups.max())))
 pd.DataFrame(coverage).to_csv(stage/'interval_coverage_width.csv',index=False)
 # Preserve paired draws: averages of seed errors within each condition, not replicated sample size.
 grouped=p.assign(sq=(p.actual-p.prediction)**2).groupby(['task','protocol','procedure','target','seed','group_id','solvent']).sq.mean().reset_index()
 averaged=grouped.groupby(['task','protocol','procedure','target','group_id','solvent']).sq.mean().rename('condition_seed_mean_mse').reset_index();averaged.to_csv(stage/'condition_seed_errors.csv',index=False)
 drawsdir=stage/'bootstrap_draws';drawsdir.mkdir(exist_ok=True);ranges=[]
 for task,(a,b) in {'A':('clipped_recipe_nn','simple_selected'),'B':('historical_rf','historical_bounded_nn')}.items():
  for (protocol,target),g in averaged[averaged.task==task].groupby(['protocol','target']):
   j=g[g.procedure==a].merge(g[g.procedure==b],on=['group_id','solvent'],suffixes=('_a','_b'),validate='one_to_one').sort_values(['solvent','group_id']).reset_index(drop=True)
   scopes=list(j.groupby('solvent')) if protocol=='leave_one_solvent_out' else [('all',j)]+list(j.groupby('solvent'))
   for solvent,z in scopes:
    z=z.reset_index(drop=True);rng=np.random.default_rng(42);strata=[s.index.to_numpy() for _,s in z.groupby('solvent')]
    indices=np.concatenate([rng.choice(ix,size=(2000,len(ix)),replace=True) for ix in strata],axis=1)
    aa=z.condition_seed_mean_mse_a.to_numpy();bb=z.condition_seed_mean_mse_b.to_numpy();delta=np.sqrt(aa[indices].mean(axis=1))-np.sqrt(bb[indices].mean(axis=1));filename=f'{task}_{protocol}_{target}_{solvent}.npz'
    np.savez_compressed(drawsdir/filename,group_ids=z.group_id.to_numpy(str),draw_indices=indices,mse_a=aa,mse_b=bb)
    ranges.append(dict(task=task,protocol=protocol,target=target,solvent=solvent,model_a=a,model_b=b,conditions=len(z),seed_count=3,bootstrap_draws=2000,rmse_difference_nm=float(np.sqrt(aa.mean())-np.sqrt(bb.mean())),descriptive_p025_nm=float(np.quantile(delta,.025)),descriptive_p975_nm=float(np.quantile(delta,.975)),draw_file='bootstrap_draws/'+filename,interpretation='Paired condition bootstrap conditional on fitted folds and fixed solvent mix; omits batch and refitting uncertainty.'))
 pd.DataFrame(ranges).to_csv(stage/'paired_error_ranges.csv',index=False)
 summary=pd.read_csv(out/'summary_sensitivity_predictions.csv',dtype={'fold':str});sm=[]
 for key,g in summary.groupby(['cohort','task','procedure','target']):
  for solvent,z in [('all',g)]+list(g.groupby('solvent')):sm.append(dict(zip(['cohort','task','procedure','target'],key),solvent=solvent,**metric(z)))
 sm=pd.DataFrame(sm);sm.to_csv(stage/'summary_sensitivity_metrics.csv',index=False)
 keys=['task','procedure','target','solvent'];j=sm[sm.cohort=='with_summaries'].merge(sm[sm.cohort=='without_summaries'],on=keys,suffixes=('_with','_without'))
 j['change_percent']=100*(j.condition_rmse_nm_with/j.condition_rmse_nm_without-1);j.to_csv(stage/'summary_inclusion_effect.csv',index=False)
 failure=p.assign(abs_error_nm=abs(p.actual-p.prediction)).sort_values('abs_error_nm',ascending=False).groupby(['task','protocol','procedure','target','seed'],sort=False).head(5);failure.to_csv(stage/'largest_errors.csv',index=False)
 sens=pd.read_csv(out/'input_sensitivity.csv');ss=sens.groupby(['task','context','procedure','target','solvent']).agg(records=('record_id','size'),median_prediction_sd_nm=('sd_change_nm','median'),max_prediction_shift_nm=('max_abs_change_nm','max'),mean_input_clip_fraction=('input_clip_fraction','mean'),borrowed_solvent_pool=('pooled_other_solvents','max')).reset_index();ss.to_csv(stage/'measurement_sensitivity_summary.csv',index=False)
 original=pd.read_csv(ROOT/'PINN/datasets/synthetic_3000.csv');provenance=json.loads((ROOT/'PINN/datasets/provenance.json').read_text())
 dump(stage/'synthetic_audit.json',dict(rows=len(original),columns=list(original.columns),source_sha256=sha(ROOT/'PINN/datasets/synthetic_3000.csv'),parent_columns=[c for c in original if 'parent' in c.lower()],provenance=provenance,training_used=False))
 dump(stage/'analysis_manifest.json',dict(source_sha256=sha(__file__),source=Path(__file__).relative_to(ROOT).as_posix(),run=out.relative_to(ROOT).as_posix(),artifacts={q.relative_to(stage).as_posix():sha(q) for q in list(stage.glob('*.csv'))+list(drawsdir.glob('*.npz'))+[stage/'synthetic_audit.json']}))
 print('Analysis outputs:',stage)
if __name__=='__main__':analyze()
