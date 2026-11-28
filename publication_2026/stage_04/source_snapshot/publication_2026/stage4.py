"""Bounded Stage 4 experiment with grouped validation and preserved history."""
import time,json,shutil
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from publication_2026.common import *
from publication_2026.neural_stage4 import fit,NeuralFit

def component_rows(d,p,task,fold,procedure,seed,fid,raw=None):
 raw=p.copy() if raw is None else raw;parts=[]
 if task=='A':values={'bonded_nm':p[:,0],'mobile_nm':p[:,1]};rv={'bonded_nm':raw[:,0],'mobile_nm':raw[:,1]}
 else:values={'bonded_nm':p[:,0],'mobile_nm':d.total_nm.to_numpy()-p[:,0]};rv={'bonded_nm':raw[:,0],'mobile_nm':d.total_nm.to_numpy()-raw[:,0]}
 for target in values:parts.append(rows(d,values[target],rv[target],task,'grouped_cv',fold,procedure,target,seed,fid))
 return pd.concat(parts,ignore_index=True)

def sweeps(train,f,fid,fold,procedure):
 frames=[]
 for solvent,g in train.groupby('solvent'):
  means=g.groupby('concentration_g_l')[['total_nm','uncoated_nm']].mean().sort_index();cs=np.geomspace(means.index.min(),means.index.max(),40)
  grid=pd.DataFrame([g.iloc[0].to_dict()]*len(cs));grid['concentration_g_l']=cs
  if f.task=='B':
   for col in ['total_nm','uncoated_nm']:grid[col]=np.interp(np.log(cs),np.log(means.index),means[col])
  p=f.predict(grid);b=p[:,0];m=p[:,1] if f.task=='A' else grid.total_nm.to_numpy()-b
  frames.append(pd.DataFrame(dict(task=f.task,fold=fold,procedure=procedure,seed=f.seed,fit_id=fid,solvent=solvent,concentration_g_l=cs,bonded_prediction=b,mobile_prediction=m,total_prediction=b+m,
      supplied_total_nm=grid.total_nm.to_numpy() if f.task=='B' else np.full(len(cs),np.nan),supplied_uncoated_nm=grid.uncoated_nm.to_numpy() if f.task=='B' else np.full(len(cs),np.nan),
      train_c_min=float(means.index.min()),train_c_max=float(means.index.max()),interpretation='constructed training-supported path; not new experimental validation')))
 return pd.concat(frames,ignore_index=True)

def run():
 start=time.monotonic();out=new_run('AB_stage04_neural');stage=ROOT/'publication_2026/stage_04';specpath=stage/'search_space.json';spec=json.loads(specpath.read_text());shutil.copyfile(specpath,out/'search_space.json')
 base=ROOT/(ROOT/'publication_2026/stage_02/latest_run.txt').read_text().strip();d=pd.read_csv(base/'measured_snapshot.csv');splits=pd.read_csv(base/'splits.csv',dtype={'fold':str});splits=splits[splits.protocol=='grouped_cv'];splits.to_csv(out/'splits.csv',index=False)
 cfg=json.loads((CAMP/'plan.json').read_text())['config'];cfg.update({k:spec[k] for k in ['hidden','epochs','patience','learning_rate','weight_decay']});cfg.update(smooth_weight=0,monotonic_weight=0,hydrodynamic_weight=0,velocity_smooth_weight=0)
 dump(out/'inputs.json',{p.relative_to(ROOT).as_posix():sha(p) for p in [base/'measured_snapshot.csv',base/'splits.csv',base/'predictions.csv',CAMP/'plan.json',ROOT/'PINN/core.py',ROOT/'PINN/physics.py',specpath]})
 (out/'models').mkdir();records=[];selection=[];candidates=[];predictions=[];sweep_frames=[];valpred=[]
 def train_save(train,val,task,fold,lam,seed,bounded,purpose='outer',fixed_epochs=None):
  fid=f'{purpose}_{task}_fold{fold}_seed{seed}_bounded{int(bounded)}_lambda{lam:g}';folder=out/'models'/fid;folder.mkdir()
  f,r,h=fit(train,val,task,cfg,lam,seed,bounded,fixed_epochs);r.update(fit_id=fid,fold=str(fold),scope=purpose);records.append(r);h.to_csv(folder/'history.csv',index=False);dump(folder/'fit_record.json',r);f.save(folder/'checkpoint.pt',r)
  if val is not None:
   p=component_rows(val,f.predict(val),task,fold,fid,seed,fid);p['scope']=purpose;valpred.append(p)
  return f,r,fid
 for fold,part in splits.groupby('fold',sort=False):
  train=d[d.record_id.isin(part[part.role=='train'].record_id)];val=d[d.record_id.isin(part[part.role=='validation'].record_id)];test=d[d.record_id.isin(part[part.role=='test'].record_id)]
  for task in ['A','B']:
   print('START',task,fold,flush=True);cache={};scores=[]
   for lam in spec['curvature_weights']:
    f,r,fid=train_save(train,val,task,fold,lam,42,True);cache[(42,True,lam)]=(f,r,fid);scores.append(r['best_validation_loss']);candidates.append(dict(task=task,fold=fold,curvature_weight=lam,validation_loss=r['best_validation_loss'],selected_epoch=r['selected_epoch'],fit_id=fid))
   chosen=spec['curvature_weights'][int(np.argmin(scores))];selection.append(dict(task=task,fold=fold,selected_weight=chosen,scores=scores));print('SELECT',task,fold,chosen,scores,flush=True)
   for seed in spec['final_seeds']:
    for name,bounded,lam in [('unbounded',False,0.),('bounded_zero',True,0.),('bounded_selected',True,chosen)]:
     key=(seed,bounded,lam)
     if key not in cache:cache[key]=train_save(train,val,task,fold,lam,seed,bounded)
     f,r,fid=cache[key];p=f.predict(test);predictions.append(component_rows(test,p,task,fold,name,seed,fid));sweep_frames.append(sweeps(train,f,fid,fold,name))
     if not bounded:
      clipped=np.maximum(p,0) if task=='A' else np.clip(p,0,test.total_nm.to_numpy().reshape(-1,1));predictions.append(component_rows(test,clipped,task,fold,'unbounded_clipped',seed,fid,raw=p))
    if task=='A':
     components=[];fid=f'matched_rf_A_fold{fold}_seed{seed}'
     for target in ['bonded_nm','mobile_nm']:
      f=Fitted(train,target,{'family':'rf'},seed);components.append(f.predict(test));dump(out/'models'/f'{fid}_{target}.json',f.record())
     p=np.column_stack(components);predictions.append(component_rows(test,p,'A',fold,'matched_train_rf',seed,fid))
  dump(out/'progress.json',dict(completed_fold=fold,elapsed_seconds=time.monotonic()-start))
 # Reuse historical conditional predictions; never overwrite or retrain that campaign.
 old=pd.read_csv(base/'predictions.csv',dtype={'fold':str});old=old[(old.task=='B')&(old.protocol=='grouped_cv')];old.procedure='historical_'+old.procedure
 predictions.append(old)
 rf=old[old.procedure=='historical_random_forest'].copy();rf.procedure='historical_rf_clipped';rf.prediction=np.clip(rf.prediction,0,rf.total_observed);predictions.append(rf)
 p=paired_totals(pd.concat(predictions,ignore_index=True));p.to_csv(out/'predictions.csv',index=False);summarize(p).to_csv(out/'metrics.csv',index=False)
 pd.concat(valpred,ignore_index=True).to_csv(out/'validation_predictions.csv',index=False);pd.DataFrame(candidates).to_csv(out/'candidate_scores.csv',index=False);dump(out/'selected_configs_by_fold.json',selection)
 sw=pd.concat(sweep_frames,ignore_index=True);sw.to_csv(out/'supported_sweeps.csv',index=False)
 diag=[]
 for keys,g in sw.groupby(['task','fold','procedure','seed','solvent']):
  v=np.maximum.reduce([np.zeros(len(g)),-g.bonded_prediction.to_numpy(),-g.mobile_prediction.to_numpy()])
  diag.append(dict(zip(['task','fold','procedure','seed','solvent'],keys),points=len(g),finite=bool(np.isfinite(g[['bonded_prediction','mobile_prediction','total_prediction']]).all().all()),violation_fraction=float(np.mean(v>1e-6)),max_violation_nm=float(v.max()),
   max_bonded_change_per_logc=float(np.max(np.abs(np.gradient(g.bonded_prediction,np.log(g.concentration_g_l))))),
   max_mobile_change_per_logc=float(np.max(np.abs(np.gradient(g.mobile_prediction,np.log(g.concentration_g_l)))))))
 pd.DataFrame(diag).to_csv(out/'domain_diagnostics.csv',index=False)
 # Deployment selection is separate from scientific evaluation. No apparent test score.
 tr,va=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=2026).split(d,groups=d.group_id));deployment=[]
 for task in ['A','B']:
  trials=[]
  for lam in spec['curvature_weights']:
   f,r,fid=train_save(d.iloc[tr],d.iloc[va],task,'deployment',lam,42,True,purpose='deployment_selection');trials.append((r['best_validation_loss'],lam,r['selected_epoch'],fid))
  best=min(trials,key=lambda x:x[0]);f,r,fid=train_save(d,None,task,'all',best[1],42,True,purpose='deployment_full',fixed_epochs=best[2])
  deployment.append(dict(task=task,selected_weight=best[1],selected_epoch=best[2],selection_fit=best[3],checkpoint=f'models/{fid}/checkpoint.pt',train_ids=list(d.record_id),note='All-data deployment fit; no independent performance estimate.'))
  print('DEPLOYMENT',task,best,flush=True)
 dump(out/'deployment_configs.json',deployment);dump(out/'fits.json',records)
 # Include every model/checkpoint/history file in the scientific run manifest.
 import importlib.metadata as metadata
 dump(out/'environment.json',dict(python=sys.version,packages={n:metadata.version(n) for n in ['numpy','pandas','scipy','scikit-learn','torch','matplotlib']}))
 sources=[ROOT/'publication_2026/stage4.py',ROOT/'publication_2026/neural_stage4.py',ROOT/'publication_2026/common.py',ROOT/'PINN/core.py',ROOT/'PINN/physics.py']
 dump(out/'run_record.json',dict(source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),elapsed_seconds=time.monotonic()-start,fit_count=len(records),source_files={x.relative_to(ROOT).as_posix():sha(x) for x in sources},artifacts={x.relative_to(out).as_posix():sha(x) for x in out.rglob('*') if x.is_file()}))
 (stage/'latest_run.txt').write_text(out.relative_to(ROOT).as_posix()+'\n');print('DONE',out,flush=True)
if __name__=='__main__':run()
