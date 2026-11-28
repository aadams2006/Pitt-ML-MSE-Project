"""Stage 5 locked OOF robustness, calibration and sensitivity suite."""
import time,json,shutil
import numpy as np
import pandas as pd
import torch
from publication_2026.robustness_stage5 import *

def sensitivity(model,train,test,task,context,rng):
 results=[];lineage=[]
 residual=train[['record_id','group_id','solvent','total_nm','uncoated_nm']].copy()
 n=residual.groupby('group_id').record_id.transform('size');residual[['total_nm','uncoated_nm']]-=residual.groupby('group_id')[['total_nm','uncoated_nm']].transform('mean');residual=residual[n>=2]
 nominal=model.predict(test)
 for solvent,g in test.groupby('solvent'):
  pool=residual[residual.solvent==solvent];borrowed=False
  if len(pool)==0:pool=residual;borrowed=True
  if len(pool)==0:raise ValueError('No replicate residuals available; do not invent precision')
  draw=rng.integers(0,len(pool),size=(len(g),100));picked=pool.iloc[draw.ravel()];rep=g.iloc[np.repeat(np.arange(len(g)),100)].copy().reset_index(drop=True)
  total=rep.total_nm.to_numpy()+picked.total_nm.to_numpy();uncoated=rep.uncoated_nm.to_numpy()+picked.uncoated_nm.to_numpy()
  clipped=(total<=0)|(uncoated<0);rep['total_nm']=np.maximum(total,1e-6);rep['uncoated_nm']=np.maximum(uncoated,0)
  values=model.predict(rep).reshape(len(g),100,2);base=model.predict(g);delta=values-base[:,None,:]
  for i,row in enumerate(g.itertuples()):
   for j,target in enumerate(['bonded_nm','mobile_nm']):
    results.append(dict(context=context,task=task,procedure=model.name,record_id=row.record_id,group_id=row.group_id,solvent=solvent,target=target,nominal_prediction=float(base[i,j]),mean_change_nm=float(delta[i,:,j].mean()),sd_change_nm=float(delta[i,:,j].std(ddof=1)),p05_change_nm=float(np.quantile(delta[i,:,j],.05)),p95_change_nm=float(np.quantile(delta[i,:,j],.95)),max_abs_change_nm=float(np.max(abs(delta[i,:,j]))),input_clip_fraction=float(clipped.reshape(len(g),100)[i].mean()),pooled_other_solvents=borrowed,draws=100))
   lineage.append(dict(context=context,task=task,procedure=model.name,record_id=row.record_id,source_record_ids=pool.iloc[draw[i]].record_id.tolist(),pool_record_ids=list(pool.record_id),pooled_other_solvents=borrowed))
 return results,lineage

def run():
 start=time.monotonic();stage=ROOT/'publication_2026/stage_05';out=new_run('AB_stage05_robustness');spec=json.loads((stage/'protocol.json').read_text());shutil.copyfile(stage/'protocol.json',out/'protocol.json')
 base=ROOT/(ROOT/'publication_2026/stage_02/latest_run.txt').read_text().strip();s3=ROOT/(ROOT/'publication_2026/stage_03/latest_run.txt').read_text().strip();s4=ROOT/(ROOT/'publication_2026/stage_04/latest_run.txt').read_text().strip()
 d=pd.read_csv(base/'measured_snapshot.csv');sp=pd.read_csv(base/'splits.csv',dtype={'fold':str});sp.to_csv(out/'outer_splits.csv',index=False)
 cfg=json.loads((CAMP/'plan.json').read_text())['config'];factory=Factory(out,cfg);parts=[];interval_rows=[];cal_scores=[];cal_predictions=[];cal_members=[];input_sens=[];input_lineage=[];reuse=[]
 a3=pd.read_csv(s3/'predictions.csv',dtype={'fold':str});a4=pd.read_csv(s4/'predictions.csv',dtype={'fold':str});b2=pd.read_csv(base/'predictions.csv',dtype={'fold':str})
 oldmap={'clipped_recipe_nn':a4[(a4.task=='A')&(a4.procedure=='unbounded_clipped')],'simple_selected':a3[(a3.task=='A')&(a3.procedure=='simple_selected')],
  'historical_rf':b2[(b2.task=='B')&(b2.procedure=='random_forest')],'historical_bounded_nn':b2[(b2.task=='B')&(b2.procedure=='bounded_nn')]}
 choices={(x['protocol'],x['fold'],x['target']):x for x in json.loads((s3/'selected_configs_by_fold.json').read_text())};search=json.loads((ROOT/'publication_2026/stage_03/search_space.json').read_text(encoding='utf-8-sig'));configs={c['id']:c for c in search['candidates']+search['simple_mobile']}
 oldcamp=pd.read_csv(CAMP/'all_predictions.csv');dump(out/'inputs.json',{p.relative_to(ROOT).as_posix():sha(p) for p in [base/'measured_snapshot.csv',base/'splits.csv',base/'predictions.csv',s3/'predictions.csv',s3/'selected_configs_by_fold.json',s4/'predictions.csv',CAMP/'plan.json',stage/'protocol.json']})
 for (protocol,fold),split in sp.groupby(['protocol','fold'],sort=False):
  print('START',protocol,fold,flush=True);context=f'{protocol}_{fold}';pool=d[d.record_id.isin(split[split.role!='test'].record_id)];train=d[d.record_id.isin(split[split.role=='train'].record_id)];val=d[d.record_id.isin(split[split.role=='validation'].record_id)];test=d[d.record_id.isin(split[split.role=='test'].record_id)]
  # Calibration split is chosen once, shared by procedures, using group IDs only.
  ip,ic=next(GroupShuffleSplit(n_splits=1,test_size=.35,random_state=42).split(pool,groups=pool.group_id));proper=pool.iloc[ip];cal=pool.iloc[ic]
  for role,frame in [('proper_pool',proper),('calibration',cal),('test',test)]:
   for r in frame.itertuples():cal_members.append(dict(protocol=protocol,fold=fold,role=role,record_id=r.record_id,group_id=r.group_id))
  for task,names in NAMES.items():
   for name in names:
    old=oldmap[name];old=old[(old.protocol==protocol)&(old.fold==fold)];point42=None;point42train=train
    if len(old):
     p=old.copy();p['procedure']=name;p['cohort']='primary';p['origin']='reused';parts.append(p);reuse.append(dict(context=context,task=task,procedure=name,rows=len(p),source='stage3' if name=='simple_selected' else 'stage4' if name=='clipped_recipe_nn' else 'stage2'))
     if name=='clipped_recipe_nn':
      fid=old[(old.seed==42)&(old.target=='bonded_nm')].fit_id.iloc[0];checkpoint=s4/'models'/fid/'checkpoint.pt';point42=Procedure(name,task,NeuralFit.load(checkpoint));factory.records.append(dict(fit_id=context+'_reused_A',role='reused_point',context=context,train_ids=list(train.record_id),validation_ids=list(val.record_id),checkpoint=checkpoint.relative_to(ROOT).as_posix(),checkpoint_sha256=sha(checkpoint)))
     elif name=='historical_bounded_nn':
      run=oldcamp[(oldcamp.label=='grouped_cv')&(oldcamp.seed==42)&(oldcamp.fold==int(fold)-1)].run_id.iloc[0];checkpoint=ROOT/'PINN/runs'/run/'bounded_nn.pt';saved=torch.load(checkpoint,map_location='cpu',weights_only=True);prep=historical.Preprocessor.restore(saved['config'],saved['preprocessing']);net=historical.ThicknessNet(saved['config'],True);net.load_state_dict(saved['state_dict']);net.eval();point42=Procedure(name,task,(net,prep));factory.records.append(dict(fit_id=context+'_reused_B',role='reused_point',context=context,train_ids=list(train.record_id),validation_ids=list(val.record_id),checkpoint=checkpoint.relative_to(ROOT).as_posix(),checkpoint_sha256=sha(checkpoint)))
     else:
      cs=[configs[choices[protocol,fold,t]['selected']['simple_selected']] for t in ['bonded_nm','mobile_nm']] if name=='simple_selected' else None
      point42,fid=factory.fit(name,task,pool,42,context+'_point_reconstruction',train,val,configs=cs)
      if name=='simple_selected':point42train=pool
     expected=old[(old.seed==42)&(old.target=='bonded_nm')].set_index('record_id').loc[test.record_id].prediction
     np.testing.assert_allclose(point42.predict(test)[:,0],expected,rtol=1e-6,atol=1e-7)
    else:
     for seed in spec['point_seeds']:
      model,fid=factory.fit(name,task,pool,seed,context+'_point',train,val);p=prediction_rows(test,model.predict(test),task,name,protocol,fold,seed,fid);p['origin']='new';parts.append(p)
      if seed==42:point42=model
    sens,lin=sensitivity(point42,point42train,test,task,context,np.random.default_rng(42));input_sens.extend(sens);input_lineage.extend(lin)
    # Independent calibration model. Its fitting/selection never sees calibration outcomes.
    model,fid=factory.fit(name,task,proper,42,context+'_interval');pc=model.predict(cal);pt=model.predict(test)
    for j,target in enumerate(['bonded_nm','mobile_nm']+(['total_nm'] if task=='A' else [])):
     cc=pc[:,j] if j<2 else pc.sum(axis=1);center=pt[:,j] if j<2 else pt.sum(axis=1)
     cp=pd.DataFrame(dict(record_id=cal.record_id.to_numpy(),group_id=cal.group_id.to_numpy(),actual=cal[target].to_numpy(),prediction=cc));errors=abs(cp.actual-cp.prediction);scores=cp.assign(error=errors).groupby('group_id').error.max();radius,k=group_radius(scores)
     for group,value in scores.items():cal_scores.append(dict(protocol=protocol,fold=fold,task=task,procedure=name,target=target,fit_id=fid,group_id=group,score=float(value)))
     cp=cp.assign(protocol=protocol,fold=fold,task=task,procedure=name,target=target,fit_id=fid);cal_predictions.append(cp)
     lower,upper,width=intervals(center,radius,task,test.total_nm.to_numpy());a=test[target].to_numpy()
     interval_rows.append(pd.DataFrame(dict(protocol=protocol,fold=fold,task=task,procedure=name,target=target,seed=42,fit_id=fid,record_id=test.record_id.to_numpy(),group_id=test.group_id.to_numpy(),solvent=test.solvent.to_numpy(),actual=a,center=center,lower_80=lower,upper_80=upper,width_nm=width,empty_intersection=lower>upper,covered=(a>=lower)&(a<=upper),radius_nm=radius,calibration_groups=len(scores),quantile_order=k,total_observed=test.total_nm.to_numpy())))
  dump(out/'progress.json',dict(completed=context,elapsed_seconds=time.monotonic()-start))
 p=pd.concat(parts,ignore_index=True);p.to_csv(out/'point_predictions.csv',index=False);summarize(p).to_csv(out/'robustness_metrics.csv',index=False)
 pd.concat(interval_rows,ignore_index=True).to_csv(out/'interval_predictions.csv',index=False);pd.DataFrame(cal_scores).to_csv(out/'calibration_scores.csv',index=False);pd.concat(cal_predictions,ignore_index=True).to_csv(out/'calibration_predictions.csv',index=False);pd.DataFrame(cal_members).to_csv(out/'calibration_membership.csv',index=False)
 pd.DataFrame(input_sens).to_csv(out/'input_sensitivity.csv',index=False);dump(out/'input_sensitivity_lineage.json',input_lineage);dump(out/'reused_predictions.json',reuse)
 # Paired summary sensitivity: common expanded-cohort group folds, primary test rows only.
 allrows,_=legacy.load_data();full=allrows[allrows.physical_valid].reset_index(drop=True)
 for solvent in ['ethyl_acetate','hexane','toluene']:full['solvent_'+solvent]=(full.solvent==solvent).astype(float)
 full.to_csv(out/'summary_sensitivity_cohort.csv',index=False);allrows[~allrows.physical_valid].to_csv(out/'unresolved_invalid_records.csv',index=False)
 sensparts=[];senssplit=[]
 for k,(tr,te) in enumerate(GroupKFold(5).split(full,groups=full.group_id),1):
  develop=full.iloc[tr];testing=full.iloc[te];test=testing[testing.primary_eligible];primary=develop[develop.primary_eligible];tr0,va0=split_validation(primary)
  for role,frame in [('development',develop),('test',testing)]:
   for r in frame.itertuples():senssplit.append(dict(fold=str(k),role=role,record_id=r.record_id,group_id=r.group_id,primary_eligible=r.primary_eligible))
  for cohort,pool in [('without_summaries',primary),('with_summaries',develop)]:
   val=pool[pool.group_id.isin(va0.group_id)];train=pool[~pool.group_id.isin(va0.group_id)]
   for task,names in NAMES.items():
    for name in names:
     model,fid=factory.fit(name,task,pool,42,f'summary_{cohort}_fold{k}',train,val);sensparts.append(prediction_rows(test,model.predict(test),task,name,'paired_summary_cv',str(k),42,fid,cohort))
  print('SUMMARY',k,flush=True)
 pd.concat(sensparts,ignore_index=True).to_csv(out/'summary_sensitivity_predictions.csv',index=False);pd.DataFrame(senssplit).to_csv(out/'summary_sensitivity_splits.csv',index=False)
 dump(out/'fits.json',factory.records);pd.DataFrame(factory.inner_scores).to_csv(out/'inner_selection_scores.csv',index=False);pd.concat(factory.inner_predictions,ignore_index=True).to_csv(out/'inner_selection_predictions.csv',index=False)
 import importlib.metadata as metadata
 dump(out/'environment.json',dict(python=sys.version,packages={x:metadata.version(x) for x in ['numpy','pandas','scipy','scikit-learn','torch','matplotlib']}))
 sourcepaths=[ROOT/'publication_2026/stage5.py',ROOT/'publication_2026/robustness_stage5.py',ROOT/'publication_2026/common.py',ROOT/'publication_2026/neural_stage4.py',ROOT/'PINN/core.py',ROOT/'PINN/physics.py',ROOT/'near_term/solvent_analysis.py']
 dump(out/'run_record.json',dict(source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),elapsed_seconds=time.monotonic()-start,procedure_fits=factory.counter,source_files={p.relative_to(ROOT).as_posix():sha(p) for p in sourcepaths},artifacts={p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file()}))
 (stage/'latest_run.txt').write_text(out.relative_to(ROOT).as_posix()+'\n');print('DONE',out,flush=True)
if __name__=='__main__':run()
