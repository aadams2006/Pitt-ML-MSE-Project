"""Stage 5 locked-procedure adapters; no historical model or result mutation."""
import copy,json,math
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold,GroupShuffleSplit
from sklearn.ensemble import RandomForestRegressor
from publication_2026.common import *
from publication_2026.neural_stage4 import fit as fit_recipe,NeuralFit,historical

NAMES={'A':['clipped_recipe_nn','simple_selected'],'B':['historical_rf','historical_bounded_nn']}

def split_validation(pool):
 a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(pool,groups=pool.group_id))
 return pool.iloc[a],pool.iloc[b]

def group_radius(scores,alpha=.2):
 s=np.sort(np.asarray(scores,float));k=math.ceil((len(s)+1)*(1-alpha));return (float(s[k-1]) if k<=len(s) else float('inf')),k

def intervals(center,radius,task,total):
 lower=np.maximum(0,center-radius);upper=center+radius
 if task=='B':upper=np.minimum(total,upper)
 return lower,upper,np.maximum(0,upper-lower)

class Procedure:
 def __init__(self,name,task,models):self.name=name;self.task=task;self.models=models
 def predict(self,d):
  if self.name=='clipped_recipe_nn':return np.maximum(0,self.models.predict(d))
  if self.name=='simple_selected':return np.column_stack([f.predict(d) for f in self.models])
  if self.name=='historical_rf':
   prep,model=self.models;b=model.predict(prep.transform(d))
  else:
   model,prep=self.models;b=historical.predict(model,prep,d)
  return np.column_stack([b,d.total_nm.to_numpy()-b])

class Factory:
 def __init__(self,out,cfg):
  self.out=out;self.cfg=copy.deepcopy(cfg);self.cfg.update(smooth_weight=0.,monotonic_weight=0.,velocity_smooth_weight=0.,hydrodynamic_weight=0.)
  self.records=[];self.inner_scores=[];self.inner_predictions=[];self.counter=0
  self.search=json.loads((ROOT/'publication_2026/stage_03/search_space.json').read_text(encoding='utf-8-sig'))
 def select_simple(self,pool,context):
  choices=[]
  for target in ['bonded_nm','mobile_nm']:
   configs=self.search['candidates'] if target=='bonded_nm' else self.search['simple_mobile'];scores=[]
   for config in configs:
    predictions=[]
    for k,(a,b) in enumerate(GroupKFold(3).split(pool,groups=pool.group_id),1):
     tr,va=pool.iloc[a],pool.iloc[b];f=Fitted(tr,target,config,42);pr=f.predict(va)
     self.records.append(dict(fit_id=f'{context}_inner_{target}_{config["id"]}_{k}',role='inner_selection',context=context,**f.record(),validation_ids=list(va.record_id)))
     p=pd.DataFrame(dict(record_id=va.record_id.to_numpy(),group_id=va.group_id.to_numpy(),actual=va[target].to_numpy(),prediction=pr,context=context,target=target,candidate=config['id'],inner_fold=k));self.inner_predictions.append(p);predictions.append(p)
    p=pd.concat(predictions,ignore_index=True);value=metric(p)['condition_rmse_nm']**2;scores.append(value);self.inner_scores.append(dict(context=context,target=target,candidate=config['id'],condition_mse=value))
   choices.append(configs[int(np.argmin(scores))])
  return choices
 def fit(self,name,task,pool,seed,context,train=None,val=None,configs=None):
  self.counter+=1;fid=f'{context}_{name}_seed{seed}';folder=self.out/'models'/fid;folder.mkdir(parents=True,exist_ok=False)
  if train is None:train,val=split_validation(pool)
  record=dict(fit_id=fid,role='procedure',context=context,name=name,task=task,seed=seed,pool_ids=list(pool.record_id),train_ids=list(train.record_id),validation_ids=list(val.record_id))
  if name=='simple_selected':
   if configs is None:configs=self.select_simple(pool,fid)
   models=[Fitted(pool,target,cfg,seed) for target,cfg in zip(['bonded_nm','mobile_nm'],configs)]
   record.update(train_ids=list(pool.record_id),validation_ids=[],selected_configs=configs,components=[f.record() for f in models]);result=Procedure(name,task,models)
  elif name=='clipped_recipe_nn':
   model,r,h=fit_recipe(train,val,'A',self.cfg,0.,seed,bounded=False);h.to_csv(folder/'history.csv',index=False);model.save(folder/'checkpoint.pt',r);record.update(neural_record=r);result=Procedure(name,task,model)
  elif name=='historical_rf':
   prep=historical.Preprocessor(self.cfg).fit(train);model=RandomForestRegressor(n_estimators=300,min_samples_leaf=2,random_state=seed,n_jobs=1).fit(prep.transform(train),train.bonded_nm)
   record.update(preprocessing=prep.export(),parameters=model.get_params());result=Procedure(name,task,(prep,model))
  else:
   cfg=copy.deepcopy(self.cfg);cfg['seed']=seed;model,prep,h=historical.fit_network(train,val,cfg,bounded=True,regularized=False)
   pd.DataFrame(h).to_csv(folder/'history.csv',index=False);torch.save(dict(state_dict=model.state_dict(),config=cfg,preprocessing=prep.export(),bounded=True),folder/'checkpoint.pt')
   record.update(cfg=cfg,preprocessing=prep.export(),selected_epoch=next(hh['epoch'] for hh in reversed(h) if hh['checkpoint_updated']));result=Procedure(name,task,(model,prep))
  dump(folder/'fit_record.json',record);self.records.append(record);return result,fid

def prediction_rows(d,p,task,name,protocol,fold,seed,fid,cohort='primary'):
 frames=[]
 for j,target in enumerate(['bonded_nm','mobile_nm']):
  a=rows(d,p[:,j],p[:,j],task,protocol,fold,name,target,seed,fid);a['cohort']=cohort;frames.append(a)
 if task=='A':
  a=rows(d,p.sum(axis=1),p.sum(axis=1),task,protocol,fold,name,'total_nm',seed,fid);a['cohort']=cohort;frames.append(a)
 return pd.concat(frames,ignore_index=True)
