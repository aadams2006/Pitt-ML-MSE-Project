"""Stage 4 additive neural paths. Historical conditional architecture unchanged."""
import copy,sys
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from publication_2026.common import ROOT,FEATURES,weights
sys.path.insert(0,str(ROOT/'PINN'))
import core as historical

class RecipeNet(nn.Module):
 def __init__(self,n,scales,bounded=True):
  super().__init__();layers=[]
  for i,(a,b) in enumerate(zip([n,16,16],[16,16,2])):
   layer=nn.Linear(a,b);nn.init.xavier_uniform_(layer.weight);nn.init.zeros_(layer.bias);layers.append(layer)
   if i<2:layers.append(nn.Tanh())
  self.network=nn.Sequential(*layers);self.bounded=bounded;self.register_buffer('scales',torch.tensor(scales,dtype=torch.float32))
 def forward(self,x):
  z=self.network(x);return (nn.functional.softplus(z) if self.bounded else z)*self.scales

class Prep:
 def __init__(self,task,cfg):self.task=task;self.cfg=cfg;self.scaler=StandardScaler()
 def raw(self,d):
  cols=FEATURES if self.task=='A' else self.cfg['features'];x=d[cols].to_numpy(float).copy()
  x[:,0]=np.log1p(x[:,0]) if self.task=='A' else np.log(x[:,0]);return x
 def fit(self,d):self.scaler.fit(self.raw(d));return self
 def transform(self,d):return self.scaler.transform(self.raw(d)).astype('float32')
 def export(self):return dict(mean=self.scaler.mean_.tolist(),scale=self.scaler.scale_.tolist())
 @classmethod
 def restore(cls,task,cfg,state):
  p=cls(task,cfg);p.scaler.mean_=np.array(state['mean']);p.scaler.scale_=np.array(state['scale']);p.scaler.var_=p.scaler.scale_**2;p.scaler.n_features_in_=len(p.scaler.mean_);return p

def output(model,x,total,task):return model(x) if task=='A' else model(x,total)
def curvature(model,x,total,prep,scale,task,cfg):
 if task=='B':return historical.regularizers(model,x,total,prep,float(scale[0]),cfg)[0]
 x=x.detach().clone().requires_grad_(True);y=model(x)/torch.tensor(scale,dtype=x.dtype);terms=[]
 for j in range(2):
  first=torch.autograd.grad(y[:,j].sum(),x,create_graph=True,retain_graph=True)[0][:,0]
  second=torch.autograd.grad(first.sum(),x,create_graph=True,retain_graph=True)[0][:,0];terms.append(second.square().mean())
 return torch.stack(terms).mean()

class NeuralFit:
 def __init__(self,model,prep,scale,task,cfg,bounded,seed,lam):self.model=model;self.prep=prep;self.scale=scale;self.task=task;self.cfg=cfg;self.bounded=bounded;self.seed=seed;self.lam=lam
 def predict(self,d):
  # A inference never reads any measured-thickness columns, including for bounds.
  x=torch.tensor(self.prep.transform(d));total=torch.zeros((len(d),1)) if self.task=='A' else torch.tensor(d.total_nm.to_numpy('float32')).reshape(-1,1)
  with torch.no_grad():return output(self.model,x,total,self.task).numpy()
 def save(self,path,record):
  torch.save(dict(state_dict=self.model.state_dict(),task=self.task,cfg=self.cfg,bounded=self.bounded,seed=self.seed,lam=self.lam,scale=list(map(float,self.scale)),preprocessing=self.prep.export(),record=record),path)
 @classmethod
 def load(cls,path):
  p=torch.load(path,map_location='cpu',weights_only=True);prep=Prep.restore(p['task'],p['cfg'],p['preprocessing'])
  model=RecipeNet(len(FEATURES),p['scale'],p['bounded']) if p['task']=='A' else historical.ThicknessNet(p['cfg'],p['bounded'])
  model.load_state_dict(p['state_dict']);model.eval();return cls(model,prep,np.array(p['scale']),p['task'],p['cfg'],p['bounded'],p['seed'],p['lam'])

def fit(train,val,task,cfg,lam,seed,bounded=True,fixed_epochs=None):
 historical.seed_all(seed);cfg=copy.deepcopy(cfg);cfg['smooth_weight']=lam;cfg['seed']=seed
 prep=Prep(task,cfg).fit(train);x=torch.tensor(prep.transform(train));w=torch.tensor(weights(train),dtype=torch.float32).reshape(-1,1)
 targets=['bonded_nm','mobile_nm'] if task=='A' else ['bonded_nm'];y=torch.tensor(train[targets].to_numpy('float32'))
 if task=='A':
  mean=np.average(train[targets],axis=0,weights=w.numpy().ravel());scale=np.maximum(np.sqrt(np.average((train[targets]-mean)**2,axis=0,weights=w.numpy().ravel())),1e-6)
  total=torch.zeros((len(train),1));model=RecipeNet(len(FEATURES),scale,bounded)
 else:scale=np.array([max(float(y.std(unbiased=False)),1e-6)]);total=torch.tensor(train.total_nm.to_numpy('float32')).reshape(-1,1);model=historical.ThicknessNet(cfg,bounded)
 scales=torch.tensor(scale,dtype=torch.float32)
 if val is not None:
  xv=torch.tensor(prep.transform(val));yv=torch.tensor(val[targets].to_numpy('float32'));wv=torch.tensor(weights(val),dtype=torch.float32).reshape(-1,1)
  tv=torch.zeros((len(val),1)) if task=='A' else torch.tensor(val.total_nm.to_numpy('float32')).reshape(-1,1)
 optimizer=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay']);best=float('inf');state=None;stale=0;history=[];selected_epoch=0
 for epoch in range(fixed_epochs or cfg['epochs']):
  model.train();optimizer.zero_grad();p=output(model,x,total,task);data=((((p-y)/scales)**2)*w).mean();smooth=x.new_zeros(())
  if lam:smooth=curvature(model,x,total,prep,scale,task,cfg)
  loss=data+lam*smooth
  if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
  loss.backward();nn.utils.clip_grad_norm_(model.parameters(),10.);optimizer.step();model.eval()
  with torch.no_grad():v=float((((output(model,xv,tv,task)-yv)/scales)**2*wv).mean()) if val is not None else None
  improved=val is None or v<best-1e-7
  history.append(dict(epoch=epoch+1,data_loss=float(data.detach()),curvature_loss=float(smooth.detach()),weighted_curvature_loss=float(lam*smooth.detach()),validation_loss=v,checkpoint_updated=improved))
  if improved:best=v if v is not None else 0.;state=copy.deepcopy(model.state_dict());selected_epoch=epoch+1;stale=0
  else:stale+=1
  if val is not None and stale>=cfg['patience']:break
 model.load_state_dict(state);model.eval()
 with torch.no_grad():data_final=float(((((output(model,x,total,task)-y)/scales)**2)*w).mean())
 curv_final=float(curvature(model,x,total,prep,scale,task,cfg).detach())
 f=NeuralFit(model,prep,scale,task,cfg,bounded,seed,lam)
 rec=dict(task=task,bounded=bounded,seed=seed,curvature_weight=lam,selected_epoch=selected_epoch,epochs_run=len(history),best_validation_loss=best if val is not None else None,
  selected_training_data_loss=data_final,selected_training_curvature_loss=curv_final,selected_training_weighted_curvature_loss=lam*curv_final,
  train_ids=list(train.record_id),validation_ids=[] if val is None else list(val.record_id),training_weights=w.numpy().ravel().tolist(),validation_weights=[] if val is None else wv.numpy().ravel().tolist(),
  preprocessing=prep.export(),target_scales=list(map(float,scale)),purpose='fixed_epoch_all_data_deployment' if val is None else 'grouped_validation_checkpoint',cfg=cfg)
 return f,rec,pd.DataFrame(history)
