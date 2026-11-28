"""Stage 4 integrity, physical constraints, selection and checkpoint tests."""
import json,unittest
import numpy as np
import pandas as pd
from publication_2026.common import *
from publication_2026.neural_stage4 import NeuralFit,Prep,fit

class NeuralIntegrity(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.out=ROOT/(ROOT/'publication_2026/stage_04/latest_run.txt').read_text().strip();cls.base=ROOT/(ROOT/'publication_2026/stage_02/latest_run.txt').read_text().strip()
  cls.d=pd.read_csv(cls.base/'measured_snapshot.csv');cls.p=pd.read_csv(cls.out/'predictions.csv',dtype={'fold':str});cls.s=pd.read_csv(cls.out/'splits.csv',dtype={'fold':str});cls.fits=json.loads((cls.out/'fits.json').read_text())
  cls.spec=json.loads((cls.out/'search_space.json').read_text());cls.byid=cls.d.set_index('record_id',drop=False)
 def test_manifests_and_historical_preservation(self):
  r=json.loads((self.out/'run_record.json').read_text())
  for p,h in r['source_files'].items():self.assertEqual(sha(ROOT/p),h,p)
  for p,h in r['artifacts'].items():self.assertEqual(sha(self.out/p),h,p)
  for p,h in json.loads((self.out/'inputs.json').read_text()).items():self.assertEqual(sha(ROOT/p),h,p)
  initial=json.loads((ROOT/'publication_2026/stage_04/initial_manifest.json').read_text())
  for p,h in initial['files'].items():
   if p!='publication_2026/STATUS.md':self.assertEqual(sha(ROOT/p),h,p)
 def test_fit_isolation_training_scaling_and_disabled_physics(self):
  for f in self.fits:
   tr=self.byid.loc[f['train_ids']];va=self.byid.loc[f['validation_ids']]
   self.assertTrue(set(tr.group_id).isdisjoint(set(va.group_id)))
   if f['scope']=='outer':
    sp=self.s[self.s.fold==f['fold']];self.assertEqual(set(tr.record_id),set(sp[sp.role=='train'].record_id));self.assertEqual(set(va.record_id),set(sp[sp.role=='validation'].record_id))
    self.assertTrue(set(tr.group_id).isdisjoint(set(sp[sp.role=='test'].group_id)))
   for key in ['hydrodynamic_weight','velocity_smooth_weight','monotonic_weight']:self.assertEqual(f['cfg'][key],0)
   prep=Prep(f['task'],f['cfg']);np.testing.assert_allclose(f['preprocessing']['mean'],prep.raw(tr).mean(axis=0),atol=1e-12)
   w=np.array(f['training_weights']);gs=pd.DataFrame({'g':tr.group_id,'w':w}).groupby('g').w.sum();np.testing.assert_allclose(gs,gs.iloc[0],rtol=1e-6)
   if f['task']=='A':
    y=tr[['bonded_nm','mobile_nm']].to_numpy();mean=np.average(y,axis=0,weights=w);scale=np.maximum(np.sqrt(np.average((y-mean)**2,axis=0,weights=w)),1e-6)
   else:scale=[max(np.std(tr.bonded_nm.to_numpy('float32')),1e-6)]
   np.testing.assert_allclose(f['target_scales'],scale,rtol=1e-6,atol=1e-7)
 def test_checkpoint_histories_and_lambda_selection(self):
  for f in self.fits:
   h=pd.read_csv(self.out/'models'/f['fit_id']/'history.csv');self.assertEqual(int(h[h.checkpoint_updated].epoch.iloc[-1]),f['selected_epoch']);self.assertEqual(len(h),f['epochs_run'])
   np.testing.assert_allclose(h.weighted_curvature_loss,h.curvature_loss*f['curvature_weight'],rtol=3e-7,atol=1e-12)
   self.assertTrue(np.isfinite(h[['data_loss','curvature_loss']]).all().all())
   if f['scope']!='deployment_full':
    va=self.byid.loc[f['validation_ids']];model=NeuralFit.load(self.out/'models'/f['fit_id']/'checkpoint.pt');pred=model.predict(va)
    y=va[['bonded_nm','mobile_nm'] if f['task']=='A' else ['bonded_nm']].to_numpy();loss=np.mean(((pred-y)/np.array(f['target_scales']))**2*np.array(f['validation_weights']).reshape(-1,1))
    np.testing.assert_allclose(loss,f['best_validation_loss'],rtol=3e-5,atol=1e-6)
  scores=pd.read_csv(self.out/'candidate_scores.csv',dtype={'fold':str})
  for selected in json.loads((self.out/'selected_configs_by_fold.json').read_text()):
   c=scores[(scores.task==selected['task'])&(scores.fold==selected['fold'])];self.assertEqual(list(c.curvature_weight),self.spec['curvature_weights']);self.assertEqual(float(c.iloc[np.argmin(c.validation_loss)].curvature_weight),selected['selected_weight'])
 def test_prediction_coverage_bounds_and_reconstruction(self):
  p=self.p;self.assertFalse(p.duplicated(['task','protocol','fold','procedure','target','seed','record_id']).any())
  for keys,g in p.groupby(['task','procedure','target','seed']):
   self.assertEqual(len(g),126);self.assertEqual(g.record_id.nunique(),126)
   np.testing.assert_allclose(g.actual,self.byid.loc[g.record_id,keys[2]],atol=1e-12)
  constrained=p[p.procedure.isin(['bounded_zero','bounded_selected','unbounded_clipped','historical_rf_clipped'])]
  self.assertTrue((constrained.prediction>=-1e-6).all())
  b=constrained[constrained.task=='B'];self.assertTrue((b.prediction<=b.total_observed+1e-6).all())
  a=p[p.task=='A'].pivot(index=['fold','procedure','seed','record_id'],columns='target',values='prediction');np.testing.assert_allclose(a.total_nm,a.bonded_nm+a.mobile_nm,atol=1e-10)
  b=p[p.task=='B'].pivot(index=['fold','procedure','seed','record_id'],columns='target',values='prediction');np.testing.assert_allclose(b.bonded_nm+b.mobile_nm,self.byid.loc[b.index.get_level_values('record_id'),'total_nm'],atol=1e-10)
  for (task,fold,procedure,seed,fid),g in p[p.procedure.isin(['bounded_zero','bounded_selected','unbounded']) & (p.target!='total_nm')].groupby(['task','fold','procedure','seed','fit_id']):
   test=self.byid.loc[g[g.target=='bonded_nm'].record_id];model=NeuralFit.load(self.out/'models'/fid/'checkpoint.pt');q=model.predict(test)
   np.testing.assert_allclose(q[:,0],g[g.target=='bonded_nm'].prediction,atol=1e-7)
 def test_A_inference_isolation_and_output_projection_controls(self):
  f=next(x for x in self.fits if x['task']=='A' and x['scope']=='outer' and x['bounded']);model=NeuralFit.load(self.out/'models'/f['fit_id']/'checkpoint.pt')
  original=model.predict(self.d);poison=self.d.copy()
  for c in ['total_nm','bonded_nm','mobile_nm','uncoated_nm','LLD Applicable','mobile_q1_scenario_nm']:poison[c]=-1e8
  np.testing.assert_array_equal(original,model.predict(poison));self.assertTrue((original>=0).all())
  rf=self.p[(self.p.task=='B')&(self.p.procedure=='historical_rf_clipped')];np.testing.assert_allclose(rf.prediction,np.clip(rf.raw_prediction,0,rf.total_observed),atol=1e-12)
 def test_independent_metrics_and_supported_sweeps(self):
  metrics=pd.read_csv(self.out/'metrics.csv')
  for r in metrics.itertuples():
   p=self.p[(self.p.task==r.task)&(self.p.procedure==r.procedure)&(self.p.target==r.target)&(self.p.seed==r.seed)]
   if r.solvent!='all':p=p[p.solvent==r.solvent]
   e=p.actual-p.prediction;g=p.assign(sq=e**2,ae=abs(e)).groupby('group_id')[['sq','ae']].mean()
   np.testing.assert_allclose([np.sqrt(g.sq.mean()),g.ae.mean(),np.sqrt(np.mean(e**2)),np.mean(abs(e))],[r.condition_rmse_nm,r.condition_mae_nm,r.row_rmse_nm,r.row_mae_nm],atol=1e-10)
  sw=pd.read_csv(self.out/'supported_sweeps.csv');self.assertTrue(((sw.concentration_g_l>=sw.train_c_min-1e-12)&(sw.concentration_g_l<=sw.train_c_max+1e-12)).all())
  self.assertTrue(np.isfinite(sw[['bonded_prediction','mobile_prediction','total_prediction']]).all().all())
  q=sw[sw.procedure!='unbounded'];self.assertTrue((q[['bonded_prediction','mobile_prediction']]>=-1e-6).all().all())
  b=sw[sw.task=='B'];np.testing.assert_allclose(b.total_prediction,b.supplied_total_nm,atol=1e-7)
 def test_recipe_curvature_has_finite_training_gradients(self):
  import torch
  from publication_2026.neural_stage4 import curvature
  f=next(x for x in self.fits if x['task']=='A' and x['scope']=='outer' and x['bounded'])
  m=NeuralFit.load(self.out/'models'/f['fit_id']/'checkpoint.pt');tr=self.byid.loc[f['train_ids']]
  x=torch.tensor(m.prep.transform(tr));m.model.zero_grad();penalty=curvature(m.model,x,torch.zeros((len(tr),1)),m.prep,m.scale,'A',m.cfg);penalty.backward()
  gradients=[p.grad for p in m.model.parameters() if p.grad is not None]
  self.assertTrue(gradients);self.assertTrue(all(torch.isfinite(g).all() for g in gradients));self.assertGreater(sum(float(g.abs().sum()) for g in gradients),0)
 def test_deployment_not_mixed_with_evaluation(self):
  configs=json.loads((self.out/'deployment_configs.json').read_text())
  for c in configs:
   trials=[f for f in self.fits if f['scope']=='deployment_selection' and f['task']==c['task']];best=min(trials,key=lambda f:f['best_validation_loss'])
   self.assertEqual(c['selected_weight'],best['curvature_weight']);self.assertEqual(c['selected_epoch'],best['selected_epoch'])
   f=next(f for f in self.fits if f['scope']=='deployment_full' and f['task']==c['task']);self.assertEqual(set(f['train_ids']),set(self.d.record_id));self.assertEqual(f['validation_ids'],[])
   self.assertEqual(f['epochs_run'],best['selected_epoch']);self.assertFalse(self.p.fit_id.str.contains(f['fit_id'],regex=False).any())
   m=NeuralFit.load(self.out/c['checkpoint']);self.assertTrue(np.isfinite(m.predict(self.d)).all())
if __name__=='__main__':unittest.main()
