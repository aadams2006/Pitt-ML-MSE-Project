"""Stage 5 independent OOF, calibration, paired-sensitivity and provenance tests."""
import unittest,json,math
import numpy as np
import pandas as pd
from publication_2026.common import *
from publication_2026.robustness_stage5 import group_radius,intervals

class RobustnessIntegrity(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.out=ROOT/(ROOT/'publication_2026/stage_05/latest_run.txt').read_text().strip();cls.base=ROOT/(ROOT/'publication_2026/stage_02/latest_run.txt').read_text().strip()
  cls.d=pd.read_csv(cls.base/'measured_snapshot.csv');cls.p=pd.read_csv(cls.out/'point_predictions.csv',dtype={'fold':str});cls.sp=pd.read_csv(cls.out/'outer_splits.csv',dtype={'fold':str});cls.cm=pd.read_csv(cls.out/'calibration_membership.csv',dtype={'fold':str});cls.fits=json.loads((cls.out/'fits.json').read_text())
 def test_source_artifact_and_historical_preservation(self):
  record=json.loads((self.out/'run_record.json').read_text())
  for p,h in record['source_files'].items():self.assertEqual(sha(ROOT/p),h,p)
  for p,h in record['artifacts'].items():self.assertEqual(sha(self.out/p),h,p)
  for p,h in json.loads((self.out/'inputs.json').read_text()).items():self.assertEqual(sha(ROOT/p),h,p)
  initial=json.loads((ROOT/'publication_2026/stage_05/initial_manifest.json').read_text())
  for p,h in initial['files'].items():
   if p!='publication_2026/STATUS.md':self.assertEqual(sha(ROOT/p),h,p)
 def test_complete_oof_and_stress_coverage(self):
  p=self.p;self.assertFalse(p.duplicated(['task','protocol','fold','procedure','target','seed','record_id']).any())
  for (task,protocol,model,target,seed),g in p.groupby(['task','protocol','procedure','target','seed']):
   tests=self.sp[(self.sp.protocol==protocol)&(self.sp.role=='test')];self.assertEqual(set(zip(g.fold,g.record_id)),set(zip(tests.fold,tests.record_id)))
   if protocol in ['grouped_cv','leave_one_solvent_out']:self.assertEqual(len(g),126)
   np.testing.assert_allclose(g.actual,self.d.set_index('record_id').loc[g.record_id,target],atol=1e-12)
  self.assertTrue(np.isfinite(p[['prediction','actual']]).all().all())
 def test_calibration_group_separation_and_actual_fit_membership(self):
  for (protocol,fold),g in self.cm.groupby(['protocol','fold']):
   self.assertEqual(g.record_id.nunique(),126);self.assertEqual(len(g),126);self.assertEqual(g.groupby('group_id').role.nunique().max(),1)
   split=self.sp[(self.sp.protocol==protocol)&(self.sp.fold==fold)];self.assertEqual(set(g[g.role=='test'].record_id),set(split[split.role=='test'].record_id))
   proper=set(g[g.role=='proper_pool'].record_id);cal=set(g[g.role=='calibration'].record_id);test=set(g[g.role=='test'].record_id)
   for f in self.fits:
    if f['context'].startswith(f'{protocol}_{fold}_interval'):
     ids=set(f['train_ids'])|set(f.get('validation_ids',[]));self.assertTrue(ids<=proper);self.assertTrue(ids.isdisjoint(cal|test));self.assertTrue(set(f['train_ids']).isdisjoint(set(f.get('validation_ids',[]))))
     if 'pool_ids' in f:self.assertEqual(set(f['pool_ids']),proper)
 def test_conformal_quantile_coverage_and_physical_intersection(self):
  r=pd.read_csv(self.out/'interval_predictions.csv',dtype={'fold':str});cp=pd.read_csv(self.out/'calibration_predictions.csv',dtype={'fold':str});saved=pd.read_csv(self.out/'calibration_scores.csv',dtype={'fold':str})
  for keys,g in r.groupby(['protocol','fold','task','procedure','target','fit_id']):
   c=cp[(cp.fit_id==keys[-1])&(cp.target==keys[-2])];scores=c.assign(e=abs(c.actual-c.prediction)).groupby('group_id').e.max();radius,k=group_radius(scores)
   sc=saved[(saved.fit_id==keys[-1])&(saved.target==keys[-2])].set_index('group_id');np.testing.assert_allclose(sc.loc[scores.index].score,scores,atol=1e-12)
   np.testing.assert_allclose(g.radius_nm,radius,atol=1e-12);self.assertEqual(set(g.quantile_order),{k});self.assertEqual(set(g.calibration_groups),{len(scores)})
   lo,hi,w=intervals(g.center.to_numpy(),radius,keys[2],g.total_observed.to_numpy());np.testing.assert_allclose(g.lower_80,lo,rtol=3e-7,atol=2e-6);np.testing.assert_allclose(g.upper_80,hi,rtol=3e-7,atol=2e-6);np.testing.assert_allclose(g.width_nm,w,rtol=3e-7,atol=2e-6)
   np.testing.assert_array_equal(g.covered,(g.actual>=g.lower_80)&(g.actual<=g.upper_80))
  self.assertEqual(group_radius([1,2,3])[0],float('inf'));self.assertEqual(group_radius([1,2,3,4]),(4.,4))
  lo,hi,w=intervals(np.array([9.]),1.,'B',np.array([2.]));self.assertGreater(lo[0],hi[0]);self.assertEqual(w[0],0)
  lo,hi,w=intervals(np.array([3.]),float('inf'),'B',np.array([2.]));np.testing.assert_allclose([lo[0],hi[0],w[0]],[0,2,2])
 def test_summary_pairing_and_invalid_exclusion(self):
  p=pd.read_csv(self.out/'summary_sensitivity_predictions.csv',dtype={'fold':str});sp=pd.read_csv(self.out/'summary_sensitivity_splits.csv',dtype={'fold':str})
  for (task,model,target),g in p.groupby(['task','procedure','target']):
   a=g[g.cohort=='with_summaries'];b=g[g.cohort=='without_summaries'];self.assertEqual(set(zip(a.fold,a.record_id)),set(zip(b.fold,b.record_id)));self.assertEqual(len(a),126);self.assertEqual(len(b),126)
   self.assertFalse(set(g.record_id)-set(self.d.record_id))
  for f in self.fits:
   if f['context'].startswith('summary_'):
    fold=f['context'].split('_fold')[1].split('_')[0];test=set(sp[(sp.fold==fold)&(sp.role=='test')].record_id)
    self.assertTrue((set(f['train_ids'])|set(f.get('validation_ids',[]))).isdisjoint(test))
    if 'without_summaries' in f['context']:self.assertTrue(set(f['train_ids'])<=set(self.d.record_id))
  bad=pd.read_csv(self.out/'unresolved_invalid_records.csv');self.assertEqual(set(bad.record_id),{'toluene:44'})
  for f in self.fits:self.assertNotIn('toluene:44',f['train_ids'])
 def test_measurement_sensitivity_sources_and_A_input_invariance(self):
  sens=pd.read_csv(self.out/'input_sensitivity.csv');self.assertTrue((sens[sens.task=='A'].max_abs_change_nm<1e-5).all())
  lineage=json.loads((self.out/'input_sensitivity_lineage.json').read_text())
  for row in lineage:
   protocol,fold=row['context'].rsplit('_',1)
   # LOSO fold names contain underscores; match declared partition context instead.
   candidates=[(p,f) for (p,f),_ in self.sp.groupby(['protocol','fold']) if f'{p}_{f}'==row['context']];self.assertEqual(len(candidates),1);protocol,fold=candidates[0]
   split=self.sp[(self.sp.protocol==protocol)&(self.sp.fold==fold)];allowed=set(split[split.role!='test'].record_id)
   if row['procedure']!='simple_selected':allowed=set(split[split.role=='train'].record_id)
   self.assertTrue(set(row['source_record_ids'])<=set(row['pool_record_ids'])<=allowed);self.assertEqual(len(row['source_record_ids']),100)
 def test_independent_point_metrics_and_component_identity(self):
  p=self.p;m=pd.read_csv(self.out/'robustness_metrics.csv')
  for row in m.itertuples():
   g=p[(p.task==row.task)&(p.protocol==row.protocol)&(p.procedure==row.procedure)&(p.target==row.target)&(p.seed==row.seed)]
   if row.solvent!='all':g=g[g.solvent==row.solvent]
   e=g.actual-g.prediction;sq=g.assign(sq=e**2).groupby('group_id').sq.mean();self.assertAlmostEqual(float(np.sqrt(sq.mean())),row.condition_rmse_nm,places=10)
  for task,g in p.groupby('task'):
   q=g.pivot(index=['protocol','fold','procedure','seed','record_id'],columns='target',values='prediction');total=q.bonded_nm+q.mobile_nm
   expected=q.total_nm if task=='A' else self.d.set_index('record_id').loc[q.index.get_level_values('record_id'),'total_nm'].to_numpy();np.testing.assert_allclose(total,expected,atol=1e-10)
 def test_reused_predictions_are_unchanged(self):
  runs={k:ROOT/(ROOT/f'publication_2026/stage_{k}/latest_run.txt').read_text().strip() for k in ['02','03','04']}
  sources={'clipped_recipe_nn':('04','unbounded_clipped'),'simple_selected':('03','simple_selected'),'historical_rf':('02','random_forest'),'historical_bounded_nn':('02','bounded_nn')}
  for name,(stage,original) in sources.items():
   old=pd.read_csv(runs[stage]/'predictions.csv',dtype={'fold':str});old=old[old.procedure==original];new=self.p[(self.p.procedure==name)&(self.p.origin=='reused')]
   keys=['task','protocol','fold','seed','target','record_id'];j=new.merge(old,on=keys,validate='one_to_one',suffixes=('_new','_old'));self.assertEqual(len(j),len(new));np.testing.assert_allclose(j.prediction_new,j.prediction_old,rtol=0,atol=1e-12)
if __name__=='__main__':unittest.main()
