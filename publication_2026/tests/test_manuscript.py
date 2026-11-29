"""Independent manuscript numerical, citation, preservation and smoke checks."""
import json,re,unittest
from pathlib import Path
import numpy as np
import pandas as pd
from publication_2026.common import ROOT,sha
P=ROOT/'publication_2026';D=P/'manuscript'
class ManuscriptIntegrity(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.eval_run=ROOT/(P/'stage_05/latest_run.txt').read_text().strip();cls.p=pd.read_csv(cls.eval_run/'point_predictions.csv');cls.catalog=json.loads((P/'stage_06/evidence_catalog.json').read_text(encoding='utf-8'));cls.paper=json.loads((D/'paper_source.json').read_text(encoding='utf-8'));cls.supp=json.loads((D/'supplement_source.json').read_text(encoding='utf-8'))
 def test_figure_sources_and_artifact_hashes(self):
  m=json.loads((P/'stage_06/figure_manifest.json').read_text(encoding='utf-8'))
  for p,h in m['sources'].items():self.assertEqual(sha(ROOT/p),h,p)
  for p,h in m['artifacts'].items():self.assertEqual(sha(P/p),h,p)
  self.assertEqual(sha(P/'stage6.py'),m['generator_sha256']);self.assertEqual(len(self.catalog['figures']),8);self.assertEqual(len(self.catalog['tables']),9)
 def test_grouped_table_independent_metrics(self):
  p=self.p[self.p.protocol=='grouped_cv'];t=pd.read_csv(P/'tables/table_02.csv');labels={'clipped_recipe_nn':'Recipe NN (clipped)','simple_selected':'Simple selector','historical_rf':'Conditional RF','historical_bounded_nn':'Conditional bounded NN'}
  for (task,model,target),g in p.groupby(['task','procedure','target']):
   values=[];mae=[];r2=[]
   for seed,z in g.groupby('seed'):
    e=z.prediction-z.actual;s=z.assign(sq=e**2,ae=abs(e)).groupby('group_id')[['sq','ae']].mean();values.append(np.sqrt(s.sq.mean()));mae.append(s.ae.mean());r2.append(1-np.sum(e**2)/np.sum((z.actual-z.actual.mean())**2))
   row=t[(t.Task==task)&(t.Procedure==labels[model])&(t.Target==target.replace('_nm',''))].iloc[0];np.testing.assert_allclose([row['RMSE (nm)'],row['Seed SD (nm)'],row['MAE (nm)'],row['Row R2']],[np.mean(values),np.std(values,ddof=1),np.mean(mae),np.mean(r2)],rtol=1e-10,atol=1e-12)
 def test_physical_violation_and_interval_claims(self):
  p=self.p[(self.p.task=='B')&(self.p.procedure=='historical_rf')&(self.p.protocol=='leave_one_solvent_out')&(self.p.target=='bonded_nm')];fractions=[];maxv=[]
  for _,z in p.groupby('seed'):
   v=np.maximum(0,np.maximum(-z.prediction,z.prediction-z.total_observed));fractions.append((v>1e-6).mean());maxv.append(v.max())
  self.assertAlmostEqual(min(fractions),6/126);self.assertAlmostEqual(max(fractions),9/126);self.assertAlmostEqual(max(maxv),.091652658730158,places=10)
  v=pd.read_csv(self.eval_run/'interval_predictions.csv');v=v[v.protocol=='grouped_cv'];t=pd.read_csv(P/'tables/table_05.csv');names={'clipped_recipe_nn':'Recipe NN (clipped)','simple_selected':'Simple selector','historical_rf':'Conditional RF','historical_bounded_nn':'Conditional bounded NN'}
  for (task,model,target),g in v.groupby(['task','procedure','target']):
   covered=(g.actual>=g.lower_80)&(g.actual<=g.upper_80);coverage=g.assign(ok=covered).groupby('group_id').ok.all().mean();row=t[(t.Task==task)&(t.Procedure==names[model])&(t.Target==target.replace('_nm',''))].iloc[0];self.assertAlmostEqual(coverage,row['Condition coverage']);self.assertAlmostEqual(g.width_nm.mean(),row['Mean width (nm)'])
 def test_citations_labels_and_complete_use(self):
  refs=json.loads((D/'references.json').read_text(encoding='utf-8'));keys={r['key'] for r in refs};self.assertEqual(len(keys),16);used=set()
  for doc in [self.paper,self.supp]:
   for b in doc['blocks']:
    for match in re.findall(r'\[(@[^\]]+)\]',b.get('text','')):used.update(k.strip().lstrip('@') for k in match.split(';'))
  self.assertEqual(used,keys)
  blocks=self.paper['blocks']+self.supp['blocks'];self.assertEqual({b['id'] for b in blocks if b['type']=='figure'},{f['id'] for f in self.catalog['figures']});self.assertEqual({b['id'] for b in blocks if b['type']=='table'},{t['id'] for t in self.catalog['tables']});self.assertEqual(len([b for b in blocks if b['type']=='equation']),9)
  for name,source in [('paper_draft','paper'),('supplement','supplement')]:
   tex=(D/f'{name}.tex').read_text(encoding='utf-8');self.assertEqual(len(re.findall(r'\\bibitem\{',tex)),16);self.assertNotIn('[@',tex);self.assertGreater((D/f'{name}.pdf').stat().st_size,10000)
   for path in re.findall(r'\\includegraphics\[[^\]]*\]\{([^}]+)\}',tex):self.assertTrue((D/path).is_file())
  self.assertIn(r'\renewcommand{\thetable}{S\arabic{table}}',(D/'supplement.tex').read_text(encoding='utf-8'))
 def test_cohort_and_table_precision(self):
  t=pd.read_csv(P/'tables/table_01.csv');self.assertEqual(t.Readings.sum(),126);self.assertEqual(t.Conditions.sum(),36);self.assertEqual(t[t.Solvent=='Toluene']['Min c (g/L)'].iloc[0],.0025);self.assertIn('0.0025',(P/'tables/table_01.md').read_text(encoding='utf-8'))
  a=pd.read_csv(P/'tables/table_S4.csv');self.assertEqual(len(a),8);self.assertEqual(set(a.N),{126});self.assertEqual(set(a.G),{36})
 def test_preservation_and_review_source_manifest(self):
  initial=json.loads((P/'stage_06/initial_manifest.json').read_text(encoding='utf-8'))
  for name,h in initial['files'].items():
   if name!='publication_2026/STATUS.md':self.assertEqual(sha(ROOT/name),h,name)
  record=json.loads((D/'build_record.json').read_text(encoding='utf-8'))
  for name,h in record['sources'].items():self.assertEqual(sha(ROOT/name),h,name)
  self.assertEqual(len(record['documents']),2)
 def test_representative_refit_and_checkpoint(self):
  rec=json.loads((P/'stage_07/smoke_result.json').read_text(encoding='utf-8'));run=ROOT/rec['run'];self.assertLess(rec['refit_max_abs_difference_nm'],2e-6);self.assertLess(rec['checkpoint_max_abs_difference_nm'],2e-6);self.assertEqual(rec['selected_epoch'],rec['original_selected_epoch'])
  for name,h in rec['artifacts'].items():self.assertEqual(sha(run/name),h,name)
  for name,h in rec['source_hashes'].items():self.assertEqual(sha(ROOT/name),h,name)
  member=json.loads((run/'membership.json').read_text(encoding='utf-8'));self.assertTrue(set(member['train_ids']).isdisjoint(member['test_ids']));self.assertTrue(set(member['validation_ids']).isdisjoint(member['test_ids']));np.testing.assert_allclose(pd.read_csv(run/'checkpoint_predictions.csv'),pd.read_csv(run/'refit_predictions.csv'),rtol=3e-6,atol=2e-6)
if __name__=='__main__':unittest.main()
