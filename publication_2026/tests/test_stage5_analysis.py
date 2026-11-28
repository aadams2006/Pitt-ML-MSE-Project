"""Independent checks of paired bootstrap and final interval summaries."""
import unittest,json
import numpy as np
import pandas as pd
from publication_2026.common import ROOT,sha
class RobustnessAnalysis(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.s=ROOT/'publication_2026/stage_05';cls.r=ROOT/(cls.s/'latest_run.txt').read_text().strip()
 def test_paired_bootstrap_seed_collapse_and_no_pooled_LOSO_CI(self):
  ranges=pd.read_csv(self.s/'paired_error_ranges.csv');self.assertFalse(((ranges.protocol=='leave_one_solvent_out')&(ranges.solvent=='all')).any())
  p=pd.read_csv(self.r/'point_predictions.csv');e=p.assign(sq=(p.actual-p.prediction)**2).groupby(['task','protocol','procedure','target','seed','group_id']).sq.mean().groupby(['task','protocol','procedure','target','group_id']).mean()
  for row in ranges.itertuples():
   f=np.load(self.s/row.draw_file,allow_pickle=False);ids=f['group_ids'];idx=f['draw_indices'];a=f['mse_a'];b=f['mse_b'];self.assertEqual(idx.shape,(2000,len(ids)));self.assertEqual(row.conditions,len(ids))
   np.testing.assert_allclose(a,e.loc[(row.task,row.protocol,row.model_a,row.target)].loc[ids],atol=1e-12);np.testing.assert_allclose(b,e.loc[(row.task,row.protocol,row.model_b,row.target)].loc[ids],atol=1e-12)
   delta=np.sqrt(a[idx].mean(axis=1))-np.sqrt(b[idx].mean(axis=1));np.testing.assert_allclose(np.quantile(delta,[.025,.975]),[row.descriptive_p025_nm,row.descriptive_p975_nm],atol=1e-12)
   self.assertEqual(row.seed_count,3)
 def test_coverage_width_analysis_hashes_and_selection(self):
  manifest=json.loads((self.s/'analysis_manifest.json').read_text())
  for p,h in manifest['artifacts'].items():self.assertEqual(sha(self.s/p),h,p)
  ip=pd.read_csv(self.r/'interval_predictions.csv',dtype={'fold':str});summary=pd.read_csv(self.s/'interval_coverage_width.csv',dtype={'fold':str})
  for r in summary.itertuples():
   g=ip[(ip.task==r.task)&(ip.protocol==r.protocol)&(ip.procedure==r.procedure)&(ip.target==r.target)]
   if r.fold!='all':g=g[g.fold==r.fold]
   if r.solvent!='all':g=g[g.solvent==r.solvent]
   self.assertAlmostEqual(g.covered.mean(),r.row_coverage_80);self.assertAlmostEqual(g.groupby('group_id').covered.all().mean(),r.group_simultaneous_coverage_80);self.assertAlmostEqual(g.width_nm.mean(),r.mean_width_nm)
  scores=pd.read_csv(self.r/'inner_selection_scores.csv');records=json.loads((self.r/'fits.json').read_text());spec=json.loads((ROOT/'publication_2026/stage_03/search_space.json').read_text(encoding='utf-8-sig'))
  for f in records:
   if f['role']=='procedure' and f.get('selected_configs') and '_point_reconstruction' not in f['context']:
    for target,cfg in zip(['bonded_nm','mobile_nm'],f['selected_configs']):
     g=scores[(scores.context==f['fit_id'])&(scores.target==target)].set_index('candidate')
     order=([c['id'] for c in spec['candidates'] if c['family']=='rf']+[c['id'] for c in spec['candidates'] if c['family']=='gb']) if target=='bonded_nm' else [c['id'] for c in spec['simple_mobile']]
     expected=min(order,key=lambda x:g.loc[x,'condition_mse']);self.assertEqual(cfg['id'],expected)
if __name__=='__main__':unittest.main()
