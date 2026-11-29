"""Representative frozen-split refit/checkpoint smoke reproduction into a new run."""
import os,sys,json,time,platform,importlib.metadata as meta
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from publication_2026.common import ROOT,new_run,dump,sha,metric,FEATURES
from publication_2026.neural_stage4 import fit,NeuralFit
from publication_2026.inference_example import predict

def main():
 start=time.perf_counter();torch.set_num_threads(1);P=ROOT/'publication_2026';D=P/'stage_07';r2=ROOT/(P/'stage_02/latest_run.txt').read_text().strip();r4=ROOT/(P/'stage_04/latest_run.txt').read_text().strip();out=new_run('A_stage07_smoke')
 d=pd.read_csv(r2/'measured_snapshot.csv');fits=json.loads((r4/'fits.json').read_text(encoding='utf-8'));record=next(f for f in fits if f['task']=='A' and f['scope']=='outer' and f['seed']==42 and str(f['fold'])=='1' and not f['bounded']);byid=d.set_index('record_id',drop=False);train=byid.loc[record['train_ids']];val=byid.loc[record['validation_ids']]
 old=pd.read_csv(r4/'predictions.csv');old=old[(old.task=='A')&(old.procedure=='unbounded_clipped')&(old.seed==42)&(old.fold.astype(str)=='1')];ids=old.record_id.drop_duplicates();test=byid.loc[ids];assert set(train.group_id).isdisjoint(test.group_id);assert set(val.group_id).isdisjoint(test.group_id)
 checkpoint=r4/'models'/record['fit_id']/'checkpoint.pt';input_data=test[FEATURES].reset_index(drop=True);input_data.to_csv(out/'inference_inputs.csv',index=False);loaded=predict(checkpoint,input_data);loaded.to_csv(out/'checkpoint_predictions.csv',index=False)
 model,rec,history=fit(train,val,'A',record['cfg'],0.,42,bounded=False);model.save(out/'checkpoint.pt',rec);history.to_csv(out/'history.csv',index=False);fresh=predict(out/'checkpoint.pt',input_data);fresh.to_csv(out/'refit_predictions.csv',index=False)
 expected=old.pivot(index='record_id',columns='target',values='prediction').loc[ids,['bonded_nm','mobile_nm','total_nm']].to_numpy();a=loaded.to_numpy();b=fresh.to_numpy();reload_error=float(np.max(abs(a-expected)));refit_error=float(np.max(abs(b-expected)));np.testing.assert_allclose(a,expected,rtol=3e-6,atol=2e-6);np.testing.assert_allclose(b,expected,rtol=3e-6,atol=2e-6)
 metrics=[]
 for j,target in enumerate(['bonded_nm','mobile_nm','total_nm']):metrics.append({'target':target,**metric(pd.DataFrame({'group_id':test.group_id.to_numpy(),'actual':test[target].to_numpy(),'prediction':b[:,j]}))})
 pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False);dump(out/'membership.json',{'train_ids':list(train.record_id),'validation_ids':list(val.record_id),'test_ids':list(test.record_id)});dump(out/'fit_record.json',rec)
 versions={'python':sys.version,'platform':platform.platform(),'packages':{k:meta.version(k) for k in ['numpy','pandas','scipy','scikit-learn','torch','matplotlib','Pillow']}};dump(D/'environment.json',versions);(D/'requirements-versions.txt').write_text('\n'.join(f'{k}=={v}' for k,v in versions['packages'].items())+'\n',encoding='utf-8')
 result={'run':out.relative_to(ROOT).as_posix(),'original_checkpoint':checkpoint.relative_to(ROOT).as_posix(),'checkpoint_max_abs_difference_nm':reload_error,'refit_max_abs_difference_nm':refit_error,'rtol':3e-6,'atol_nm':2e-6,'selected_epoch':rec['selected_epoch'],'original_selected_epoch':record['selected_epoch'],'elapsed_seconds':time.perf_counter()-start,'scope':'One Task A fold/seed refit and reload, not certification of all historical runs','head':json.loads((P/'stage_06/initial_manifest.json').read_text(encoding='utf-8'))['head'],'source_hashes':{p:sha(ROOT/p) for p in ['publication_2026/smoke_stage7.py','publication_2026/inference_example.py','publication_2026/neural_stage4.py','publication_2026/common.py']},'artifacts':{p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file()}}
 dump(out/'run_record.json',result);dump(D/'smoke_result.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
