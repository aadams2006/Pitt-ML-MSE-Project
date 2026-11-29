"""Explicit-checkpoint inference for Stage 4 neural artifacts; no retraining."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from publication_2026.neural_stage4 import NeuralFit

def predict(checkpoint,data,clip=True):
 f=NeuralFit.load(checkpoint)
 required=['concentration_g_l','polarity','viscosity_cp','boiling_point_k','surface_tension_mn_m'] if f.task=='A' else f.cfg['features']
 missing=set(required)-set(data.columns)
 if missing:raise ValueError('Missing inputs: '+', '.join(sorted(missing)))
 if not np.isfinite(data[required].to_numpy(float)).all():raise ValueError('Inputs must be finite')
 if (data.concentration_g_l<=0).any():raise ValueError('Only positive observed-domain concentrations are supported')
 if f.task=='B' and (data.total_nm<0).any():raise ValueError('Supplied total must be nonnegative')
 z=f.predict(data)
 if f.task=='A':
  if clip:z=np.maximum(0,z)
  return pd.DataFrame({'bonded_prediction_nm':z[:,0],'mobile_prediction_nm':z[:,1],'total_prediction_nm':z.astype(float).sum(axis=1)})
 b=z.ravel();return pd.DataFrame({'bonded_prediction_nm':b,'mobile_prediction_nm':data.total_nm.to_numpy()-b,'supplied_total_nm':data.total_nm.to_numpy()})
if __name__=='__main__':
 a=argparse.ArgumentParser(description=__doc__);a.add_argument('--checkpoint',required=True,type=Path);a.add_argument('--input',required=True,type=Path);a.add_argument('--output',required=True,type=Path);a.add_argument('--raw',action='store_true');args=a.parse_args()
 if args.output.exists():raise FileExistsError('Refusing to overwrite output')
 predict(args.checkpoint,pd.read_csv(args.input),clip=not args.raw).to_csv(args.output,index=False)
