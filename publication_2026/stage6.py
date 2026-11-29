"""Stage 6: manuscript evidence from immutable saved predictions (no fitting)."""
from pathlib import Path
import json,hashlib,textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from publication_2026.common import ROOT,sha,dump,metric
P=ROOT/'publication_2026';F=P/'figures';T=P/'tables';D=P/'stage_06'
for folder in [F,T,D,F/'plot_data']:folder.mkdir(parents=True,exist_ok=True)
runs={s:ROOT/(P/f'stage_{s}/latest_run.txt').read_text().strip() for s in ['02','03','04','05']}
S=P/'stage_05';sources={};manifest=[];tables=[]
def read(path):
 sources[path.relative_to(ROOT).as_posix()]=sha(path)
 return pd.read_csv(path)
def fmt(x):return f'{x:.4g}' if isinstance(x,(float,np.floating)) else str(x)
def escape(x):
 s=str(x)
 for a,b in [('\\',r'\textbackslash{}'),('_',r'\_'),('%',r'\%'),('&',r'\&'),('#',r'\#')]:s=s.replace(a,b)
 return s
names={'clipped_recipe_nn':'Recipe NN (clipped)','simple_selected':'Simple selector','historical_rf':'Conditional RF','historical_bounded_nn':'Conditional bounded NN','bounded_selected':'Bounds + selected curvature','bounded_zero':'Bounds only','unbounded':'Unbounded NN','unbounded_clipped':'Clipped NN','matched_train_rf':'Matched-training RF','historical_pinn':'Archived curvature NN','historical_random_forest':'Archived RF'}
solvents=['ethyl_acetate','hexane','toluene'];sc={'ethyl_acetate':'#0072B2','hexane':'#D55E00','toluene':'#009E73'};sl={'ethyl_acetate':'Ethyl acetate','hexane':'Hexane','toluene':'Toluene'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'savefig.dpi':300})
def savefig(fig,key,title,caption,data):
 fig.tight_layout(pad=1.4);fig.savefig(F/f'{key}.pdf',bbox_inches='tight');fig.savefig(F/f'{key}.png',dpi=300,bbox_inches='tight');plt.close(fig)
 data.to_csv(F/'plot_data'/f'{key}.csv',index=False)
 manifest.append(dict(id=key,title=title,caption=caption,pdf=f'figures/{key}.pdf',png=f'figures/{key}.png',plot_data=f'figures/plot_data/{key}.csv'))
def table(key,title,caption,df):
 df.to_csv(T/f'{key}.csv',index=False)
 md='| '+' | '.join(map(str,df.columns))+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(x) for x in row)+' |' for row in df.itertuples(index=False,name=None))
 (T/f'{key}.md').write_text(f'# {title}\n\n{caption}\n\n'+md+'\n',encoding='utf-8')
 tex=r'\begin{tabular}{'+('l'*len(df.columns))+'}\n'+r'\toprule'+'\n'+' & '.join(escape(x) for x in df.columns)+r' \\'+'\n'+r'\midrule'+'\n'+'\n'.join(' & '.join(escape(fmt(x)) for x in row)+r' \\' for row in df.itertuples(index=False,name=None))+'\n'+r'\bottomrule'+'\n'+r'\end{tabular}'
 (T/f'{key}.tex').write_text(tex,encoding='utf-8');tables.append(dict(id=key,title=title,caption=caption,csv=f'tables/{key}.csv'))
def panel(ax,label,title):ax.set_title(f'({label}) {title}',loc='left',fontsize=10,fontweight='bold');ax.grid(alpha=.18)
def seedplot(ax,frame,order,target):
 for y,name in enumerate(order):
  z=frame[(frame.procedure==name)&(frame.target==target)].condition_rmse_nm
  ax.scatter(z,np.full(len(z),y),s=27,color='#0072B2');ax.plot([z.mean()],[y],'|',color='black',markersize=14)
 ax.set_yticks(range(len(order)),[names.get(n,n) for n in order]);ax.invert_yaxis();ax.set_xlabel('Condition RMSE (nm)');ax.grid(axis='x',alpha=.2)
canonical=read(runs['02']/'canonical_records.csv');cohort=read(runs['02']/'measured_snapshot.csv');pred=read(runs['05']/'point_predictions.csv');m=read(S/'robustness_metrics.csv');iv=read(S/'interval_coverage_width.csv');m4=read(runs['04']/'metrics.csv');p4=read(runs['04']/'predictions.csv');p3=read(runs['03']/'predictions.csv');m3=read(runs['03']/'metrics.csv');boot=read(S/'paired_error_ranges.csv');sens=read(S/'summary_inclusion_effect.csv');learn=read(ROOT/'PINN/campaigns/20261111T134229Z_measured_followup/learning_curve_metrics.csv');sweeps=read(runs['04']/'supported_sweeps.csv')
# Figure 1: cohort accounting and sampled domain.
fig,axes=plt.subplots(1,2,figsize=(9,3.8));ax=axes[0]
counts=[len(canonical),int((canonical.record_type=='workbook_summary').sum()),int((~canonical.physical_valid).sum()),len(cohort)];labels=['Source records','Summary rows\nexcluded','Invalid record\nexcluded','Primary readings'];ax.barh(labels,counts,color=['#888888','#E69F00','#CC79A7','#0072B2']);ax.invert_yaxis()
for y,n in enumerate(counts):ax.text(n+2,y,str(n),va='center');ax.set_xlim(0,165)
panel(ax,'a','Cohort accounting (not additive bars)');ax.set_xlabel('Number of records')
ax=axes[1]
for y,s in enumerate(solvents):
 z=canonical[canonical.solvent==s];good=z[z.primary_eligible];summ=z[z.record_type=='workbook_summary'];ax.scatter(good.concentration_g_l,np.full(len(good),y),s=24,color=sc[s],alpha=.6);ax.scatter(summ.concentration_g_l,np.full(len(summ),y+.16),s=30,marker='x',color='black')
ax.set_xscale('log');ax.set_yticks(range(3),[sl[s] for s in solvents]);ax.set_xlabel('Concentration (g/L; log scale)');panel(ax,'b','Observed concentration coverage')
savefig(fig,'figure_01','Cohort and concentration coverage','Figure 1. (a) The 142 source records yield 126 primary readings after excluding 15 summary rows and one physically inconsistent record. Bars show successive categories, not independent sample sizes. (b) Primary readings (colored circles; overlapping replicates) and excluded summary rows (black crosses). Grouping uses solvent and numeric concentration. The retained cohort contains 36 conditions, not 126 independent coating batches.',canonical)
# Figure 2: A parity and residuals at seed 42; no ensemble scores.
a=pred[(pred.task=='A')&(pred.protocol=='grouped_cv')&(pred.seed==42)].copy();fig,axes=plt.subplots(3,2,figsize=(9,9))
for i,target in enumerate(['bonded_nm','mobile_nm','total_nm']):
 for model,mark in [('simple_selected','o'),('clipped_recipe_nn','^')]:
  for s in solvents:
   z=a[(a.target==target)&(a.procedure==model)&(a.solvent==s)];axes[i,0].scatter(z.actual,z.prediction,color=sc[s],marker=mark,s=18,alpha=.65);axes[i,1].scatter(z.prediction,z.prediction-z.actual,color=sc[s],marker=mark,s=18,alpha=.65)
 lim=max(a[a.target==target].actual.max(),a[a.target==target].prediction.max())*1.04;axes[i,0].plot([0,lim],[0,lim],'k--',lw=.8);axes[i,1].axhline(0,color='black',ls='--',lw=.8)
 panel(axes[i,0],chr(97+2*i),target.replace('_nm','').title()+' parity');panel(axes[i,1],chr(98+2*i),'Residuals');axes[i,0].set_xlabel('Measured thickness (nm)');axes[i,0].set_ylabel('Predicted thickness (nm)');axes[i,1].set_xlabel('Predicted thickness (nm)');axes[i,1].set_ylabel('Prediction - measurement (nm)')
from matplotlib.lines import Line2D
handles=[Line2D([],[],marker='o',ls='',color=sc[s],label=sl[s]) for s in solvents]+[Line2D([],[],marker=x,ls='',color='black',label=n) for x,n in [('o','Simple selector'),('^','Recipe NN')]]
fig.legend(handles=handles,loc='upper center',ncol=5,fontsize=8);fig.subplots_adjust(top=.94)
savefig(fig,'figure_02','Recipe-only parity and residuals','Figure 2. Task A grouped OOF predictions, seed 42, for bonded, mobile and derived total thickness. Every primary reading is predicted once per procedure. Circles denote the simple selector and triangles the clipped NN; colors identify solvent. Panels show readings, whereas headline error weights conditions equally. These are not predictions from an all-data model or a seed ensemble.',a)
# Figure 3 A allocation-matched comparison, with larger-budget reference labeled.
q=m4[(m4.task=='A')&(m4.solvent=='all')].copy();ref=m3[(m3.procedure=='simple_selected')&(m3.protocol=='grouped_cv')&(m3.solvent=='all')].copy();ref.procedure='simple_selected';q=pd.concat([q,ref]);order=['matched_train_rf','unbounded','unbounded_clipped','bounded_zero','bounded_selected','simple_selected'];fig,axes=plt.subplots(1,2,figsize=(10,4.2))
for ax,target,label in zip(axes,['bonded_nm','mobile_nm'],['a','b']):seedplot(ax,q,order,target);panel(ax,label,target.replace('_nm','').title());ax.axhline(4.5,color='gray',ls=':')
savefig(fig,'figure_03','Task A model and physical-constraint comparisons','Figure 3. Task A grouped OOF condition RMSE. Dots are seeds 11, 42 and 73; black marks indicate their mean, not a confidence interval. Above the dotted separator all procedures use the same neural training subset and condition-balanced fits. The simple selector below the separator refits on the larger outer-development allocation after inner selection. It is a practical reference, not an allocation-matched ablation. Bounds, clipping and curvature are separate interventions; horizontal axes use linear scales.',q)
# Figure 4 B ablations and paired effect.
q=m4[(m4.task=='B')&(m4.solvent=='all')&(m4.target=='bonded_nm')];order=['historical_random_forest','historical_bounded_nn','historical_pinn','unbounded','unbounded_clipped','bounded_zero','bounded_selected'];delta=read(P/'stage_04/physics_ablation_table.csv');delta=delta[(delta.task=='B')&(delta.new=='bounded_selected')&(delta.reference=='bounded_zero')&(delta.target=='bonded_nm')];fig,axes=plt.subplots(1,2,figsize=(10,4.5));seedplot(axes[0],q,order,'bonded_nm');axes[0].axhline(2.5,color='gray',ls=':');panel(axes[0],'a','Conditional bonded inference')
axes[1].bar(delta.seed.astype(str),delta.delta_condition_rmse_nm,color='#0072B2');axes[1].axhline(0,color='black',lw=.8);axes[1].set_xlabel('Optimization seed');axes[1].set_ylabel('Selected-curvature minus bounds-only RMSE (nm)');panel(axes[1],'b','Matched curvature effect')
savefig(fig,'figure_04','Task B bounds and curvature ablations','Figure 4. Task B grouped OOF bonded error (mobile error has identical magnitude because total is supplied). (a) Archived row-weighted models appear above the separator; the newer condition-balanced neural ablations appear below. Same outer partitions do not make the weighting policies interchangeable. Dots show seeds; the large seed-73 balanced-model failure is retained. (b) Paired selected-curvature minus bounds-only differences under the new policy. Small curvature gains do not overcome checkpoint instability. No hydrodynamic residual was active.',q)
# Figure 5 full stress and interval outcomes for primary targets.
contexts=[('grouped_cv','all','Grouped'),('leave_one_solvent_out','ethyl_acetate','EA held out'),('leave_one_solvent_out','hexane','Hexane held out'),('leave_one_solvent_out','toluene','Toluene held out'),('ood_low_concentration','all','Low c'),('ood_high_concentration','all','High c')];fig,axes=plt.subplots(3,2,figsize=(10,9));plot=[]
for j,(task,target,models) in enumerate([('A','mobile_nm',['simple_selected','clipped_recipe_nn']),('B','bonded_nm',['historical_rf','historical_bounded_nn'])]):
 for k,model in enumerate(models):
  e=[];coverage=[];width=[]
  for protocol,solvent,label in contexts:
   z=m[(m.task==task)&(m.target==target)&(m.procedure==model)&(m.protocol==protocol)&(m.solvent==solvent)&(m.fold=='all')];v=iv[(iv.task==task)&(iv.target==target)&(iv.procedure==model)&(iv.protocol==protocol)&(iv.solvent==solvent)&(iv.fold=='all')].iloc[0];e.append(z.condition_rmse_nm.mean());coverage.append(v.group_simultaneous_coverage_80);width.append(v.mean_width_nm);plot.append(dict(task=task,target=target,procedure=model,context=label,rmse_nm=e[-1],coverage=coverage[-1],width_nm=width[-1]))
  for ax,values in zip(axes[:,j],[e,coverage,width]):ax.plot(range(6),values,'o-',label=names[model],color=['#0072B2','#D55E00'][k],markersize=4)
 for i,ax in enumerate(axes[:,j]):ax.set_xticks(range(6),[c[2] for c in contexts],rotation=30,ha='right');panel(ax,chr(97+i*2+j),f'Task {task}: '+['point error','interval coverage','interval width'][i])
 axes[0,j].set_yscale('log');axes[0,j].set_ylabel('Condition RMSE (nm)');axes[0,j].legend(fontsize=7);axes[1,j].axhline(.8,color='black',ls='--');axes[1,j].set_ylim(-.04,1.04);axes[1,j].set_ylabel('Condition coverage');axes[2,j].set_ylabel('Mean interval width (nm)')
savefig(fig,'figure_05','Distribution shift and interval performance','Figure 5. Task A mobile and Task B bonded results. Point errors average condition RMSE over three seeds; intervals use separate seed-42 proper-training/calibration fits. EA means ethyl acetate. Solvent-holdout points each evaluate the named unseen solvent; edge tests hold out numeric concentration extremes. Coverage is the fraction of conditions with every reading covered by a targetwise interval. The dashed line is the nominal 80% level, not an achieved guarantee. Width is averaged across readings. Connecting lines guide the eye across categorical regimes and imply no continuity.',pd.DataFrame(plot))
# Supplements: per-solvent A errors, learning curves, and supported B sweeps.
q=m[(m.task=='A')&(m.protocol=='grouped_cv')&(m.fold=='all')&(m.solvent!='all')];fig,axes=plt.subplots(1,3,figsize=(10,3.5))
for i,(ax,t) in enumerate(zip(axes,['bonded_nm','mobile_nm','total_nm'])):
 for k,name in enumerate(['simple_selected','clipped_recipe_nn']):
  values=[q[(q.target==t)&(q.solvent==s)&(q.procedure==name)].condition_rmse_nm.mean() for s in solvents];ax.bar(np.arange(3)+(k-.5)*.32,values,.32,label=names[name])
 ax.set_xticks(range(3),['EA','Hexane','Toluene']);ax.set_ylabel('Condition RMSE (nm)');panel(ax,chr(97+i),t.replace('_nm','').title())
axes[0].legend(fontsize=7);savefig(fig,'figure_S1','Task A solvent-specific grouped errors','Figure S1. Task A grouped OOF condition RMSE by solvent and target, mean of three seed scores. EA means ethyl acetate. These are within-cohort grouped errors, not leave-solvent-out results. No seed SD is interpreted as a confidence interval.',q)
fig,ax=plt.subplots(figsize=(7,3.8))
for model in ['random_forest','bounded_nn','pinn']:
 z=learn[learn.model==model]
 color={'random_forest':'#0072B2','bounded_nn':'#D55E00','pinn':'#009E73'}[model]
 for seed,g in z.groupby('seed'):ax.plot(g.fraction,g.group_rmse_nm,alpha=.2,lw=.7,color=color)
 means=z.groupby('fraction').group_rmse_nm.mean();ax.plot(means.index,means,'o-',label=model.replace('_',' '),color=color)
ax.set_xlabel('Fraction of fold-1 training allocation');ax.set_ylabel('Condition RMSE (nm)');ax.legend();panel(ax,'a','Historical Task B learning-curve sensitivity')
savefig(fig,'figure_S2','One-fold learning-curve sensitivity','Figure S2. Re-rendering of the archived Task B learning-curve results, fold 1 only. Thin traces are optimization seeds; bold traces are seed means. Fractions refer to the original training allocation. This experiment does not estimate a universal sample-size requirement, learning asymptote or independent-batch learning curve.',learn)
q=sweeps[(sweeps.task=='B')&(sweeps.fold.astype(str)=='1')&(sweeps.seed==42)&(sweeps.procedure.isin(['bounded_zero','bounded_selected']))];fig,axes=plt.subplots(1,3,figsize=(10,3.5))
for ax,s in zip(axes,solvents):
 for model,g in q[q.solvent==s].groupby('procedure'):ax.plot(g.concentration_g_l,g.bonded_prediction,label=names[model])
 ax.set_xscale('log');ax.set_xlabel('Concentration (g/L)');ax.set_ylabel('Bonded prediction (nm)');ax.set_title(sl[s]);ax.grid(alpha=.2)
axes[0].legend(fontsize=7);savefig(fig,'figure_S3','Constructed smoothness diagnostics','Figure S3. Task B fold-1, seed-42 concentration sweeps within the training-supported range. Supplied total and uncoated inputs follow the archived constructed path; these are neither new observations nor evidence for a physical concentration law. Fold 1 selected zero curvature, so the two curves overlap. Selection is based on internal validation, not these sweeps.',q)
# Main and supplementary tables.
data=cohort.groupby('solvent').agg(Readings=('record_id','size'),Conditions=('group_id','nunique'),Minimum=('concentration_g_l','min'),Maximum=('concentration_g_l','max')).reset_index();data.solvent=data.solvent.map(sl);data=data.rename(columns={'solvent':'Solvent','Minimum':'Min c (g/L)','Maximum':'Max c (g/L)'})
table('table_01','Table 1. Primary experimental cohort','All thicknesses are in nm. Conditions are solvent-by-concentration groups; batch independence is unknown. Minimum and maximum refer to retained primary readings.',data)
features=pd.DataFrame([['Concentration','g/L','A and B input','Source unit mapping; log transforms differ'],['Solvent descriptors','mixed','A NN input','Polarity; viscosity cP; boiling K; surface tension mN/m'],['Solvent identity','category','B input / selected A trees','Three observed solvents'],['Uncoated thickness','nm','B input only','Operational source label; metrology unverified'],['Total thickness','nm','A target; B input','Never supplied to A inference'],['Bonded thickness','nm','A and B target','Source label; operational protocol needs PI confirmation'],['Mobile thickness','nm','Derived target','Total minus bonded'],['Estimated solution properties','mixed','Not active physics loss','Hypotheses, not new measurements']],columns=['Field','Units','Role','Qualification'])
table('table_S1','Table S1. Inputs and target availability','A and B answer different scientific questions; there is no valid cross-task leaderboard.',features)
q=m[(m.protocol=='grouped_cv')&(m.fold=='all')&(m.solvent=='all')];g=q.groupby(['task','procedure','target']).agg(RMSE=('condition_rmse_nm','mean'),SeedSD=('condition_rmse_nm','std'),MAE=('condition_mae_nm','mean'),R2=('r2','mean')).reset_index();g.procedure=g.procedure.map(names);g.target=g.target.str.replace('_nm','');g=g.rename(columns={'task':'Task','procedure':'Procedure','target':'Target','RMSE':'RMSE (nm)','SeedSD':'Seed SD (nm)','MAE':'MAE (nm)','R2':'Row R2'})
table('table_02','Table 2. Grouped OOF measured performance','126 readings, 36 conditions, five outer folds. RMSE/MAE weight conditions equally; R2 weights readings. Means over seeds 11/42/73; SD is optimization variability, not a confidence interval. B mobile errors equal bonded errors algebraically.',g)
rows=[]
for protocol,solvent,label in contexts[1:]:
 for task,target,models in [('A','mobile_nm',['simple_selected','clipped_recipe_nn']),('B','bonded_nm',['historical_rf','historical_bounded_nn'])]:
  for model in models:
   z=m[(m.task==task)&(m.target==target)&(m.procedure==model)&(m.protocol==protocol)&(m.solvent==solvent)&(m.fold=='all')];rows.append([task,label,names[model],int(z.n.iloc[0]),int(z.conditions.iloc[0]),z.condition_rmse_nm.mean()])
table('table_03','Table 3. Stress-test performance','A mobile and B bonded condition RMSE, averaged over three seeds. Each solvent is held out in full; concentration-edge holdouts are pooled. N counts readings and G counts conditions. Complete target-specific errors remain in the machine-readable Stage 5 tables.',pd.DataFrame(rows,columns=['Task','Test','Procedure','N','G','RMSE (nm)']))
q=m[(m.fold=='all')&(m.solvent=='all')&(((m.task=='A')&(m.target=='mobile_nm'))|((m.task=='B')&(m.target=='bonded_nm')))];g=q.groupby(['task','protocol','procedure']).agg(Fraction=('violation_fraction','mean'),Maximum=('max_violation_nm','max')).reset_index();g.procedure=g.procedure.map(names);g.protocol=g.protocol.map({'grouped_cv':'Grouped','leave_one_solvent_out':'Solvent holdout','ood_low_concentration':'Low c','ood_high_concentration':'High c'});g=g.rename(columns={'task':'Task','protocol':'Test','procedure':'Procedure','Fraction':'Violation fraction','Maximum':'Max excess (nm)'})
table('table_04','Table 4. Final-output physical violations','Violation threshold is 1e-6 nm. A requires nonnegative components; B requires 0 <= bonded <= supplied total. Fraction averages seeds; maximum is over seeds and readings. B excess produces negative derived mobile thickness. RF is not retroactively clipped.',g)
q=iv[(iv.protocol=='grouped_cv')&(iv.fold=='all')&(iv.solvent=='all')][['task','procedure','target','group_simultaneous_coverage_80','mean_width_nm']].copy();q.procedure=q.procedure.map(names);q.target=q.target.str.replace('_nm','');q.columns=['Task','Procedure','Target','Condition coverage','Mean width (nm)'];table('table_05','Table 5. Grouped targetwise 80% interval diagnostics','Seed-42 calibration fits, 126 test readings/36 conditions pooled over five folds; 10-11 calibration groups per fold. Coverage requires every reading within each condition to be covered. Width averages readings. No joint multi-target guarantee.',q)
q=boot[(boot.protocol=='grouped_cv')&(boot.solvent=='all')][['task','target','rmse_difference_nm','descriptive_p025_nm','descriptive_p975_nm']].copy();q.target=q.target.str.replace('_nm','');q.columns=['Task','Target','Delta RMSE (nm)','2.5% (nm)','97.5% (nm)'];table('table_S2','Table S2. Paired descriptive error ranges','A: NN minus simple selector. B: RF minus bounded NN. Seeds are collapsed within condition before 2,000 paired condition bootstrap draws. Negative favors the first model. Ranges are conditional on fitted folds, not population confidence intervals; no pooled three-solvent inference.',q)
q=sens[sens.solvent=='all'][['task','procedure','target','condition_rmse_nm_without','condition_rmse_nm_with','change_percent']].copy();q.procedure=q.procedure.map(names);q.target=q.target.str.replace('_nm','');q.columns=['Task','Procedure','Target','Without (nm)','With (nm)','Change (%)'];table('table_S3','Table S3. Summary-inclusion sensitivity','Seed 42. Both training arms use the same expanded-cohort group partitions and identical 126 primary test readings. Four summary-only conditions expand the split universe to 40; 15 summaries are training additions only. Do not compare either arm directly against Table 2.',q)
# Explicit analytical and conventional baseline table; all use archived Stage 2 predictions.
baselines=read(runs['02']/'baseline_metrics.csv');q=baselines[(baselines.task=='A')&(baselines.protocol=='grouped_cv')&(baselines.solvent=='all')&(baselines.target=='mobile_nm')].copy();q=q[q.procedure.isin(['fixed_lld','mean_pooled','linear_local','scaled_lld_local','saturating_mobile_local','rf_balanced_pooled','ridge_balanced','gb_balanced'])];q=q[['procedure','seed','condition_rmse_nm','condition_mae_nm','n','conditions']];q.columns=['Procedure','Seed','RMSE (nm)','MAE (nm)','N','G'];table('table_S4','Table S4. Recipe-only mobile analytical and conventional baselines','Archived Stage 2 grouped OOF results, one seed per baseline as shown. Fitted baselines use outer development with equal condition weighting; fixed LLD is unfitted and unvalidated as a dry-film law. These are individual baselines, not post-test selected winners or three-seed NN ablations.',q)
dump(D/'evidence_catalog.json',{'figures':manifest,'tables':tables,'sources':sources,'generator':{'path':'publication_2026/stage6.py','sha256':sha(Path(__file__))}})
dump(D/'figure_manifest.json',{'sources':sources,'artifacts':{p.relative_to(P).as_posix():sha(p) for p in list(F.rglob('*'))+list(T.rglob('*')) if p.is_file()},'generator_sha256':sha(Path(__file__))})
(D/'captions.md').write_text('# Figure captions\n\n'+'\n\n'.join(x['caption'] for x in manifest)+'\n',encoding='utf-8');print('Created',len(manifest),'figures and',len(tables),'tables.')
if __name__=='__main__':pass
