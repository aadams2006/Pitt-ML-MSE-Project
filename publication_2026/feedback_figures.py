"""Replot four figures from saved plotting data; never refit models."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parents[1];P=ROOT/'publication_2026';D=P/'manuscript_revision_20261129_v2';F=D/'figures'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
names={'simple_selected':'Simple selector','clipped_recipe_nn':'Recipe NN','historical_rf':'Conditional RF','historical_bounded_nn':'Conditional bounded NN','bounded_selected':'Bounds + selected curvature','bounded_zero':'Bounds only','unbounded':'Unbounded NN','unbounded_clipped':'Clipped NN','matched_train_rf':'Matched-training RF','historical_pinn':'Archived curvature NN','historical_random_forest':'Archived RF'}
solvents=['ethyl_acetate','hexane','toluene'];colors={'ethyl_acetate':'#0072B2','hexane':'#D55E00','toluene':'#009E73'};labels={'ethyl_acetate':'Ethyl acetate','hexane':'Hexane','toluene':'Toluene'}
def panel(ax,c,s):ax.set_title(f'({c}) {s}',loc='left',fontsize=10,fontweight='bold');ax.grid(alpha=.18)
def save(fig,key):
    for ext in ['png','pdf']:fig.savefig(F/f'{key}.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
def seeds(ax,df,order,target):
    for y,model in enumerate(order):
        v=df[(df.procedure==model)&(df.target==target)].condition_rmse_nm
        ax.scatter(v,np.full(len(v),y),s=27,color='#0072B2');ax.plot([v.mean()],[y],'|',color='black',markersize=14)
    ax.set_yticks(range(len(order)),[names.get(n,n) for n in order]);ax.invert_yaxis();ax.set_xlabel('Condition RMSE (nm)');ax.set_xlim(left=0);ax.grid(axis='x',alpha=.2)
a=pd.read_csv(F/'plot_data/figure_02.csv');fig,axes=plt.subplots(3,2,figsize=(9,9.5))
for i,target in enumerate(['bonded_nm','mobile_nm','total_nm']):
    for model,marker in [('simple_selected','o'),('clipped_recipe_nn','^')]:
        for s in solvents:
            z=a[(a.target==target)&(a.procedure==model)&(a.solvent==s)];axes[i,0].scatter(z.actual,z.prediction,color=colors[s],marker=marker,s=18,alpha=.65);axes[i,1].scatter(z.prediction,z.prediction-z.actual,color=colors[s],marker=marker,s=18,alpha=.65)
    lim=max(a[a.target==target].actual.max(),a[a.target==target].prediction.max())*1.04;axes[i,0].plot([0,lim],[0,lim],'k--',lw=.8);axes[i,1].axhline(0,color='black',ls='--',lw=.8)
    panel(axes[i,0],chr(97+2*i),target.replace('_nm','').title()+' parity');panel(axes[i,1],chr(98+2*i),'Residuals')
    axes[i,0].set_xlabel('Measured thickness (nm)');axes[i,0].set_ylabel('Predicted thickness (nm)');axes[i,1].set_xlabel('Predicted thickness (nm)');axes[i,1].set_ylabel('Prediction − measurement (nm)')
handles=[Line2D([],[],marker='o',ls='',color=colors[s],label=labels[s]) for s in solvents]+[Line2D([],[],marker=x,ls='',color='black',label=n) for x,n in [('o','Simple selector'),('^','Recipe NN')]]
fig.tight_layout(rect=(0,0,1,.88),pad=1.7);legend=fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.98),ncol=3,fontsize=9,frameon=False)
fig.canvas.draw();renderer=fig.canvas.get_renderer();assert all(not legend.get_window_extent(renderer).overlaps(ax._left_title.get_window_extent(renderer)) for ax in axes.flat)
save(fig,'figure_02')
q=pd.read_csv(F/'plot_data/figure_03.csv');order=['matched_train_rf','unbounded','unbounded_clipped','bounded_zero','bounded_selected','simple_selected'];fig,axes=plt.subplots(1,2,figsize=(10,4.2))
for ax,t,c in zip(axes,['bonded_nm','mobile_nm'],['a','b']):seeds(ax,q,order,t);panel(ax,c,t.replace('_nm','').title());ax.axhline(4.5,color='gray',ls=':');ax.set_xlim(0,max(q[q.target==t].condition_rmse_nm)*1.12)
fig.tight_layout(pad=1.5);save(fig,'figure_03')
q=pd.read_csv(F/'plot_data/figure_04.csv');delta=pd.read_csv(P/'stage_04/physics_ablation_table.csv');delta=delta[(delta.task=='B')&(delta.new=='bounded_selected')&(delta.reference=='bounded_zero')&(delta.target=='bonded_nm')]
order=['historical_random_forest','historical_bounded_nn','historical_pinn','unbounded','unbounded_clipped','bounded_zero','bounded_selected'];fig,axes=plt.subplots(1,2,figsize=(10,4.5));seeds(axes[0],q,order,'bonded_nm');axes[0].axhline(2.5,color='gray',ls=':');panel(axes[0],'a','Conditional bonded inference')
axes[1].scatter(delta.seed.astype(str),delta.delta_condition_rmse_nm,color='#0072B2',s=35);axes[1].axhline(0,color='black',lw=.8);axes[1].set_ylim(-.1,.1);axes[1].set_xlabel('Optimization seed');axes[1].set_ylabel('Selected-curvature minus bounds-only RMSE (nm)');panel(axes[1],'b','Matched curvature effect')
for i,value in enumerate(delta.delta_condition_rmse_nm):axes[1].annotate(f'{value:+.4f} nm',(i,value),xytext=(0,9),textcoords='offset points',ha='center',fontsize=8)
fig.tight_layout(pad=1.5);save(fig,'figure_04')
q=pd.read_csv(F/'plot_data/figure_05.csv');contexts=['Grouped','EA held out','Hexane held out','Toluene held out','Low c','High c'];fig,axes=plt.subplots(3,2,figsize=(10,9))
for j,(task,models) in enumerate([('A',['simple_selected','clipped_recipe_nn']),('B',['historical_rf','historical_bounded_nn'])]):
    for k,model in enumerate(models):
        z=q[(q.task==task)&(q.procedure==model)].set_index('context').loc[contexts]
        for ax,col in zip(axes[:,j],['rmse_nm','coverage','width_nm']):ax.scatter(np.arange(6)+(k-.5)*.16,z[col],label=names[model],color=['#0072B2','#D55E00'][k],marker=['o','s'][k],s=28)
    for i,ax in enumerate(axes[:,j]):ax.set_xticks(range(6),contexts,rotation=30,ha='right');panel(ax,chr(97+i*2+j),f'Task {task}: '+['point error','interval coverage','interval width'][i])
    axes[0,j].set_yscale('log');axes[0,j].set_ylabel('Condition RMSE (nm)');axes[0,j].legend(fontsize=7);axes[1,j].axhline(.8,color='black',ls='--');axes[1,j].set_ylim(-.04,1.04);axes[1,j].set_ylabel('Condition coverage');axes[2,j].set_ylabel('Mean interval width (nm)');axes[2,j].set_ylim(bottom=0)
fig.tight_layout(pad=1.5);save(fig,'figure_05')
(D/'figure_checks.json').write_text(json.dumps({'legend_reserved_top_fraction':.12,'legend_title_overlap':False,'figure_5_error_axes_start_at_zero':True,'figure_6b_delta_axis_nm':[-.1,.1],'figure_7_categorical_connections':False,'numerical_inputs_modified':False},indent=2)+'\n')
print('Four corrected figures exported as PDF and PNG.')
