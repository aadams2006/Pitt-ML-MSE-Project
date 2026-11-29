"""Build a separate, conventional manuscript revision without altering earlier evidence."""
import json, re, shutil, hashlib
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'publication_2026'
D=P/'manuscript_revision_20261129'
D.mkdir(exist_ok=True)
for n in ['figures','tables']:(D/n).mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2)+'\n',encoding='utf-8')
sources={}
def source(p):
    sources[p.relative_to(ROOT).as_posix()]=digest(p)
    return p
def para(s):return {'type':'paragraph','text':s}
def head(s):return {'type':'heading','text':s}
def table(k):return {'type':'table','id':k}
def fig(k):return {'type':'figure','id':k}
base=read(source(P/'manuscript/paper_source.json'))
supp=read(source(P/'manuscript/supplement_source.json'))
cat=read(source(P/'stage_06/evidence_catalog.json'))
refs=read(source(P/'manuscript/references.json'))
source(ROOT/'research_paper.tex')
for rel in ['near_term/results/manuscript_update.tex','near_term/solvent_results/manuscript_update.tex']:
    source(ROOT/rel)
for obj in cat['figures']:
    for ext in ['pdf','png']:
        shutil.copy2(source(P/obj[ext]),D/obj[ext])
for obj in cat['tables']:
    shutil.copy2(source(P/obj['csv']),D/obj['csv'])
shutil.copytree(P/'figures/plot_data',D/'figures/plot_data',dirs_exist_ok=True)

hist=ROOT/'Holdout Validation/results'
early=pd.read_csv(source(ROOT/'results/optimized_hyperparams_20260311_202103/summary_metrics.csv'))
ensemble=pd.read_csv(source(hist/'ensemble_rf_gb_stratified_kfold_20260510_101516/out_of_fold_summary.csv'))
bond=read(source(hist/'rf_bayesian_optimization_full_dataset_20260510_102621/summary_metrics.json'))
mobile=read(source(hist/'rf_bayesian_optimization_mobile_layer_20260826_104905/summary_metrics.json'))
for rel in ['holdout_optimized_20260502_130645/summary_metrics.json','holdout_validation_20260502_113931/summary_metrics.json']:
    source(hist/rel)
ensemble.columns=['Model','R2','RMSE (nm)','MAE (nm)','MSE (nm2)']
ensemble=pd.concat([ensemble,pd.DataFrame([{'Model':'Bayesian RF','R2':bond['optimized_oof_metrics']['R2'],'RMSE (nm)':bond['optimized_oof_metrics']['RMSE'],'MAE (nm)':bond['optimized_oof_metrics']['MAE'],'MSE (nm2)':bond['optimized_oof_metrics']['MSE']}])],ignore_index=True)
analytical=[]
for solvent,stamp in [('hexane','104917'),('toluene','104918'),('ethyl acetate','104917')]:
    f=ROOT/f'analytical model comparision/{solvent}/results/comparison_20260826_{stamp}/mobile_layer_metrics.csv'
    frame=pd.read_csv(source(f));frame.insert(0,'Solvent',solvent.title());analytical.append(frame)
analytical=pd.concat(analytical,ignore_index=True)
analytical['model']=analytical['model'].replace({'Landau-Levich Mobile Layer':'LLD mobile','Bayesian Optimized RF (Mobile Layer)':'Bayesian RF'})
analytical=analytical.rename(columns={'model':'Model','RMSE':'RMSE (nm)','MAE':'MAE (nm)'})[['Solvent','Model','R2','RMSE (nm)','MAE (nm)']]
early=early.rename(columns={'RMSE':'RMSE (nm)','MAE':'MAE (nm)'})[['Model','R2','RMSE (nm)','MAE (nm)']]
def addtable(key,frame,title,caption):
    frame.to_csv(D/f'tables/{key}.csv',index=False)
    cat['tables'].append({'id':key,'csv':f'tables/{key}.csv','title':title,'caption':caption})
addtable('table_H1',early,'Historical synthetic hexane benchmark','Optimized models on the 1,000-row synthetic hexane corpus with a random 80/20 split. These are development scores within a generated distribution, not independent experimental validation. RMSE and MAE are in nm.')
addtable('table_H2',ensemble.drop(columns=['MSE (nm2)']),'Historical solvent-expanded ensemble comparison','Bonded-thickness predictions on 3,000 synthetic rows using target-quantile-stratified five-fold validation. The Bayesian search reused these folds; its OOF score is selection-conditioned. These scores cannot be compared directly with measured, condition-grouped results.')
addtable('table_H3',analytical,'Historical mobile-layer comparison with source experiments','Archived source-table comparison after fitting the synthetic mobile model. The source experiments contributed to synthesis, so RF agreement is not an external test. Historical toluene includes summary rows and clips one negative mobile difference; the primary measured cohort instead excludes these records. RMSE and MAE are in nm.')

plt.rcParams.update({'font.family':'serif','font.size':10,'pdf.fonttype':42})
f,axs=plt.subplots(1,2,figsize=(7,3.1),layout='constrained')
axs[0].barh(early.Model.str.replace(' Regression','',regex=False),early['RMSE (nm)'],color='#365f8d');axs[0].set_xlabel('Bonded RMSE (nm)');axs[0].set_title('(a) Synthetic hexane: random split',fontsize=10)
axs[1].barh(ensemble.Model,ensemble['RMSE (nm)'],color='#397d69');axs[1].set_xlabel('Bonded RMSE (nm)');axs[1].set_title('(b) Synthetic mixture: stratified CV',fontsize=10)
for ax in axs:ax.spines[['top','right']].set_visible(False)
for ext in ['pdf','png']:f.savefig(D/f'figures/figure_H1.{ext}',dpi=300,bbox_inches='tight')
plt.close(f)
cat['figures'].append({'id':'figure_H1','title':'Historical model-family and ensemble comparisons','pdf':'figures/figure_H1.pdf','png':'figures/figure_H1.png','caption':'Historical development benchmarks: (a) optimized model families on the synthetic hexane random split; (b) ensembles and Bayesian optimization on the solvent-expanded synthetic corpus. The panels have different populations and validation protocols. Lower errors within either panel do not establish improvement on independent measured conditions.'})
f,ax=plt.subplots(figsize=(6.3,3),layout='constrained')
for i,model in enumerate(['LLD mobile','Bayesian RF']):
    z=analytical[analytical.Model==model];ax.bar([j+(i-.5)*.32 for j in range(3)],z['RMSE (nm)'],width=.32,label=model,color=['#ad6544','#365f8d'][i])
ax.set_xticks(range(3),['Hexane','Toluene','Ethyl acetate']);ax.set_yscale('log');ax.set_ylabel('Mobile RMSE (nm; log scale)');ax.legend(frameon=False);ax.spines[['top','right']].set_visible(False)
for ext in ['pdf','png']:f.savefig(D/f'figures/figure_H2.{ext}',dpi=300,bbox_inches='tight')
plt.close(f)
cat['figures'].append({'id':'figure_H2','title':'Historical analytical mobile-layer comparison','pdf':'figures/figure_H2.pdf','png':'figures/figure_H2.png','caption':'Mobile-layer errors on the historical source experimental tables. The concentration-adjusted, fixed-property LLD approximation is strongly solvent-dependent. RF agreement measures reconstruction of source-related data, not independent generalization. The logarithmic axis displays the large scale difference without truncating the toluene error.'})

refs += [
 {'key':'xu2019','authors':'L. Xu, M. Skoularidou, A. Cuesta-Infante, and K. Veeramachaneni','title':'Modeling Tabular Data using Conditional GAN','publication':'Advances in Neural Information Processing Systems 32 (2019)','doi':'10.48550/arXiv.1907.00503','url':'https://arxiv.org/abs/1907.00503','verification':'Author arXiv abstract and bibliographic record opened November 29, 2026.'},
 {'key':'snoek2012','authors':'J. Snoek, H. Larochelle, and R. P. Adams','title':'Practical Bayesian Optimization of Machine Learning Algorithms','publication':'Advances in Neural Information Processing Systems 25 (2012)','doi':'10.48550/arXiv.1206.2944','url':'https://arxiv.org/abs/1206.2944','verification':'Author arXiv abstract and bibliographic record opened November 29, 2026.'}]

title='Machine Learning and Physically Constrained Neural Networks for PDMS Thin-Film Thickness Prediction'
blocks=base['blocks']
# Preserve all scientific comparisons while expanding the earlier investigation.
abstract=next(i for i,b in enumerate(blocks) if b.get('text')=='Abstract')+1
blocks[abstract]=para('Predicting dry polymer-film thickness requires accounting for solvent-dependent deposition while learning from limited experimental data. This study integrates synthetic-data development, conventional machine learning, Bayesian optimization, analytical coating models, and physically constrained neural networks for bonded and mobile poly(dimethylsiloxane) (PDMS) layers in three solvents. Early benchmarks progressed from conditional generative modeling to bootstrap-based correlated synthesis, producing 3,000 synthetic records; Bayesian random forests achieved development R-squared values of 0.9734 for bonded and 0.9996 for mobile thickness, but these estimates do not establish independent experimental generalization. A subsequent audit retained 126 measured readings in 36 conditions and separated recipe-only prediction from inference using measured total thickness. In grouped evaluation, the recipe selector achieved mobile RMSE of 0.322 nm versus 0.766 nm for a clipped neural network, while conditional random forest and bounded neural inference achieved bonded RMSEs of 0.102 and 0.106 nm. Solvent transfer failures, physical violations and interval undercoverage demonstrate that high synthetic accuracy and admissible neural outputs must be evaluated separately from generalization to new coating conditions.')
intro=next(i for i,b in enumerate(blocks) if b.get('text')=='1. Introduction')+1
blocks[intro:intro]=[
 para('Dip coating provides a simple route to polymer films whose thickness affects surface interactions and coating function. For PDMS, distinguishing the bonded fraction from the removable or mobile fraction is essential: an empirical model of one response need not describe the other. The practical objective is therefore to predict component thicknesses while identifying which measurements and processing conditions are needed to make those predictions.'),
 para('The investigation began with a 58-reading hexane dataset and expanded through several connected modeling approaches. Initial experimental regressions motivated synthetic-data development, followed by solvent-property descriptors, five regression families, ensemble learning and Bayesian hyperparameter search. A target-separated analytical comparison then exposed large solvent-dependent errors, motivating measured-data auditing, grouped evaluation and physically constrained neural modeling. This paper reports that progression as one investigation, retaining earlier results while evaluating what each validation design can support.'),
 para('Three questions organize the analysis. First, how do synthesis, feature construction and model selection affect the apparent accuracy of conventional regressors? Second, how does performance change when validation separates measured processing conditions and distinguishes recipe forecasting from measured-state inference? Third, do output bounds and smoothness regularization improve accuracy, physical admissibility and transfer together? These questions connect the original machine-learning development to the subsequent neural and out-of-fold studies.')]
data_idx=next(i for i,b in enumerate(blocks) if b.get('text')=='2.1. Experimental records and audit')
for b in blocks:
    if b.get('type')=='heading':
        b['text']=b['text'].replace('2.1. Experimental','2.2. Experimental').replace('2.2. Distinct','2.3. Distinct').replace('2.3. Physical','2.4. Physical')
blocks[data_idx:data_idx]=[
 head('2.1. Dataset development and synthetic augmentation'),
 para('The initial table contained 58 hexane readings with concentration, uncoated-layer thickness, total thickness and bonded thickness. Linear regression, k-nearest neighbors, a backpropagation neural network (BPNN) and random forest were explored directly on these observations. The limited sample supported exploratory diagnostics but offered little basis for stable ranking of flexible regressors. Augmentation was investigated to construct a richer computational benchmark; it did not increase the number of independent experiments.'),
 para('The first synthesis trial used the SDV implementation of a conditional tabular generative adversarial network (CTGAN), a framework designed for mixed tabular distributions [@xu2019]. The original project report described insufficient reproduction of the small source table and did not retain this trial as the primary benchmark. This observation concerns the present training sample and implementation, rather than a general assessment of CTGAN. No quantitative CTGAN-versus-bootstrap superiority estimate is inferred from the surviving artifacts.'),
 para('The replacement generator resampled source rows and added perturbations correlated through a Cholesky factor of the empirical correlation matrix. In schematic form, a synthetic vector is a resampled source vector plus scaled correlated Gaussian noise, followed by range control. This preserved the intended dependence between concentration and measured thickness variables more directly than independently perturbing columns. Nevertheless, matching pairwise correlation does not preserve every nonlinear relation or enforce nonnegative concentration and mobile thickness.'),
 para('A 1,000-row hexane benchmark was followed by three solvent-specific synthetic tables of 1,000 rows each. The combined 3,000-row corpus added four fixed solvent descriptors: polarity (XLogP3), viscosity, boiling point and surface tension. Together with concentration, uncoated thickness and total thickness, these formed seven inputs for bonded prediction. Descriptor values were historical solvent-property proxies rather than measured concentration-dependent solution properties. Legacy derived tables labeled concentration as g/mL although source workbook values were in g/L; the measured-data audit corrected the canonical schema while preserving originals.'),
 para('Physical auditing later identified 113 synthetic rows with negative total-minus-bonded thickness; excluding these left 2,887 rows for the historical mobile model. A broader audit found 192 rows violating concentration or component constraints, so these counts describe different criteria. A subsequent training-only constrained bootstrap generated 300 audit rows with parent identifiers and no invalid records by perturbing nonnegative components and reconstructing total. That feasibility check was not an augmentation efficacy experiment, and its outputs were not inserted into measured-data validation.')]
methods_idx=next(i for i,b in enumerate(blocks) if b.get('text')=='3.1. Candidate procedures and training allocations')
for b in blocks:
    if b.get('type')=='heading' and re.match(r'3\.[1-5]\.',b['text']):
        b['text']=re.sub(r'^3\.(\d+)\.',lambda m:f'3.{int(m[1])+1}.',b['text'])
blocks[methods_idx:methods_idx]=[
 head('3.1. Conventional regression, ensembles and Bayesian optimization'),
 para('Linear regression supplied an additive baseline; k-nearest neighbors represented local interpolation in standardized input space; the BPNN learned nonlinear combinations of the inputs. Random forests average randomized decision trees, whereas gradient boosting constructs trees sequentially to reduce residual error [@breiman2001; @friedman2001]. Scaling was applied to distance-based and neural models in the historical workflow. Gradient boosting was added during the solvent-expanded study rather than the initial four-model hexane comparison.'),
 para('The first synthetic benchmark used an 80/20 random split. A later deterministic split trained on rows 0-1999 of the combined corpus and evaluated rows 2000-2999, exposing a substantial distribution shift. Subsequent five-fold cross-validation stratified rows by target-quantile bins to balance response ranges. These experiments answer different questions: balancing the target distribution does not resolve the original transfer problem, and none of the synthetic protocols establishes separation of experimental parents across folds.'),
 para('The ensemble study compared random forest and gradient boosting with a fixed equal-weight average, an adaptive blend whose forest weight was selected over 0.0 to 1.0 in increments of 0.1 using inner validation, and ridge stacking over out-of-fold base predictions. Bayesian optimization then allocated 32 evaluations to the forest hyperparameter space, varying tree count (100-450), depth (8-30), minimum split size (2-12), leaf size (1-6), feature sampling and bootstrap use. Bayesian search uses previous evaluations to guide subsequent parameter choices [@snoek2012]; it does not make reuse of the selection folds an independent test.'),
 para('The bonded search selected 323 bootstrapped trees, maximum depth 30, log2 feature sampling, leaf size 1 and split size 2. The mobile search selected 450 bootstrapped trees, depth 27, unrestricted feature sampling and the same minimum leaf/split sizes. Mobile targets were computed as total minus bonded, with total retained as an input. This explains why that historical problem is measured-state inference rather than prediction from a coating recipe alone. The later conditional baseline and recipe-only models use separately documented procedures and are not rebranded versions of this optimized synthetic estimator.')]

results_idx=next(i for i,b in enumerate(blocks) if b.get('text')=='4.1. Recipe-only accuracy within the cohort')
for b in blocks:
    if b.get('type')=='heading' and re.match(r'4\.[1-4]\.',b['text']):
        b['text']=re.sub(r'^4\.(\d+)\.',lambda m:f'4.{int(m[1])+2}.',b['text'])
blocks[results_idx:results_idx]=[
 head('4.1. Synthetic-data benchmarks and model development'),
 para('On the 1,000-row synthetic hexane random split, optimized forest, BPNN, k-nearest neighbors and linear regression achieved R-squared values of 0.8082, 0.7984, 0.7972 and 0.7398, respectively (Table H1; Figure H1a). These results show that multiple families represented the generated distribution reasonably well; the modest differences did not establish a universal algorithm ranking.'),
 table('table_H1'),
 para('The original three-input sequential holdout produced negative R-squared values for every baseline, including approximately -332 for BPNN and -1.22 for random forest, as recorded in the earlier manuscript. Expanding the feature set and optimizing the holdout forest increased its reported R-squared to 0.3284. The recovery remained incomplete and cannot be attributed solely to chemistry descriptors because model configuration also changed. This failure was an early indication that the training and test populations differed materially.'),
 para('Within the target-stratified synthetic corpus, the forest achieved pooled OOF R-squared of 0.971620. Stacking improved this to 0.972202, while Bayesian optimization reached 0.973424 with RMSE 0.029855 nm (Table H2; Figure H1b). The best mean search-fold score, 0.973392, differs from pooled OOF R-squared and should not be substituted for it. The small ensemble and tuning gains are development results conditional on the generator and selection procedure, not evidence that the coating process can be forecast at this precision.'),
 table('table_H2'),fig('figure_H1'),
 para('The mobile forest improved from baseline OOF R-squared 0.999350 and RMSE 0.046171 nm to 0.999597 and 0.036338 nm after Bayesian search; optimized MAE was 0.020013 nm in the saved run record. These high scores are retained because they document substantial earlier model development. Their interpretation is limited by synthetic parent dependence, selection-fold reuse and the presence of total thickness in both the feature vector and the target definition.'),
 head('4.2. Analytical comparison and solvent-specific failure'),
 para('The historical analytical study multiplied wet LLD thickness by an approximate polymer volume fraction, c/(c+965), for concentration c in g/L and assumed PDMS density 0.965 g/mL. It used a withdrawal speed of 1 mm/s and fixed solvent-property estimates without fitting a retention factor. Its target was mobile thickness; LLD was excluded from bonded-thickness comparisons. The conversion assumes a particular solids-retention and drying scenario and is not a measured wet-to-dry relation.'),
 para('On the source experimental tables, the fixed-property approximation gave mobile R-squared 0.990529 and RMSE 0.267725 nm for hexane. Toluene and ethyl acetate RMSEs were 30.529349 and 2.821235 nm (Table H3; Figure H2). The extreme negative toluene R-squared is accentuated by its narrow response range, but the large RMSE independently confirms the scale error. The synthetic-trained forest reproduced these source-related tables closely; because those experiments informed synthesis, this agreement is not an external validation result.'),
 table('table_H3'),fig('figure_H2'),
 para('The subsequent solvent-specific analysis showed that the discrepancy was not simply an amplitude offset. The fixed concentration dependence has local log-log slope 965/(965+c), approximately 0.95-1.00 over the observed range, whereas descriptive condition-mean slopes were 0.784 for hexane, 0.301 for ethyl acetate and -0.014 for toluene. Constant changes in speed or fluid properties change amplitude without reproducing these distinct shapes. These slopes describe the observed cohort and do not identify evaporation, adsorption or solution rheology as a causal explanation.'),
 para('Training-only scaled-LLD and saturation comparators were therefore evaluated alongside local empirical models. Their fitted scales can absorb missing transport and drying effects, so they should not be interpreted as identified physical parameters. The later nested comparisons retain this analytical work, while the neural study tests whether algebraic constraints and regularization supply additional predictive benefit without assuming unmeasured physics.')]

discussion=next(i for i,b in enumerate(blocks) if b.get('text')=='5. Discussion and applicability')+1
blocks[discussion:discussion]=[
 para('The full investigation shows why the development history matters. Synthesis enabled broad computational comparisons, descriptor expansion improved representation, and ensembles and Bayesian optimization extracted small additional gains from the generated corpus. The analytical comparison then exposed solvent-dependent behavior that aggregate ML scores concealed. The measured-data and neural studies extend these findings by changing the validation unit and input availability; they do not erase the earlier engineering work or demonstrate that synthetic augmentation is intrinsically ineffective.'),
 para('Earlier importance and residual diagnostics emphasized concentration, total and uncoated thickness, with solvent descriptors contributing additional structure. Those rankings motivate predictive hypotheses but not causal attribution: several descriptors take only three solvent-specific values, and measured thickness inputs summarize the film state. Correlated features and the synthetic generator can redistribute apparent importance. The recipe-only task removes these measured-state shortcuts; its results therefore address a more demanding use case than historical seven-input inference.')]
for b in blocks:
    if b.get('type')=='paragraph':
        b['text']=b['text'].replace('Keywords: dip coating; PDMS; grouped validation; thin-film thickness; physical constraints; conformal prediction.','Keywords: machine learning; random forest; neural networks; synthetic data; dip coating; PDMS; physical constraints.')
        b['text']=b['text'].replace('The contribution is a reproducible separation','A contribution is a reproducible separation')
        b['text']=b['text'].replace('No new experiments, governing-law identification or broad deployment claim is made.','The analysis uses existing experimental and synthetic data and assesses transfer within the available solvent and concentration coverage.')
# Keep repository operational instructions in the supplement and revision notes.
for b in blocks:
    if b.get('type')=='paragraph' and b['text'].startswith('Artifacts reside under'):
        b['text']='The accompanying repository contains source data mappings, analysis code, archived predictions, split memberships, model records and figure data. Data-release permissions, author contributions, funding and competing-interest declarations remain to be finalized before submission.'
    if b.get('type')=='paragraph' and b['text'].startswith('Measured-data auditing and task-separated'):
        b['text']='This investigation developed and evaluated a sequence of machine-learning approaches for bonded and mobile PDMS thickness, from correlated synthetic-data generation and conventional regressors to Bayesian forest optimization and physically constrained neural networks. The historical synthetic benchmarks established strong within-corpus fits and small gains from ensembles and tuning, while the analytical mobile-layer study revealed substantial solvent-dependent departures from the fixed-property LLD approximation. Condition-grouped measured-data evaluation then showed that simple recipe models remain competitive and that supplied total thickness changes the prediction problem fundamentally. Output bounds preserve admissibility, but the tested curvature penalties yield only small average improvements and do not establish a transferable coating law. The combined evidence supports bounded claims about prediction within the observed cohort and identifies transfer, calibration and data provenance as the principal limitations.'
base={'title':title,'subtitle':'Alexander Adams | University of Pittsburgh','blocks':blocks}
supp['title']='Supplementary Information: Machine Learning for PDMS Thin-Film Thickness Prediction'
supp['subtitle']=base['subtitle']
for b in supp['blocks']:
    if b.get('text','').startswith('The preserved root research_paper.tex'):
        b['text']='The main text now reports the earlier synthetic benchmarks, Bayesian optimization, mobile-layer comparison and solvent-failure analysis alongside measured-data validation. Historical numbers retain their original populations and input requirements. Source paths and checksums for the restored comparisons are provided in the revision evidence manifest.'

# Assign sequential main-text numbers from first appearance, including restored work.
number={}
for kind in ['table','figure']:
    seq=[b['id'] for b in blocks if b['type']==kind]
    for i,key in enumerate(seq,1):number[key]=str(i)
for obj in cat['figures']+cat['tables']:
    key=obj['id'];prefix='Figure' if key.startswith('figure') else 'Table'
    num=number.get(key,key.split('_')[1]);old=re.sub(r'^(Figure|Table) \w+\. ','',obj['title'])
    obj['title']=f'{prefix} {num}. {old}'
    obj['caption']=re.sub(r'^(Figure|Table) \w+\. ','',obj['caption'])
def renumber(s):
    def sub(m):
        kind=m[1].lower();label=m[2];key=kind+'_'+(label if label.startswith(('H','S')) else label.zfill(2))
        return m[1]+' '+number.get(key,label)
    return re.sub(r'\b(Table|Figure) (H\d+|S\d+|\d+)(?=[a-z]?\b)',sub,s)
for doc in [base,supp]:
    for b in doc['blocks']:
        if 'text' in b:b['text']=renumber(b['text'])
    # Combined references such as Figures S2-S3 remain supplemental.
save(D/'paper_source.json',base);save(D/'supplement_source.json',supp)
save(D/'references.json',refs);save(D/'evidence_catalog.json',cat)
save(D/'historical_evidence_manifest.json',{'sources':sources,'mobile_optimized_metrics':mobile['optimized_oof_metrics'],'bonded_optimized_metrics':bond['optimized_oof_metrics'],'main_numbering':number})

def esc(s):
    return s.replace('\\',r'\textbackslash{}').replace('&',r'\&').replace('%',r'\%').replace('_',r'\_').replace('#',r'\#')
refnum={r['key']:i+1 for i,r in enumerate(refs)}
def cite(s,tex=True):
    def sub(m):
        keys=[k.strip().lstrip('@') for k in m[1].split(';')]
        assert all(k in refnum for k in keys)
        return r'\cite{'+','.join(keys)+'}' if tex else '['+', '.join(str(refnum[k]) for k in keys)+']'
    return re.sub(r'\[(@[^\]]+)\]',sub,s)
figs={o['id']:o for o in cat['figures']};tabs={o['id']:o for o in cat['tables']}
PREAMBLE=r'''\documentclass[10pt,letterpaper]{article}
\usepackage[left=1.5in,right=1.5in,top=1in,bottom=1in]{geometry}
\usepackage{fontspec}
\setmainfont{Times New Roman}
\usepackage{amsmath,amssymb,graphicx,booktabs,array,tabularx,longtable}
\usepackage{titlesec,caption,float,placeins}
\usepackage[hidelinks]{hyperref}
\usepackage{microtype}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5.5pt}
\renewcommand{\baselinestretch}{1.0}
\titleformat{\section}{\normalfont\fontsize{12}{13}\bfseries}{\thesection}{0.8em}{}
\titleformat{\subsection}{\normalfont\fontsize{10}{11}\bfseries}{\thesubsection}{0.8em}{}
\titlespacing*{\section}{0pt}{11pt}{5.5pt}
\titlespacing*{\subsection}{0pt}{9pt}{4pt}
\captionsetup{font=small,labelfont=bf,skip=6pt}
\setcounter{topnumber}{3}
\renewcommand{\topfraction}{0.95}
\renewcommand{\textfraction}{0.05}
\renewcommand{\floatpagefraction}{0.8}
\emergencystretch=2em
\begin{document}
\fontsize{10}{11}\selectfont
'''
def render(doc,stem):
    tex=[PREAMBLE,r'\hrule height 4pt\vspace{12pt}',r'\begin{center}{\fontsize{17}{19}\selectfont\bfseries '+esc(doc['title'])+r'\par}\end{center}',r'\vspace{5pt}\hrule height 1pt\vspace{12pt}',r'\begin{center}\textbf{Alexander Adams}\\University of Pittsburgh\end{center}\vspace{10pt}']
    if stem=='supplement':tex.append(r'\renewcommand{\thefigure}{S\arabic{figure}}\renewcommand{\thetable}{S\arabic{table}}')
    md=['# '+doc['title'],doc['subtitle']]
    isabstract=False
    for b in doc['blocks']:
        typ=b['type']
        if typ=='heading':
            s=b['text']
            if s=='Abstract':
                tex.append(r'\begin{center}\textbf{\large Abstract}\end{center}\begin{list}{}{\setlength{\leftmargin}{0.5in}\setlength{\rightmargin}{0.5in}}\item[]');isabstract=True
            else:
                numeric=re.match(r'^(\d+)(\.\d+)?\.\s+',s)
                clean=re.sub(r'^\d+(?:\.\d+)?\.\s+','',s)
                command='subsection' if numeric and numeric[2] else 'section'
                tex.append('\\'+command+('' if numeric else '*')+'{'+esc(clean)+'}')
            md.append('## '+s)
        elif typ=='paragraph':
            tex.append(cite(esc(b['text']))+'\n');md.append(cite(b['text'],False))
            if isabstract:tex.append(r'\end{list}');isabstract=False
        elif typ=='equation':
            tex.append(r'\begin{equation}\label{'+b['id']+'}\n'+b['latex']+'\n'+r'\end{equation}'+'\n'+esc(b['description']));md.append('$$\n'+b['latex']+'\n$$\n\n'+b['description'])
        elif typ=='figure':
            o=figs[b['id']];tex.append(r'\begin{figure}[htbp]\centering\includegraphics[width=\linewidth,height=.64\textheight,keepaspectratio]{'+o['pdf']+'}\n'+r'\caption{'+esc(o['caption'])+r'}\label{'+b['id']+'}\n'+r'\end{figure}');md.append(f"![{o['title']}]({o['png']})\n\n{o['title']} {o['caption']}")
        elif typ=='table':
            o=tabs[b['id']];df=pd.read_csv(D/o['csv']);data=[['{:.4g}'.format(x) if isinstance(x,float) else str(x) for x in row] for row in df.itertuples(index=False,name=None)]
            tex.append(r'\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{3pt}'+ '\n'+r'\caption{'+esc(re.sub(r'^Table \w+\. ','',o['title'])+'. '+o['caption'])+r'}\label{'+b['id']+'}\n'+r'\begin{tabularx}{\linewidth}{'+r'>{\raggedright\arraybackslash}X'*len(df.columns)+'}\n'+r'\toprule'+'\n'+' & '.join(esc(c) for c in df.columns)+r' \\ \midrule'+'\n'+'\n'.join(' & '.join(esc(x) for x in row)+r' \\' for row in data)+'\n'+r'\bottomrule\end{tabularx}\end{table}')
            md.append('### '+o['title']+'\n\n'+o['caption']+'\n\n| '+' | '.join(df.columns)+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(row)+' |' for row in data))
    tex.append(r'\FloatBarrier\begin{thebibliography}{99}');md.append('## References')
    for i,r in enumerate(refs,1):
        entry=f"{r['authors']}. {r['title']}. {r['publication']}."
        tex.append(r'\bibitem{'+r['key']+'} '+esc(entry)+r' \url{'+r['url']+'}')
        md.append(f'[{i}] '+entry+' '+r['url'])
    tex.append(r'\end{thebibliography}\end{document}')
    (D/f'{stem}.tex').write_text('\n\n'.join(tex)+'\n',encoding='utf-8')
    (D/f'{stem}.md').write_text('\n\n'.join(md)+'\n',encoding='utf-8')
render(base,'paper_draft');render(supp,'supplement')
print('Revised sources written to',D)
