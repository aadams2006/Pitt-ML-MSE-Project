"""Build additive reproducibility and interpretation documentation."""
from pathlib import Path
import json,csv,hashlib,sys,platform,importlib.metadata as md,subprocess
R=Path(__file__).resolve().parents[1];P=R/'publication_2026';S=P/'stage_07';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();runs={s:R/(P/f'stage_{s}/latest_run.txt').read_text().strip() for s in ['02','03','04','05']}
def write(path,text):path.write_text(text,encoding='utf-8')
claims=[
('C1','Measured cohort: 126 readings/36 conditions from 142 source records','Result','tables/table_01.csv','runs/'+runs['02'].name+'/canonical_records.csv','Groups are conditions, not verified independent batches.'),
('C2','A selector mobile/total grouped RMSE 0.322/0.307 nm; NN 0.766/0.754','Result','tables/table_02.csv','stage_05/robustness_metrics.csv','Mean seed condition RMSE; different final training allocations; retrospective finalists.'),
('C3','B RF/bounded NN grouped bonded RMSE 0.102/0.106 nm','Result','tables/table_02.csv','stage_05/robustness_metrics.csv','Conditional on measured total; not comparable to recipe-only A.'),
('C4','Curvature changes are small and B seed-73 failure is retained','Result','figures/figure_04.pdf','stage_04/physics_ablation_table.csv','Matched new policy only; not proof of physics or improved generalization.'),
('C5','Unseen-solvent and concentration-edge errors increase substantially','Result','tables/table_03.csv','stage_05/robustness_metrics.csv','Named solvents only, no three-solvent population confidence interval.'),
('C6','B RF LOSO physical violation 4.8-7.1%, max 0.0917 nm','Result','tables/table_04.csv','stage_05/robustness_metrics.csv','Fraction across readings; range across seeds; raw fitted RF retained.'),
('C7','Some nominal 80% intervals reach only 66.7% condition coverage','Result','tables/table_05.csv','stage_05/interval_coverage_width.csv','Targetwise group coverage; no calibration guarantee under shift.'),
('C8','Summaries worsen A NN mobile error about 53.5%','Sensitivity','tables/table_S3.csv','stage_05/summary_inclusion_effect.csv','Paired expanded-cohort partitions; not primary split comparison.'),
('C9','Physical estimates justify no active hydrodynamic loss','Assumption boundary','stage_05/applicability.md','stage_05/protocol.json','Property estimates and standard protocol are not row-linked measurements.'),
('C10','Legacy synthetic rows excluded from measured evidence','Provenance decision','stage_05/synthetic_use_decision.md','stage_05/synthetic_audit.json','Not a finding that augmentation is ineffective.'),
('C11','Learning curves and smoothness paths are limited diagnostics','Diagnostic','figures/figure_S2.pdf','figures/plot_data/figure_S2.csv','One historical fold only; constructed paths do not validate a physical law.'),
('C12','Historical source certification remains unresolved','Limitation','stage_07/provenance_reconciliation.json','stage_05/inherited_provenance_mismatches.json','Do not edit historical hashes to make tests green.')]
text='# Claim-to-evidence ledger\n\nNo manuscript number comes from synthetic test scores. Every result refers to the saved measured-data evaluation, not a new full-data fit.\n\n| ID | Claim | Type | Display | Numerical/source evidence | Qualification |\n| --- | --- | --- | --- | --- | --- |\n'
for key,claim,typ,display,source,limit in claims:text+=f'| {key} | {claim} | {typ} | [{display}]({display}) | [{source}]({source}) | {limit} |\n'
write(P/'claims.md',text)
versions={dist.metadata['Name']:dist.version for dist in md.distributions() if dist.metadata['Name']};environment={'python':sys.version,'platform':platform.platform(),'packages':dict(sorted(versions.items()))};write(S/'environment_full.json',json.dumps(environment,indent=2)+'\n');write(S/'requirements-core.txt','\n'.join(f'{n}=={md.version(n)}' for n in ['numpy','pandas','scipy','scikit-learn','torch','matplotlib','Pillow'])+'\n')
write(S/'requirements-environment-snapshot.txt','\n'.join(f'{k}=={v}' for k,v in sorted(versions.items()))+'\n')
# Complete column inventory, distinguishing targets/inputs from metadata and hypotheses.
with (runs['02']/'measured_snapshot.csv').open(encoding='utf-8-sig',newline='') as f:columns=next(csv.reader(f))
roles={'concentration_g_l':('g/L','A and B recipe input','Numeric condition key; A log1p, B natural log; canonical source-unit mapping'),'uncoated_nm':('nm','B measured input','Excluded from A; source operational definition needs PI confirmation'),'total_nm':('nm','A target / B measured input','B total is supplied, never scored as a forecast'),'bonded_nm':('nm','A and B target','Source measurement label; metrology not inferred'),'mobile_nm':('nm','Derived target','total_nm - bonded_nm; shares measurement covariance'),'polarity':('source scale','A solvent descriptor','Fixed solvent-level descriptor; not solution measurement'),'viscosity_cp':('cP','A solvent descriptor','Pure-solvent descriptor; distinct from estimated solution viscosity'),'boiling_point_k':('K','A solvent descriptor','Fixed solvent descriptor'),'surface_tension_mn_m':('mN/m','A solvent descriptor','Fixed pure-solvent descriptor'),'solvent':('category','Grouping / encoding','Three observed identities'),'group_id':('identifier','Split unit','Solvent plus canonical numeric concentration'),'record_id':('identifier','Provenance','Source row identity; not verified specimen/batch identity'),'concentration_g_ml':('g/mL','Derived metadata','canonical g/L divided by 1000'),'LLD Applicable':('binary','Physics eligibility','Zero for current experimental cohort'),'Withdrawal Velocity (mm/s)':('mm/s','Assumed metadata','1 mm/s standard protocol; row linkage unverified'),'Dwell Time (s)':('s','Assumed metadata','20 s standard protocol; row linkage unverified')}
rows=[]
for c in columns:
 if c in roles:u,role,note=roles[c]
 elif c.startswith('solvent_'):u,role,note='binary','B solvent indicator','One-hot identity; A NN uses fixed descriptors instead'
 elif any(k in c.lower() for k in ['scenario','model_min','model_max','analogue','volume_fraction','viscosity (','surface tension (','density (','wet-to-dry']):
  u='nm' if c.endswith('_nm') else ('cP' if c.endswith('_cp') or '(cP)' in c else ('mN/m' if c.endswith('_mn_m') or '(mN/m)' in c else ('kg/m3' if 'kg_m3' in c or 'kg/m3' in c else 'dimensionless or source-defined')));role='Estimated scenario / diagnostic';note='Not an observed solution property or active physics-loss label; see assumptions_2026-11-27/ASSUMPTIONS.md'
 else:u,role,note='source-defined','Audit/provenance metadata','Not used as predictive feature; retain exact original column and values'
 rows.append({'column':c,'unit':u,'role':role,'definition_or_limitation':note})
with (S/'data_dictionary.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
write(S/'DATA_DICTIONARY.md','# Data dictionary\n\n[data_dictionary.csv](data_dictionary.csv) inventories every column of the measured snapshot. Predictive input lists, transforms and target definitions are authoritative in the manuscript and `selected_model_procedures.json`. All thicknesses are nm and canonical concentration is g/L. The standard 1 mm/s / 20 s protocol is not a per-record measurement. Unknown specimen/batch linkage and metrology remain unresolved. Estimated scenario fields must not be relabeled as measurements.\n')
procedures={'status':'Frozen research procedures, not a new deployment promotion','A':['simple_selected: nested 20-candidate bonded tree selector + four-family mobile selector, three inner group folds, full outer-development refit','clipped_recipe_nn: fixed 16/16 tanh, condition-balanced, log1p concentration + four descriptors, zero curvature, nonnegative component clipping'],'B':['historical_rf: 300 trees, leaf2, row-weighted, natural log concentration + uncoated + total + solvent indicators, matched inner train allocation','historical_bounded_nn: archived row-weighted total*sigmoid NN, zero curvature, natural-log inputs, internal checkpoint'],'point_seeds':[11,42,73],'calibration_seed':42,'new_full_data_fits':False,'deployment_note':'Stage 4 all-data constrained checkpoints are experimental and untested as full-data fits. They are not the winning OOF model and are not silently promoted.','inference_scope':'inference_example.py loads explicit Stage 4-format neural checkpoint. Forest/simple procedures remain reproducible through frozen source/configs; no unsafe pickle export added.'}
write(S/'selected_model_procedures.json',json.dumps(procedures,indent=2)+'\n')
manifest={'incoming_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),'runs':{s:{'path':p.relative_to(R).as_posix(),'run_record_sha256':sha(p/'run_record.json'),'predictions_sha256':sha(p/('point_predictions.csv' if s=='05' else 'predictions.csv'))} for s,p in runs.items()},'physics_assumptions':'PINN/datasets/assumptions_2026-11-27','manuscript_old':'research_paper.tex','old_manuscript_sha256':sha(R/'research_paper.tex'),'scope':'No old result or model modified; no new tuning/augmentation/full-data model.'};write(S/'run_manifest.json',json.dumps(manifest,indent=2)+'\n')
write(S/'REPRODUCE.md','''# Reproduction guide

Run commands from repository root. Use Python 3.12 and the pinned core packages in requirements-core.txt. environment_full.json and requirements-environment-snapshot.txt record the available environment; the full snapshot is evidence, not a portable cross-platform lock. CPU PyTorch is sufficient. Do not run legacy fixed-output scripts against historical folders.

## Rebuild manuscript evidence without training

```powershell
python -m publication_2026.stage6
python -m publication_2026.manuscript_content
python -m publication_2026.render_manuscript
python -m unittest discover -s publication_2026/tests -p 'test_manuscript.py' -v
```

Only new publication figures/tables/manuscript outputs are regenerated. Stage 2-5 results are inputs. The PDF renderer uses installed Matplotlib (Agg), local figures and local fonts, not TeX; paper_draft.tex and supplement.tex are editable LaTeX source. In a TeX-equipped environment, run pdflatex twice from publication_2026/manuscript to resolve citations. Bibliography entries are embedded; references.bib is also supplied. The review PDF is not a claim that LaTeX compiled here.

## Representative end-to-end model check

```powershell
python -m publication_2026.smoke_stage7
```

This creates a new timestamped A_stage07_smoke directory. It reconstructs Task A fold 1 / seed 42 from the original train/validation IDs, checks checkpoint inference, refits with the frozen zero-curvature unbounded policy, clips outputs, compares held-out predictions and writes metrics/history. Tolerances: absolute 2e-6 nm and relative 3e-6. It does not certify every historical fit. See smoke_result.json and validation status for whether this execution completed in the current environment.

## Explicit inference

Use the original Stage 4 checkpoint path recorded by smoke_result.json (or a named Stage 4-format checkpoint selected from its run manifest), together with the example input CSV produced by smoke reproduction:

```powershell
python -m publication_2026.inference_example --checkpoint PATH_TO_CHECKPOINT --input PATH_TO_INPUT_CSV --output NEW_OUTPUT_CSV
```

The output must not exist. A needs only concentration and four descriptors; it never reads measured thickness. B needs the six archived features including supplied total/uncoated. Positive concentrations and finite inputs are required. This example validates software usage, not applicability outside observed solvents/ranges. A raw flag exists only for reproducing unclipped ablations; the Stage 5 A finalist uses clipping.

## Integrity and determinism

CSV metric reconstruction and membership checks should be deterministic at numerical tolerance. Neural refits may vary by hardware/library despite fixed seeds. PDF bytes may differ because font embedding or metadata changes. Figure CSV inputs and code hashes support numerical traceability; byte equality is required for preserved historical evidence. Four pre-existing historical provenance tests failed in Stage 5; source reconciliation did not recover eight earlier source entries. Do not replace their hashes with current hashes to hide this discrepancy.

## Environment restrictions

The active permission profile makes .git read-only. Commit commands are provided in FINAL_HANDOFF.md for an authorized Git-writable session; no push is implied. Automatic approval review also detected an unexpected Visual Studio telemetry endpoint during rendering/refit processes. No networking/SSL/approval controls were bypassed. See render_network_audit.md and final validation status for completed versus blocked steps.
''')
write(P/'stage_06/HANDOFF.md','''# Stage 6 handoff

Eight figures (five main, three supplemental) and nine tables (five main, four supplemental) are generated from saved measured-data evaluations. See evidence_catalog.json, figure_manifest.json, captions.md and ../claims.md. Figures are vector PDF and 300-dpi PNG with exact CSV plotting inputs. Generator: ../stage6.py. Source provenance is bound by hashes; no new model selection was performed.

The main figures cover cohort/coverage, A parity/residuals, matched-allocation A comparisons, separate B bounds/curvature, and stress accuracy/intervals. Supplementary figures show per-solvent A errors, historical one-fold learning curves and constructed B paths (zero selected curvature in fold 1, so paths overlap).

Keep task input contracts and training allocations visible. No seed SD is a confidence interval. Do not treat synthetic rows as independent measurements. Stage 7 uses these frozen comparisons to assemble the draft, not to select another winner. Existing results and the root manuscript remain unchanged.
''')
write(S/'PI_REVIEW.md','''# PI scientific review before submission

1. Confirm operational bonded/mobile definitions, uncoated measurement meaning, substrate/preparation, thickness instrument and uncertainty from existing records.
2. Confirm canonical concentration units and whether individual rows share specimens/batches; clarify row linkage to 1 mm/s withdrawal / 20 s dwell.
3. Evaluate whether the scientifically useful claim is a task/validation study rather than a hydrodynamic PINN advance. Retain negative transfer and undercoverage findings.
4. Review synthetic exclusion and unresolved earlier source certification; do not imply independent experimental confirmation.
5. Agree authorship/order, contributions, funding, conflicts, data-release permissions, repository archive and venue. No submission is authorized or performed here.

No additional experimental data is assumed. Metadata confirmation should not be described as new experimental validation.
''')
print('Claims, environment, dictionary, procedures and reproduction guide saved.')
