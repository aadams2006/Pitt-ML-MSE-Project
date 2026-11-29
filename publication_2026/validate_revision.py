"""Check the editorial revision against preserved evidence and package it."""
import hashlib,json,re,zipfile
from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1];P=ROOT/'publication_2026';D=P/'manuscript_revision_20261129'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
manifest=read(D/'historical_evidence_manifest.json')
for p,h in manifest['sources'].items():assert sha(ROOT/p)==h,p
initial=read(P/'stage_06/initial_manifest.json')
changed=[p for p,h in initial['files'].items() if not (ROOT/p).exists() or sha(ROOT/p)!=h]
assert changed==['publication_2026/STATUS.md'],changed
early=pd.read_csv(ROOT/'results/optimized_hyperparams_20260311_202103/summary_metrics.csv')
restored=pd.read_csv(D/'tables/table_H1.csv')
np.testing.assert_allclose(restored[['R2','RMSE (nm)','MAE (nm)']],early[['R2','RMSE','MAE']])
ensemble=pd.read_csv(D/'tables/table_H2.csv');last=ensemble[ensemble.Model=='Bayesian RF'].iloc[0]
for col,key in [('R2','R2'),('RMSE (nm)','RMSE'),('MAE (nm)','MAE')]:assert abs(last[col]-manifest['bonded_optimized_metrics'][key])<1e-12
analytical=pd.read_csv(D/'tables/table_H3.csv')
for solvent,stamp in [('hexane','104917'),('toluene','104918'),('ethyl acetate','104917')]:
    raw=pd.read_csv(ROOT/f'analytical model comparision/{solvent}/results/comparison_20260826_{stamp}/mobile_layer_metrics.csv')
    np.testing.assert_allclose(analytical[analytical.Solvent==solvent.title()][['R2','RMSE (nm)','MAE (nm)']],raw[['R2','RMSE','MAE']])
refs=read(D/'references.json');keys={r['key'] for r in refs};assert len(keys)==18
cat=read(D/'evidence_catalog.json');assert len(cat['figures'])==10 and len(cat['tables'])==12
used=set();html_stats={}
for source,stem in [('paper','paper_draft'),('supplement','supplement')]:
    doc=read(D/f'{source}_source.json');tex=(D/f'{stem}.tex').read_text(encoding='utf-8')
    for b in doc['blocks']:
        for match in re.findall(r'\[(@[^\]]+)\]',b.get('text','')):used.update(k.strip().lstrip('@') for k in match.split(';'))
    for path in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}',tex):assert (D/path).is_file(),path
    assert len(re.findall(r'\\bibitem\{',tex))==18
    content=(D/f'{stem}.html').read_text(encoding='utf-8')
    assert 'References' in content and 'Snoek' in content and content.endswith('</html>')
    assert '<script' not in content and '<link' not in content
    assert all(x.startswith('data:image/png;base64,') for x in re.findall(r'src="([^"]+)"',content))
    assert content.count('<figure ')==sum(b['type']=='figure' for b in doc['blocks'])
    assert content.count('<table ')==sum(b['type']=='table' for b in doc['blocks'])
    assert content.count('<li id="ref-')==18
    html_stats[stem]={'sha256':sha(D/f'{stem}.html'),'offline_assets':True,'complete_document':True}
assert used==keys,(used^keys)
paper=read(D/'paper_source.json')
for kind in ['table','figure']:
    ids=[b['id'] for b in paper['blocks'] if b['type']==kind]
    assert [manifest['main_numbering'][k] for k in ids]==[str(i+1) for i in range(len(ids))]
assert len([b for b in paper['blocks'] if b['type']=='equation'])==9
summary={'status':'source_and_html_checks_passed_pdf_build_blocked','checks':['historical source checksums','restored numerical tables','all 18 references cited','10 figures and 12 tables','sequential main labels','nine equations','complete offline HTML with embedded figures','relative figure assets','preservation of 2525 incoming tracked files except STATUS'],
         'html':html_stats,'latex_compiled':False,'complete_pdf_available':False,'model_training_rerun':False,'inherited_provenance_failures':4,'source_files_checked':len(manifest['sources']),
         'generator_sha256':{p.name:sha(p) for p in [P/'revise_manuscript.py',P/'render_revised_manuscript.py',P/'render_revision_html.py',Path(__file__)]}}
(D/'validation.json').write_text(json.dumps(summary,indent=2)+'\n')
archive=D/'review_package.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(D.rglob('*')):
        if p.is_file() and p!=archive and 'review_pages' not in p.parts and 'incomplete_build' not in p.parts and p.name not in {'package_manifest.json','build_record.json'}:z.write(p,p.relative_to(D).as_posix())
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
(D/'package_manifest.json').write_text(json.dumps({'archive_sha256':sha(archive),'bytes':archive.stat().st_size,'crc_check':'passed'},indent=2)+'\n')
print(json.dumps(summary,indent=2))
