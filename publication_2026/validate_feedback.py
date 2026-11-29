"""Validate the feedback corrections and package main paper with supplement."""
import hashlib,json,re,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];P=ROOT/'publication_2026';D=P/'manuscript_revision_20261129_v2';OLD=P/'manuscript_revision_20261129'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
refs=read(D/'references.json');assert len(refs)==20
order=[];num={r['key']:i+1 for i,r in enumerate(refs)}
for name in ['paper','supplement']:
    doc=read(D/f'{name}_source.json')
    for b in doc['blocks']:
        for m in re.findall(r'\[(@[^\]]+)\]',b.get('text','')):
            ks=[x.strip().lstrip('@') for x in m.split(';')]
            assert [num[k] for k in ks]==sorted(num[k] for k in ks)
            for k in ks:
                if k not in order:order.append(k)
assert order==[r['key'] for r in refs]
for f in (OLD/'tables').glob('*.csv'):assert sha(f)==sha(D/'tables'/f.name)
for f in (OLD/'figures/plot_data').glob('*.csv'):assert sha(f)==sha(D/'figures/plot_data'/f.name)
for p,h in read(D/'feedback_record.json')['source_documents'].items():assert sha(ROOT/p)==h
for stem in ['paper_draft','supplement']:
    for ext in ['html','md','tex']:
        s=(D/f'{stem}.{ext}').read_text(encoding='utf-8');assert 'et al..' not in s;assert 'Mechanical Engineering and Materials Science' in s
    html=(D/f'{stem}.html').read_text(encoding='utf-8');assert html.endswith('</html>');assert '<script' not in html
    assert len(re.findall(r'<li id="ref-',html))==20
    for target in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}',(D/f'{stem}.tex').read_text()):assert (D/target).is_file()
main=(D/'paper_draft.html').read_text(encoding='utf-8')
assert '<td>0.9720</td>' in main
for value in ['0.999986','0.930008','0.999790']:assert '<td>'+value+'</td>' in main
assert 'All thicknesses are in nm.' not in next(t for t in read(D/'evidence_catalog.json')['tables'] if t['id']=='table_01')['caption']
combined=(D/'paper_with_supplement.html').read_text(encoding='utf-8');ids=re.findall(r'id="([^"]+)"',combined);assert len(ids)==len(set(ids))
assert combined.count('<figure ')==10 and combined.count('<table ')==12
assert 'table_S4' in combined and 'table_S2' in combined and 'table_S3' in combined
for anchor in re.findall(r'href="#([^"]+)"',combined):assert anchor in ids,anchor
assert '<script' not in combined and all(x.startswith('data:image/') for x in re.findall(r'src="([^"]+)"',combined))
cat=read(D/'evidence_catalog.json')
for f in cat['figures']:
    for ext in ['png','pdf']:assert (D/f[ext]).stat().st_size>1000
checks={'status':'passed_with_author_information_pending','references':20,'first_appearance_order':True,'sorted_grouped_citations':True,'punctuation_fixed':True,'fixed_R2_decimal_precision':True,'unchanged_numerical_CSVs':True,'combined_paper_supplement':True,'figures':10,'tables':12,'prior_draft_preserved':True,'pending':read(D/'feedback_record.json')['pending_author_information'],'figure_checks':read(D/'figure_checks.json'),'full_pdf_compiled':False,'model_tests_rerun':False}
(D/'validation.json').write_text(json.dumps(checks,indent=2)+'\n')
archive=D/'paper_and_supplement.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(D.rglob('*')):
        if p.is_file() and p!=archive and p.name!='package_manifest.json':z.write(p,p.relative_to(D).as_posix())
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
(D/'package_manifest.json').write_text(json.dumps({'archive_sha256':sha(archive),'bytes':archive.stat().st_size,'source_scripts':{p.name:sha(p) for p in [P/'manuscript_feedback.py',P/'feedback_figures.py',P/'render_revision_html.py',Path(__file__)]},'artifacts':{str(p.relative_to(D)):sha(p) for p in D.rglob('*') if p.is_file() and p.name not in ['package_manifest.json','paper_and_supplement.zip']}},indent=2)+'\n')
print(json.dumps(checks,indent=2))
