"""Create fully offline, print-ready papers using only the Python standard library."""
import base64,csv,html,json,re,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'publication_2026/manuscript_revision_20261129'
if len(sys.argv)>1:D=Path(sys.argv[1]).resolve()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
cat=read(D/'evidence_catalog.json');refs=read(D/'references.json')
figs={x['id']:x for x in cat['figures']};tabs={x['id']:x for x in cat['tables']};nums={r['key']:i+1 for i,r in enumerate(refs)}
def text(s):
    s=html.escape(s)
    return re.sub(r'\[(@[^\]]+)\]',lambda m:'['+', '.join(f'<a href="#ref-{nums[k.strip().lstrip("@")]}" class="cite">{nums[k.strip().lstrip("@")]}</a>' for k in m[1].split(';'))+']',s)
# Equivalent HTML math typography for the nine source equations, avoiding online scripts.
eqs={
'eq_balance':'h<sub>M</sub> = h<sub>T</sub> − h<sub>B</sub>, &nbsp; h<sub>T</sub> = h<sub>B</sub> + h<sub>M</sub>',
'eq_bound':'ĥ<sub>B</sub> = h<sub>T</sub> σ(f<sub>θ</sub>(x)), &nbsp; ĥ<sub>M</sub> = h<sub>T</sub> − ĥ<sub>B</sub>',
'eq_lld':'h<sub>wet</sub> ≃ 0.94 √(γ/(ρg)) (μU/γ)<sup>2/3</sup>',
'eq_saturation':'ĥ<sub>M</sub>(c) = ac/(k + c), &nbsp; a &gt; 0, k &gt; 0',
'eq_loss':'ℒ = (1/(NK)) ∑<sub>i=1</sub><sup>N</sup> w<sub>i</sub> ∑<sub>t=1</sub><sup>K</sup> ((ĥ<sub>it</sub> − h<sub>it</sub>)/s<sub>t</sub>)<sup>2</sup> + λℛ, &nbsp; w<sub>i</sub> ∝ 1/n<sub>g(i)</sub>',
'eq_curvature':'ℛ<sub>A</sub> = (1/(2N)) ∑<sub>i=1</sub><sup>N</sup> ∑<sub>t=1</sub><sup>2</sup> [∂<sup>2</sup>(ĥ<sub>it</sub>/s<sub>t</sub>)/∂z<sub>c</sub><sup>2</sup>]<sup>2</sup>',
'eq_rmse':'RMSE<sub>cond</sub> = [(1/G) ∑<sub>g=1</sub><sup>G</sup> (1/n<sub>g</sub>) ∑<sub>i∈g</sub> (ĥ<sub>i</sub> − h<sub>i</sub>)<sup>2</sup>]<sup>1/2</sup>',
'eq_conformal':'S<sub>g</sub> = max<sub>i∈g</sub> |h<sub>i</sub> − ĥ<sub>i</sub>|, &nbsp; k = ⌈(G<sub>cal</sub> + 1)(1 − α)⌉',
'eq_bootstrap':'ē<sub>g</sub> = (1/S) ∑<sub>s=1</sub><sup>S</sup> (1/n<sub>g</sub>) ∑<sub>i∈g</sub> (ĥ<sub>is</sub> − h<sub>i</sub>)<sup>2</sup>, &nbsp; Δ* = √⟨ē<sup>A</sup>⟩<sub>*</sub> − √⟨ē<sup>B</sup>⟩<sub>*</sub>'}
css='''@page {size:letter; margin:1in 1.5in;} * {box-sizing:border-box;} body {margin:0; color:#111; background:#e9e9e9; font-family:"Times New Roman",Times,serif; font-size:10pt; line-height:1.1;} article {width:8.5in; margin:24px auto; padding:1in 1.5in; background:white; min-height:11in;} header {text-align:center;} h1 {font-size:17pt; line-height:1.12; border-top:4pt solid black; border-bottom:1pt solid black; padding:14pt 0; margin:0 0 16pt;} .author {text-align:center; margin:0 0 24pt;} .abstract {margin:0 .5in 16pt;} .abstract h2 {text-align:center; font-size:12pt;} h2 {font-size:12pt; margin:14pt 0 6pt; break-after:avoid;} h3 {font-size:10pt; margin:11pt 0 5.5pt; break-after:avoid;} p {margin:0 0 5.5pt; text-align:justify; orphans:3; widows:3;} figure {margin:12pt 0; break-inside:avoid;} figure img {width:100%; height:auto;} figcaption {font-size:9pt; line-height:1.13; text-align:justify; margin-top:6pt;} table {width:100%; border-collapse:collapse; font-size:8pt; line-height:1.12; margin:12pt 0; break-inside:avoid;} caption {font-size:9pt; text-align:justify; margin-bottom:6pt;} th {border-top:1pt solid; border-bottom:.5pt solid; text-align:left;} th,td {padding:4pt 3pt; vertical-align:top;} tbody tr:last-child td {border-bottom:1pt solid;} thead {display:table-header-group;} .equation {position:relative; padding:10pt 22pt 8pt 0; text-align:center; font-size:11pt; break-inside:avoid;} .eqno {position:absolute; right:0; top:10pt;} .eqdesc {font-size:9pt;} .references {font-size:9pt; padding-left:20pt;} .references li {padding-left:3pt; margin-bottom:6pt; overflow-wrap:anywhere;} a {color:inherit;text-decoration:none;} @media print {body {background:white;} article {width:auto; margin:0; padding:0; min-height:0;} a {color:black;} }'''
for name,stem in [('paper','paper_draft'),('supplement','supplement')]:
    doc=read(D/f'{name}_source.json');affiliation=doc.get('affiliation','University of Pittsburgh');out=['<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>'+html.escape(doc['title'])+'</title><style>'+css+'</style></head><body><article>', '<header><h1>'+html.escape(doc['title'])+'</h1><p class="author"><strong>Alexander Adams</strong><br>'+html.escape(affiliation)+'</p></header>'];abstract=False;n=0
    for b in doc['blocks']:
        typ=b['type']
        if typ=='heading':
            if b['text']=='Abstract':out.append('<section class="abstract"><h2>Abstract</h2>');abstract=True
            else:
                tag='h3' if re.match(r'^\d+\.\d+\.',b['text']) else 'h2';out.append(f'<{tag}>'+text(b['text'])+f'</{tag}>')
        elif typ=='paragraph':
            out.append('<p>'+text(b['text'])+'</p>')
            if abstract:out.append('</section>');abstract=False
        elif typ=='equation':
            n+=1;assert b['id'] in eqs,b['id'];out.append(f'<div class="equation" id="{b["id"]}">'+eqs[b['id']]+f'<span class="eqno">({n})</span></div><p class="eqdesc">'+text(b['description'])+'</p>')
        elif typ=='figure':
            o=figs[b['id']];data=base64.b64encode((D/o['png']).read_bytes()).decode();label=o['title'].split('. ',1)[0]
            out.append(f'<figure id="{b["id"]}"><img alt="'+html.escape(o['title'])+'" src="data:image/png;base64,'+data+'"><figcaption><strong>'+label+'.</strong> '+text(o['caption'])+'</figcaption></figure>')
        elif typ=='table':
            o=tabs[b['id']]
            with (D/o['csv']).open(encoding='utf-8',newline='') as f:rows=list(csv.reader(f))
            out.append('<table id="'+b['id']+'"><caption><strong>'+text(o['title'])+'.</strong> '+text(o['caption'])+'</caption><thead><tr>'+''.join('<th>'+html.escape(x)+'</th>' for x in rows[0])+'</tr></thead><tbody>')
            for row in rows[1:]:
                formatted=[]
                for x,col in zip(row,rows[0]):
                    try:x=(f'{float(x):.6f}' if b['id']=='table_H3' else f'{float(x):.4f}') if col=='R2' else f'{float(x):.4g}'
                    except ValueError:pass
                    formatted.append('<td>'+html.escape(x)+'</td>')
                out.append('<tr>'+''.join(formatted)+'</tr>')
            out.append('</tbody></table>')
    out.append('<h2>References</h2><ol class="references">')
    for i,r in enumerate(refs,1):out.append(f'<li id="ref-{i}">'+html.escape(r['authors'].rstrip('.')+f". {r['title']}. {r['publication']}. ")+f'<a href="{html.escape(r["url"])}">'+html.escape(r['url'])+'</a></li>')
    out.append('</ol></article></body></html>');(D/f'{stem}.html').write_text('\n'.join(out),encoding='utf-8')
print('Complete offline HTML paper and supplement saved; no external assets or scripts.')
paper=(D/'paper_draft.html').read_text(encoding='utf-8');supp=(D/'supplement.html').read_text(encoding='utf-8').split('<article>',1)[1].split('</article>',1)[0]
supp=re.sub(r'(id|href)="(#?)([^\"]+)"',lambda m:f'{m[1]}="{m[2]}supp-{m[3]}"' if m[1]=='id' or m[2]=='#' else m[0],supp)
combined=paper.replace('</article></body></html>','</article><article style="break-before:page">'+supp+'</article></body></html>')
(D/'paper_with_supplement.html').write_text(combined,encoding='utf-8')
print('Combined paper and supplement saved.')
