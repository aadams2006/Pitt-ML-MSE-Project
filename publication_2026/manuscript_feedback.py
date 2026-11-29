"""Apply reviewer corrections in an additive v2 manuscript directory."""
import csv,hashlib,json,re,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];P=ROOT/'publication_2026';OLD=P/'manuscript_revision_20261129';D=P/'manuscript_revision_20261129_v2'
D.mkdir(exist_ok=True)
for name in ['figures','tables']:shutil.copytree(OLD/name,D/name,dirs_exist_ok=True)
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def save(name,x):(D/name).write_text(json.dumps(x,indent=2)+'\n',encoding='utf-8')
docs={name:read(OLD/f'{name}_source.json') for name in ['paper','supplement']};refs=read(OLD/'references.json');cat=read(OLD/'evidence_catalog.json')
affiliation='Department of Mechanical Engineering and Materials Science, University of Pittsburgh'
for doc in docs.values():doc['affiliation']=affiliation;doc['subtitle']='Alexander Adams | '+affiliation
updates={
'raissi2017':{'title':'Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations','publication':'Journal of Computational Physics 378, 686-707 (2019)','doi':'10.1016/j.jcp.2018.10.045'},
'lei2017':{'title':'Distribution-Free Predictive Inference for Regression','publication':'Journal of the American Statistical Association 113(523), 1094-1111 (2018)','doi':'10.1080/01621459.2017.1307116'},
'barber2023':{'publication':'The Annals of Statistics 51(2), 816-845 (2023)','doi':'10.1214/23-AOS2276'}}
for r in refs:
    if r['key'] in updates:
        r.update(updates[r['key']]);r['url']='https://doi.org/'+r['doi'];r['verification']='Published journal metadata verified against publisher-indexed record, November 29, 2026; direct publisher access was restricted.';r['verified_date']='2026-11-29'
refs += [
 {'key':'landau1942','authors':'L. Landau and B. Levich','title':'Dragging of a Liquid by a Moving Plate','publication':'Acta Physicochimica U.R.S.S. 17, 42-54 (1942)','doi':'','url':'https://iypt.ru/wp-content/uploads/2021/09/Dragging-of-a-Liquid-by-a-Moving-Plate-1.pdf','verification':'Original article facsimile opened; original page numbering 42-54, not the later anthology pagination 141-153.','verified_date':'2026-11-29'},
 {'key':'derjaguin1993','authors':'B. V. Derjaguin','title':'On the thickness of the liquid film adhering to the walls of a vessel after emptying','publication':'Progress in Surface Science 43(1-4), 134-137 (1993), historical reprint','doi':'10.1016/0079-6816(93)90022-N','url':'https://doi.org/10.1016/0079-6816(93)90022-N','verification':'Publisher-indexed title, volume, issue, pages and DOI verified. Cite the identifiable reprint rather than attach its DOI to inconsistent original-year citations.','verified_date':'2026-11-29'}]
for b in docs['paper']['blocks']:
    if 'text' not in b:continue
    b['text']=b['text'].replace('[@wilson1982]','[@landau1942; @derjaguin1993; @wilson1982]')
    b['text']=b['text'].replace('The uncoated, bonded and total labels follow the source tables; substrate preparation, metrology and the operational bonded-layer protocol require confirmation from existing laboratory records before submission.','The uncoated, bonded and total labels are retained from the source tables. The reported experimental sequence was solution dip coating and initial thickness measurement, followed by washing to isolate the bonded layer; the researcher recalls the washing solvent as "Vertrel". [PI confirmation: verify solvent product and grade, wash duration and procedure, drying conditions, substrate preparation, and thickness instrument/method. This protocol description is provisional.]')
    if b['text'].startswith('The accompanying repository contains'):
        b['text']='Analysis code, source-data mappings, archived predictions, split memberships, model records and figure data are retained in the project repository. Data availability: [PI to confirm data-release permissions, access conditions and the final repository or archive link.]'
docs['paper']['blocks'].extend([
    {'type':'heading','text':'Funding'},
    {'type':'paragraph','text':'[PI to confirm funding organization(s), award or contract number(s), and required acknowledgment wording.]'},
    {'type':'heading','text':'Author contributions'},
    {'type':'paragraph','text':'[PI to confirm author list/order and individual contributions, including experimental work, conceptualization, methodology, software, validation, analysis, supervision and writing.]'},
    {'type':'heading','text':'Competing interests'},
    {'type':'paragraph','text':'[Authors and PI to provide the competing-interest declaration.]'}])
# Citation order is determined by main text first, then supplement, not metadata order.
lookup={r['key']:r for r in refs};order=[]
for doc in docs.values():
    for b in doc['blocks']:
        for m in re.findall(r'\[(@[^\]]+)\]',b.get('text','')):
            for k in [x.strip().lstrip('@') for x in m.split(';')]:
                assert k in lookup,k
                if k not in order:order.append(k)
assert set(order)==set(lookup)
refs=[lookup[k] for k in order];numbers={k:i+1 for i,k in enumerate(order)}
for doc in docs.values():
    for b in doc['blocks']:
        if 'text' in b:
            b['text']=re.sub(r'\[(@[^\]]+)\]',lambda m:'['+'; '.join('@'+k for k in sorted([x.strip().lstrip('@') for x in m[1].split(';')],key=numbers.get))+']',b['text'])
for t in cat['tables']:
    if t['id']=='table_01':t['caption']='Conditions are solvent-by-concentration groups; batch independence is unknown. Concentration minima and maxima are in g/L and refer to retained primary readings.'
for f in cat['figures']:
    if f['id']=='figure_03':f['caption']+=' Both error axes start at zero; small numerical differences are not evidence of statistical or practical significance.'
    if f['id']=='figure_04':f['caption']+=' Panel (b) uses a symmetric -0.1 to 0.1 nm scale; annotations give the much smaller observed differences. This display range is a plotting convention, not a measured noise threshold.'
    if f['id']=='figure_05':f['caption']=f['caption'].replace('Connecting lines guide the eye across categorical regimes and imply no continuity.','Unconnected, horizontally offset dots compare categorical regimes without implying continuity.')
for name,doc in docs.items():save(f'{name}_source.json',doc)
save('references.json',refs);save('evidence_catalog.json',cat)
def esc(s):return s.replace('&',r'\&').replace('%',r'\%').replace('_',r'\_').replace('#',r'\#')
def cite(s,tex=False):
    def sub(m):
        keys=[x.strip().lstrip('@') for x in m[1].split(';')]
        return r'\cite{'+','.join(keys)+'}' if tex else '['+', '.join(str(numbers[k]) for k in keys)+']'
    return re.sub(r'\[(@[^\]]+)\]',sub,s)
def cell(x,col,key):
    try:v=float(x)
    except ValueError:return str(x)
    if col=='R2':return f'{v:.6f}' if key=='table_H3' else f'{v:.4f}'
    return f'{v:.4g}'
figs={o['id']:o for o in cat['figures']};tabs={o['id']:o for o in cat['tables']}
for name,stem in [('paper','paper_draft'),('supplement','supplement')]:
    doc=docs[name];oldtex=(OLD/f'{stem}.tex').read_text(encoding='utf-8');prefix=oldtex.split(r'\begin{document}')[0]+r'\begin{document}'
    tex=[prefix,r'\fontsize{10}{11}\selectfont',r'\hrule height 4pt\vspace{12pt}',r'\begin{center}{\fontsize{17}{19}\selectfont\bfseries '+esc(doc['title'])+r'\par}\end{center}\vspace{5pt}\hrule height 1pt\vspace{12pt}',r'\begin{center}\textbf{Alexander Adams}\\Department of Mechanical Engineering and Materials Science\\University of Pittsburgh\end{center}\vspace{10pt}']
    if name=='supplement':tex.append(r'\renewcommand{\thefigure}{S\arabic{figure}}\renewcommand{\thetable}{S\arabic{table}}')
    md=['# '+doc['title'],doc['subtitle']];abstract=False
    for b in doc['blocks']:
        typ=b['type']
        if typ=='heading':
            s=b['text'];md.append('## '+s)
            if s=='Abstract':tex.append(r'\begin{center}\textbf{\large Abstract}\end{center}\begin{list}{}{\setlength{\leftmargin}{0.5in}\setlength{\rightmargin}{0.5in}}\item[]');abstract=True
            else:
                m=re.match(r'^(\d+)(\.\d+)?\.\s+',s);cmd='subsection' if m and m[2] else 'section';tex.append('\\'+cmd+('' if m else '*')+'{'+esc(re.sub(r'^\d+(?:\.\d+)?\.\s+','',s))+'}')
        elif typ=='paragraph':
            tex.append(cite(esc(b['text']),True));md.append(cite(b['text']))
            if abstract:tex.append(r'\end{list}');abstract=False
        elif typ=='equation':
            tex.append(r'\begin{equation}\label{'+b['id']+'}\n'+b['latex']+'\n'+r'\end{equation}'+'\n'+esc(b['description']));md.append('$$\n'+b['latex']+'\n$$\n\n'+b['description'])
        elif typ=='figure':
            o=figs[b['id']];tex.append(r'\begin{figure}[htbp]\centering\includegraphics[width=\linewidth,height=.64\textheight,keepaspectratio]{'+o['pdf']+'}\n'+r'\caption{'+esc(o['caption'])+r'}\label{'+b['id']+'}\n'+r'\end{figure}');md.append(f"![{o['title']}]({o['png']})\n\n{o['title']} {o['caption']}")
        elif typ=='table':
            o=tabs[b['id']]
            with (D/o['csv']).open(newline='',encoding='utf-8') as f:raw=list(csv.reader(f))
            cols=raw[0];rows=[[cell(x,c,b['id']) for x,c in zip(row,cols)] for row in raw[1:]]
            tex.append(r'\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{3pt}'+'\n'+r'\caption{'+esc(re.sub(r'^Table \w+\. ','',o['title'])+'. '+o['caption'])+r'}\label{'+b['id']+'}\n'+r'\begin{tabularx}{\linewidth}{'+r'>{\raggedright\arraybackslash}X'*len(cols)+'}\n'+r'\toprule'+'\n'+' & '.join(esc(c) for c in cols)+r' \\ \midrule'+'\n'+'\n'.join(' & '.join(esc(x) for x in row)+r' \\' for row in rows)+'\n'+r'\bottomrule\end{tabularx}\end{table}')
            md.append('### '+o['title']+'\n\n'+o['caption']+'\n\n| '+' | '.join(cols)+' |\n| '+' | '.join(['---']*len(cols))+' |\n'+'\n'.join('| '+' | '.join(row)+' |' for row in rows))
    tex.append(r'\FloatBarrier\begin{thebibliography}{99}');md.append('## References')
    for i,r in enumerate(refs,1):
        entry=r['authors'].rstrip('.')+'. '+r['title']+'. '+r['publication']+'.'
        tex.append(r'\bibitem{'+r['key']+'} '+esc(entry)+r' \url{'+r['url']+'}');md.append(f'[{i}] '+entry+' '+r['url'])
    tex.append(r'\end{thebibliography}\end{document}')
    (D/f'{stem}.tex').write_text('\n\n'.join(tex)+'\n',encoding='utf-8');(D/f'{stem}.md').write_text('\n\n'.join(md)+'\n',encoding='utf-8')
paper=(D/'paper_draft.tex').read_text();supp=(D/'supplement.tex').read_text();tail=supp[supp.index(r'\section*{Supplementary information}'):supp.index(r'\FloatBarrier\begin{thebibliography}')]
(D/'paper_with_supplement.tex').write_text(paper.replace(r'\end{document}',r'\clearpage\setcounter{figure}{0}\setcounter{table}{0}\renewcommand{\thefigure}{S\arabic{figure}}\renewcommand{\thetable}{S\arabic{table}}'+'\n'+tail+'\n'+r'\end{document}'),encoding='utf-8')
save('feedback_record.json',{'affiliation':affiliation,'references_in_first_appearance_order':order,'reference_count':len(refs),'pending_author_information':['thickness metrology','bonded-layer washing protocol','data release authorization','author contributions','funding','competing interests'],'source_documents':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [OLD/'paper_source.json',OLD/'supplement_source.json',OLD/'references.json']}})
print('Feedback sources saved:',D)
