"""Render one structured manuscript to Markdown, LaTeX and a paginated review PDF.
The PDF uses Matplotlib because no TeX engine is present; it is not a TeX compilation.
"""
import json,re,textwrap,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextToPath
from PIL import Image
# Rendering is deliberately isolated from training/model modules.
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,obj):Path(p).write_text(json.dumps(obj,indent=2)+'\n',encoding='utf-8')
P=ROOT/'publication_2026';D=P/'manuscript';catalog=json.loads((P/'stage_06/evidence_catalog.json').read_text(encoding='utf-8'));figures={x['id']:x for x in catalog['figures']};tables={x['id']:x for x in catalog['tables']};refs=json.loads((D/'references.json').read_text(encoding='utf-8'));numbers={r['key']:i+1 for i,r in enumerate(refs)}
plt.rcParams.update({'font.family':'DejaVu Serif','mathtext.fontset':'dejavuserif','pdf.fonttype':42})
def cite(s,tex=False):
 def repl(m):
  keys=[k.strip().lstrip('@') for k in m.group(1).split(';')];assert all(k in numbers for k in keys)
  return r'\cite{'+','.join(keys)+'}' if tex else '['+', '.join(str(numbers[k]) for k in keys)+']'
 return re.sub(r'\[(@[^\]]+)\]',repl,s)
def esc(s):
 for a,b in [('&',r'\&'),('%',r'\%'),('_',r'\_'),('#',r'\#')]:s=s.replace(a,b)
 return s
measurer=TextToPath();fontcache={}
def width(s,size=11,bold=False):
 key=(size,bold)
 if key not in fontcache:fontcache[key]=FontProperties(family='DejaVu Serif',size=size,weight='bold' if bold else 'normal')
 return measurer.get_text_width_height_descent(s,fontcache[key],ismath=False)[0]
def wrap(s,maxwidth,size=11,bold=False):
 result=[]
 for raw in s.split('\n'):
  line=''
  for word in raw.split():
   if width((line+' '+word).strip(),size,bold)<=maxwidth:line=(line+' '+word).strip()
   else:
    if line:result.append(line)
    if width(word,size,bold)>maxwidth:
     piece=''
     for char in word:
      if width(piece+char,size,bold)>maxwidth:result.append(piece);piece=''
      piece+=char
     line=piece
    else:line=word
  result.append(line)
 return result
class ReviewPDF:
 def __init__(self,path):
  self.path=path;self.pdf=PdfPages(path,metadata={'Title':path.stem,'Author':'Draft prepared by Alexander Adams; authorship pending','Subject':'PI review draft; generated from structured source'});self.page=0;self.fig=None;self.preview=D/'review_pages'/path.stem;self.preview.mkdir(parents=True,exist_ok=True);self.layout=[];self.newpage()
 def newpage(self):
  if self.fig is not None:self.finishpage()
  self.page+=1;self.fig=plt.figure(figsize=(8.5,11),facecolor='white');self.y=733
  self.draw('PDMS thickness prediction | PI review draft',54,760,8,color='#666666');self.draw(str(self.page),552,33,9,ha='right')
 def draw(self,text,x,y,size=11,bold=False,**kw):return self.fig.text(x/612,y/792,text,fontsize=size,va='top',fontweight='bold' if bold else 'normal',**kw)
 def finishpage(self):
  self.pdf.savefig(self.fig);self.fig.savefig(self.preview/f'page_{self.page:02d}.png',dpi=100);plt.close(self.fig)
 def ensure(self,space):
  if self.y-space<54:self.newpage()
 def text(self,s,size=11,bold=False,after=9):
  lines=wrap(cite(s),504,size,bold);leading=size*1.34
  for line in lines:self.ensure(leading);self.draw(line,54,self.y,size,bold);self.y-=leading
  self.y-=after
 def heading(self,s):self.ensure(60);self.y-=8;self.text(s,12,True,after=9)
 def equation(self,b,n):
  self.ensure(100);self.y-=7;tex='$'+b['latex']+'$';artist=self.draw(tex,306,self.y,12,ha='center');self.fig.canvas.draw();extent=artist.get_window_extent(self.fig.canvas.get_renderer());w=extent.width/self.fig.dpi*72
  if w>465:artist.set_fontsize(12*465/w)
  self.draw(f'({n})',558,self.y,10,ha='right');self.y-=51;self.text(b['description'],9,after=12)
 def figure(self,key):
  f=figures[key];img=Image.open(P/f['png']);ratio=img.height/img.width;lines=wrap(f['caption'],504,9);capheight=len(lines)*12+10;fh=min(504*ratio,600-capheight);need=fh+capheight+15
  self.ensure(need);self.y-=7;ax=self.fig.add_axes([54/612,(self.y-fh)/792,504/612,fh/792]);ax.imshow(img);ax.axis('off');self.y-=fh+9;self.text(f['caption'],9,after=15);self.layout.append({'type':'figure','id':key,'page':self.page})
 def table(self,key):
  t=tables[key];df=pd.read_csv(P/t['csv']);data=[[f'{x:.4g}' if isinstance(x,float) else str(x) for x in row] for row in df.itertuples(index=False,name=None)];heads=list(df.columns);size=8.2
  pref=np.array([min(170,max(45,max([width(str(heads[j]),size,True)]+[width(r[j],size) for r in data])+12)) for j in range(len(heads))]);widths=pref/pref.sum()*504
  def cells(row,bold=False):return [wrap(str(x),w-10,size,bold) for x,w in zip(row,widths)]
  def rowdraw(row,bold=False):
   lines=cells(row,bold);height=max(map(len,lines))*11.4+8;self.ensure(height);x=54
   if bold:self.fig.patches.append(plt.Rectangle((54/612,(self.y-height+4)/792),504/612,height/792,color='#eeeeee',transform=self.fig.transFigure,zorder=-1))
   for w,ls in zip(widths,lines):
    for k,line in enumerate(ls):self.draw(line,x+4,self.y-3-k*11.4,size,bold)
    x+=w
   self.y-=height
  total_height=sum(max(map(len,cells(row)))*11.4+8 for row in data)+max(map(len,cells(heads,True)))*11.4+len(wrap(t['caption'],504,9))*12+45
  self.ensure(min(total_height,620));self.text(t['title'],10,True,after=6);rowdraw(heads,True)
  for row in data:
   height=max(map(len,cells(row)))*11.4+8
   if self.y-height<80:self.newpage();self.text(t['title']+' (continued)',10,True,after=6);rowdraw(heads,True)
   rowdraw(row)
  self.y-=5;self.text(t['caption'],9,after=16);self.layout.append({'type':'table','id':key,'page':self.page})
 def close(self):self.finishpage();self.pdf.close();return self.page

def render(name):
 doc=json.loads((D/f'{name}_source.json').read_text(encoding='utf-8'));stem='paper_draft' if name=='paper' else 'supplement';pdf=ReviewPDF(D/f'{stem}.pdf');pdf.text(doc['title'],17,True,after=16);pdf.text(doc['subtitle'],9,after=18)
 md=['# '+doc['title'],doc['subtitle']]
 tex=[r'\documentclass[11pt]{article}',r'\usepackage[margin=1in]{geometry}',r'\usepackage[T1]{fontenc}',r'\usepackage{amsmath,amssymb,graphicx,booktabs,array,tabularx,longtable}',r'\usepackage[hidelinks]{hyperref}',r'\setlength{\parskip}{0.5em}',r'\title{'+esc(doc['title'])+'}',r'\author{Draft prepared by Alexander Adams\\Authorship pending PI confirmation}',r'\date{November 28, 2026}',r'\begin{document}',r'\maketitle']
 if name=='supplement':tex.insert(-1,r'\renewcommand{\thefigure}{S\arabic{figure}}\renewcommand{\thetable}{S\arabic{table}}')
 eqnum=0
 for b in doc['blocks']:
  typ=b['type']
  if typ=='heading':pdf.heading(b['text']);md.append('## '+b['text']);tex.append(r'\section*{'+esc(b['text'])+'}')
  elif typ=='paragraph':pdf.text(b['text']);md.append(cite(b['text']));tex.append(cite(esc(b['text']),True)+'\n')
  elif typ=='equation':
   eqnum+=1;pdf.equation(b,eqnum);md.append('$$\n'+b['latex']+r'\tag{'+str(eqnum)+'}\n$$\n\n'+b['description']);tex.append(r'\begin{equation}\label{'+b['id']+'}\n'+b['latex']+'\n'+r'\end{equation}'+'\n'+esc(b['description']))
  elif typ=='figure':
   pdf.figure(b['id']);f=figures[b['id']];md.append(f"![{f['title']}](../{f['png']})\n\n{f['caption']}");tex.append(r'\begin{figure}[htbp]\centering'+'\n'+r'\includegraphics[width=\linewidth,height=.78\textheight,keepaspectratio]{../'+f['pdf']+'}\n'+r'\caption{'+esc(re.sub(r'^Figure \w+\. ','',f['caption']))+r'}\label{'+f['id']+'}\n'+r'\end{figure}')
  elif typ=='table':
   pdf.table(b['id']);t=tables[b['id']];md.append((P/'tables'/f"{b['id']}.md").read_text(encoding='utf-8').replace('# ','### ',1));df=pd.read_csv(P/t['csv']);cols=len(df.columns)
   # Wrapped tabularx columns avoid the tiny-font resize-to-fit failure mode.
   tex.append(r'\begin{table}[htbp]\centering\small'+'\n'+r'\caption{'+esc(re.sub(r'^Table \w+\. ','',t['title'])+'. '+t['caption'])+r'}\label{'+t['id']+'}\n'+r'\begin{tabularx}{\linewidth}{'+('>{\\raggedright\\arraybackslash}X'*cols)+'}\n'+r'\toprule'+'\n'+' & '.join(esc(str(x)) for x in df.columns)+r' \\ \midrule'+'\n'+'\n'.join(' & '.join(esc(f'{x:.4g}' if isinstance(x,float) else str(x)) for x in row)+r' \\' for row in df.itertuples(index=False,name=None))+'\n'+r'\bottomrule\end{tabularx}\end{table}')
 # Use the same reference numbering in both documents, even where a supplement refers back to main text.
 pdf.heading('References');md.append('## References');tex.append(r'\clearpage\begin{thebibliography}{99}')
 for i,r in enumerate(refs,1):
  ref=f"[{i}] {r['authors']}. {r['title']}. {r['publication']}.";url='https://doi.org/'+r['doi'] if r['doi'] else r['url'];pdf.ensure(len(wrap(ref+' '+url,504,9))*12.1+10);pdf.text(ref+' '+url,9,after=8);md.append(ref+' '+url);tex.append(r'\bibitem{'+r['key']+'} '+esc(ref.split('] ',1)[1])+r' \url{'+url+'}')
 tex.append(r'\end{thebibliography}\end{document}');pages=pdf.close();(D/f'{stem}.md').write_text('\n\n'.join(md)+'\n',encoding='utf-8');(D/f'{stem}.tex').write_text('\n\n'.join(tex)+'\n',encoding='utf-8');return {'document':stem,'pages':pages,'layout':pdf.layout,'equations':eqnum}
if __name__=='__main__':
 results=[render('paper'),render('supplement')]
 bib=[]
 for r in refs:
  bib_author=r['authors'].replace(', and ', ' and ').replace(', ', ' and ').replace(' et al.', ' and others')
  bib.append('@misc{'+r['key']+',\n  author = {'+bib_author+'},\n  title = {{'+r['title']+'}},\n  howpublished = {'+r['publication']+'},\n  url = {'+r['url']+'}'+(',\n  doi = {'+r['doi']+'}' if r['doi'] else '')+'\n}')
 (D/'references.bib').write_text('\n\n'.join(bib)+'\n',encoding='utf-8');dump(D/'build_record.json',{'renderer':'Matplotlib PdfPages; review PDF, not TeX compilation','reason':'No TeX engine found on PATH; optional PDF library installation blocked by environment. No security settings changed.','documents':results,'sources':{p.relative_to(ROOT).as_posix():sha(p) for p in [D/'paper_source.json',D/'supplement_source.json',D/'references.json',Path(__file__)]}});print(results)
