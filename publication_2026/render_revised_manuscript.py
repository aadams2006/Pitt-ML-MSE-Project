"""Offline, Times-set PDF fallback for the revised conference-style manuscript."""
import json,re
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties,fontManager
from matplotlib.textpath import TextToPath
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'publication_2026/manuscript_revision_20261129'
for name in ['times.ttf','timesbd.ttf','timesi.ttf','timesbi.ttf']:
    fontManager.addfont('C:/Windows/Fonts/'+name)
plt.rcParams.update({'font.family':'Times New Roman','mathtext.fontset':'stix','pdf.fonttype':42})
cat=json.loads((D/'evidence_catalog.json').read_text());refs=json.loads((D/'references.json').read_text())
figs={x['id']:x for x in cat['figures']};tabs={x['id']:x for x in cat['tables']}
numbers={x['key']:i+1 for i,x in enumerate(refs)}
measure=TextToPath()
@lru_cache(maxsize=100000)
def width(s,size=10,bold=False):
    return measure.get_text_width_height_descent(s,FontProperties(family='Times New Roman',size=size,weight='bold' if bold else 'normal'),ismath=False)[0]
def wrap(s,w,size=10,bold=False):
    out=[];line=''
    for word in s.split():
        trial=(line+' '+word).strip()
        if width(trial,size,bold)>w and line:out.append(line);line=word
        else:line=trial
        if width(line,size,bold)>w:
            cut=''
            for ch in line:
                if width(cut+ch,size,bold)>w:out.append(cut);cut=''
                cut+=ch
            line=cut
    if line:out.append(line)
    return out
def cite(s):return re.sub(r'\[(@[^\]]+)\]',lambda m:'['+', '.join(str(numbers[k.strip().lstrip('@')]) for k in m[1].split(';'))+']',s)

class Paper:
    def __init__(self,stem,title):
        self.pdf=PdfPages(D/f'{stem}.pdf',metadata={'Title':title,'Author':'Alexander Adams','Subject':'Research manuscript draft; authorship pending review'})
        self.stem=stem;self.preview=D/'review_pages'/stem;self.preview.mkdir(parents=True,exist_ok=True)
        self.page=0;self.fig=None;self.layout=[];self.newpage()
    def draw(self,s,x,y,size=10,bold=False,**kw):
        return self.fig.text(x/612,y/792,s,fontsize=size,fontweight='bold' if bold else 'normal',va='top',**kw)
    def line(self,y,lw=1,x=108,w=396):
        self.fig.lines.append(plt.Line2D([x/612,(x+w)/612],[y/792,y/792],transform=self.fig.transFigure,color='black',linewidth=lw))
    def finish(self):
        self.pdf.savefig(self.fig);self.fig.savefig(self.preview/f'page_{self.page:02}.png',dpi=120);plt.close(self.fig)
    def newpage(self):
        if self.fig is not None:self.finish()
        self.page+=1;self.fig=plt.figure(figsize=(8.5,11),facecolor='white');self.y=720
        self.draw(str(self.page),306,43,9,ha='center')
    def ensure(self,h):
        if self.y-h<72:self.newpage()
    def text(self,s,size=10,bold=False,after=5.5,x=108,w=396,justify=True):
        lines=wrap(cite(s),w,size,bold);lead=size*1.1
        if len(lines)>1:self.ensure(2*lead)
        for i,line in enumerate(lines):
            if len(lines)-i==2:self.ensure(2*lead)
            self.ensure(lead)
            words=line.split();gap=(w-sum(width(word,size,bold) for word in words))/(len(words)-1) if len(words)>1 else 0
            if justify and i<len(lines)-1 and len(words)>1 and gap<width(' ',size)*3:
                xx=x
                for word in words:self.draw(word,xx,self.y,size,bold);xx+=width(word,size,bold)+gap
            else:self.draw(line,x,self.y,size,bold)
            self.y-=lead
        self.y-=after
    def heading(self,s):
        size=10 if re.match(r'^\d+\.\d+\.',s) else 12
        self.ensure(55);self.y-=9;self.text(s,size,True,after=5.5,justify=False)
    def title(self,s):
        self.line(self.y,4);self.y-=17
        for line in wrap(s,396,17,True):self.draw(line,306,self.y,17,True,ha='center');self.y-=19
        self.y-=10;self.line(self.y,1);self.y-=18
        self.draw('Alexander Adams',306,self.y,10,True,ha='center');self.y-=13
        self.draw('University of Pittsburgh',306,self.y,10,ha='center');self.y-=28
    def equation(self,b,n):
        self.ensure(77);a=self.draw('$'+b['latex']+'$',299,self.y-3,11,ha='center');self.fig.canvas.draw()
        wid=a.get_window_extent(self.fig.canvas.get_renderer()).width/self.fig.dpi*72
        if wid>355:a.set_fontsize(11*355/wid)
        self.draw(f'({n})',504,self.y-3,10,ha='right');self.y-=40
        self.text(b['description'],9,after=8)
    def figure(self,key):
        o=figs[key];im=Image.open(D/o['png']);caption=o['title'].split('. ',1)[0]+'. '+o['caption'];ch=len(wrap(caption,396,9))*9.9+12
        h=min(396*im.height/im.width,550-ch);self.ensure(h+ch+18)
        ax=self.fig.add_axes([108/612,(self.y-h)/792,396/612,h/792]);ax.imshow(im);ax.axis('off');self.y-=h+8
        self.text(caption,9,after=12);self.layout.append({'type':'figure','id':key,'page':self.page})
    def table(self,key):
        o=tabs[key];df=pd.read_csv(D/o['csv']);rows=[[f'{x:.4g}' if isinstance(x,float) else str(x) for x in row] for row in df.itertuples(index=False,name=None)]
        heads=list(df.columns);size=8
        pref=np.array([min(135,max(38,max(width(str(r[j]),size) for r in [heads]+rows)+8)) for j in range(len(heads))]);ww=pref/pref.sum()*396
        def cells(row):return [wrap(str(x),w-6,size) for x,w in zip(row,ww)]
        def height(row):return max(map(len,cells(row)))*9+5
        cap=o['title']+'. '+o['caption'];total=len(wrap(cap,396,9))*9.9+sum(height(r) for r in rows+[heads])+25
        self.ensure(min(total,620));self.text(cap,9,after=7);self.line(self.y,.8);self.y-=4
        def rowdraw(row,bold=False):
            x=108
            for w,lines in zip(ww,cells(row)):
                for k,line in enumerate(lines):self.draw(line,x+2,self.y-k*9,size,bold)
                x+=w
            self.y-=height(row)
        rowdraw(heads,True);self.line(self.y,.5);self.y-=3
        for row in rows:
            if self.y-height(row)<78:
                self.newpage();self.text(o['title']+' (continued)',9,True);rowdraw(heads,True)
            rowdraw(row)
        self.line(self.y,.8);self.y-=13;self.layout.append({'type':'table','id':key,'page':self.page})
    def close(self):self.finish();self.pdf.close()

build=[]
for source,stem in [('paper','paper_draft'),('supplement','supplement')]:
    doc=json.loads((D/f'{source}_source.json').read_text());p=Paper(stem,doc['title']);p.title(doc['title']);eq=0;abstract=False
    for b in doc['blocks']:
        typ=b['type']
        if typ=='heading':
            if b['text']=='Abstract':p.draw('Abstract',306,p.y,12,True,ha='center');p.y-=19;abstract=True
            else:p.heading(b['text'])
        elif typ=='paragraph':
            p.text(b['text'],x=144 if abstract else 108,w=324 if abstract else 396)
            if abstract:p.y-=10;abstract=False
        elif typ=='equation':eq+=1;p.equation(b,eq)
        elif typ=='figure':p.figure(b['id'])
        elif typ=='table':p.table(b['id'])
    p.heading('References')
    for i,r in enumerate(refs,1):
        s=f"[{i}] {r['authors']}. {r['title']}. {r['publication']}. {r['url']}"
        p.ensure(len(wrap(s,396,9))*9.9+5);p.text(s,9,after=5)
    p.close();build.append({'document':stem,'pages':p.page,'equations':eq,'layout':p.layout})
(D/'build_record.json').write_text(json.dumps({'renderer':'Offline Matplotlib PDF with embedded Times New Roman','layout':'NeurIPS-inspired 5.5 inch single column; 10/11 pt body; inset abstract; title rules; justified text','latex_compiled':False,'reason':'Automatic approval review blocked the attempted Tectonic build after an untrusted telemetry connection; no bypass attempted.','documents':build},indent=2)+'\n')
print(json.dumps(build,indent=2))
