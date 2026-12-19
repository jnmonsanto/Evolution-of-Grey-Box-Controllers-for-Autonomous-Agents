"""Build the two original TikZ charts using the published measurements."""
import argparse
import math
from pathlib import Path
import subprocess

from records import read, report, routes

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True, help="New folder for PDFs and TeX")
out = parser.parse_args().output.resolve()
report(out)
data = read("training-xy.json")
results = read("validation.json")

preamble=r"""\documentclass[tikz,border=1pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{helvet}
\definecolor{ink}{HTML}{173651}
\definecolor{blue}{HTML}{2767A0}
\definecolor{teal}{HTML}{007969}
\definecolor{orange}{HTML}{BE481A}
\definecolor{grid}{HTML}{CFDCE5}
\begin{document}
\begin{tikzpicture}[x=1mm,y=1mm,text=ink,font=\sffamily\fontsize{8.5}{10}\selectfont,every node/.style={inner sep=.3mm}]
"""
lines=[]
def emit(s): lines.append(s)
def label(x,y,t,opt=''):
    emit(rf'\node[{opt}] at ({x},{y}) {{{t}}};')
def line(x,y,u,v,s='grid'):
    emit(rf'\draw[{s}] ({x},{y})--({u},{v});')
def build(name):
    (out/(name+'.tex')).write_text(preamble+'\n'.join(lines)+r"""
\end{tikzpicture}
\end{document}
""")
    subprocess.run(['pdflatex','-interaction=batchmode','-halt-on-error',name+'.tex'],cwd=out,check=True)
    lines.clear()
def x(n):return 10+136*n/1024
def y(m):return 9+2.55*m
for m in range(0,13,3):
    line(10,y(m),146,y(m))
    label(8,y(m),m,'anchor=east')
label(1,25,'Distance (m)','rotate=90')
for n in [0,216,512,816,1024]:
    line(x(n),9,x(n),7.8,'ink')
    label(x(n),5.4,n)
label(78,1,'Training action')
for n in [512,1024]:
    line(x(n),9,x(n),40,'densely dashed,ink')
    label(x(n)-1,37.5,'Update '+str(n//512),'anchor=east,fill=white')
start=0
for episode,colour,end in zip(routes(),['blue','teal','blue'],['Clearance stop','Timeout','Budget reached']):
    k=episode['episode']
    group=[d for d in data if d[0]==k]
    pts=[(x(i),y(math.dist(d[1:],episode['route'][-1][:2]))) for i,d in enumerate(group,start+1)]
    emit(r'\draw[line width=1.1pt,'+colour+'] '+'--'.join(f'({a:.3f},{b:.3f})' for a,b in pts)+';')
    stop=start+len(group)
    label(x((start+stop)/2),44,rf'\textbf{{Episode {k}}}','text='+colour)
    if start:line(x(start),9,x(start),45,'grid,dotted,thick')
    a,b=pts[-1]
    emit(rf'\fill[{colour}] ({a},{b}) circle (1.1mm);')
    label(a-1 if k!=2 else a-2,b-4 if k!=2 else b+1,end,'anchor=east,text='+colour)
    start=stop
build('native-fit')
label(0,47,r'\textbf{(a) Linked rounds}','anchor=west')
label(52,47,r'\textbf{(b) Separate starts}','anchor=west')
line(49,4,49,49)
for t in range(0,61,15):
    h=10+t/2
    for a,b in [(8,46),(59,149)]:line(a,h,b,h)
    for a in [7,58]:label(a,h,t,'anchor=east')
label(1,26,'Time (s)','rotate=90')
for mode,x0,width in [('linked',8,38),('independent',59,90)]:
    group=results[mode]
    step=width/len(group)
    for i,t in enumerate(group):
        assert not t['contact'] and t['clearance_breach'] != (t['outcome']=='timeout')
        assert abs(t['time_s']-t['actions']/10)<1e-6
        h=10+t['time_s']/2
        a=x0+step*(i+.5)
        c='teal' if t['clearance_breach'] else 'orange'
        emit(rf'\fill[{c}] ({a-step*.34},10) rectangle ({a+step*.34},{h});')
        if mode=='linked':
            label(a,h+2.6,f"{t['time_s']:.1f}")
        if mode=='linked' or i%2==0:label(a,6.6,i+1)
label(27,1.8,'Round')
label(104,1.8,'Leg')
for a,c,t in [(101,'teal','Clearance stop'),(131,'orange','Timeout')]:
    emit(rf'\fill[{c}] ({a},45.8) rectangle ({a+2.4},48.2);')
    label(a+3.3,47,t,'anchor=west')
build('native-validation')
