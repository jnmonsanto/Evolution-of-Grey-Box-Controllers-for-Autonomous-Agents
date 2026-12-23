"""Build the four figures in section 4.6.4 from the saved action and sensor records."""
import argparse
import math
from pathlib import Path
import subprocess

from records import read, report, routes, training_steps

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True, help="New folder for PDFs and TeX")
out = parser.parse_args().output.resolve()
# Validate the recorded data and write the numerical series before drawing the four thesis figures.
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
# Each figure gets a standalone TikZ source. Stop on a compiler error and clear the drawing buffer
# after a successful build.
def build(name):
    (out/(name+'.tex')).write_text(preamble+'\n'.join(lines)+r"""
\end{tikzpicture}
\end{document}
""")
    subprocess.run(['pdflatex','-interaction=batchmode','-halt-on-error',name+'.tex'],cwd=out,check=True)
    lines.clear()


def curve(pairs, style):
    emit(r'\draw[line join=round,'+style+'] '+'--'.join(f'({a:.3f},{b:.3f})' for a,b in pairs)+';')


def dot(a, b, colour, radius=1):
    emit(rf'\fill[{colour}] ({a},{b}) circle ({radius}mm);')


def box(a, b, c, d, colour):
    emit(rf'\fill[{colour}] ({a},{b}) rectangle ({c},{d});')


def x(n):
    return 13+133*n/1024


# Split at resets, not at optimisation steps.
steps = training_steps()
for m in range(0, 13, 3):
    y = 44+2.35*m
    line(13,y,146,y)
    label(11,y,m,'anchor=east')
for m in (-90,-60,-30,0,30):
    y = 30+.225*m
    line(13,y,146,y,'ink!55' if m == 0 else 'grid')
    label(11,y,m,'anchor=east')
label(1,58,'Distance (m)','rotate=90')
label(1,23,'Reward sum','rotate=90')
for n in [0,216,512,816,1024]:
    line(x(n),9,x(n),7.8,'ink')
    label(x(n),5.4,n)
label(78,1,'Training action')
# PPO updates use the global action count. Episode boundaries below restart the reward curve
# independently.
for n in [512,1024]:
    line(x(n),9,x(n),72.5,'densely dashed,ink')
    label(x(n)-1,45.8,'Update '+str(n//512),'anchor=east,fill=white')
start=0
for episode,colour,end in zip(routes(),['blue','teal','blue'],['Clearance stop','Timeout','Budget reached']):
    k=episode['episode']
    group=[r for r in steps if r['episode']==k]
    points=[]
    reward=[]
    total=0
    for i,r in enumerate(group,start+1):
        points.append((x(i),44+2.35*math.dist(r['pose'][:2],episode['route'][-1][:2])))
        total+=r['reward']
        reward.append((x(i),30+.225*total))
    for series in (points,reward):
        curve(series,'line width=1pt,'+colour)
        dot(*series[-1],colour)
    stop=start+len(group)
    label(x((start+stop)/2),77,rf'\textbf{{Episode {k}}}','text='+colour)
    if start:line(x(start),9,x(start),74,'grid,dotted,thick')
    a,b=points[-1]
    label(a-1,b-4.8 if k!=2 else b+1,end,'anchor=east,text='+colour)
    a,b=reward[-1]
    label(a-2,b-2 if k!=3 else b-7,rf'\textbf{{{total:.2f}}}','anchor=east,text='+colour)
    start=stop
build('ppo-recorded-fit')

label(0,47,r'\textbf{(a) Linked rounds}','anchor=west')
label(52,47,r'\textbf{(b) Separate starts}','anchor=west')
line(49,4,49,49)
for t in range(0,36,5):
    h=10+t*.86
    for a,b in [(8,46),(59,149)]:line(a,h,b,h)
    for a in [7,58]:label(a,h,t,'anchor=east')
label(1,26,'Time (s)','rotate=90')
# Keep linked rounds and independent starts on separate horizontal axes with the same vertical time
# scale.
for mode,x0,width in [('linked',8,38),('independent',59,90)]:
    group=results[mode]
    step=width/len(group)
    for i,t in enumerate(group):
        assert t['contact'] != t['clearance_breach'] and 0 < t['time_s'] < 35
        h=10+t['time_s']*.86
        a=x0+step*(i+.5)
        c='teal' if t['clearance_breach'] else 'orange'
        box(a-step*.34,10,a+step*.34,h,c)
        if mode=='linked':
            label(a,h+2.6,f"{t['time_s']:.1f}",'text='+c)
        if mode=='linked' or i%2==0:label(a,6.6,i+1)
label(27,1.8,'Round')
label(104,1.8,'Leg')
for a,c,t in [(101,'teal','Clearance stop'),(131,'orange','Contact')]:
    box(a,45.8,a+2.4,48.2,c)
    label(a+3.3,47,t,'anchor=west')
build('ppo-recorded-validation')

# Four maps at one scale, translated to fit, with the original world orientation.
cases=read("behaviour.json")
for i,(key,r) in enumerate(cases.items()):
    x0=38*i+1
    y0=9
    scale=4.8
    points=r['route']+r['xy']
    cx,cy=[(min(q)+max(q))/2 for q in zip(*points)]
    # Apply the same translation and scale to both trajectories so the gap between plan and driven
    # path remains meaningful.
    def project(p):
        return x0+17+(p[0]-cx)*scale,y0+26+(p[1]-cy)*scale
    box(x0,y0,x0+34,y0+52,'grid!20')
    for j in range(-3,4):
        a=x0+17+scale*j
        line(a,y0,a,y0+52,'grid!80,very thin')
    for j in range(-5,6):
        a=y0+26+scale*j
        line(x0,a,x0+34,a,'grid!80,very thin')
    curve([project(p) for p in r['route']],'ink!68,densely dashed,line width=.9pt')
    curve([project(p) for p in r['xy']],'blue,line width=1.35pt')
    a,b=project(r['goal'])
    box(a-1.1,b-1.1,a+1.1,b+1.1,'ink')
    a,b=project(r['xy'][0])
    emit(rf'\draw[fill=white,draw=blue,line width=.9pt] ({a},{b}) circle (1.1mm);')
    trial=results['independent'][int(key)-1]
    col='orange' if trial['contact'] else 'teal'
    dot(*project(r['xy'][-1]),col,1.18)
    label(x0+17,65,rf'\textbf{{Leg {key}}}')
    label(x0+17,5,('Contact' if trial['contact'] else 'Stop')+f" at {trial['time_s']:.1f} s",'text='+col)
line(2,73,11,73,'ink!68,densely dashed,line width=.9pt')
label(13,73,'Planned route','anchor=west')
line(43,73,52,73,'blue,line width=1.35pt')
label(54,73,'Driven path','anchor=west')
emit(r'\draw[blue,fill=white,line width=.9pt] (82,73) circle (1.1mm);')
label(85,73,'Start','anchor=west')
box(99,72,101,74,'ink')
label(103,73,'Target','anchor=west')
line(125,73,134.6,73,'ink,thick')
for a in [125,134.6]:line(a,72,a,74,'ink,thick')
label(137,73,'2 m','anchor=west')
build('ppo-recorded-routes')

# A grid cell in the exported data stores exactly five times the input intensity.
# Draw the raster with forward to the right, and positive lateral displacement up.
leg=cases['5']
for i,(action,grid) in enumerate(leg['grids'].items()):
    x0=5+51*i
    y0=44
    label(x0+20,88,rf"\textbf{{{int(action)/10:.1f} s}}")
    box(x0,y0,x0+40,y0+40,"ink")
    for value in range(1,6):
        cells=[f'({x0+.5*x},{y0+.5*y}) rectangle ++(.5,.5)'
               for y,row in enumerate(grid) for x,v in enumerate(row) if v==value]
        emit(r'\fill[white!'+str(value*17+10)+'!ink] '+' '.join(cells)+';')
    emit(rf'\fill[orange!65!yellow] ({x0+19.2},63.25)--({x0+21.05},64)--({x0+19.2},64.75)--cycle;')
label(4,39.5,'Return age','anchor=west')
for j in range(1,6):
    a=29+12*j
    box(a-1.6,38,a+1.6,41,'white!'+str(j*17+10)+'!ink')
    emit(rf'\draw[ink!60,very thin] ({a-1.6},38) rectangle ({a+1.6},41);')
    label(a+2.6,39.5,'now' if j==5 else f'{(5-j)/10:.1f} s','anchor=west')
label(147,39.5,r'Forward $\rightarrow$','anchor=east')
for y in [0,1,2,3]:
    line(13,8+y*7.7,146,8+y*7.7)
    label(11,8+y*7.7,y,'anchor=east')
label(1,19,'Clearance (m)','rotate=90')
def tx(s):
    return 13+s*133/17
for t in [0,5,10,12,15,17]:
    label(tx(t),5,t)
label(80,1,'Time on leg 5 (s)')
line(13,10.31,146,10.31,'orange,dashed,thick')
label(15,12.5,'30 cm threshold','anchor=west,text=orange')
points=[(tx((i+1)/10),8+7.7*c) for i,c in enumerate(leg['clearance'])]
curve(points,'blue,line width=1pt')
for j in [50,120,169]:
    a,b=points[j-1]
    line(a,b,a,33,'teal,densely dotted')
    dot(a,b,'teal',.75)
dot(*points[-1],'orange',1)
label(144,17,'Contact','text=orange,anchor=east')
build('ppo-recorded-lidar')
