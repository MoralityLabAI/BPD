from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import numpy as np
ROOT=Path(__file__).resolve().parent
F=ROOT/'figures'; F.mkdir(exist_ok=True)
NAVY='#19324b'; TEAL='#007d82'; PALE='#e9f5f4'; GOLD='#b97b27'; TAN='#fff3db'; BLUE='#4075ad'; GRAY='#657483'; LIGHT='#edf1f6'; RED='#b24a48'; GREEN='#357a53'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':NAVY,'text.color':NAVY,'xtick.color':GRAY,'ytick.color':GRAY,'axes.titlecolor':NAVY,'axes.edgecolor':'#c8d0d9','figure.facecolor':'white','savefig.facecolor':'white'})
def canvas(w,h):
    f,a=plt.subplots(figsize=(w,h));a.set_xlim(0,1);a.set_ylim(0,1);a.axis('off');f.subplots_adjust(left=.025,right=.975,bottom=.03,top=.97);return f,a
def box(a,x,y,w,h,txt,fc=LIGHT,ec=NAVY,fs=10,weight='normal'):
    a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.009,rounding_size=0.02',fc=fc,ec=ec,lw=1.2));a.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=fs,weight=weight)
def arrow(a,x,y,X,Y,color=GRAY,rad=0,style='-|>',lw=1.4):
    a.add_patch(FancyArrowPatch((x,y),(X,Y),connectionstyle=f'arc3,rad={rad}',arrowstyle=style,mutation_scale=12,lw=lw,color=color))
def label(a,x,y,s,fs=9,color=GRAY,ha='center'):
    a.text(x,y,s,fontsize=fs,color=color,ha=ha,va='center')
def save(f,n):
    f.savefig(F/f'fig{n}.png',dpi=220,bbox_inches='tight',pad_inches=.09);plt.close(f)
# 1: Physical weights vs execution trace
f,a=canvas(7.4,2.8)
box(a,.31,.72,.38,.20,'Shared physical matrix $W_m$\n' + r'$\sum_c u_c v_c^\top + E_m$',PALE,TEAL,12,'bold')
xs=[.07,.34,.61]; labels=['Visit 1','Visit 2','Visit 3']
for j,x in enumerate(xs):
    box(a,x,.29,.23,.23,labels[j]+'\n'+rf'$w_{{c,{j+1}}}=u_c(v_c^\top z_{{{j+1}}})$',LIGHT,BLUE,10)
    arrow(a,.5,.71,x+.115,.53,TEAL)
    label(a,x+.115,.19,rf'state $h_{{{j+1}}}$',10)
    if j<2: arrow(a,x+.235,.405,x+.265,.405,BLUE)
arrow(a,.845,.405,.94,.405,BLUE);label(a,.943,.31,'readout',8)
label(a,.5,.07,'Same factors; different state, write magnitude, and downstream effect.',10)
save(f,1)
# 2: BPD training cycle
f,a=canvas(7.4,3.05)
items=[(.03,.60,'1  Fit-only atlas\nCapture component writes',PALE,TEAL),(.36,.60,'2  Causal audit\nAblate / restore / sham',LIGHT,BLUE),(.69,.60,'3  Choose credit\nFreeze visit and basis',TAN,GOLD),(.69,.16,'4  Train student\nTask + guided loss',PALE,TEAL),(.36,.16,'5  Fresh evaluation\nRecovery / corruption',LIGHT,BLUE),(.03,.16,'6  Next checkpoint\nRecord and re-fit',LIGHT,GRAY)]
for x,y,t,fc,ec in items:box(a,x,y,.27,.23,t,fc,ec,9.5)
for x in [.30,.63]:arrow(a,x+.005,.715,x+.055,.715)
arrow(a,.825,.59,.825,.40);arrow(a,.685,.275,.64,.275);arrow(a,.355,.275,.31,.275);arrow(a,.165,.40,.165,.59,TEAL)
label(a,.5,.94,'Training and validation roots select guidance; fresh roots score it.',10)
label(a,.5,.065,'Confirmation remains sealed until separately authorized.',9)
save(f,2)
# 3: grouped bars measured HB02
f,a=plt.subplots(figsize=(7.1,3.15));names=['Standard\nsupervised','Shuffled\ncredit','Recurrent\ncredit','Matched-compute\nunguided','BPD-guided\nauxiliary'];p=[85.85,86.28,86.94,87.50,89.63];q=[58.77,58.44,81.57,83.14,88.56];x=np.arange(5);b1=a.bar(x-.18,p,.36,label='Preference revision',color=BLUE);b2=a.bar(x+.18,q,.36,label='Auxiliary reasoning',color=TEAL);a.set_ylim(0,108);a.set_ylabel('Accuracy (%)');a.set_xticks(x,names,fontsize=8.4);a.set_yticks(np.arange(0,101,20));a.grid(axis='y',alpha=.20);a.set_axisbelow(True);a.legend(loc='upper left',ncols=2,frameon=False,fontsize=8.5);a.bar_label(b1,fmt='%.1f',padding=2,fontsize=8);a.bar_label(b2,fmt='%.1f',padding=2,fontsize=8);f.tight_layout();save(f,3)
# 4: scatter, avoid label overlap with explicit callouts
f,a=plt.subplots(figsize=(7.1,3.5));data=[('Sequential LoRA',.3792,.6935,GRAY),('Orthogonal gradient',.4033,.7073,GRAY),('Modular adapters',.3492,.7079,GRAY),('Final-visit BPD',.0692,.8246,BLUE),('Random all visits',.0733,.8423,GOLD),('Trajectory + KL',.0008,.8504,TEAL),('Labeled replay',.0,.9950,GREEN)];offs=[(-8,-19),(-5,12),(-7,13),(20,-16),(19,9),(14,-4),(12,0)]
for (n,forg,score,c),(dx,dy) in zip(data,offs):
    a.scatter(forg,score,s=63,color=c,zorder=3,edgecolor='white',linewidth=.7);a.annotate(n,(forg,score),xytext=(dx,dy),textcoords='offset points',ha='right' if dx<0 else 'left',va='center',fontsize=8.6,color=NAVY)
a.set_xlim(-.018,.45);a.set_ylim(.65,1.025);a.set_xlabel('Task-A forgetting (lower is better)');a.set_ylabel('Joint score');a.grid(alpha=.22);f.tight_layout();save(f,4)
# 5: architecture diagram, width proportional-ish but labels clear
f,a=canvas(7.4,3.8)
rows=[('Inkling-2-Mini',.73,['P6','C12','C12','C12','D6'],[LIGHT,PALE,PALE,PALE,LIGHT],['Prelude','Same physical core ×3','Coda']),('Basil-1B',.43,['P2','C5','C5','C5','C5','D7'],[LIGHT,PALE,PALE,PALE,PALE,LIGHT],['One denoising pass; repeat entire schedule']),('DG Aleph-1B (design)',.13,['P1','A5','B5','A5','B5','Y2','D1'],[LIGHT,PALE,TAN,PALE,TAN,'#eae8fa',LIGHT],['Alternating typed groups; separate answer depth'])]
for name,y,blocks,cols,notes in rows:
    label(a,.02,y+.135,name,10,NAVY,'left');x0=.02;step=.119 if len(blocks)==7 else .119
    for j,(t,c) in enumerate(zip(blocks,cols)):
        x=x0+j*step;box(a,x,y,.097,.10,t,c,TEAL if c==PALE else GOLD if c==TAN else BLUE if c=='#eae8fa' else GRAY,10,'bold');
        if j+1<len(blocks):arrow(a,x+.098,y+.05,x+.118,y+.05,GRAY,lw=1)
    if len(blocks)==5: label(a,.985,y+.05,'48 blocks/token',9,GRAY,'right')
    if len(blocks)==6: label(a,.985,y+.05,'29 blocks/pass',9,GRAY,'right')
    if len(blocks)==7: label(a,.985,y+.05,'24 blocks/token',9,GRAY,'right')
    label(a,.02,y-.045,notes[-1] if len(notes)==1 else 'Repeated core; same physical weights at each visit',8.6,GRAY,'left')
# Basil outer recurrence marker
arrow(a,.712,.425,.025,.425,GOLD,rad=-.10,style='-|>',lw=1.1)
save(f,5)
# 6: DG internal and external loop
f,a=canvas(7.4,3.6)
box(a,.035,.66,.26,.20,'Typed research state\nBudget + evidence',LIGHT,BLUE,10)
box(a,.37,.66,.26,.20,'Compact driver\nP  (A B)ʳ  Yˢ  D',PALE,TEAL,10)
box(a,.705,.66,.26,.20,'Proposed action\nTyped tool request',TAN,GOLD,10)
arrow(a,.295,.76,.365,.76);arrow(a,.63,.76,.70,.76)
box(a,.705,.30,.26,.20,'Beast boundary\nGrant / scope / revoke',TAN,GOLD,10)
box(a,.37,.30,.26,.20,'Worker + verifier\nIndependent receipt',LIGHT,BLUE,10)
box(a,.035,.30,.26,.20,'State update\nVerified outcome',LIGHT,BLUE,10)
arrow(a,.835,.655,.835,.51,GOLD);arrow(a,.70,.40,.635,.40);arrow(a,.365,.40,.30,.40);arrow(a,.165,.51,.165,.655,BLUE)
box(a,.37,.055,.26,.125,'Training custody\nAdmit eligible examples',PALE,TEAL,9)
arrow(a,.5,.30,.5,.19,TEAL);arrow(a,.37,.115,.30,.115,TEAL);label(a,.18,.115,'offline training',9,TEAL)
label(a,.5,.955,'Model recurrence is inside the outer research and verification loop.',10)
save(f,6)
