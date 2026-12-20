"""Typeset the editable REPORT.md with ReportLab on Windows. No model dependencies."""
from pathlib import Path
import os
import re
from html import escape

from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics as fonts
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

HERE = Path(__file__).resolve().parent
W,H = A4
L,R = 44,W-44
U = R-L
NIGHT = "#112C3E"
INK = "#193648"
GRAY = "#435F6D"
MUTED = "#516B76"
SEA = "#00675F"
ICE = "#E6F3EF"
WHITE = "#FFFFFF"
CORAL = "#AA421F"
BLUE = "#275C88"
LINE = "#CEDCDB"
PALE = "#F1F6F5"
SUBJECTS = ("Research brief","Native loop","Transfer","Shared plan","Ablation","Experiment design","Evidence")
SOURCES = (
    "Horizon study  /  100 independent fits, 64 common worlds    +    Gym replay",
    "PianoKeyNeckTie  /  Native study and baseline  /  e111ec2",
    "BPD  /  Tracking, blind use, meter transfer and multi-direction studies",
    "Gym  /  Shared-plan replay  /  800 fixed-cue strata across 100 fits",
    "Gym  /  Equal-weight comparison and proposed agreement test",
    "Gym  /  DESIGN.md and PROTOCOL.md",
    "BPD  /  Horizon proof check, paths and results  /  4b513a3",
)
for name,file in (("Body","segoeui"),("Bold","segoeuib"),("Serif","georgia"),
                  ("Title","georgiab"),("Mono","consola")):
    fonts.registerFont(TTFont(name,str(Path(os.environ.get("WINDIR","C:/Windows"))/
                                       "Fonts"/(file+".ttf"))))
fonts.registerFontFamily("Body",normal="Body",bold="Bold")


def text(c,x,y,s,size,face="Body",color=INK,align="left"):
    c.setFont(face,size)
    c.setFillColor(HexColor(color))
    {"left":c.drawString,"right":c.drawRightString,"middle":c.drawCentredString}[align](x,H-y,s)


def line(c,x,y,x1,y1,col=LINE,lw=.6):
    c.setStrokeColor(HexColor(col))
    c.setLineWidth(lw)
    c.line(x,H-y,x1,H-y1)


def box(c,x,y,w,h,col):
    c.setFillColor(HexColor(col))
    c.rect(x,H-y-h,w,h,stroke=0,fill=1)


def dot(c,x,y,r,col):
    c.setFillColor(HexColor(col))
    c.circle(x,H-y,r,stroke=0,fill=1)


def paragraph(raw,face,size,lead,color,width):
    s = re.sub(r"\*\*(.+?)\*\*",r"<b>\1</b>",escape(raw))
    style = ParagraphStyle("report",fontName=face,fontSize=size,leading=lead,
                           textColor=HexColor(color),alignment=TA_LEFT,splitLongWords=0,
                           spaceShrinkage=0)
    p = Paragraph(s,style)
    h = p.wrap(width,1000)[1]
    for ln in p.blPara.lines:
        room = ln[0] if isinstance(ln,tuple) else ln.extraSpace
        if room<-.05:
            raise ValueError(raw)
    return p,h


def header(c,num):
    # A single set of shared weights, three distinct visits.
    for j in range(3):
        x = L+6+6.2*j
        c.setStrokeColor(HexColor([SEA,BLUE,NIGHT][j]))
        c.setLineWidth(1.2)
        c.ellipse(x-5.5,H-42,x+5.5,H-29,fill=0,stroke=1)
    text(c,L+33,39,"BPD   /   "+SUBJECTS[num-1].upper(),9.4,"Bold",NIGHT)
    text(c,R,39,"20 DEC 2026     /     LOCAL RESEARCH",9,"Mono",GRAY,"right")
    line(c,L,52,R,52,NIGHT,1.1)
    line(c,L,H-46,R,H-46)
    text(c,L,H-28,SOURCES[num-1],8.2,"Body",MUTED)
    text(c,R,H-28,f"{num:02}   /   07",9,"Mono",SEA,"right")


def grid(c,y,num,rows):
    widths = {1:[.216,.28,.261,.243],2:[.342,.188,.239,.231],3:[.297,.418,.285],
              5:[.267,.244,.244,.245],6:[.252,.748],7:[.36,.31,.33]}[num]
    widths = [w*U for w in widths]
    height = {1:37,2:29,3:26,5:30,6:24,7:25}[num]
    if not c:
        return height*(len(rows)-1)+26
    for j,row in enumerate(rows):
        dy = height if j else 26
        box(c,L,y,U,dy,NIGHT if not j else ICE if num==1 and j==3 else PALE if j%2 else WHITE)
        x=L
        for i,(s,w) in enumerate(zip(row,widths,strict=True)):
            col = WHITE if not j else SEA if not i else INK
            face = "Bold" if j==0 or not i else "Body"
            if num==1 and i and j:
                col = (NIGHT,SEA,BLUE,CORAL)[i]
                box(c,x+8,y+26,w-16,3,"#DCE6E6")
                box(c,x+8,y+26,(w-16)*float(s.rstrip("%"))/100,3,col)
                text(c,x+8,y+20,s,13,"Bold",col)
            else:
                right = (num==3 and i==2) or (num not in (1,3,6) and i>0)
                size = 9.3 if not j else 10.4 if num!=3 else 9.9
                if fonts.stringWidth(s,face,size)>w-14:
                    raise ValueError((num,w,s))
                text(c,x+w-8 if right else x+8,y+dy*.5+3.5,s,size,face,col,
                     "right" if right else "left")
            x+=w
        y += dy
    line(c,L,y,R,y,LINE,.8)


def curve(c,y,rows):
    if not c:
        return 185
    x0,x1 = L+47,R-21
    zero = y+137
    span=117
    text(c,L,y+9,"Prearranged receiver flagged",9.8,"Bold",INK)
    text(c,R,y+9,"8 observations per window",9,"Body",GRAY,"right")
    for k in [0,.25,.5,.75,1]:
        t = zero-span*k
        line(c,x0,t,x1,t)
        text(c,x0-7,t+3,f"{k:.0%}",8.5,"Mono",GRAY,"right")
    values = [float(s[:-1])/100 for s in rows[1][1:]]
    pts = [(x0+(x1-x0)*i/8,zero-span*v) for i,v in enumerate(values)]
    for (x,v),(xx,vv) in zip(pts,pts[1:]):
        line(c,x,v,xx,vv,SEA,2.2)
    for i,(x,val) in enumerate(pts):
        dot(c,x,val,4,WHITE)
        dot(c,x,val,2.9,CORAL if i in (0,8) else SEA)
        text(c,x,zero+15,str(i),9.5,"Bold",INK,"middle")
        dx = {0:16,2:13,6:-13,8:-5}.get(i,0)
        text(c,x+dx,val-9,rows[1][i+1],9.3,"Bold",CORAL if i in (0,8) else SEA,"middle")
    text(c,(x0+x1)/2,zero+36,"Private sender events switched after the receiver schedule was fixed",
         9.6,"Body",GRAY,"middle")


def layout(section,num,size):
    title,*raw = section.strip().split("\n\n")
    title_size = 26 if num==1 else 24.5
    p,ht = paragraph(title,"Title",title_size,title_size*1.16,NIGHT,U)
    sequence=[("title",p,ht,0)]
    for item in raw:
        if item.startswith("|"):
            rows = [[s.strip() for s in ln.strip("|").split("|")]
                    for ln in item.splitlines() if not ln.startswith("|---")]
            height = curve(None,0,rows) if num==4 else grid(None,0,num,rows)
            sequence.append(("table",rows,height,.96))
        elif item.startswith("> "):
            p,h = paragraph(item[2:],"Serif",13.2,18.1,SEA,U-15)
            sequence.append(("intro",p,h+4,1.17))
        elif item.startswith("### "):
            p,h = paragraph(item[4:],"Bold",13,16.2,SEA,U)
            sequence.append(("head",p,h,1.34))
        else:
            p,h = paragraph(item,"Body",size,1.41*size,INK,U)
            sequence.append(("para",p,h,1.0))
    space = H-66-72-sum(row[2] for row in sequence)
    gap = space/sum(row[3] for row in sequence)
    return title,sequence,gap


def render():
    raw=(HERE/"REPORT.md").read_text(encoding="utf-8")
    first,*sections=raw.split("\n## ")
    assert len(sections)==7
    c = Canvas(str(HERE/"BPD-report.pdf"),pagesize=A4,pageCompression=1,invariant=1)
    c.setAuthor("BPD research")
    c.setTitle(first.splitlines()[0][2:]+" | 20 December 2026")
    c.setSubject("Evidence from looped models and a design for future BPD experiments")
    for num,section in enumerate(sections,1):
        for size in (11.6,11.3,11.1,10.9,10.7,10.5,10.3):
            title,seq,gap=layout(section,num,size)
            if gap>=10:
                break
        if gap<6:
            raise ValueError((title,gap))
        print(num,round(gap,2),size)
        c.bookmarkPage(str(num))
        c.addOutlineEntry(title,str(num),0)
        header(c,num)
        y=72
        for kind,obj,h,weight in seq:
            y+=gap*weight
            if kind=="table":
                if num==4:
                    curve(c,y,obj)
                else:
                    grid(c,y,num,obj)
            elif kind=="intro":
                box(c,L,y,2.6,h,SEA)
                obj.drawOn(c,L+15,H-y-h+2)
            else:
                obj.drawOn(c,L,H-y-h)
            y+=h
        c.showPage()
    c.save()


if __name__=="__main__":
    render()
