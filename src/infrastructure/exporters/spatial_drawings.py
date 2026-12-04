"""Portable drawings from the shared, GUI-independent projection."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET

from domain.planning.spatial_visualization import Drawing, WIDTH, HEIGHT, project
from shared.spatial_glyphs import glyph_paths

# Printing is always high contrast, independently of the current UI theme.
LIGHT = dict(background='#ffffff',room='#f1f5f9',aggregate='#e1e7ed',wall='#64748b',object='#b9d1ef',side='#91aacb',text='#17212f',lan='#255fc1',power='#607086',door='#475569',window='#3b78e7')
DARK = dict(background='#1d222b',room='#303744',aggregate='#3e4654',wall='#b6c0cf',object='#345f91',side='#29486c',text='#edf2f7',lan='#7aa7ff',power='#b6c0cf',door='#b6c0cf',window='#7aa7ff')


def style(role, colors):
    if role in ('room','aggregate','object','side'):
        return colors[role],colors['wall'],1.2,''
    return 'none',colors[role], 4 if role in ('door','window') else 1.7, {'lan':'7 4','power':'2 4','wall':'3 4','door':'8 3'}.get(role,'')


def _short(s, limit=55):
    s = "".join(c if c in "\t\n\r" or 0x20 <= ord(c) <= 0xD7FF or 0xE000 <= ord(c) <= 0xFFFD or 0x10000 <= ord(c) <= 0x10FFFF else "�" for c in s)
    return s if len(s)<=limit else s[:limit-1]+'…'


def notes(drawing):
    return ('LAN — штрих; питание — точки; окно — синий; дверь — толстый штрих.',
            'Условные габариты / высоты; соединения — оценка, не монтажная трасса.' if drawing.spatial else 'Размеры в метрах; соединения — оценка, не монтажная трасса.',
            'Разнесение этажей и высоты объектов в 3D — только визуализация.' if drawing.spatial else f'Масштаб: 100 единиц чертежа ≈ {drawing.metres_per_100px:.2f} м.')


def svg(drawing: Drawing, *, dark=False) -> str:
    c=DARK if dark else LIGHT
    root=ET.Element('svg',{'xmlns':'http://www.w3.org/2000/svg','viewBox':f'0 0 {WIDTH} {HEIGHT}','width':str(WIDTH),'height':str(HEIGHT)})
    ET.SubElement(root,'title').text=_short(drawing.title,200)
    ET.SubElement(root,'rect',{'width':str(WIDTH),'height':str(HEIGHT),'fill':c['background']})
    def text(x,y,value,size=14,anchor='start'):
        t=ET.SubElement(root,'text',{'x':f'{x:.3f}','y':f'{y:.3f}','font-size':str(size),'font-family':'DejaVu Sans, sans-serif','fill':c['text'],'text-anchor':anchor})
        t.text=_short(value,110 if size==14 else 55)
        return t
    for e in drawing.elements:
        if e.role == 'glyph':
            x,y=e.points[0]
            for path in glyph_paths(e.label):
                ET.SubElement(root,'polyline',{'points':' '.join(f'{x+(a-12)*.62:.3f},{y+(b-12)*.62:.3f}' for a,b in path),'fill':'none','stroke':c['text'],'stroke-width':'1.1','stroke-linecap':'round','stroke-linejoin':'round','data-role':'glyph'})
            continue
        if e.label:
            x,y=e.points[0]; t=text(x+3,y-(13 if e.role=='object_text' else 4),e.label,11,'middle' if e.role=='object_text' else 'start')
            ET.SubElement(t,'title').text=_short(e.label,400)
            continue
        fill,stroke,width,dash=style(e.role,c)
        attrs={'points':' '.join(f'{x:.3f},{y:.3f}' for x,y in e.points),'fill':fill,'stroke':stroke,'stroke-width':str(width),'stroke-linejoin':'round','data-key':_short(e.key,400),'data-role':e.role}
        if dash: attrs['stroke-dasharray']=dash
        ET.SubElement(root,'polygon' if e.closed else 'polyline',attrs)
    if not drawing.elements: text(WIDTH/2,HEIGHT/2,'Нет объектов для отображения',20,'middle')
    for y,h in ((0,42),(HEIGHT-68,68)):
        ET.SubElement(root,'rect',{'x':'0','y':str(y),'width':str(WIDTH),'height':str(h),'fill':c['background']})
    text(18,30,drawing.title,20)
    for i,line in enumerate(notes(drawing)): text(18,HEIGHT-50+17*i,line)
    return ET.tostring(root,encoding='unicode',xml_declaration=True)


def png(drawing: Drawing) -> tuple[bytes,int,int]:
    """Existing matplotlib Agg backend; no Qt, no external SVG converter."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.patches import Polygon, Rectangle
    fig=Figure(figsize=(10,7),dpi=150,facecolor=LIGHT['background'])
    canvas=FigureCanvasAgg(fig)
    ax=fig.add_axes((0,0,1,1)); ax.set(xlim=(0,WIDTH),ylim=(HEIGHT,0)); ax.set_axis_off()
    def text(x,y,s,size=8,center=False,zorder=1000000):
        ax.text(x,y,_short(s,110 if size>=8 else 55),fontsize=size,ha='center' if center else 'left',va='baseline',color=LIGHT['text'],clip_on=True,zorder=zorder)
    for i,e in enumerate(drawing.elements):
        zorder=i+2
        if e.role == 'glyph':
            x,y=e.points[0]
            for path in glyph_paths(e.label):
                points=[(x+(a-12)*.62,y+(b-12)*.62) for a,b in path]
                ax.plot(*zip(*points),color=LIGHT['text'],linewidth=.7,zorder=zorder)
            continue
        if e.label:
            x,y=e.points[0]; text(x+3,y-(13 if e.role=='object_text' else 4),e.label,6.6,e.role=='object_text'); continue
        fill,stroke,width,dash=style(e.role,LIGHT)
        ls=(0,tuple(float(v) for v in dash.split())) if dash else '-'
        if e.closed: ax.add_patch(Polygon(e.points,closed=True,facecolor=fill,edgecolor=stroke,linewidth=width*.6,linestyle=ls,zorder=zorder))
        else: ax.plot(*zip(*e.points),color=stroke,linewidth=width*.6,linestyle=ls,zorder=zorder)
    if not drawing.elements: text(WIDTH/2,HEIGHT/2,'Нет объектов для отображения',12,True)
    for y,h in ((0,42),(HEIGHT-68,68)):
        ax.add_patch(Rectangle((0,y),WIDTH,h,color=LIGHT['background'],zorder=1000001))
    text(18,30,drawing.title,12,zorder=1000002)
    for i,line in enumerate(notes(drawing)): text(18,HEIGHT-50+17*i,line,zorder=1000002)
    output=BytesIO(); canvas.print_png(output); w,h=canvas.get_width_height(); fig.clear()
    return output.getvalue(),w,h


def report_drawings(plan):
    for i,floor in enumerate(sorted(plan.floors,key=lambda f:(f.level,f.elevation_m,f.id)),1):
        yield f'spatial_floor_{i:03d}',project(plan,floor.id)
    if plan.floors:
        yield 'spatial_3d',project(plan,spatial=True,separation=1.5)


def export_drawings(plan, folder: Path):
    folder.mkdir(parents=True,exist_ok=True)
    paths={}
    for key,drawing in report_drawings(plan):
        path=folder/f'{key}.svg'; path.write_text(svg(drawing),encoding='utf-8'); paths[key]=path
    return paths
