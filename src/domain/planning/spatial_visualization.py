"""Read-only projection of SpatialPlan. Drawing coordinates never enter engineering.

A small scene vocabulary is shared by SVG, Qt and report rasterization. Dimensions
are schematic; the object footprint is authoritative, display height is illustrative.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import cos, sin, radians, isfinite

from domain.planning.spatial import OBJECT_SPECS, SpatialPlan
from domain.planning.spatial_engineering import coordinates, length_m

Point = tuple[float, float]
Point3 = tuple[float, float, float]
WIDTH, HEIGHT = 1000, 700
# Schematic display heights only, never used for loads or cable lengths.
HEIGHTS = {"workstation":1.15,"desk":.75,"printer":.45,"peripheral":.45,"server":1.4,"rack":1.9,
           "switch":.12,"router":.15,"network_device":.15,"wifi":.18,"ups":.45,"aircon":.28,
           "lanSocket":.12,"powerSocket":.12}

@dataclass(frozen=True)
class Primitive:
    points: tuple[Point, ...]
    role: str
    key: str = ""
    label: str = ""
    closed: bool = False

@dataclass(frozen=True)
class Drawing:
    title: str
    elements: tuple[Primitive, ...]
    metres_per_100px: float
    spatial: bool

@dataclass(frozen=True)
class FloorSummary:
    id: str
    name: str
    elevation_m: float
    rooms: int
    area_m2: float
    workstations: int
    placed: int
    declared_rooms: int
    lan_m: float
    power_m: float
    cross_links: int

@dataclass(frozen=True)
class FloorComparison:
    floors: tuple[FloorSummary, ...]
    cross_lan_m: float
    cross_power_m: float


def compare_floors(plan: SpatialPlan) -> FloorComparison:
    locations, pos = plan.object_locations(), coordinates(plan)
    totals = {f.id: [0., 0., 0] for f in plan.floors}
    cross = [0., 0.]
    for c in plan.cables:
        a, b = (locations[i][0].floor_id for i in (c.from_id,c.to_id))
        n = 0 if c.kind == 'lan' else 1
        length = length_m(pos[c.from_id],pos[c.to_id])
        if a == b:
            totals[a][n] += length
        else:
            cross[n] += length
            totals[a][2] += 1
            totals[b][2] += 1
    rows = []
    for f in sorted(plan.floors,key=lambda f:(f.level,f.elevation_m,f.id)):
        rooms = [r for r in plan.rooms if r.floor_id == f.id]
        lan,power,links = totals[f.id]
        rows.append(FloorSummary(f.id,f.name,f.elevation_m,len(rooms),sum(r.area for r in rooms),
            sum(r.aggregate_room().workstations for r in rooms),sum(len(r.objects) for r in rooms),
            sum(r.declared is not None for r in rooms),round(lan,2),round(power,2),links))
    return FloorComparison(tuple(rows),round(cross[0],2),round(cross[1],2))


def opening_points(room, opening):
    a,b = opening.offset_m-opening.width_m/2,opening.offset_m+opening.width_m/2
    x,y = room.x_m,room.y_m
    if opening.wall in ('top','bottom'):
        y += room.length_m if opening.wall == 'bottom' else 0
        return (x+a,y),(x+b,y)
    x += room.width_m if opening.wall == 'right' else 0
    return (x,y+a),(x,y+b)


def _rect(x,y,w,h,z):
    return ((x,y,z),(x+w,y,z),(x+w,y+h,z),(x,y+h,z))


def project(plan: SpatialPlan, floor_id: str | None = None, *, spatial=False,
            azimuth=35., tilt=35., separation=0., labels=True, lan=True, power=True,
            scale_limit: float | None = None, zoom=1.) -> Drawing:
    """Orthographic projection; separation is cosmetic, not a physical Z change."""
    if scale_limit is not None and (not isfinite(scale_limit) or scale_limit <= 0):
        raise ValueError("Некорректный масштаб сравнения")
    if not all(isfinite(v) for v in (azimuth,tilt,separation,zoom)) or not 0 <= tilt <= 90 or separation < 0 or not .5 <= zoom <= 4:
        raise ValueError('Некорректные параметры проекции')
    floors = sorted(plan.floors,key=lambda f:(f.elevation_m,f.level,f.id))
    if floor_id is not None and not any(f.id == floor_id for f in floors):
        raise ValueError('Этаж не найден')
    if not spatial and floor_id is None and len(floors)>1:
        raise ValueError('Для 2D выберите этаж')
    visible = {f.id for f in floors if floor_id is None or f.id == floor_id}
    zmap = {f.id:f.elevation_m+(i*separation if spatial and floor_id is None else 0) for i,f in enumerate(floors)}
    names = {f.id:f.name for f in floors}
    ca,sa,ct,st = cos(radians(azimuth)),sin(radians(azimuth)),cos(radians(tilt)),sin(radians(tilt))
    def projection(p):
        x,y,z = p
        return (ca*x-sa*y,(sa*x+ca*y)*st-z*ct) if spatial else (x,y)
    def depth(p):
        x,y,z = p
        return (sa*x+ca*y)*ct+z*st
    raw = []
    def add(points,role,key='',label='',closed=False):
        raw.append(Primitive(tuple(projection(p) for p in points),role,key,label,closed))
    room_list = [r for r in plan.rooms if r.floor_id in visible]
    # Transparent wall edges; avoid an opaque enclosing box hiding equipment.
    for r in sorted(room_list,key=lambda r:(zmap[r.floor_id],depth((r.x_m,r.y_m,zmap[r.floor_id])))):
        z = zmap[r.floor_id]
        base = _rect(r.x_m,r.y_m,r.width_m,r.length_m,z)
        add(base,'aggregate' if r.declared is not None else 'room',r.id,closed=True)
        if spatial:
            top = tuple((x,y,z+r.height_m) for x,y,z in base)
            add(top,'wall',r.id,closed=True)
            for a,b in zip(base,top): add((a,b),'wall',r.id)
        for o in r.openings:
            a,b = opening_points(r,o)
            if spatial:
                low,high = (0,min(2.1,r.height_m)) if o.kind=='door' else (min(.9,r.height_m*.4),min(2.,r.height_m*.9))
                add(((a[0],a[1],z+low),(b[0],b[1],z+low),(b[0],b[1],z+high),(a[0],a[1],z+high)),o.kind,o.id,closed=True)
            else: add(((a[0],a[1],z),(b[0],b[1],z)),o.kind,o.id)
        if labels:
            suffix = ' · количества, без расстановки' if r.declared is not None else ''
            title = f'{r.name} · {r.width_m:g}×{r.length_m:g} м{suffix}'
            if spatial: title = f'{names[r.floor_id]} / {title}'
            add(((r.x_m,r.y_m,z+(r.height_m if spatial else 0)),),'text',r.id,title)
    loc = plan.object_locations()
    for cable in plan.cables:
        if not (lan if cable.kind=='lan' else power): continue
        r,o = loc[cable.from_id]; s,q = loc[cable.to_id]
        if not ({r.floor_id,s.floor_id}&visible): continue
        if r.floor_id not in visible: r,o,s,q=s,q,r,o
        a = (r.x_m+o.x_m,r.y_m+o.y_m,zmap[r.floor_id]); b=(s.x_m+q.x_m,s.y_m+q.y_m,zmap[s.floor_id])
        if s.floor_id in visible:
            add((a,(b[0],a[1],a[2]),(b[0],b[1],a[2]),b),cable.kind,cable.id)
        else:
            end=(a[0]+.45,a[1]-.45,a[2]); add((a,end),cable.kind,cable.id)
            if labels: add((end,),'text',cable.id,'→ '+names[s.floor_id])
    objects = [(r,o) for r in room_list for o in r.objects]
    for r,o in sorted(objects,key=lambda t:depth((t[0].x_m+t[1].x_m,t[0].y_m+t[1].y_m,zmap[t[0].floor_id]))):
        x0,y0,x1,y1=o.bounds; z=zmap[r.floor_id]
        base=_rect(r.x_m+x0,r.y_m+y0,x1-x0,y1-y0,z)
        if spatial:
            h=min(HEIGHTS[o.kind],r.height_m)
            top=tuple((x,y,z+h) for x,y,z in base)
            sides=[(base[i],base[(i+1)%4],top[(i+1)%4],top[i]) for i in range(4)]
            for side in sorted(sides,key=lambda pts:sum(depth(p) for p in pts)/4): add(side,'side',o.id,closed=True)
            add(top,'object',o.id,closed=True)
        else:
            h=0; add(base,'object',o.id,closed=True)
        add(((r.x_m+o.x_m,r.y_m+o.y_m,z+h),),'glyph',o.id,o.kind)
        if labels:
            add(((r.x_m+o.x_m,r.y_m+o.y_m,z+h),),'object_text',o.id,o.label or OBJECT_SPECS[o.kind].title)
    # Keep labels on top; same drawing geometry for vector and raster exports.
    raw.sort(key=lambda e: 2 if e.role in ('text','object_text') else 1 if e.role == 'glyph' else 0)
    pts=[p for e in raw for p in e.points]
    if pts:
        minx,maxx=min(x for x,y in pts),max(x for x,y in pts)
        miny,maxy=min(y for x,y in pts),max(y for x,y in pts)
        scale=min(820/max(maxx-minx,.1),510/max(maxy-miny,.1))
        if scale_limit is not None: scale=min(scale,scale_limit)
        scale *= zoom
        cx,cy=(minx+maxx)/2,(miny+maxy)/2
        elements=tuple(Primitive(tuple((WIDTH/2+(x-cx)*scale,345+(y-cy)*scale) for x,y in e.points),e.role,e.key,e.label,e.closed) for e in raw)
    else:
        scale=scale_limit if scale_limit is not None else 100.; elements=()
    title = ('3D · ' if spatial else '2D · ')+(names[floor_id] if floor_id is not None else 'Все этажи')
    return Drawing(title,elements,100/scale,spatial)
