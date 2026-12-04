"""Projection, shared glyphs, export packaging and non-mutating integration."""
from dataclasses import replace
from io import BytesIO
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pytest
from domain.planning.spatial import AggregateCounts, Cable, Floor, Opening, SpatialObject, SpatialPlan, SpatialRoom, OBJECT_SPECS
from domain.planning.spatial_engineering import analyze
from domain.planning.spatial_visualization import compare_floors, project
from infrastructure.exporters.spatial_drawings import png, svg, export_drawings, report_drawings
from shared.spatial_glyphs import glyph_paths
from ui_qt.presenters.app_presenter import QtAppPresenter
from ui_qt.presenters.rooms_presenter import RoomsPresenter


def sample():
    return SpatialPlan((Floor('f','Офис <&>',1,0),Floor('g','Этаж 2',2,3),Floor('h','Пустой',3,6)),(
        SpatialRoom('r','f','Офис',7,5,objects=(SpatialObject('pc','workstation',1,1,label='ПК <&>'),SpatialObject('sw','switch',4,1),SpatialObject('socket','powerSocket',1,3)),openings=(Opening('w','window','top',2,1.2),Opening('d','door','bottom',2,.9))),
        SpatialRoom('s','g','Серверная',4,3,objects=(SpatialObject('server','server',2,1),)),
        SpatialRoom('t','g','Без координат',3,3,x_m=5,declared=AggregateCounts(workstations=4)),
    ),(Cable('local','lan','pc','sw'),Cable('cross','lan','sw','server'),Cable('p','power','socket','pc')))


def test_floor_comparison_conservation():
    plan=sample(); c=compare_floors(plan); e=analyze(plan)
    assert sum(f.lan_m for f in c.floors)+c.cross_lan_m == pytest.approx(e.lan_m)
    assert sum(f.power_m for f in c.floors)+c.cross_power_m == pytest.approx(e.power_m)
    assert [f.cross_links for f in c.floors]==[1,1,0]
    assert c.floors[1].workstations==4 and c.floors[1].placed==1 and c.floors[1].declared_rooms==1
    assert c.floors[2].area_m2==0
    assert sum(f.area_m2 for f in c.floors)==56


def test_projection_filter_and_openings():
    p=sample(); d=project(p,'f'); ids={e.key for e in d.elements}
    assert {'r','pc','sw','socket','w','d','local','cross','p'}<=ids
    assert 'server' not in ids and 't' not in ids
    assert any(e.key=='cross' and e.label=='→ Этаж 2' for e in d.elements)
    filtered=project(p,'f',labels=False,lan=False,power=False)
    assert not any(e.role in ('lan','power','text','object_text') for e in filtered.elements)
    assert any(e.role=='glyph' for e in filtered.elements)


def test_camera_changes_picture_not_engineering():
    p=sample(); original=p.to_mapping(); estimate=analyze(p)
    a=project(p,spatial=True); b=project(p,spatial=True,azimuth=110,tilt=55,separation=3)
    assert a!=b and p.to_mapping()==original and analyze(p)==estimate
    assert {e.key for e in a.elements if e.role=='object'}=={'pc','sw','socket','server'}
    assert len(next(e for e in b.elements if e.key=='cross' and e.role=='lan').points)==4
    assert any(e.role=='aggregate' and e.key=='t' for e in b.elements)
    assert sum(e.role=='side' and e.key=='pc' for e in b.elements)==4


def test_translation_invariance():
    p=sample(); shifted=replace(p,rooms=tuple(replace(r,x_m=r.x_m+100,y_m=r.y_m-100) for r in p.rooms))
    a,b=project(p,spatial=True),project(shifted,spatial=True)
    assert a.metres_per_100px==pytest.approx(b.metres_per_100px)
    for x,y in zip(a.elements,b.elements):
        assert (x.role,x.key)==(y.role,y.key)
        for u,v in zip(x.points,y.points): assert u==pytest.approx(v)


def test_same_scale_floor_pair_and_rotation():
    p=sample(); a,b=project(p,'f'),project(p,'g'); limit=min(100/a.metres_per_100px,100/b.metres_per_100px)
    assert project(p,'f',scale_limit=limit).metres_per_100px==pytest.approx(project(p,'g',scale_limit=limit).metres_per_100px)
    o=p.object_locations()['pc'][1]
    rotated=p.with_object('r',replace(o,rotation=90))
    a=next(e for e in project(p,'f').elements if e.key=='pc' and e.role=='object')
    b=next(e for e in project(rotated,'f').elements if e.key=='pc' and e.role=='object')
    assert abs(a.points[1][0]-a.points[0][0])>abs(b.points[1][0]-b.points[0][0])


def test_svg_safe_text_and_shared_glyphs(tmp_path):
    d=project(sample(),'f'); value=svg(d)
    root=ET.fromstring(value); ns={'s':'http://www.w3.org/2000/svg'}
    assert 'ПК <&>' in ''.join(root.itertext())
    assert root.findall('.//s:polyline[@data-role="glyph"]',ns)
    assert root.findall('.//s:polyline[@data-role="lan"]',ns)
    assert all(glyph_paths(kind) for kind in OBJECT_SPECS)
    assert svg(d,dark=True)!=value
    paths=export_drawings(sample(),tmp_path)
    assert set(paths)=={'spatial_floor_001','spatial_floor_002','spatial_floor_003','spatial_3d'}
    assert all(ET.parse(path).getroot().tag.endswith('svg') for path in paths.values())


def test_empty_and_invalid_views():
    assert not project(SpatialPlan(),spatial=True).elements
    assert list(report_drawings(SpatialPlan()))==[]
    with pytest.raises(ValueError): project(sample())
    with pytest.raises(ValueError): project(sample(),'bad')
    with pytest.raises(ValueError): project(sample(),spatial=True,zoom=100)


def test_png_signature_and_dimensions():
    pytest.importorskip("matplotlib", exc_type=ImportError)
    import struct
    data,w,h=png(project(sample(),spatial=True))
    assert data.startswith(b'\x89PNG\r\n\x1a\n')
    assert struct.unpack('>II',data[16:24])==(w,h)==(1500,1050)


def test_full_report_and_word_report(tmp_path):
    pytest.importorskip("matplotlib", exc_type=ImportError)
    import json
    app=QtAppPresenter(repo_root=tmp_path); rooms=RoomsPresenter(app)
    p=sample(); rooms.save_spatial_plan(p)
    before=app.session_store.session_state()
    paths=app.export_decision_report()
    assert {'spatial_3d','spatial_floor_001','spatial_floor_002','spatial_floor_003'}<=paths.keys()
    report=json.loads(paths['json'].read_text())['report']
    assert SpatialPlan.from_mapping(report['spatial_plan'])==p
    assert 'spatial_floor_001.svg' in paths['markdown'].read_text()
    assert 'Межэтажные линии отдельно' in paths['markdown'].read_text()
    assert rooms.saved_spatial_plan()==p
    # Export adds artifacts, not plan edits.
    assert app.session_store.session_state()==before
    for path in (paths['docx'],app.export_selected_fragment('word_report')['docx']):
        with ZipFile(path) as z:
            media=[n for n in z.namelist() if n.startswith('word/media/')]
            assert len(media)==4
            rel=ET.fromstring(z.read('word/_rels/document.xml.rels'))
            images=[r for r in rel if r.attrib['Type'].endswith('/image')]
            assert len(images)==4 and all('word/'+r.attrib['Target'] in media for r in images)
            document=ET.fromstring(z.read('word/document.xml'))
            embeds=document.findall('.//{http://schemas.openxmlformats.org/drawingml/2006/main}blip')
            assert len(embeds)==4 and {r.attrib['Id'] for r in images}=={e.attrib['{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed'] for e in embeds}
            assert all(z.read(n).startswith(b'\x89PNG') for n in media)
    assert any(a.kind=='spatial_3d' for a in app.list_export_artifacts())


def test_no_matplotlib_keeps_svg_and_word_export(tmp_path, monkeypatch):
    from infrastructure.exporters import spatial_drawings
    def absent(*args, **kwargs):
        raise ModuleNotFoundError("matplotlib", name="matplotlib")
    monkeypatch.setattr(spatial_drawings, "png", absent)
    app=QtAppPresenter(repo_root=tmp_path); RoomsPresenter(app).save_spatial_plan(sample())
    paths=app.export_selected_fragment('word_report')
    assert {'spatial_3d','spatial_floor_001','spatial_floor_002','spatial_floor_003','docx'} == paths.keys()
    with ZipFile(paths['docx']) as z:
        text=''.join(ET.fromstring(z.read('word/document.xml')).itertext())
        assert 'Растровое вложение недоступно' in text and 'spatial_3d.svg' in text
        assert not any(n.startswith('word/media/') for n in z.namelist())
    assert all(p.exists() for p in paths.values())
