"""Engineering behaviour independent of optional Qt and catalogue libraries."""
from dataclasses import replace

import pytest

from domain.planning.rooms import RoomPrices, estimate_premises, estimate_room
from domain.planning.spatial import AggregateCounts, Cable, Floor, Opening, SpatialObject, SpatialPlan, SpatialRoom
from domain.planning.spatial_engineering import analyze, suggest_connections, length_m
from ui_qt.presenters.app_presenter import QtAppPresenter
from ui_qt.presenters.rooms_presenter import RoomsPresenter
from ui_qt.presenters.spatial_editor import SpatialEditor


def plan():
    return SpatialPlan((Floor('f','Офис',1,0),Floor('g','Серверная',2,3)),(
        SpatialRoom('r','f','Офис',8,6,objects=(SpatialObject('pc','workstation',1,1),SpatialObject('sw','switch',4,1),SpatialObject('socket','powerSocket',1,3),SpatialObject('ups','ups',4,3)),openings=(Opening('w','window','top',3,1),)),
        SpatialRoom('s','g','Серверная',5,4,x_m=10,server_room=True,objects=(SpatialObject('server','server',1,1),SpatialObject('router','router',3,1),SpatialObject('socket2','powerSocket',2,3))),
    ),(Cable('manual','lan','pc','sw','1','5'),))


def codes(result):
    return {i.code for i in result.issues}


def test_orthogonal_length_and_floor_elevation():
    p = plan().with_cable(Cable('cross','lan','sw','router','6','2'))
    result = analyze(p)
    row = next(c for c in result.cables if c.id == 'cross')
    assert (row.horizontal_m,row.vertical_m,row.length_m) == (9,3,14.3)
    assert result.lan_m == pytest.approx(18.7)
    assert length_m((0,0,0),(0,0,3)) == 4.4


def test_translation_invariance_and_cost_delta():
    p = plan()
    r = analyze(p)
    moved = replace(p, rooms=tuple(replace(room,x_m=room.x_m+50,y_m=room.y_m-20) for room in p.rooms))
    assert analyze(moved) == r
    obj = p.object_locations()['sw'][1]
    changed = p.with_object('r',replace(obj,x_m=5))
    a = analyze(changed)
    assert a.lan_m-r.lan_m == pytest.approx(1.1)
    assert a.total > r.total


def test_reverse_edge_does_not_change_cost_or_length():
    p = plan().with_cable(Cable('cross','lan','sw','router','6','2'))
    rev = replace(p,cables=tuple(replace(c,from_id=c.to_id,to_id=c.from_id,from_port=c.to_port,to_port=c.from_port) for c in p.cables))
    assert analyze(p).lines == analyze(rev).lines
    assert analyze(p).lan_m == analyze(rev).lan_m


def test_auto_is_additive_and_idempotent():
    p = plan()
    wired = suggest_connections(p)
    assert wired.cables[:len(p.cables)] == p.cables
    assert wired.rooms == p.rooms
    assert len(wired.cables)>len(p.cables)
    assert suggest_connections(wired) == wired
    assert not {'port_reuse','lan_capacity','power_capacity','lan_disconnected'} & codes(analyze(wired))
    assert len(analyze(wired).networks) == 1
    assert p.cables == (Cable('manual','lan','pc','sw','1','5'),)


def test_auto_disabled_kind_unchanged():
    p=plan()
    assert suggest_connections(p,lan=False,power=False)==p
    assert all(c.kind=='lan' for c in suggest_connections(p,power=False).cables)
    assert [c for c in suggest_connections(p,lan=False).cables if c.kind=='lan']==list(p.cables)


def test_auto_respects_ports_and_never_invents_equipment():
    clients=tuple(SpatialObject(f'pc{i}','workstation',1+(i%5)*2,1+(i//5)*2) for i in range(27))
    p=SpatialPlan((Floor('f','F'),),(SpatialRoom('r','f','R',12,16,objects=clients+(SpatialObject('sw','switch',11,14),)),))
    q=suggest_connections(p,power=False)
    assert len(q.cables)==24
    assert len({c.to_port for c in q.cables})==24
    assert q.rooms==p.rooms
    assert sum(i.code=='lan_disconnected' for i in analyze(q).issues)==3


def test_no_hubs_no_connections_and_clear_diagnostics():
    p=SpatialPlan((Floor('f','F'),),(SpatialRoom('r','f','R',3,3,objects=(SpatialObject('pc','workstation',1,1),)),))
    assert suggest_connections(p)==p
    assert {'lan_disconnected','power_disconnected','windows'}<=codes(analyze(p))
    assert analyze(p).lan_m==0
    assert not any(l.group=='СКС' for l in analyze(p).lines)


def test_port_reuse_and_incompatible_endpoint():
    p=plan().with_cable(Cable('c','lan','server','sw','1','5')).with_cable(Cable('d','lan','ups','sw','1','7'))
    assert {'port_reuse','lan_type'}<=codes(analyze(p))


def test_passive_socket_reachability_and_isolated_components():
    p=plan()
    p=p.with_object('r',SpatialObject('jack','lanSocket',2,1))
    p=replace(p,cables=(Cable('a','lan','pc','jack','1','1'),Cable('b','lan','jack','sw','2','1')))
    r=analyze(p)
    assert not any(i.code=='lan_disconnected' and i.target==('object','pc') for i in r.issues)
    assert any(i.code=='lan_disconnected' and i.target==('object','server') for i in r.issues)
    assert len(r.networks)==3


def test_ups_load_excludes_wall_input_and_deduplicates_output():
    p=plan()
    for c in (Cable('in','power','socket','ups','OUT-1','IN-1'), Cable('out','power','ups','server','OUT-1','IN-1'),Cable('out2','power','server','ups','IN-2','OUT-2')):
        p=p.with_cable(c)
    r=analyze(p)
    assert r.ups[0].choice.load_w==400
    assert r.ups[0].choice.model is not None
    assert r.ups[0].choice.runtime_min>=15
    assert r.ups[1].choice.load_w==80  # switch + router, not server twice
    assert r.ups[0].choice.price>0


def test_bad_power_pair_and_multiple_feeds():
    p=plan().with_cable(Cable('a','power','pc','server')).with_cable(Cable('b','power','ups','pc')).with_cable(Cable('c','power','socket','pc'))
    assert {'power_type','multiple_power'}<=codes(analyze(p))


def test_aggregate_preserves_old_estimate():
    p=SpatialPlan((Floor('f','F'),),(SpatialRoom('r','f','R',5,4,declared=AggregateCounts(workstations=4,servers=1)),))
    r=analyze(p)
    old=estimate_premises(p.aggregate_rooms())
    assert r.rooms==old.rooms
    assert r.total==old.total
    assert r.monthly_kwh==old.monthly_kwh
    assert r.aggregate_rooms==1 and not r.cables


def test_mixed_estimate_charges_each_cable_once():
    p=plan().with_room(SpatialRoom('t','g','T',5,4,x_m=20,declared=AggregateCounts(workstations=2)))
    p=p.with_cable(Cable('cross','lan','sw','router','6','2'))
    r=analyze(p)
    detail=sum(l.quantity for l in r.lines if l.name=='Кабель LAN (оценка)')
    assert detail==pytest.approx(r.lan_m)
    assert r.aggregate_rooms==1
    assert sum(e.lan_cables for e in r.rooms)==len(r.cables)+2
    assert r.total==pytest.approx(sum(l.total for l in r.lines))


def test_geometry_checks_and_height():
    room=SpatialRoom('r','f','R',2,2,objects=(SpatialObject('a','workstation',1,.5),SpatialObject('b','desk',1,.5)),openings=(Opening('d','door','top',1,1),Opening('w','window','top',1,1)))
    p=SpatialPlan((Floor('f','F'),),(room,SpatialRoom('r2','f','R2',2,2,x_m=1)))
    assert {'room_overlap','object_overlap','opening_overlap','door_clearance','area'}<=codes(analyze(p))
    tall=replace(p,rooms=(replace(room,height_m=5),p.rooms[1]))
    assert analyze(tall).rooms[0].required_cooling_w>analyze(p).rooms[0].required_cooling_w
    assert analyze(tall).rooms[0].luminaires>=analyze(p).rooms[0].luminaires


def test_existing_estimate_height_default_unchanged():
    r=plan().rooms[0].aggregate_room()
    assert estimate_room(r)==estimate_room(r,height_m=2.7)


def test_long_lan_warning():
    p=plan().with_cable(Cable('cross','lan','sw','router','6','2'))
    p=p.with_room(replace(p.rooms[1],x_m=100))
    assert 'lan_length' in codes(analyze(p))


def test_unknown_load_and_invalid_prices():
    p=plan().with_object('r',SpatialObject('per','peripheral',2,3))
    assert 'unknown_power' in codes(analyze(p))
    with pytest.raises(ValueError):
        analyze(p,RoomPrices(luminaire_flux_lm=0))
    with pytest.raises(ValueError):
        analyze(p,ups_minutes=float('nan'))


def test_no_state_write_analysis_and_atomic_auto_undo(tmp_path):
    presenter=RoomsPresenter(QtAppPresenter(repo_root=tmp_path))
    editor=SpatialEditor(presenter)
    p=plan()
    editor.commit(p,'создание')
    revision=editor.app.active_session().revision
    assert presenter.spatial_engineering(editor.plan).cables
    assert editor.app.active_session().revision==revision
    q=suggest_connections(p)
    editor.commit(q,'автосоединения')
    assert editor.app.active_session().revision==revision+1
    assert editor.history() and editor.plan==p
    assert editor.history(redo=True) and editor.plan==q


def test_auto_does_not_add_long_lan():
    p=plan().with_room(replace(plan().rooms[1],x_m=200))
    q=suggest_connections(p,power=False)
    assert all(c.length_m<=90 for c in analyze(q).cables)
    assert any(i.code=='lan_disconnected' and i.target==('object','server') for i in analyze(q).issues) is False  # local router remains reachable
    assert len(analyze(q).networks)==2


def test_numeric_port_alias_and_out_of_range():
    p=plan().with_cable(Cable('a','lan','server','sw','1','05')).with_cable(Cable('b','lan','router','sw','1','99'))
    assert {'port_reuse','port_range'} <= codes(analyze(p))
    q=suggest_connections(plan().with_cable(Cable('u','lan','sw','router','01','1')),power=False)
    assert 'port_reuse' not in codes(analyze(q))


def test_detailed_small_room_uses_actual_dimensions():
    p=SpatialPlan((Floor('f','F'),),(SpatialRoom('r','f','R',.3,.3),))
    r=analyze(p)
    assert r.rooms[0].room.area==pytest.approx(.09)
    assert r.rooms[0].heat_w==round(.09*2.7*30)


def test_generic_network_object_requires_explicit_role():
    p=plan().with_object('r',replace(plan().object_locations()['sw'][1],kind='network_device'))
    assert 'unknown_network_role' in codes(analyze(p))
    assert 'lan_disconnected' in codes(analyze(p))
