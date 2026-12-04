from dataclasses import replace
import json

import pytest

from application.services.spatial_selection_service import selected_inventory, reconcile_allocations
from domain.planning.rooms import Room, estimate_premises
from domain.planning.spatial import (
    AggregateCounts, Cable, ComponentRef, Floor, Opening, SpatialObject, SpatialPlan, SpatialRoom,
)
from ui_qt.presenters.app_presenter import QtAppPresenter
from ui_qt.presenters.rooms_presenter import RoomsPresenter, RoomsSettings
from ui_qt.presenters.ga_presenter import GaInput, GaPresenter


def example_plan():
    hw = ComponentRef("technical", "client", "pc", "PC")
    sw = ComponentRef("software", "licenses", "os", "OS")
    return SpatialPlan(
        floors=(Floor("f1", "Первый", 1), Floor("f2", "Второй", 2, 3.2)),
        rooms=(
            SpatialRoom("r1", "f1", "Кабинет", 6, 4, 2, 3,
                        objects=(SpatialObject("pc1", "workstation", 1, 1, 90, hardware=hw, software=(sw,)),),
                        openings=(Opening("w1", "window", "top", 2, 1.2),)),
            SpatialRoom("r2", "f2", "Серверная", 4, 4, 0, 0, server_room=True,
                        objects=(SpatialObject("sw1", "switch", 1, 1),)),
        ),
        cables=(Cable("c1", "lan", "pc1", "sw1", "eth0", "1"),),
    )


def test_spatial_roundtrip_and_coordinate_frames():
    plan = example_plan()
    payload = json.loads(json.dumps(plan.to_mapping(), allow_nan=False))
    assert payload == plan.to_mapping()
    assert SpatialPlan.from_mapping(payload) == plan
    assert plan.object_position("pc1") == ("f1", 3, 4, 0)
    assert plan.object_position("sw1") == ("f2", 1, 1, 3.2)
    assert plan.rooms[0].objects[0].footprint == (.7, 1.2)
    assert plan.aggregate_rooms()[0].has_windows
    assert plan.aggregate_rooms()[0].workstations == 1
    assert plan.aggregate_rooms()[1].network_devices == 1
    assert not plan.aggregate_rooms()[1].has_windows


@pytest.mark.parametrize("bad", [
    lambda p: replace(p, version=2),
    lambda p: replace(p, floors=p.floors[:1]),
    lambda p: replace(p, floors=p.floors + p.floors[:1]),
    lambda p: replace(p, cables=(Cable("bad", "lan", "pc1", "missing"),)),
    lambda p: replace(p, cables=p.cables + (Cable("c2", "lan", "sw1", "pc1", "1", "eth0"),)),
    lambda p: replace(p.rooms[0], objects=(replace(p.rooms[0].objects[0], x_m=.1),)),
    lambda p: replace(p.rooms[0], openings=(Opening("bad", "door", "right", 3.9, 1),)),
    lambda p: replace(p.rooms[0], declared=AggregateCounts()),
    lambda p: replace(p.rooms[0], width_m=float("nan")),
    lambda p: replace(p.rooms[0].objects[0], rotation=45),
    lambda p: replace(p.rooms[0].objects[0], software=(p.rooms[0].objects[0].hardware,)),
    lambda p: Cable("bad", "power", "pc1", "pc1"),
    lambda p: SpatialPlan.from_mapping({**p.to_mapping(), "floors": {}}),
    lambda p: SpatialPlan.from_mapping({**p.to_mapping(), "version": True}),
])
def test_structurally_invalid_plans_fail(bad):
    with pytest.raises(ValueError):
        bad(example_plan())


def test_deletion_and_move_preserve_referential_integrity():
    plan = example_plan()
    with pytest.raises(ValueError):
        plan.without_floor("f1")
    moved = plan.with_room(replace(plan.rooms[0], x_m=20))
    assert moved.object_position("pc1") == ("f1", 21, 4, 0)
    assert moved.cables == plan.cables
    assert not moved.without_object("pc1").cables
    reduced = moved.without_room("r2").without_floor("f2")
    assert not reduced.cables
    assert reduced.rooms == (moved.rooms[0],)
    assert len(plan.cables) == 1
    # Multiple physical connections require distinct port pairs.
    two = plan.with_cable(Cable("c2", "lan", "pc1", "sw1", "eth1", "2"))
    assert len(two.cables) == 2


def test_legacy_projection_is_lossless_without_fake_object_positions():
    legacy = (Room("Офис", 5, 4, 4, 1, 0, 2, 1, True), Room("Серверная", 3, 3, servers=2, has_windows=False, server_room=True))
    draft = SpatialPlan.from_aggregate(legacy)
    assert draft.aggregate_rooms() == legacy
    assert estimate_premises(draft.aggregate_rooms()) == estimate_premises(legacy)
    assert not draft.object_locations()
    assert draft.rooms[1].x_m > draft.rooms[0].width_m
    assert draft.rooms[0].declared.workstations == 4
    # Explicitly switch to detailed mode before placing equipment.
    detailed = replace(draft.rooms[0], declared=None, objects=(SpatialObject("pc", "workstation", 1, 1),))
    assert detailed.aggregate_room().workstations == 1


def test_overlap_is_editable_for_later_engineering_validation():
    plan = example_plan()
    room = plan.rooms[0]
    duplicate_location = replace(room.objects[0], id="pc2")
    overlap = plan.with_room(replace(room, objects=(*room.objects, duplicate_location)))
    assert overlap.aggregate_rooms()[0].workstations == 2


def test_selection_allocation_and_no_implicit_software_licensing_assumption():
    plan = example_plan()
    rows = {"technical": {"components": [
        {"id": "pc", "source_category": "client", "name": "PC", "quantity": 2, "component_type": "workstation"},
        {"id": "rental", "source_category": "server_rental", "name": "Rental", "quantity": 2, "component_type": "server"},
        {"id": "server", "source_category": "solution_components", "name": "Server", "quantity": 1, "component_type": "server"},
    ]}, "software": {"components": [{"id": "os", "category": "licenses", "name": "OS", "quantity": 0.5}]}}
    inv = selected_inventory(rows)
    allocations = {a.ref.component_id: a for a in reconcile_allocations(plan, inv)}
    assert set(allocations) == {"pc", "server", "os"}
    assert allocations["pc"].remaining_hardware == 1
    assert allocations["pc"].status == "unplaced"
    assert allocations["server"].placed == 0
    assert allocations["os"].status == "matched"
    assert allocations["os"].remaining_hardware is None
    assert not inv.unavailable_scopes
    # A reduced selected quantity does not rewrite the placed geometry.
    rows["technical"]["components"][0]["quantity"] = 0
    assert reconcile_allocations(plan, selected_inventory(rows))[0].status == "overallocated"
    assert plan.rooms[0].objects[0].hardware.component_id == "pc"


def test_selection_identity_ambiguity_and_missing_vs_unavailable():
    plan = example_plan()
    row = {"id": "pc", "source_category": "client", "name": "PC", "quantity": 1}
    inv = selected_inventory({"technical": {"components": [row, row]}, "software": None})
    states = {a.ref.component_id: a.status for a in reconcile_allocations(plan, inv)}
    assert states == {"pc": "ambiguous", "os": "unavailable"}
    inv = selected_inventory({"technical": {"components": [{**row, "name": "Other"}]}, "software": {"components": []}})
    states = {a.ref.name: a.status for a in reconcile_allocations(plan, inv)}
    assert states == {"Other": "unplaced", "PC": "missing", "OS": "missing"}
    inv = selected_inventory({"technical": {"components": [{**row, "component_type": "peripheral"}]}})
    allocation = reconcile_allocations(plan, inv)[0]
    assert allocation.status == "incompatible"
    assert allocation.incompatible_object_ids == ("pc1",)
    assert allocation.remaining_hardware is None


def test_session_draft_persistence_undo_redo_and_backup(tmp_path):
    app = QtAppPresenter(repo_root=tmp_path)
    presenter = RoomsPresenter(app)
    legacy = RoomsSettings((Room("Legacy", 5, 4, workstations=4),), custom=True)
    presenter.save_settings(legacy)
    before = app.session_store.session_state()
    assert presenter.saved_spatial_plan() is None
    draft = presenter.spatial_draft()
    assert draft.aggregate_rooms() == legacy.rooms
    assert presenter.build_spatial_preview(draft, legacy) == presenter.build(legacy)
    assert app.session_store.session_state() == before
    plan = example_plan()
    presenter.save_spatial_plan(plan, checkpoint=True)
    assert presenter.saved_spatial_plan() == plan
    assert presenter.saved_settings() == legacy
    assert app.move_project_history() == "Пространственный план"
    assert presenter.saved_spatial_plan() is None
    assert app.move_project_history(redo=True) == "Пространственный план"
    assert presenter.saved_spatial_plan() == plan
    revision = app.active_session().revision
    presenter.save_spatial_plan(plan)
    assert app.active_session().revision == revision
    path = app.export_session_backup(path=tmp_path / "spatial.json")
    app.import_sessions_backup(path)
    assert presenter.saved_spatial_plan() == plan
    app.session_store.create_session("Empty", from_global=False)
    assert presenter.saved_spatial_plan() is None
    presenter.save_spatial_plan(SpatialPlan())
    assert presenter.spatial_draft() == SpatialPlan()
    reopened = RoomsPresenter(QtAppPresenter(repo_root=tmp_path))
    assert reopened.saved_spatial_plan() == SpatialPlan()


def test_corrupt_saved_plan_is_not_silently_discarded(tmp_path):
    app = QtAppPresenter(repo_root=tmp_path)
    app.session_store.mutate_active_state(lambda state: state.update(spatial_plan={"version": 99}))
    before = app.session_store.session_state()
    with pytest.raises(ValueError):
        RoomsPresenter(app).spatial_draft()
    assert app.session_store.session_state() == before


def test_real_hybrid_selection_and_staleness(tmp_path):
    app = QtAppPresenter(repo_root=tmp_path)
    app.replace_entities({"client": [
        {"id": "pc-a", "name": "PC A", "quantity": 2, "price": 100, "ram_gb": 8, "cpu_cores": 2,
         "storage_gb": 256, "client_seats": 2, "energy": 30},
        {"id": "pc-b", "name": "PC B", "quantity": 2, "price": 150, "ram_gb": 16, "cpu_cores": 4,
         "storage_gb": 512, "client_seats": 2, "energy": 50},
    ], "server": [{"id": "srv", "name": "Server", "quantity": 1, "price": 50,
                     "ram_gb": 16, "cpu_cores": 4, "storage_gb": 512, "energy": 80}],
         "network": [{"id": "net", "name": "Router", "quantity": 1, "price": 20,
                      "lan_ports": 8, "lan_speed_mbps": 1000, "ipv6_support": True, "energy": 10}]})
    rooms = RoomsPresenter(app)
    assert rooms.spatial_inventory().components == ()
    ga = GaPresenter(app, scope="technical")
    assert ga.run(GaInput(population=10, generations=8, seed=3, budget=500, min_units=2, max_units=3))["status"] == "ok"
    assert app.run_ahp_for_candidate_pool("technical")["status"] == "ok"
    app.run_pareto_for_candidate_pool("technical")
    assert app.run_hybrid_assessment("technical")["status"] == "ok"
    winner = app.selected_hybrid_candidate("technical")
    inv = rooms.spatial_inventory()
    assert len(inv.components) == 3
    pc = next(item for item in inv.components if item.ref.category == "client")
    assert pc.ref.component_id == next(row["id"] for row in winner["components"] if row["source_category"] == "client")
    assert pc.quantity == 2
    ref = pc.ref
    room = SpatialRoom("r", "f", "Room", 5, 4, objects=(SpatialObject("o", "workstation", 1, 1, hardware=ref),))
    plan = SpatialPlan((Floor("f", "Floor"),), (room,))
    rooms.save_spatial_plan(plan)
    assert next(a.status for a in rooms.spatial_allocations(plan) if a.ref == ref) == "unplaced"
    assert app.selected_hybrid_candidate("technical") == winner
    app.update_entity("client", 0, {"name": "Changed", "quantity": 1, "price": 10})
    assert next(a.status for a in rooms.spatial_allocations(plan) if a.ref == ref) == "unavailable"
    assert rooms.saved_spatial_plan() == plan
    app.move_project_history()
    assert next(a.status for a in rooms.spatial_allocations(plan) if a.ref == ref) == "unplaced"


def test_move_object_between_floors_keeps_cable_and_rejects_bad_destination():
    plan = example_plan()
    obj = plan.rooms[0].objects[0]
    moved = plan.with_object("r2", replace(obj, x_m=2, y_m=2))
    assert moved.object_position("pc1") == ("f2", 2, 2, 3.2)
    assert moved.cables == plan.cables
    assert not moved.rooms[0].objects
    with pytest.raises(ValueError):
        plan.with_object("r2", replace(obj, x_m=9))
    with pytest.raises(KeyError):
        plan.with_object("missing", obj)
    assert plan.object_position("pc1") == ("f1", 3, 4, 0)


def test_session_scoped_writes_and_checkpoint_restore(tmp_path):
    app = QtAppPresenter(repo_root=tmp_path)
    rooms = RoomsPresenter(app)
    source_id = app.active_session().session_id
    plan = example_plan()
    rooms.save_spatial_plan(plan)
    checkpoint = app.session_store.create_checkpoint("Plan before changes")
    duplicate = app.session_store.duplicate_session(source_id)
    assert rooms.saved_spatial_plan() == plan
    rooms.save_spatial_plan(SpatialPlan(), session_id=source_id)
    assert rooms.saved_spatial_plan() == plan
    assert rooms.saved_spatial_plan(source_id) == SpatialPlan()
    app.session_store.restore_checkpoint(checkpoint)
    assert rooms.saved_spatial_plan() == plan
    assert app.active_session().session_id not in (source_id, duplicate.session_id)
