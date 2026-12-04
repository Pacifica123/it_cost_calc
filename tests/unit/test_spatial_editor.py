"""Editing contract independent of the Qt installation."""
from dataclasses import replace

import pytest

from domain.planning.rooms import Room
from domain.planning.spatial import Cable, Floor, Opening, SpatialObject, SpatialPlan, SpatialRoom
from ui_qt.presenters.app_presenter import QtAppPresenter
from ui_qt.presenters.rooms_presenter import RoomsPresenter, RoomsSettings
from ui_qt.presenters.spatial_editor import (
    SpatialEditor, initial_object, opening_points, position_object, snap,
)


@pytest.fixture
def editor(tmp_path):
    return SpatialEditor(RoomsPresenter(QtAppPresenter(repo_root=tmp_path)))


def two_rooms():
    return SpatialPlan((Floor("f", "Этаж", 1), Floor("f2", "Этаж 2", 2, 3.)), (
        SpatialRoom("r1", "f", "Офис", 5., 4., objects=(SpatialObject("pc", "workstation", 1., 1.),)),
        SpatialRoom("r2", "f", "Сеть", 4., 4., x_m=6., objects=(SpatialObject("sw", "switch", 2., 2.),)),
        SpatialRoom("r3", "f2", "Серверная", 4., 4.),
    ), (Cable("c", "lan", "pc", "sw"),))


def test_open_draft_is_read_only_until_first_edit(tmp_path):
    presenter = RoomsPresenter(QtAppPresenter(repo_root=tmp_path))
    settings = RoomsSettings((Room("Legacy", 5, 4, workstations=4),), custom=True)
    presenter.save_settings(settings)
    revision = presenter.app_presenter.active_session().revision
    editor = SpatialEditor(presenter)
    assert editor.stored is None and editor.plan.rooms[0].declared.workstations == 4
    assert presenter.app_presenter.active_session().revision == revision
    editor.commit(editor.plan, "создание черновика")
    assert presenter.saved_settings() == settings
    assert presenter.saved_spatial_plan() == editor.plan
    assert presenter.app_presenter.active_session().revision == revision + 1
    assert editor.history() and editor.stored is None
    assert editor.history(redo=True) and editor.stored is not None
    assert presenter.saved_settings() == settings


def test_new_floor_and_room_defaults_are_nonoverlapping(editor):
    f = editor.new_floor()
    editor.commit(SpatialPlan((f,)), "этаж")
    r1 = editor.new_room(f.id)
    editor.commit(editor.plan.with_room(r1), "помещение")
    r2 = editor.new_room(f.id)
    assert r2.x_m > r1.x_m + r1.width_m
    assert editor.new_floor().elevation_m > f.elevation_m


def test_drag_one_history_step_and_noop(editor):
    plan = two_rooms()
    editor.commit(plan, "создание")
    revision = editor.app.active_session().revision
    editor.move(("object", "pc"), .05, .02)
    assert editor.app.active_session().revision == revision
    editor.move(("object", "pc"), .41, .32)
    assert editor.plan.object_locations()["pc"][1].x_m == 1.5
    assert editor.plan.object_locations()["pc"][1].y_m == 1.25
    assert editor.app.active_session().revision == revision + 1
    changed = editor.plan
    assert editor.history() == "Пространственный план: перемещение"
    assert editor.plan == plan
    assert editor.history(redo=True) and editor.plan == changed


def test_cross_room_and_room_drag_preserve_ids_and_cables(editor):
    plan = two_rooms()
    editor.commit(plan, "создание")
    editor.move(("object", "pc"), 6.5, 1., target_room_id="r2")
    room, item = editor.plan.object_locations()["pc"]
    assert room.id == "r2" and (item.x_m, item.y_m) == (1.5, 2.)
    assert editor.plan.cables == plan.cables
    editor.move(("room", "r2"), -1.3, .6)
    assert editor.plan.object_position("pc") == ("f", 6.25, 2.5, 0.)
    assert editor.plan.cables == plan.cables
    editor.commit(editor.plan.with_object("r3", item), "межэтажное перемещение")
    assert editor.plan.object_position("pc")[0] == "f2"
    assert editor.plan.cables == plan.cables


def test_stale_editor_does_not_overwrite_newer_plan(editor):
    editor.commit(two_rooms(), "создание")
    other = SpatialEditor(editor.presenter)
    other.move(("room", "r1"), 2., 0.)
    revision = editor.app.active_session().revision
    with pytest.raises(RuntimeError, match="вне редактора"):
        editor.move(("object", "pc"), 1., 1.)
    with pytest.raises(RuntimeError, match="вне редактора"):
        editor.history()
    assert editor.app.active_session().revision == revision
    assert editor.presenter.saved_spatial_plan() == other.plan


def test_captured_session_cannot_write_after_switch(editor):
    editor.commit(two_rooms(), "создание")
    first = editor.session_id
    editor.app.create_session("Другой проект", from_global=False)
    with pytest.raises(RuntimeError, match="сессия"):
        editor.move(("room", "r1"), 2., 0.)
    with pytest.raises(RuntimeError, match="сессия"):
        editor.history()
    assert editor.presenter.saved_spatial_plan() is None
    assert editor.presenter.saved_spatial_plan(first) == two_rooms()


def test_plan_undo_does_not_cross_unrelated_edit(editor):
    editor.commit(two_rooms(), "создание")
    editor.presenter.save_settings(RoomsSettings((Room("Иное", 4, 4),), custom=True))
    revision = editor.app.active_session().revision
    assert not editor.is_plan_action(editor.history_target())
    assert editor.history() is None
    assert editor.app.active_session().revision == revision
    assert editor.app.move_project_history() is not None  # global history remains available
    assert editor.history() and editor.stored is None


def test_invalid_geometry_does_not_record_history(editor):
    editor.commit(two_rooms(), "создание")
    revision = editor.app.active_session().revision
    before = editor.plan
    with pytest.raises(ValueError):
        editor.commit(editor.plan.with_room(replace(editor.plan.rooms[0], width_m=.5)), "изменение размеров")
    assert editor.app.active_session().revision == revision
    assert editor.plan == before


def test_drag_rejects_aggregate_target(editor):
    plan = two_rooms()
    from domain.planning.spatial import AggregateCounts
    aggregate = replace(plan.rooms[2], declared=AggregateCounts(workstations=4))
    editor.commit(plan.with_room(aggregate), "создание")
    revision = editor.app.active_session().revision
    with pytest.raises(ValueError, match="детальный"):
        editor.move(("object", "pc"), 0, 0, target_room_id=aggregate.id)
    assert editor.app.active_session().revision == revision


@pytest.mark.parametrize("grid", [True, False])
def test_placement_and_rotation_stay_inside_room(grid):
    r = SpatialRoom("r", "f", "R", 2.6, 2.1, x_m=-.1, y_m=.1)
    item = SpatialObject("pc", "workstation", 0., 0., 90)
    placed = position_object(r, item, -5., 20., grid=grid)
    assert replace(r, objects=(placed,)).objects[0] == placed
    if grid:
        assert (r.x_m + placed.x_m) / .25 == pytest.approx(round((r.x_m + placed.x_m) / .25))
        assert (r.y_m + placed.y_m) / .25 == pytest.approx(round((r.y_m + placed.y_m) / .25))
    else:
        assert placed.x_m == pytest.approx(.35)
        assert placed.y_m == pytest.approx(1.5)


def test_exact_fit_without_grid_intersection():
    r = SpatialRoom("r", "f", "R", 1.2, .7, x_m=.1, y_m=.1)
    placed = position_object(r, SpatialObject("o", "desk", 0, 0), 0, 0)
    assert placed.x_m == pytest.approx(.6)
    assert placed.y_m == pytest.approx(.35)
    assert replace(r, objects=(placed,))
    with pytest.raises(ValueError, match="не помещается"):
        position_object(r, replace(placed, rotation=90), 0, 0)


def test_quick_placement_avoids_existing_objects_and_has_bounded_failure():
    r = SpatialRoom("r", "f", "R", 5., 4.)
    first = initial_object(r, "workstation")
    r = replace(r, objects=(first,))
    second = initial_object(r, first.kind, original=first)
    assert second.id != first.id
    a, b, c, d = first.bounds
    e, f, g, h = second.bounds
    assert c <= e or a >= g or d <= f or b >= h
    tight = SpatialRoom("t", "f", "T", 1.2, .7, objects=(SpatialObject("o", "desk", .6, .35),))
    with pytest.raises(ValueError, match="Нет свободной"):
        initial_object(tight, "desk")


@pytest.mark.parametrize("wall,expected", [
    ("top", ((3.5, 3), (4.5, 3))), ("bottom", ((3.5, 7), (4.5, 7))),
    ("left", ((2, 4.5), (2, 5.5))), ("right", ((7, 4.5), (7, 5.5))),
])
def test_opening_endpoints_share_floor_coordinates(wall, expected):
    room = SpatialRoom("r", "f", "R", 5, 4, x_m=2, y_m=3)
    assert opening_points(room, Opening("door", "door", wall, 2, 1)) == expected


def test_detail_transition_checkpoint_and_undo_preserve_old_counts(editor):
    plan = SpatialPlan.from_aggregate((Room("Офис", 5, 4, workstations=9),))
    editor.commit(plan, "черновик")
    room = plan.rooms[0]
    editor.commit(plan.with_room(replace(room, declared=None)), "детализация", checkpoint=True)
    assert editor.plan.rooms[0].declared is None
    assert editor.app.list_checkpoints()
    assert editor.history() and editor.plan == plan


def test_snap_finite():
    assert snap(-.36) == -.25
    assert snap(1.14, False) == 1.14
    with pytest.raises(ValueError):
        snap(float("nan"))


def test_suggested_layout_preserves_counts_but_never_invents_openings():
    from domain.planning.spatial import AggregateCounts, COUNT_FIELDS
    from ui_qt.presenters.spatial_editor import suggest_detail
    room = SpatialRoom("r", "f", "R", 10, 8, x_m=.1, y_m=-.1,
                       declared=AggregateCounts(10, 2, 2, 3, 1, True))
    result = suggest_detail(room)
    assert result.declared is None
    assert not result.openings
    assert not any(o.hardware or o.software for o in result.objects)
    assert all(getattr(result.aggregate_room(), f) == getattr(room.declared, f) for f in COUNT_FIELDS)
    for i, a in enumerate(result.objects):
        x0, y0, x1, y1 = a.bounds
        for b in result.objects[i+1:]:
            u0, v0, u1, v1 = b.bounds
            assert x1 <= u0 + 1e-9 or u1 <= x0 + 1e-9 or y1 <= v0 + 1e-9 or v1 <= y0 + 1e-9


def test_suggested_layout_failure_is_not_partial():
    from domain.planning.spatial import AggregateCounts
    from ui_qt.presenters.spatial_editor import suggest_detail
    r = SpatialRoom("r", "f", "R", 1, 1, declared=AggregateCounts(workstations=4))
    with pytest.raises(ValueError, match="не помещаются"):
        suggest_detail(r)
    with pytest.raises(ValueError, match="ограничена"):
        suggest_detail(replace(r, declared=AggregateCounts(workstations=501)))
    assert r.declared.workstations == 4 and not r.objects
