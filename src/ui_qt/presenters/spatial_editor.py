"""Qt-independent editing operations; one accepted gesture = one persisted plan.

The view owns navigation and previews only. No alternative plan or history store.
"""
from __future__ import annotations

from dataclasses import replace
from math import ceil, floor, isfinite

from domain.planning.spatial import (
    GRID_STEP_M, OBJECT_SPECS, Floor, SpatialObject, SpatialPlan, SpatialRoom, new_id,
)
from ui_qt.presenters.rooms_presenter import RoomsPresenter


def snap(value: float, enabled: bool = True) -> float:
    if not isfinite(value):
        raise ValueError("Координата должна быть конечной")
    return round(round(value / GRID_STEP_M) * GRID_STEP_M, 9) if enabled else round(value, 9)


def position_object(room: SpatialRoom, item: SpatialObject, x: float, y: float,
                    *, grid: bool = True) -> SpatialObject:
    if room.declared is not None:
        raise ValueError("Сначала переведите помещение в детальный режим")
    w, h = item.footprint
    if w > room.width_m + 1e-9 or h > room.length_m + 1e-9:
        raise ValueError("Объект не помещается в комнате")

    def axis(value, half, length, origin):
        value = snap(value + origin, True) - origin if grid else snap(value, False)
        low, high = half, max(half, length - half)
        if grid:
            first = ceil((low + origin - 1e-9) / GRID_STEP_M) * GRID_STEP_M - origin
            last = floor((high + origin + 1e-9) / GRID_STEP_M) * GRID_STEP_M - origin
            if first <= last:
                low, high = first, last
        # When no grid intersection fits, use the closest valid boundary.
        return min(high, max(low, value))

    return replace(item, x_m=axis(x, w / 2, room.width_m, room.x_m),
                   y_m=axis(y, h / 2, room.length_m, room.y_m))


def initial_object(room: SpatialRoom, kind: str, *, grid: bool = True,
                   original: SpatialObject | None = None) -> SpatialObject:
    """Find a nearby non-overlapping starting position, not an engineering layout solver."""
    item = replace(original, id=new_id()) if original else SpatialObject(new_id(), kind, 0, 0)
    w, h = item.footprint
    occupied = [o.bounds for o in room.objects]
    start = position_object(room, item, original.x_m + w if original else w / 2,
                            original.y_m if original else h / 2, grid=grid)

    def free(candidate):
        a, b, c, d = candidate.bounds
        return all(c <= x0 + 1e-9 or a >= x1 - 1e-9 or d <= y0 + 1e-9 or b >= y1 - 1e-9
                   for x0, y0, x1, y1 in occupied)

    if free(start):
        return start
    # Candidate count is bounded even when imported room dimensions are very large.
    step_x = max(GRID_STEP_M, ceil(w / GRID_STEP_M) * GRID_STEP_M) if grid else w
    step_y = max(GRID_STEP_M, ceil(h / GRID_STEP_M) * GRID_STEP_M) if grid else h
    x, y = w / 2, h / 2
    for _ in range(4096):
        candidate = position_object(room, item, x, y, grid=grid)
        if free(candidate):
            return candidate
        x += step_x
        if x > room.width_m - w / 2 + 1e-9:
            x, y = w / 2, y + step_y
        if y > room.length_m - h / 2 + 1e-9:
            break
    raise ValueError("Нет свободной позиции в быстром поиске. Освободите место или добавьте объект по координатам.")


# Only an explicitly requested suggested layout. No inferred device identities or wiring.
MAX_SUGGESTED_OBJECTS = 500


def suggest_detail(room: SpatialRoom, *, grid: bool = True) -> SpatialRoom:
    """Deterministic shelf packing of declared quantities, with no silent omissions.

    This is not a clearance/ergonomics solver. Retain all original openings; the
    aggregate has_windows flag cannot locate a window, so never invent one.
    """
    if room.declared is None:
        raise ValueError("Помещение уже детализировано")
    kinds = (("workstation", room.declared.workstations), ("server", room.declared.servers),
             ("printer", room.declared.printers), ("network_device", room.declared.network_devices),
             ("wifi", room.declared.wifi_points))
    count = sum(n for _, n in kinds)
    if count > MAX_SUGGESTED_OBJECTS:
        raise ValueError(f"Быстрая расстановка ограничена {MAX_SUGGESTED_OBJECTS} объектами за комнату")
    # Long/large items first; visual separation is not a normative clearance.
    objects = []
    x, y, bottom = 0., 0., 0.

    def first_center(edge, half, origin):
        value = edge + half
        if grid:
            value = ceil((value + origin - 1e-9) / GRID_STEP_M) * GRID_STEP_M - origin
        return value

    for kind, n in kinds:
        spec = OBJECT_SPECS[kind]
        w, h = spec.width_m, spec.depth_m
        for _ in range(n):
            cx = first_center(x, w / 2, room.x_m)
            if cx + w / 2 > room.width_m + 1e-9:
                x, y = 0., bottom
                cx = first_center(x, w / 2, room.x_m)
            cy = first_center(y, h / 2, room.y_m)
            if cx + w / 2 > room.width_m + 1e-9 or cy + h / 2 > room.length_m + 1e-9:
                raise ValueError("Все количества не помещаются в предложенной расстановке. Измените размеры, отключите сетку или разместите вручную.")
            objects.append(SpatialObject(new_id(), kind, cx, cy))
            x, bottom = cx + w / 2, max(bottom, cy + h / 2)
    return replace(room, declared=None, objects=tuple(objects))


def room_of(plan: SpatialPlan, room_id: str) -> SpatialRoom:
    return next(r for r in plan.rooms if r.id == room_id)


def opening_points(room, opening):
    """Endpoints in floor coordinates, shared by scene render and tests."""
    a, b = opening.offset_m - opening.width_m / 2, opening.offset_m + opening.width_m / 2
    x, y = room.x_m, room.y_m
    if opening.wall in ("top", "bottom"):
        y += room.length_m if opening.wall == "bottom" else 0
        return (x + a, y), (x + b, y)
    x += room.width_m if opening.wall == "right" else 0
    return (x, y + a), (x, y + b)


class SpatialEditor:
    def __init__(self, presenter: RoomsPresenter):
        self.presenter = presenter
        self.app = presenter.app_presenter
        self.session_id = self.app.session_store.active_session_id()
        self.reload()

    def check_session(self):
        if self.app.session_store.active_session_id() != self.session_id:
            raise RuntimeError("Активная сессия изменилась. Откройте редактор заново.")

    def reload(self):
        self.check_session()
        self.stored = self.presenter.saved_spatial_plan(self.session_id)
        self.plan = self.stored if self.stored is not None else self.presenter.spatial_draft()

    def commit(self, plan: SpatialPlan, action: str, *, checkpoint=False):
        self.check_session()
        self.presenter.save_spatial_plan(plan, session_id=self.session_id, checkpoint=checkpoint,
                                         expected=self.stored, history_label=f"Пространственный план: {action}")
        self.stored = self.plan = plan

    def history_target(self, *, redo=False):
        rows = [r for r in self.app.session_store.history(self.session_id) if bool(r["applied"]) != redo]
        return (rows[-1] if redo else rows[0])["label"] if rows else None

    @staticmethod
    def is_plan_action(label):
        return label == "Пространственный план" or bool(label and label.startswith("Пространственный план:"))

    def history(self, *, redo=False):
        self.check_session()
        # Do not silently undo an unrelated financial/optimization edit in this modal.
        if self.presenter.saved_spatial_plan(self.session_id) != self.stored:
            raise RuntimeError("План изменён вне редактора. Откройте его заново.")
        if not self.is_plan_action(self.history_target(redo=redo)):
            return None
        label = self.app.move_project_history(redo=redo)
        if label:
            self.reload()
        return label

    def move(self, key, dx, dy, *, grid=True, target_room_id=None):
        kind, ident = key
        if kind == "room":
            room = room_of(self.plan, ident)
            result = self.plan.with_room(replace(room, x_m=snap(room.x_m + dx, grid),
                                                  y_m=snap(room.y_m + dy, grid)))
        elif kind == "object":
            room, item = self.plan.object_locations()[ident]
            target = room_of(self.plan, target_room_id) if target_room_id else room
            moved = position_object(target, item, room.x_m + item.x_m + dx - target.x_m,
                                    room.y_m + item.y_m + dy - target.y_m, grid=grid)
            result = self.plan.with_object(target.id, moved)
        else:
            raise ValueError("Этот элемент нельзя перемещать мышью")
        if result != self.plan:
            self.commit(result, "перемещение")

    def new_floor(self):
        level = max((f.level for f in self.plan.floors), default=0) + 1
        return Floor(new_id(), f"Этаж {level}", level,
                     max((f.elevation_m for f in self.plan.floors), default=-3.0) + 3.0)

    def new_room(self, floor_id):
        rooms = [r for r in self.plan.rooms if r.floor_id == floor_id]
        x = max((r.x_m + r.width_m + 1 for r in rooms), default=0.)
        return SpatialRoom(new_id(), floor_id, f"Помещение {len(rooms) + 1}", 5., 4., x_m=x)
