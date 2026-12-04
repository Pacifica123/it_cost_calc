"""Versioned, immutable spatial plan. Metres; room-local object centres, floor-local room origins.

Structural integrity is enforced here; engineering feasibility (collisions, ports,
clearances, cable routes) is deliberately a separate analysis, not a save constraint.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from math import isfinite
from types import MappingProxyType
from typing import Any, Mapping, Sequence
from uuid import uuid4

from domain.models import to_plain_data
from domain.planning.rooms import Room

SPATIAL_VERSION = 1
GRID_STEP_M = 0.25
WALL_HEIGHT_M = 2.7


@dataclass(frozen=True, slots=True)
class ObjectSpec:
    title: str
    width_m: float
    depth_m: float
    count_field: str | None = None


# Footprints follow the mobile editor; generic kinds cover unclassified desktop components.
OBJECT_SPECS = MappingProxyType({
    "workstation": ObjectSpec("Рабочее место", 1.2, .7, "workstations"),
    "desk": ObjectSpec("Стол", 1.2, .7),
    "printer": ObjectSpec("Принтер / МФУ", .6, .5, "printers"),
    "peripheral": ObjectSpec("Периферия", .6, .5),
    "server": ObjectSpec("Сервер", .6, .8, "servers"),
    "rack": ObjectSpec("Серверный шкаф", .6, .8),
    "switch": ObjectSpec("Коммутатор", .5, .3, "network_devices"),
    "router": ObjectSpec("Маршрутизатор", .4, .3, "network_devices"),
    "network_device": ObjectSpec("Сетевое устройство", .5, .3, "network_devices"),
    "wifi": ObjectSpec("Точка Wi-Fi", .3, .3, "wifi_points"),
    "ups": ObjectSpec("ИБП", .4, .4),
    "aircon": ObjectSpec("Кондиционер", .8, .25),
    "lanSocket": ObjectSpec("Розетка RJ-45", .25, .25),
    "powerSocket": ObjectSpec("Электророзетка", .25, .25),
})
COUNT_FIELDS = ("workstations", "printers", "servers", "network_devices", "wifi_points")


def new_id() -> str:
    return uuid4().hex


def _text(value: object, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field}: требуется непустая строка")


def _number(value: object, field: str, *, positive: bool = False) -> None:
    try:
        valid = not isinstance(value, bool) and isinstance(value, (int, float)) and isfinite(value)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"{field}: требуется конечное число")
    if positive and value <= 0:
        raise ValueError(f"{field}: требуется положительный размер")


def _array(value: object) -> tuple | list:
    if not isinstance(value, (list, tuple)):
        raise ValueError("Ожидался массив элементов пространственного плана")
    return value


def _items(value: object, cls: type, field: str) -> tuple:
    if not isinstance(value, (tuple, list)) or any(not isinstance(item, cls) for item in value):
        raise ValueError(f"{field}: неверный список")
    return tuple(value)


@dataclass(frozen=True, slots=True)
class ComponentRef:
    """Identity from a selected component, not a catalogue row or GA rank.

    Name guards against reuse of a generated/index-based ID for a different product.
    No fuzzy matching: rebind explicitly if identity changes.
    """
    scope: str
    category: str
    component_id: str
    name: str

    def __post_init__(self) -> None:
        if self.scope not in ("technical", "software"):
            raise ValueError("Неизвестная область компонента")
        for field in ("category", "component_id", "name"):
            _text(getattr(self, field), field)


@dataclass(frozen=True, slots=True)
class Floor:
    id: str
    name: str
    level: int = 0
    elevation_m: float = 0.0

    def __post_init__(self) -> None:
        _text(self.id, "floor.id")
        _text(self.name, "floor.name")
        if type(self.level) is not int:
            raise ValueError("Номер этажа должен быть целым")
        _number(self.elevation_m, "floor.elevation_m")


@dataclass(frozen=True, slots=True)
class SpatialObject:
    id: str
    kind: str
    x_m: float
    y_m: float
    rotation: int = 0
    label: str = ""
    hardware: ComponentRef | None = None
    software: tuple[ComponentRef, ...] = ()

    def __post_init__(self) -> None:
        _text(self.id, "object.id")
        if not isinstance(self.kind, str) or self.kind not in OBJECT_SPECS:
            raise ValueError(f"Неизвестный тип объекта: {self.kind}")
        _number(self.x_m, "object.x_m")
        _number(self.y_m, "object.y_m")
        if type(self.rotation) is not int or self.rotation not in (0, 90, 180, 270):
            raise ValueError("Поворот: 0, 90, 180 или 270 градусов")
        if not isinstance(self.label, str):
            raise ValueError("Подпись объекта должна быть строкой")
        if self.hardware is not None and (not isinstance(self.hardware, ComponentRef) or self.hardware.scope != "technical"):
            raise ValueError("Привязка ТО должна ссылаться на технический компонент")
        refs = _items(self.software, ComponentRef, "object.software")
        if any(ref.scope != "software" for ref in refs) or len(set(refs)) != len(refs):
            raise ValueError("Повторная или неверная привязка ПО")
        object.__setattr__(self, "software", refs)

    @property
    def footprint(self) -> tuple[float, float]:
        spec = OBJECT_SPECS[self.kind]
        if self.rotation in (90, 270):
            return spec.depth_m, spec.width_m
        return spec.width_m, spec.depth_m

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        width, depth = self.footprint
        return (self.x_m - width / 2, self.y_m - depth / 2,
                self.x_m + width / 2, self.y_m + depth / 2)


@dataclass(frozen=True, slots=True)
class Opening:
    id: str
    kind: str
    wall: str
    offset_m: float  # centre measured from left (horizontal walls) or top (vertical walls)
    width_m: float

    def __post_init__(self) -> None:
        _text(self.id, "opening.id")
        if self.kind not in ("door", "window") or self.wall not in ("top", "right", "bottom", "left"):
            raise ValueError("Неизвестный вид проёма или сторона стены")
        _number(self.offset_m, "opening.offset_m")
        _number(self.width_m, "opening.width_m", positive=True)


@dataclass(frozen=True, slots=True)
class AggregateCounts:
    """Imported counts with no invented locations; mutually exclusive with placed objects."""
    workstations: int = 0
    printers: int = 0
    servers: int = 0
    network_devices: int = 0
    wifi_points: int = 0
    has_windows: bool = True

    def __post_init__(self) -> None:
        for field in COUNT_FIELDS:
            value = getattr(self, field)
            if type(value) is not int or value < 0:
                raise ValueError(f"{field}: требуется неотрицательное целое")
        if type(self.has_windows) is not bool:
            raise ValueError("has_windows: требуется логическое значение")


@dataclass(frozen=True, slots=True)
class SpatialRoom:
    id: str
    floor_id: str
    name: str
    width_m: float
    length_m: float
    x_m: float = 0.0
    y_m: float = 0.0
    height_m: float = WALL_HEIGHT_M
    server_room: bool = False
    objects: tuple[SpatialObject, ...] = ()
    openings: tuple[Opening, ...] = ()
    declared: AggregateCounts | None = None

    def __post_init__(self) -> None:
        for field in ("id", "floor_id", "name"):
            _text(getattr(self, field), f"room.{field}")
        for field in ("width_m", "length_m", "height_m"):
            _number(getattr(self, field), f"room.{field}", positive=True)
        for field in ("x_m", "y_m"):
            _number(getattr(self, field), f"room.{field}")
        if type(self.server_room) is not bool:
            raise ValueError("server_room: требуется логическое значение")
        objects = _items(self.objects, SpatialObject, "room.objects")
        openings = _items(self.openings, Opening, "room.openings")
        if self.declared is not None and (not isinstance(self.declared, AggregateCounts) or objects):
            raise ValueError("Количественная модель и размещённые объекты не смешиваются")
        for item in objects:
            x0, y0, x1, y1 = item.bounds
            if min(x0, y0) < -1e-9 or x1 > self.width_m + 1e-9 or y1 > self.length_m + 1e-9:
                raise ValueError(f"Объект {item.id} выходит за границы помещения")
        for item in openings:
            wall_length = self.width_m if item.wall in ("top", "bottom") else self.length_m
            if item.offset_m - item.width_m / 2 < -1e-9 or item.offset_m + item.width_m / 2 > wall_length + 1e-9:
                raise ValueError(f"Проём {item.id} выходит за границы стены")
        object.__setattr__(self, "objects", objects)
        object.__setattr__(self, "openings", openings)

    @property
    def area(self) -> float:
        return self.width_m * self.length_m

    def aggregate_room(self) -> Room:
        """Projection to the existing *approximate* estimate, not geometry-based engineering."""
        if self.declared is not None:
            counts = asdict(self.declared)
        else:
            counts = dict.fromkeys(COUNT_FIELDS, 0)
            for item in self.objects:
                key = OBJECT_SPECS[item.kind].count_field
                if key:
                    counts[key] += 1
            counts["has_windows"] = any(item.kind == "window" for item in self.openings)
        return Room(self.name, self.width_m, self.length_m, **counts, server_room=self.server_room)


@dataclass(frozen=True, slots=True)
class Cable:
    id: str
    kind: str
    from_id: str
    to_id: str
    from_port: str = ""
    to_port: str = ""

    def __post_init__(self) -> None:
        for field in ("id", "from_id", "to_id"):
            _text(getattr(self, field), f"cable.{field}")
        if self.kind not in ("lan", "power") or self.from_id == self.to_id:
            raise ValueError("Неверный тип или петля соединения")
        if not isinstance(self.from_port, str) or not isinstance(self.to_port, str):
            raise ValueError("Обозначения портов должны быть строками")

    @property
    def endpoints(self) -> tuple[tuple[str, str], ...]:
        return tuple(sorted(((self.from_id, self.from_port), (self.to_id, self.to_port))))


@dataclass(frozen=True, slots=True)
class SpatialPlan:
    floors: tuple[Floor, ...] = ()
    rooms: tuple[SpatialRoom, ...] = ()
    cables: tuple[Cable, ...] = ()
    version: int = SPATIAL_VERSION

    def __post_init__(self) -> None:
        if type(self.version) is not int or self.version != SPATIAL_VERSION:
            raise ValueError(f"Неподдерживаемая версия пространственной модели: {self.version}")
        for field, cls in (("floors", Floor), ("rooms", SpatialRoom), ("cables", Cable)):
            object.__setattr__(self, field, _items(getattr(self, field), cls, field))
        floor_ids = {floor.id for floor in self.floors}
        objects = [item for room in self.rooms for item in room.objects]
        ids = [item.id for item in (*self.floors, *self.rooms, *objects, *self.cables)]
        ids.extend(item.id for room in self.rooms for item in room.openings)
        if len(set(ids)) != len(ids):
            raise ValueError("Идентификаторы элементов плана должны быть уникальны")
        if any(room.floor_id not in floor_ids for room in self.rooms):
            raise ValueError("Помещение ссылается на отсутствующий этаж")
        object_ids = {item.id for item in objects}
        if any(c.from_id not in object_ids or c.to_id not in object_ids for c in self.cables):
            raise ValueError("Соединение ссылается на отсутствующий объект")
        connections = {(c.kind, c.endpoints) for c in self.cables}
        if len(connections) != len(self.cables):
            raise ValueError("Повторное соединение тех же портов")

    def aggregate_rooms(self) -> tuple[Room, ...]:
        return tuple(room.aggregate_room() for room in self.rooms)

    def object_locations(self) -> dict[str, tuple[SpatialRoom, SpatialObject]]:
        return {item.id: (room, item) for room in self.rooms for item in room.objects}

    def object_position(self, object_id: str) -> tuple[str, float, float, float]:
        """Floor ID, floor-local XY and floor elevation (not cable attachment height)."""
        room, item = self.object_locations()[object_id]
        floor = next(f for f in self.floors if f.id == room.floor_id)
        return floor.id, room.x_m + item.x_m, room.y_m + item.y_m, floor.elevation_m

    def with_floor(self, floor: Floor) -> SpatialPlan:
        floors = tuple(floor if f.id == floor.id else f for f in self.floors)
        return replace(self, floors=floors if any(f.id == floor.id for f in self.floors) else (*floors, floor))

    def with_room(self, room: SpatialRoom) -> SpatialPlan:
        rooms = tuple(room if r.id == room.id else r for r in self.rooms)
        return replace(self, rooms=rooms if any(r.id == room.id for r in self.rooms) else (*rooms, room))

    def with_object(self, room_id: str, item: SpatialObject) -> SpatialPlan:
        """Place/update/move one object atomically, retaining cables by stable object ID."""
        if not any(r.id == room_id for r in self.rooms):
            raise KeyError(room_id)
        rooms = []
        for room in self.rooms:
            if room.id == room_id:
                objects = tuple(item if old.id == item.id else old for old in room.objects)
                if not any(old.id == item.id for old in room.objects):
                    objects = (*objects, item)
            else:
                objects = tuple(old for old in room.objects if old.id != item.id)
            rooms.append(replace(room, objects=objects) if objects != room.objects else room)
        return replace(self, rooms=tuple(rooms))

    def with_cable(self, cable: Cable) -> SpatialPlan:
        cables = tuple(cable if c.id == cable.id else c for c in self.cables)
        return replace(self, cables=cables if any(c.id == cable.id for c in self.cables) else (*cables, cable))

    def without_cable(self, cable_id: str) -> SpatialPlan:
        return replace(self, cables=tuple(c for c in self.cables if c.id != cable_id))

    def without_object(self, object_id: str) -> SpatialPlan:
        room, _ = self.object_locations()[object_id]
        return replace(self, rooms=tuple(replace(r, objects=tuple(o for o in r.objects if o.id != object_id)) if r.id == room.id else r for r in self.rooms),
                       cables=tuple(c for c in self.cables if object_id not in (c.from_id, c.to_id)))

    def without_room(self, room_id: str) -> SpatialPlan:
        room = next((r for r in self.rooms if r.id == room_id), None)
        if room is None:
            raise KeyError(room_id)
        removed = {o.id for o in room.objects}
        return replace(self, rooms=tuple(r for r in self.rooms if r.id != room_id),
                       cables=tuple(c for c in self.cables if c.from_id not in removed and c.to_id not in removed))

    def without_floor(self, floor_id: str) -> SpatialPlan:
        if any(r.floor_id == floor_id for r in self.rooms):
            raise ValueError("Сначала перенесите или удалите помещения этажа")
        return replace(self, floors=tuple(f for f in self.floors if f.id != floor_id))

    @classmethod
    def from_aggregate(cls, rooms: Sequence[Room]) -> SpatialPlan:
        """Explicit draft import; synthetic floor arrangement, no synthetic device positions."""
        if not rooms:
            return cls()
        floor = Floor(new_id(), "Этаж 1", 1)
        converted = []
        x = 0.0
        for room in rooms:
            counts = AggregateCounts(**{key: getattr(room, key) for key in COUNT_FIELDS}, has_windows=room.has_windows)
            converted.append(SpatialRoom(new_id(), floor.id, room.name, room.width_m, room.length_m,
                                         x_m=x, server_room=room.server_room, declared=counts))
            x += room.width_m + 1.0
        return cls((floor,), tuple(converted))

    def to_mapping(self) -> dict[str, Any]:
        return to_plain_data(self)

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> SpatialPlan:
        # Fail visibly instead of replacing corrupted/future plans with an empty plan.
        try:
            if not isinstance(payload, Mapping) or type(payload.get("version")) is not int or payload["version"] != SPATIAL_VERSION:
                raise ValueError("Неизвестная версия пространственного плана")
            data = dict(payload)
            data["floors"] = tuple(Floor(**f) for f in _array(data["floors"]))
            rooms = []
            for raw in _array(data["rooms"]):
                r = dict(raw)
                objects = []
                for obj in _array(r["objects"]):
                    o = dict(obj)
                    o["hardware"] = ComponentRef(**o["hardware"]) if o.get("hardware") is not None else None
                    o["software"] = tuple(ComponentRef(**ref) for ref in _array(o.get("software", ())))
                    objects.append(SpatialObject(**o))
                r["objects"] = tuple(objects)
                r["openings"] = tuple(Opening(**item) for item in _array(r["openings"]))
                r["declared"] = AggregateCounts(**r["declared"]) if r.get("declared") is not None else None
                rooms.append(SpatialRoom(**r))
            data["rooms"] = tuple(rooms)
            data["cables"] = tuple(Cable(**c) for c in _array(data["cables"]))
            return cls(**data)
        except (TypeError, KeyError) as exc:
            raise ValueError("Некорректная структура пространственного плана") from exc
