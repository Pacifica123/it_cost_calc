"""Read-only engineering estimates and additive wiring suggestions for SpatialPlan.

Coordinates are aligned across floors. Orthogonal distances are estimates, not
obstacle-aware routes or a certified electrical/network design. No catalogue
prices or selected hardware are charged here; financial integration is separate.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from itertools import combinations
from math import ceil, isfinite

from domain.planning.rooms import (
    CostLine, RoomPrices, RoomEstimate, UpsChoice, choose_ups, critical_load_w,
    estimate_room, DEVICE_POWER_W, AIRCON_COOLING_W, AIRCON_POWER_W, BUILDING_HEAT_W_PER_M3,
    COOLING_RESERVE, PERSON_HEAT_W, WORK_SURFACE_M, CHANNEL_PIECE_M,
)
from domain.planning.spatial import Cable, OBJECT_SPECS, SpatialPlan, SpatialRoom, new_id

LAN_CLIENTS = frozenset({'workstation', 'printer', 'server', 'wifi'})
HUBS = frozenset({'switch', 'router'})
LAN_KINDS = LAN_CLIENTS | HUBS | {'lanSocket', 'network_device'}
POWER_LOAD_W = {
    'workstation': DEVICE_POWER_W['workstation'], 'printer': DEVICE_POWER_W['printer'],
    'server': DEVICE_POWER_W['server'], 'switch': DEVICE_POWER_W['network'],
    'router': DEVICE_POWER_W['network'], 'network_device': DEVICE_POWER_W['network'],
    'wifi': DEVICE_POWER_W['wifi'], 'aircon': AIRCON_POWER_W,
}
# Planning defaults only; actual specifications are not available in SpatialObject.
LAN_CAPACITY = {**dict.fromkeys(LAN_CLIENTS, 1), 'switch': 24, 'router': 4, 'lanSocket': 2}
POWER_SOURCES = frozenset({'powerSocket', 'ups'})
POWER_CAPACITY = {'powerSocket': 1, 'ups': 4}
CABLE_RESERVE = 1.10
CABLE_END_ALLOWANCE_M = 1.0
LAN_LIMIT_M = 90.0
WORKPLACE_AREA_TARGET_M2 = 4.5
DOOR_CLEARANCE_M = 0.9
ASSUMPTIONS = (
    'Длина: |ΔX| + |ΔY| + |ΔZ|, плюс 1 м на концы и 10 % запаса. Этажи имеют общую систему XY; препятствия, стояки и высоты подключения не моделируются.',
    'Условные порты: коммутатор 24, роутер 4, конечное устройство 1, RJ-45 2. Электророзетка 1 выход, ИБП 4 выхода; реальные паспорта устройств не проверяются. Автосоединения не добавляют LAN свыше 90 м, не ищут маршрут через пассивные розетки.',
    'Смета детальных помещений содержит только нанесённые линии/розетки, ориентировочный кабель-канал без вычитания общих трасс, потребность в климате и свете. Патч-панели и патч-корды отдельно не подбираются. Питание до щита, сечения, автоматы, монтаж силовой сети и точные цены не определяются.',
    'Мощности типовые, не паспортные. ИБП — подбор модели по нагрузке и времени, не проверка установленной модели. Для неизвестной нагрузки требуется уточнение.',
    'Проверки 4,5 м²/место, зоны двери 0,9 м, окон и длины LAN 90 м — проектные ориентиры, не заключение о соблюдении норм.',
    'Количественные комнаты оцениваются прежним методом; их кабельные линии не входят в журнал. Итог не прибавляется автоматически к CAPEX/TCO: отдельно подтверждаются недостающие количества и дополнительная энергия.',
)


def port_key(value):
    value = value.strip().casefold()
    if value.isascii() and value.isdigit():
        return value.lstrip('0') or '0'
    for prefix in ('out-', 'in-'):
        if value.startswith(prefix):
            number = value[len(prefix):]
            if number.isascii() and number.isdigit():
                return prefix + (number.lstrip('0') or '0')
    return value


def name(item):
    return item.label or OBJECT_SPECS[item.kind].title


@dataclass(frozen=True)
class Issue:
    severity: str
    code: str
    text: str
    target: tuple[str, str] | None = None


@dataclass(frozen=True)
class CableRow:
    id: str
    kind: str
    source: str
    source_port: str
    target: str
    target_port: str
    horizontal_m: float
    vertical_m: float
    length_m: float


@dataclass(frozen=True)
class UpsRow:
    name: str
    choice: UpsChoice
    source: str


@dataclass(frozen=True)
class EngineeringResult:
    rooms: tuple[RoomEstimate, ...]
    cables: tuple[CableRow, ...]
    ups: tuple[UpsRow, ...]
    issues: tuple[Issue, ...]
    networks: tuple[tuple[str, ...], ...]
    lines: tuple[CostLine, ...]
    monthly_kwh: float
    monthly_energy_cost: float
    aggregate_rooms: int

    @property
    def total(self):
        return round(sum(line.total for line in self.lines), 2)

    @property
    def lan_m(self):
        return round(sum(row.length_m for row in self.cables if row.kind == 'lan'), 2)

    @property
    def power_m(self):
        return round(sum(row.length_m for row in self.cables if row.kind == 'power'), 2)


def coordinates(plan):
    elevations = {f.id: f.elevation_m for f in plan.floors}
    return {i: (r.x_m + o.x_m, r.y_m + o.y_m, elevations[r.floor_id])
            for i, (r, o) in plan.object_locations().items()}


def distance(a, b):
    return abs(a[0]-b[0]) + abs(a[1]-b[1]), abs(a[2]-b[2])


def length_m(a, b):
    horizontal, vertical = distance(a, b)
    return round((horizontal + vertical + CABLE_END_ALLOWANCE_M) * CABLE_RESERVE, 2)


def adjacency(plan, kind):
    graph = defaultdict(set)
    for c in plan.cables:
        if c.kind == kind:
            graph[c.from_id].add(c.to_id)
            graph[c.to_id].add(c.from_id)
    return graph


def reachable(start, graph, allowed):
    seen, pending = {start}, [start]
    while pending:
        for other in graph.get(pending.pop(), ()):
            if other in allowed and other not in seen:
                seen.add(other)
                pending.append(other)
    return seen


def _power_pair(a, b):
    # Return (source, load) independent of stored cable direction.
    for source, load in ((a, b), (b, a)):
        if (source.kind in POWER_SOURCES and
                (load.kind in POWER_LOAD_W or load.kind == 'peripheral' or
                 (source.kind == 'powerSocket' and load.kind == 'ups'))):
            return source, load
    return None


def suggest_connections(plan: SpatialPlan, *, lan=True, power=True) -> SpatialPlan:
    """Only add missing links; preserve all manual links/ports. No fabricated devices.

    Existing ambiguous/unnumbered links occupy capacity too. A client with any
    existing link is not rewritten. Hubs are connected to routers when possible;
    direct client links bypass passive sockets (user can route manually).
    """
    locations = plan.object_locations()
    pos = coordinates(plan)
    objects = {i: o for i, (_, o) in locations.items()}
    cables = list(plan.cables)
    for kind in ('lan', 'power'):
        if not (lan if kind == 'lan' else power):
            continue
        graph = adjacency(plan, kind)
        degree = Counter()
        used = defaultdict(set)
        feeds = Counter()
        output = Counter()
        for c in cables:
            if c.kind != kind:
                continue
            for i, p in ((c.from_id, c.from_port), (c.to_id, c.to_port)):
                degree[i] += 1
                used[i].add(port_key(p))
            if kind == 'power':
                pair = _power_pair(objects[c.from_id], objects[c.to_id])
                if pair:
                    output[pair[0].id] += 1
                    feeds[pair[1].id] += 1
                else:
                    # Ambiguous manual wiring occupies potential output capacity.
                    for i in (c.from_id,c.to_id):
                        if objects[i].kind in POWER_SOURCES:
                            output[i] += 1
        def port(i, prefix='', capacity=None):
            for n in range(1, (capacity if capacity is not None else degree[i] + len(used[i]) + 1) + 1):
                value = f'{prefix}{n}'
                if port_key(value) not in used[i]:
                    used[i].add(port_key(value))
                    return value
            return None
        def add(a, b):
            if kind == 'lan' and length_m(pos[a],pos[b]) > LAN_LIMIT_M:
                return False
            if kind == 'lan':
                pa, pb = port(a, capacity=LAN_CAPACITY[objects[a].kind]), port(b, capacity=LAN_CAPACITY[objects[b].kind])
            else:
                pa, pb = port(a, 'OUT-', POWER_CAPACITY[objects[a].kind]), port(b, 'IN-')
            if pa is None or pb is None:
                return False
            cables.append(Cable(new_id(), kind, a, b, pa, pb))
            degree[a] += 1
            degree[b] += 1
            graph[a].add(b)
            graph[b].add(a)
            return True
        def closest(i, candidates):
            return sorted(candidates, key=lambda j: (sum(distance(pos[i], pos[j])), j))
        if kind == 'lan':
            hubs = [i for i, o in objects.items() if o.kind in HUBS]
            routers = [i for i in hubs if objects[i].kind == 'router']
            # Reserve uplink capacity before client links; never create a cycle.
            for i in sorted(hubs):
                if objects[i].kind != 'switch' or degree[i] >= LAN_CAPACITY['switch']:
                    continue
                connected = reachable(i, graph, set(hubs) | {j for j,o in objects.items() if o.kind == 'lanSocket'})
                if connected.intersection(routers):
                    continue
                for j in closest(i, (j for j in routers if j not in connected and degree[j] < LAN_CAPACITY['router'])):
                    if add(i, j):
                        break
            for i in sorted(objects):
                if objects[i].kind not in LAN_CLIENTS or degree[i]:
                    continue
                for j in closest(i, (j for j in hubs if degree[j] < LAN_CAPACITY[objects[j].kind])):
                    if add(i, j):
                        break
        else:
            # Connect UPS inputs first. No automatic UPS-to-UPS chain.
            for i in sorted(objects, key=lambda i: (objects[i].kind != 'ups', i)):
                item = objects[i]
                if item.kind not in POWER_LOAD_W and item.kind != 'ups':
                    continue
                if feeds[i] or (degree[i] and item.kind != 'ups'):
                    continue
                sources = [j for j, o in objects.items() if _power_pair(o, item) == (o, item)
                           and j != i and output[j] < POWER_CAPACITY[o.kind]
                           and i not in graph[j]]
                # Avoid automatically feeding cooling from a UPS.
                sources = [j for j in sources if item.kind != 'aircon' or objects[j].kind == 'powerSocket']
                for j in closest(i, sources):
                    if add(j, i):
                        output[j] += 1
                        feeds[i] += 1
                        break
    return replace(plan, cables=tuple(cables))


def _overlaps(a, b):
    return min(a[2], b[2]) - max(a[0], b[0]) > 1e-8 and min(a[3], b[3]) - max(a[1], b[1]) > 1e-8


def _door_zone(room, o):
    a, b = o.offset_m-o.width_m/2, o.offset_m+o.width_m/2
    depth = min(DOOR_CLEARANCE_M, room.length_m if o.wall in ('top', 'bottom') else room.width_m)
    return {'top': (a, 0, b, depth), 'bottom': (a, room.length_m-depth, b, room.length_m),
            'left': (0, a, depth, b), 'right': (room.width_m-depth, a, room.width_m, b)}[o.wall]


def analyze(plan: SpatialPlan, prices: RoomPrices | None = None, *, ups_minutes=15., ups_for_workstations=False):
    prices = prices or RoomPrices()
    if not isfinite(ups_minutes) or ups_minutes <= 0 or any(not isfinite(v) or v < 0 for v in vars(prices).values()) or prices.luminaire_flux_lm <= 0:
        raise ValueError('Некорректные цены, световой поток или время ИБП')
    loc = plan.object_locations()
    pos = coordinates(plan)
    floors = {f.id: f.name for f in plan.floors}
    objects = {i: o for i, (_, o) in loc.items()}
    issues, rows, estimates, ups_rows, networks = [], [], [], [], []
    def issue(code, text, target=None, severity='warning'):
        issues.append(Issue(severity, code, text, target))
    prefixes = Counter(i[:8] for i in objects)
    def full(i):
        r, o = loc[i]
        mark = i[:8] if prefixes[i[:8]] == 1 else i
        return f'{floors[r.floor_id]} / {r.name} / {name(o)} [{mark}]' 
    lan_graph = adjacency(plan, 'lan')
    ports, degree, outputs = Counter(), Counter(), Counter()
    loads = defaultdict(set)
    feeds = defaultdict(set)
    feed_count = Counter()
    room_cables = defaultdict(list)
    # Assign cross-room cable costs once, to a canonical endpoint room (direction invariant).
    for c in plan.cables:
        a, b = objects[c.from_id], objects[c.to_id]
        h, v = distance(pos[a.id], pos[b.id])
        row = CableRow(c.id, c.kind, full(a.id), c.from_port, full(b.id), c.to_port, h, v, length_m(pos[a.id], pos[b.id]))
        rows.append(row)
        room_cables[min(loc[a.id][0].id, loc[b.id][0].id)].append(row)
        for i, p in ((a.id, c.from_port), (b.id, c.to_port)):
            degree[c.kind, i] += 1
            if p.strip():
                ports[c.kind, i, port_key(p)] += 1
                if c.kind == 'lan' and objects[i].kind in LAN_CAPACITY and p.strip().isascii() and p.strip().isdigit():
                    # Do not parse arbitrarily large imported numeric labels.
                    token = p.strip().lstrip('0') or '0'
                    if len(token) > 2 or not 1 <= int(token) <= LAN_CAPACITY[objects[i].kind]:
                        issue('port_range', f'{full(i)}: номер порта {p} вне условного диапазона', ('cable', c.id))
            else:
                issue('port_unknown', f'{full(i)}: порт не задан ({c.kind})', ('cable', c.id), 'info')
        if c.kind == 'lan':
            if a.kind not in LAN_KINDS or b.kind not in LAN_KINDS:
                issue('lan_type', 'LAN соединяет несовместимые типы объектов', ('cable', c.id))
            if row.length_m > LAN_LIMIT_M:
                issue('lan_length', f'Оценочная длина LAN {row.length_m:g} м > {LAN_LIMIT_M:g} м', ('cable', c.id))
        else:
            pair = _power_pair(a, b)
            if pair is None:
                issue('power_type', 'Не определены источник и потребитель питания', ('cable', c.id))
            else:
                source, load = pair
                outputs[source.id] += 1
                feeds[load.id].add(source.id)
                feed_count[load.id] += 1
                if source.kind == 'ups':
                    loads[source.id].add(load.id)
    for (kind, i, p), n in ports.items():
        if n > 1:
            issue('port_reuse', f'{full(i)}: порт {p} используется {n} раз ({kind})', ('object', i))
    traversable = {j for j,t in objects.items() if t.kind in HUBS | {'lanSocket'}}
    for i, o in objects.items():
        if o.kind in LAN_CAPACITY and degree['lan', i] > LAN_CAPACITY[o.kind]:
            issue('lan_capacity', f'{full(i)}: {degree["lan", i]} линий, условный предел {LAN_CAPACITY[o.kind]}', ('object', i))
        if o.kind in POWER_CAPACITY and outputs[i] > POWER_CAPACITY[o.kind]:
            issue('power_capacity', f'{full(i)}: {outputs[i]} выходов, условный предел {POWER_CAPACITY[o.kind]}', ('object', i))
        if feed_count[i] > 1:
            issue('multiple_power', f'{full(i)}: несколько линий питания; резервирование и распределение нагрузки не определены', ('object', i))
        if o.kind in LAN_CLIENTS:
            if not any(objects[j].kind in HUBS for j in reachable(i, lan_graph, traversable)):
                issue('lan_disconnected', f'{full(i)}: нет пути к коммутатору/роутеру', ('object', i))
        if o.kind in POWER_LOAD_W or o.kind == 'ups':
            if not feeds[i]:
                issue('power_disconnected', f'{full(i)}: источник питания не задан', ('object', i))
        if o.kind == 'network_device':
            issue('unknown_network_role', f'{full(i)}: тип сетевого устройства не уточнён; для автосоединений выберите коммутатор или роутер', ('object', i), 'info')
        if o.kind == 'peripheral':
            issue('unknown_power', f'{full(i)}: мощность периферии неизвестна, не включена в расчёт', ('object', i))
    valid_lan = {i for i,o in objects.items() if o.kind in LAN_KINDS}
    pending = set(valid_lan)
    while pending:
        connected = reachable(min(pending), lan_graph, valid_lan)
        pending -= connected
        networks.append(tuple(full(i) for i in sorted(connected)))
    for a,b in combinations(plan.rooms, 2):
        if a.floor_id == b.floor_id and _overlaps((a.x_m,a.y_m,a.x_m+a.width_m,a.y_m+a.length_m), (b.x_m,b.y_m,b.x_m+b.width_m,b.y_m+b.length_m)):
            issue('room_overlap', f'{a.name} / {b.name}: пересечение помещений', ('room', a.id))
    aggregate = []
    fallback_load = 0.
    for room in plan.rooms:
        r = room.aggregate_room()
        if room.declared is not None:
            aggregate.append(r)
            estimates.append(estimate_room(r, prices))
            issue('aggregate', f'{room.name}: только количественная оценка, геометрические проверки недоступны', ('room', room.id), 'info')
            continue
        if r.workstations and room.area/r.workstations < WORKPLACE_AREA_TARGET_M2:
            issue('area', f'{room.name}: {room.area/r.workstations:.2f} м² на место; ориентир {WORKPLACE_AREA_TARGET_M2:g}', ('room', room.id))
        if r.workstations and not r.has_windows and not r.server_room:
            issue('windows', f'{room.name}: на плане нет окон; естественное освещение не оценено', ('room', room.id))
        if room.height_m <= WORK_SURFACE_M:
            issue('height', f'{room.name}: высота ниже/равна рабочей поверхности; освещение приблизительно', ('room', room.id))
        for a,b in combinations(room.objects, 2):
            if _overlaps(a.bounds,b.bounds):
                issue('object_overlap', f'{room.name}: {name(a)} / {name(b)} пересекаются', ('object', a.id))
        for a,b in combinations(room.openings, 2):
            if a.wall == b.wall and abs(a.offset_m-b.offset_m) < (a.width_m+b.width_m)/2-1e-8:
                issue('opening_overlap', f'{room.name}: проёмы пересекаются', ('opening', a.id))
        for o in room.openings:
            if o.kind == 'door':
                for item in room.objects:
                    if _overlaps(_door_zone(room, o), item.bounds):
                        issue('door_clearance', f'{room.name}: {name(item)} в условной зоне двери', ('object', item.id))
        equipment = sum(POWER_LOAD_W.get(o.kind, 0) for o in room.objects if o.kind != 'aircon')
        heat = room.area*room.height_m*BUILDING_HEAT_W_PER_M3['windows' if r.has_windows else 'no_windows'] + (0 if room.server_room else r.workstations*PERSON_HEAT_W) + equipment
        # Reuse the existing lighting calculation (height-aware), override climate by actual typed objects.
        base = estimate_room(r, prices, height_m=room.height_m)
        needed = ceil(heat*COOLING_RESERVE/AIRCON_COOLING_W) if heat else 0
        placed = sum(o.kind == 'aircon' for o in room.objects)
        if needed > placed:
            issue('cooling', f'{room.name}: расчётная потребность {needed} сплит-систем, размещено {placed}', ('room', room.id), 'info')
        # Estimate required provision, not an incremental purchase. Placed excess still consumes energy.
        aircons = max(placed, needed)
        lines = [l for l in base.lines if l.group == 'Освещение']
        if aircons:
            lines.append(CostLine('Климат','Сплит-система 3,5 кВт с монтажом','шт.',aircons,prices.aircon+prices.aircon_install))
        if room_cables[room.id]:
            for kind, group, title, price in (('lan','СКС','Кабель LAN (оценка)',prices.lan_cable_per_m), ('power','Электрика','Кабель питания (оценка)',prices.power_cable_per_m)):
                subset = [c for c in room_cables[room.id] if c.kind == kind]
                if subset:
                    lines.append(CostLine(group,title,'м',round(sum(c.length_m for c in subset),2),price))
                    if kind == 'lan':
                        lines.extend((CostLine(group,'Коннекторы RJ-45 (+10 %)','шт.',ceil(len(subset)*2*1.1),prices.connector), CostLine(group,'Монтаж линии','шт.',len(subset),prices.install_per_point)))
            lines.append(CostLine('СКС','Кабель-канал 2 м (без объединения трасс)','шт.',ceil(sum(c.length_m for c in room_cables[room.id])/CHANNEL_PIECE_M),prices.channel_piece))
        for kind,group,title,price in (('lanSocket','СКС','Розетка RJ-45',prices.lan_socket),('powerSocket','Электрика','Электророзетка',prices.power_socket)):
            n = sum(o.kind == kind for o in room.objects)
            if n:
                lines.append(CostLine(group,title,'шт.',n,price))
        technical = room.server_room or (not r.workstations and r.servers > 0)
        kwh = round((base.lighting_power_w*(44 if technical else 176) + aircons*AIRCON_POWER_W*(720 if technical else 176)*.5)/1000,1)
        lan = [c for c in room_cables[room.id] if c.kind == 'lan']
        estimates.append(replace(base,lan_cables=len(lan),lan_meters=round(sum(c.length_m for c in lan),2),heat_w=round(heat),required_cooling_w=round(heat*COOLING_RESERVE),aircons=aircons,monthly_kwh=kwh,lines=tuple(lines)))
        for o in room.objects:
            if o.kind in ({'server','switch','router','network_device','wifi'} | ({'workstation'} if ups_for_workstations else set())) and not any(objects[i].kind == 'ups' for i in feeds[o.id]):
                fallback_load += POWER_LOAD_W[o.kind]
    for i,o in objects.items():
        if o.kind == 'ups':
            load = sum(POWER_LOAD_W.get(j.kind,0) for j in (objects[x] for x in loads[i]))
            ups_rows.append(UpsRow(full(i), choose_ups(load, ups_minutes), 'Подключённые потребители'))
    fallback_load += critical_load_w(aggregate, include_workstations=ups_for_workstations)
    if fallback_load:
        ups_rows.append(UpsRow('Нераспределённая критическая нагрузка',choose_ups(fallback_load,ups_minutes),'Оценка по составу; требуется распределение'))
    lines = [l for e in estimates for l in e.lines]
    for u in ups_rows:
        if u.choice.model:
            lines.append(CostLine('ИБП',f'{u.name}: {u.choice.model.va} ВА + {u.choice.packs} блоков','компл.',1,u.choice.price))
        elif u.choice.load_w:
            issue('ups_unavailable',f'{u.name}: нет подходящего типового ИБП для {u.choice.load_w:g} Вт')
    kwh = round(sum(e.monthly_kwh for e in estimates),1)
    return EngineeringResult(tuple(estimates),tuple(rows),tuple(ups_rows),tuple(issues),tuple(networks),tuple(lines),kwh,round(kwh*prices.tariff_per_kwh,2),len(aggregate))
