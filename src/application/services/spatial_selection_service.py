"""Read-only reconciliation of plan objects against current Hybrid winners.

No catalogue fallback, no inferred purchases, no silent reassignment. Software
assignments are descriptive: licensing terms are not assumed to be per device.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import isfinite
from typing import Any, Mapping

from domain.planning.spatial import ComponentRef, SpatialPlan

SCOPES = ("technical", "software")
NETWORK_KINDS = frozenset({"switch", "router", "wifi", "network_device", "rack"})
CLIENT_KINDS = frozenset({"workstation", "printer", "peripheral"})
HARDWARE_TYPES = {
    "server": frozenset({"server"}),
    "workstation": frozenset({"workstation"}),
    "peripheral": frozenset({"printer", "peripheral"}),
    "network_device": NETWORK_KINDS,
}
HARDWARE_CATEGORIES = {"server": frozenset({"server"}), "client": CLIENT_KINDS, "network": NETWORK_KINDS}
SOFTWARE_TYPES = {"software_license", "software_subscription", "software_service"}
SOFTWARE_CATEGORIES = {"licenses", "subscription_licenses"}


@dataclass(frozen=True, slots=True)
class SelectedComponent:
    ref: ComponentRef
    quantity: float
    allowed_kinds: frozenset[str]  # empty for software


@dataclass(frozen=True, slots=True)
class SelectionInventory:
    components: tuple[SelectedComponent, ...]
    unavailable_scopes: tuple[str, ...]
    ambiguous_refs: frozenset[ComponentRef]
    issues: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Allocation:
    ref: ComponentRef
    object_ids: tuple[str, ...]
    selected_quantity: float | None
    status: str  # matched / unplaced / overallocated / incompatible / unavailable / missing / ambiguous
    incompatible_object_ids: tuple[str, ...] = ()

    @property
    def placed(self) -> int:
        return len(self.object_ids)

    @property
    def remaining_hardware(self) -> float | None:
        if self.ref.scope != "technical" or self.selected_quantity is None or self.incompatible_object_ids:
            return None
        return self.selected_quantity - self.placed


def _string(value: Any) -> str:
    return str(value) if value is not None else ""


def selected_inventory(candidates: Mapping[str, Mapping[str, Any] | None]) -> SelectionInventory:
    components: list[SelectedComponent] = []
    unavailable: list[str] = []
    issues: list[str] = []
    seen: Counter[ComponentRef] = Counter()
    invalid: set[ComponentRef] = set()
    for scope in SCOPES:
        candidate = candidates.get(scope)
        rows = candidate.get("components") if isinstance(candidate, Mapping) else None
        if not isinstance(rows, (list, tuple)):
            unavailable.append(scope)
            continue
        for row in rows:
            if not isinstance(row, Mapping):
                issues.append(f"{scope}: некорректная строка выбранной конфигурации")
                continue
            category = _string(row.get("source_category") or row.get("category"))
            ctype = _string(row.get("component_type"))
            # Explicit types win; do not infer physical equipment from a rental/service.
            if scope == "technical":
                if category not in (*HARDWARE_CATEGORIES, "solution_components"):
                    continue
                allowed = HARDWARE_TYPES.get(ctype) if ctype else HARDWARE_CATEGORIES.get(category)
                if not allowed:
                    continue
            else:
                if category not in (*SOFTWARE_CATEGORIES, "solution_components"):
                    continue
                if ctype and ctype not in SOFTWARE_TYPES:
                    continue
                if not ctype and category not in SOFTWARE_CATEGORIES:
                    continue
                allowed = frozenset()
            try:
                ref = ComponentRef(scope, category, _string(row.get("id")), _string(row.get("name")))
            except ValueError:
                issues.append(f"{scope}: позиция без идентификатора или названия: {row.get('name', '')}")
                continue
            seen[ref] += 1
            try:
                raw = row.get("quantity", 1)
                if isinstance(raw, bool):
                    raise ValueError
                quantity = float(raw)
                if not isfinite(quantity) or quantity < 0:
                    raise ValueError
            except (TypeError, ValueError, OverflowError):
                invalid.add(ref)
                issues.append(f"{ref.name}: некорректное количество")
                continue
            components.append(SelectedComponent(ref, quantity, allowed))
    # A duplicate full identity is not a safe link, even when quantities agree.
    ambiguous = frozenset(ref for ref, count in seen.items() if count > 1) | invalid
    return SelectionInventory(tuple(c for c in components if c.ref not in ambiguous), tuple(unavailable), ambiguous, tuple(issues))


def reconcile_allocations(plan: SpatialPlan, inventory: SelectionInventory) -> tuple[Allocation, ...]:
    linked: dict[ComponentRef, list[tuple[str, str]]] = defaultdict(list)
    for room in plan.rooms:
        for item in room.objects:
            refs = ((item.hardware,) if item.hardware else ()) + item.software
            for ref in refs:
                linked[ref].append((item.id, item.kind))
    entries = {item.ref: item for item in inventory.components}
    result = []
    # Report unplaced selected hardware as well as all explicit links.
    refs = dict.fromkeys((*entries, *linked, *sorted(inventory.ambiguous_refs, key=lambda r: (r.scope, r.category, r.component_id, r.name))))
    for ref in refs:
        locations = linked.get(ref, [])
        item = entries.get(ref)
        object_ids = tuple(object_id for object_id, _ in locations)
        incompatible = ()
        if ref.scope in inventory.unavailable_scopes:
            status = "unavailable"
        elif ref in inventory.ambiguous_refs:
            status = "ambiguous"
        elif item is None:
            status = "missing"
        elif ref.scope == "technical":
            incompatible = tuple(object_id for object_id, kind in locations if kind not in item.allowed_kinds)
            if incompatible:
                status = "incompatible"
            elif len(object_ids) > item.quantity:
                status = "overallocated"
            elif len(object_ids) < item.quantity:
                status = "unplaced"
            else:
                status = "matched"
        else:
            # We know the selected contract quantity, not its licensing metric.
            status = "matched" if object_ids else "unplaced"
        result.append(Allocation(ref, object_ids, item.quantity if item else None, status, incompatible))
    return tuple(result)
