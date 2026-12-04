"""Small helpers to keep screen settings of the planning tabs in the active session.

The values live next to the other session state under their own key, so they survive
a restart and follow «Сессии» like the NPV draft does. Nothing here marks analysis
results as stale: these are inputs of independent calculations.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

from ui_qt.presenters.app_presenter import QtAppPresenter


def load_extra(app: QtAppPresenter, key: str) -> dict[str, Any]:
    try:
        state = app.session_store.session_state()
    except Exception:  # pragma: no cover - storage fallback
        return {}
    payload = state.get(key, {})
    return deepcopy(dict(payload)) if isinstance(payload, Mapping) else {}


def save_extra(app: QtAppPresenter, key: str, payload: Mapping[str, Any]) -> None:
    data = deepcopy(dict(payload))

    def persist(state: dict[str, Any]) -> None:
        if key == "rooms_settings":
            _invalidate_rooms_finance(app, state, data)
        state[key] = data

    app.session_store.mutate_active_state(persist, history_label=f"Параметры: {key}")


def save_extras(app: QtAppPresenter, payloads: Mapping[str, Mapping[str, Any]], *, label: str) -> None:
    """Commit a group of planning settings as a single undoable operation."""
    data = deepcopy({key: dict(payload) for key, payload in payloads.items()})

    def persist(state: dict[str, Any]) -> None:
        if "rooms_settings" in data:
            _invalidate_rooms_finance(app, state, data["rooms_settings"])
        state.update(data)

    app.session_store.mutate_active_state(persist, history_label=label)


def _invalidate_rooms_finance(app, state, new):
    if not state.get("spatial_finance_review"):
        return
    from ui_qt.presenters.rooms_presenter import RoomsSettings
    before = RoomsSettings.from_mapping(state.get("rooms_settings", {}))
    after = RoomsSettings.from_mapping(new)
    def inputs(s):
        return s.ups_minutes, s.ups_for_workstations, s.tariff_per_kwh
    if inputs(before) != inputs(after):
        app.session_store._mark_stale_in_state(state, ("npv", "npv_basis"))
