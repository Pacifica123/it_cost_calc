from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from ui_qt.presenters.app_presenter import QtAppPresenter


@dataclass(frozen=True)
class NpvInput:
    investment: float
    discount_rate: float
    cash_flows: tuple[float, ...]
    annual_effect: float = 0.0
    horizon_years: int = 5


@dataclass(frozen=True)
class NpvChartPoint:
    year: int
    accumulated_npv: float


@dataclass(frozen=True)
class NpvSummary:
    npv: float
    investment: float
    rate: float
    years: int
    final_accumulated: float
    status: str


class NpvPresenter:
    """Qt presenter for NPV without QWidget or Tkinter dependencies."""

    def __init__(self, app_presenter: QtAppPresenter | None = None) -> None:
        self.app_presenter = app_presenter or QtAppPresenter()
        saved_basis = self.app_presenter.get_npv_basis()
        saved_report = self.app_presenter.get_npv_report()
        raw_basis = self.app_presenter.session_store.session_state().get("npv_basis", {})
        self._stale_basis = bool(not saved_basis and isinstance(raw_basis, Mapping) and (raw_basis.get("cost_signature") or raw_basis.get("financial_source")))
        self._financial_basis: dict[str, Any] | None = deepcopy(saved_basis) if saved_basis else None
        self._last_report: dict[str, Any] | None = deepcopy(saved_report) if saved_report else None

    def default_input(self) -> NpvInput:
        saved = self.app_presenter.get_npv_inputs()
        if saved:
            horizon = max(int(saved.get("horizon_years", 5) or 5), 1)
            cash_flows = tuple(float(value) for value in saved.get("cash_flows", ()))
            if not cash_flows:
                cash_flows = tuple(0.0 for _ in range(horizon))
            return NpvInput(
                investment=float(saved.get("investment", 0.0) or 0.0),
                discount_rate=float(saved.get("discount_rate", 0.1) or 0.0),
                cash_flows=cash_flows,
                annual_effect=float(saved.get("annual_effect", 0.0) or 0.0),
                horizon_years=horizon,
            )
        return NpvInput(
            investment=0.0,
            discount_rate=0.1,
            cash_flows=tuple(0.0 for _ in range(5)),
            annual_effect=0.0,
            horizon_years=5,
        )

    def saved_report(self) -> dict[str, Any]:
        return deepcopy(self._last_report or {})

    def has_saved_basis(self) -> bool:
        return bool(self._financial_basis)

    def prepare_from_costs(
        self,
        *,
        horizon_years: int,
        annual_effect: float,
        discount_rate: float,
    ) -> NpvInput:
        basis = self.app_presenter.prepare_npv_basis_from_current_costs(
            horizon_years=horizon_years,
            annual_effect=annual_effect,
            discount_rate=discount_rate,
        )
        self._financial_basis = deepcopy(basis)
        self._stale_basis = False
        self._last_report = None
        return NpvInput(
            investment=float(basis.get("investment", 0.0) or 0.0),
            discount_rate=discount_rate,
            cash_flows=tuple(float(value) for value in basis.get("cash_flows", [])),
            annual_effect=annual_effect,
            horizon_years=int(basis.get("horizon_years", horizon_years) or horizon_years),
        )

    def calculate(self, values: NpvInput | Mapping[str, Any]) -> dict[str, Any]:
        if self._stale_basis or not self.app_presenter._financial_basis_current(self._financial_basis):
            raise ValueError("Финансовая основа изменилась: загрузите текущий TCO или явно измените ручные расходы.")
        npv_input = self._ensure_input(values)
        financial_basis = deepcopy(self._financial_basis) if self._financial_basis else None
        if financial_basis is not None:
            financial_basis["discount_rate"] = npv_input.discount_rate
            financial_basis["horizon_years"] = len(npv_input.cash_flows)
        self.app_presenter.save_npv_draft(
            investment=npv_input.investment,
            discount_rate=npv_input.discount_rate,
            cash_flows=list(npv_input.cash_flows),
            annual_effect=npv_input.annual_effect,
            horizon_years=npv_input.horizon_years,
            financial_basis=financial_basis,
        )
        report = self.app_presenter.build_npv_report(
            investment=npv_input.investment,
            discount_rate=npv_input.discount_rate,
            cash_flows=list(npv_input.cash_flows),
            financial_basis=financial_basis,
        )
        report["discount_rate"] = npv_input.discount_rate
        self._last_report = deepcopy(report)
        return report

    def clear_basis(self) -> None:
        self._financial_basis = None
        self._stale_basis = False

    def basis_is_stale(self) -> bool:
        return self._stale_basis or not self.app_presenter._financial_basis_current(self._financial_basis)

    def summary(self, report: Mapping[str, Any] | None = None) -> NpvSummary:
        payload = dict(report or self._last_report or {})
        rows = list(payload.get("rows", []))
        npv_value = float(payload.get("npv", 0.0) or 0.0)
        investment = self._row_number(rows[0], "investment") if rows else 0.0
        rate = self._basis_rate(payload)
        final_accumulated = (
            self._row_number(rows[-1], "accumulated_npv") if rows else npv_value
        )
        years = max(len(rows) - 1, 0)
        if not rows:
            status = "Нет расчёта"
        elif npv_value >= 0:
            status = "Окупается"
        else:
            status = "Не окупается"
        return NpvSummary(
            npv=npv_value,
            investment=investment,
            rate=rate,
            years=years,
            final_accumulated=final_accumulated,
            status=status,
        )

    def chart_points(self, report: Mapping[str, Any] | None = None) -> list[NpvChartPoint]:
        payload = dict(report or self._last_report or {})
        raw_points = payload.get("accumulated_points")
        if isinstance(raw_points, Sequence) and not isinstance(raw_points, (str, bytes)):
            return [
                NpvChartPoint(year=index, accumulated_npv=float(value or 0.0))
                for index, value in enumerate(raw_points)
            ]

        rows = list(payload.get("rows", []))
        points: list[NpvChartPoint] = []
        for index, row in enumerate(rows):
            if not isinstance(row, Mapping):
                continue
            year = int(float(row.get("year", index) or 0))
            points.append(
                NpvChartPoint(
                    year=year,
                    accumulated_npv=float(row.get("accumulated_npv", 0.0) or 0.0),
                )
            )
        return points

    def table_rows(self, report: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
        payload = dict(report or self._last_report or {})
        rows = list(payload.get("rows", []))
        return [self._format_table_row(row) for row in rows]

    def basis_rows(self, report: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
        payload = dict(report or self._last_report or {})
        basis = payload.get("financial_basis")
        if not isinstance(basis, Mapping):
            basis = self._financial_basis or {}
        sources = basis.get("cost_sources", {}) if isinstance(basis, Mapping) else {}
        if not isinstance(sources, Mapping):
            sources = {}
        rows = [
            {"name": "CAPEX", "value": float(sources.get("capex", 0.0) or 0.0)},
            {"name": "Разово", "value": float(sources.get("one_time_costs", 0.0) or 0.0)},
            {"name": "OPEX/мес", "value": float(sources.get("monthly_opex", 0.0) or 0.0)},
            {"name": "Энергия", "value": float(sources.get("electricity_monthly_cost", 0.0) or 0.0)},
        ]
        spatial = basis.get("financial_source", {}).get("spatial_finance", {}) if isinstance(basis.get("financial_source"), Mapping) else {}
        if spatial:
            rows.extend([{"name": "В т.ч. CAPEX помещений", "value": float(spatial.get("capex") or 0)},
                         {"name": "В т.ч. монтаж помещений", "value": float(spatial.get("one_time") or 0)},
                         {"name": "В т.ч. энергия помещений/мес", "value": float(spatial.get("energy_monthly") or 0)}])
        break_even = basis.get("break_even_annual_effect") if isinstance(basis, Mapping) else None
        if break_even is not None:
            rows.append(
                {
                    "name": "Безубыт. эффект/год",
                    "value": float(break_even),
                }
            )
        return rows

    def warnings(self, report: Mapping[str, Any] | None = None) -> list[str]:
        payload = dict(report or self._last_report or {})
        warnings = payload.get("warnings", [])
        return [str(value) for value in warnings]

    def basis_source_status(self) -> str:
        basis = self._financial_basis or {}
        source = basis.get("financial_source") if isinstance(basis, Mapping) else None
        if isinstance(source, Mapping):
            return str(source.get("status") or "missing")
        return "missing"

    def _ensure_input(self, values: NpvInput | Mapping[str, Any]) -> NpvInput:
        if isinstance(values, NpvInput):
            return values
        cash_flows = values.get("cash_flows", ())
        return NpvInput(
            investment=float(values.get("investment", 0.0) or 0.0),
            discount_rate=float(values.get("discount_rate", 0.0) or 0.0),
            cash_flows=tuple(float(value) for value in cash_flows),
            annual_effect=float(values.get("annual_effect", 0.0) or 0.0),
            horizon_years=int(values.get("horizon_years", 0) or 0),
        )

    def _format_table_row(self, row: Mapping[str, Any]) -> dict[str, Any]:
        discount_factor = row.get("discount_factor")
        return {
            "year": int(float(row.get("year", 0) or 0)),
            "cash_flow": float(row.get("cash_flow", 0.0) or 0.0),
            "discount_factor": "—" if discount_factor is None else f"{float(discount_factor):.4f}",
            "present_value": float(row.get("present_value", 0.0) or 0.0),
            "accumulated_npv": float(row.get("accumulated_npv", 0.0) or 0.0),
        }

    def _basis_rate(self, payload: Mapping[str, Any]) -> float:
        if "discount_rate" in payload:
            return float(payload.get("discount_rate", 0.0) or 0.0)
        basis = payload.get("financial_basis")
        if isinstance(basis, Mapping) and "discount_rate" in basis:
            return float(basis.get("discount_rate", 0.0) or 0.0)
        if self._financial_basis and "discount_rate" in self._financial_basis:
            return float(self._financial_basis.get("discount_rate", 0.0) or 0.0)
        return 0.0

    @staticmethod
    def _row_number(rows: Mapping[str, Any] | Any, key: str) -> float:
        if not isinstance(rows, Mapping):
            return 0.0
        return float(rows.get(key, 0.0) or 0.0)


def parse_cash_flows(text: str, *, fallback_years: int = 5, fallback_value: float = 0.0) -> tuple[float, ...]:
    """Parse comma-separated cash flows for UI and tests."""

    parts = [part.strip() for part in text.replace(";", ",").split(",")]
    values = [float(part.replace(" ", "")) for part in parts if part]
    if values:
        return tuple(values)
    years = max(int(fallback_years), 1)
    return tuple(float(fallback_value) for _ in range(years))



def fit_cash_flows_to_horizon(
    values: Sequence[float],
    *,
    horizon_years: int,
    fallback_value: float = 0.0,
) -> tuple[float, ...]:
    """Trim or extend cash flows so the horizon field has real effect."""

    horizon = max(int(horizon_years), 1)
    normalized = [float(value) for value in values[:horizon]]
    if len(normalized) < horizon:
        normalized.extend(float(fallback_value) for _ in range(horizon - len(normalized)))
    return tuple(normalized)

def format_cash_flows(values: Sequence[float]) -> str:
    return ", ".join(f"{float(value):.2f}" for value in values)
