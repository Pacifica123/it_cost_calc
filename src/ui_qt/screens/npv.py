from __future__ import annotations

from ui_qt.models import RowTableModel
from ui_qt.presenters import NpvInput, NpvPresenter, QtAppPresenter
from ui_qt.presenters.npv_presenter import (
    fit_cash_flows_to_horizon,
    format_cash_flows,
    parse_cash_flows,
)
from ui_qt.widgets import CollapsibleSection, CompactLabel, EmptyState, InfoHint
from ui_qt.widgets.npv_chart import NpvChart
from ui_qt.widgets.analysis_chart import AnalysisChart
from ui_qt.presenters.npv_risk_presenter import NpvRiskPresenter, RiskSettings

try:
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtGui import QDoubleValidator, QIntValidator
    from PySide6.QtWidgets import (
        QFrame,
        QLabel,
        QGridLayout,
        QHBoxLayout,
        QHeaderView,
        QLineEdit,
        QPushButton,
        QScrollArea,
        QStackedLayout,
        QTableView,
        QVBoxLayout,
        QWidget,
    )
except ModuleNotFoundError as exc:
    if exc.name != "PySide6":
        raise
    Qt = QTimer = None  # type: ignore[assignment]
    QDoubleValidator = QIntValidator = None  # type: ignore[assignment]
    QLabel = None  # type: ignore[assignment]
    QFrame = QGridLayout = QHBoxLayout = QHeaderView = QLineEdit = QPushButton = None  # type: ignore[assignment]
    QScrollArea = QStackedLayout = QTableView = QVBoxLayout = None  # type: ignore[assignment]
    QWidget = object  # type: ignore[assignment,misc]


class NpvScreen(QWidget):  # type: ignore[misc,valid-type]
    """Compact Qt screen for NPV analysis."""

    def __init__(
        self,
        app_presenter: QtAppPresenter | None = None,
        parent: QWidget | None = None,  # type: ignore[valid-type]
    ) -> None:
        if QLineEdit is None:
            raise RuntimeError("PySide6 is required to create NpvScreen")
        super().__init__(parent)
        self.presenter = NpvPresenter(app_presenter)
        self._basis_loaded = False
        self._flows_generated = True
        self._regenerate_flows_on_recalc = False
        self.cash_flow_model = RowTableModel(columns=self._columns(), headers=self._headers())
        self.basis_model = RowTableModel(columns=("name", "value"), headers={"name": "Источник", "value": "Сумма"})
        self._summary_labels: dict[str, CompactLabel] = {}
        self.risk_presenter = NpvRiskPresenter()
        self.metrics_model = RowTableModel(
            columns=("name", "value", "note"),
            headers={"name": "Показатель", "value": "Значение", "note": "Вывод"},
        )
        self.monte_carlo_model = RowTableModel(columns=("name", "value"), headers={"name": "Показатель", "value": "Значение"})
        self.tornado_model = RowTableModel(
            columns=("factor", "low", "high", "range", "break_even"),
            headers={
                "factor": "Фактор",
                "low": "Пессимистично",
                "high": "Оптимистично",
                "range": "Размах",
                "break_even": "Точка безубыточности",
            },
        )
        self.last_risk_view = None
        self._build_ui()
        self._setup_auto_recalculation()
        self._load_defaults()
        self._restore_saved_state()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        layout.addWidget(self._build_header(), 0)

        scroll = QScrollArea(self)
        scroll.setObjectName("contentArea")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        content = QWidget(scroll)
        content.setObjectName("contentArea")
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(10)
        content_layout.addWidget(self._build_summary(), 0)
        content_layout.addWidget(self._build_inputs(), 0)
        content_layout.addWidget(self._build_details(), 0)
        content_layout.addStretch(1)
        scroll.setWidget(content)

        layout.addWidget(scroll, 1)
        layout.addLayout(self._build_actions(), 0)

    def _build_header(self) -> QWidget:  # type: ignore[valid-type]
        header = QFrame(self)
        header.setObjectName("surface")
        row = QHBoxLayout(header)
        row.setContentsMargins(12, 8, 12, 8)
        row.setSpacing(8)
        row.addWidget(CompactLabel("NPV-модель", header), 0)
        row.addWidget(
            InfoHint(
                "Экран оценивает инвестиции, будущие потоки и дисконтирование по годам.",
                header,
            ),
            0,
        )
        row.addStretch(1)
        self.status_label = CompactLabel("Нет расчёта", header)
        row.addWidget(self.status_label, 0)
        return header

    def _build_summary(self) -> QWidget:  # type: ignore[valid-type]
        panel = QFrame(self)
        panel.setObjectName("surface")
        grid = QGridLayout(panel)
        grid.setContentsMargins(12, 10, 12, 10)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)
        for index, (key, label) in enumerate(
            (
                ("npv", "NPV"),
                ("investment", "Инвестиции"),
                ("years", "Лет"),
                ("status", "Статус"),
            )
        ):
            card = QFrame(panel)
            card.setObjectName("card")
            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(12, 10, 12, 10)
            card_layout.setSpacing(4)
            card_layout.addWidget(CompactLabel(label, card, object_name="pageStatus"), 0)
            value = CompactLabel("—", card, object_name="pageTitle")
            card_layout.addWidget(value, 0)
            self._summary_labels[key] = value
            grid.addWidget(card, 0, index)
            grid.setColumnStretch(index, 1)
        return panel

    def _build_inputs(self) -> QWidget:  # type: ignore[valid-type]
        panel = QFrame(self)
        panel.setObjectName("surface")
        grid = QGridLayout(panel)
        grid.setContentsMargins(12, 10, 12, 10)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)

        self.investment_input = self._line("0")
        self.rate_input = self._line("0.10")
        self.horizon_input = self._line("5")
        self.effect_input = self._line("0")

        if QDoubleValidator is not None:
            self.investment_input.setValidator(QDoubleValidator(0.0, 1_000_000_000_000.0, 2, self))
            self.rate_input.setValidator(QDoubleValidator(0.0, 10.0, 4, self))
            self.effect_input.setValidator(QDoubleValidator(-1_000_000_000_000.0, 1_000_000_000_000.0, 2, self))
        if QIntValidator is not None:
            self.horizon_input.setValidator(QIntValidator(1, 50, self))

        self._add_field(grid, "Инвестиции", self.investment_input, 0, 0)
        self._add_field(grid, "Ставка", self.rate_input, 0, 2)
        self._add_field(grid, "Лет", self.horizon_input, 1, 0)
        self._add_field(grid, "Эффект/год", self.effect_input, 1, 2)

        for column in (1, 3):
            grid.setColumnStretch(column, 1)
        return panel

    def _build_details(self) -> QWidget:  # type: ignore[valid-type]
        details = QWidget(self)
        details.setObjectName("contentArea")
        layout = QVBoxLayout(details)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(self._build_chart_section(), 0)
        layout.addWidget(self._build_profitability_section(), 0)
        layout.addWidget(self._build_risk_section(), 0)
        layout.addWidget(self._build_cash_flow_section(), 0)
        layout.addWidget(self._build_basis_section(), 0)
        layout.addWidget(self._build_table_section(), 0)
        return details


    def _build_chart_section(self) -> CollapsibleSection:
        content = QFrame(self)
        content.setObjectName("card")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(10, 8, 10, 8)
        self.npv_chart = NpvChart(content)
        layout.addWidget(self.npv_chart)
        return CollapsibleSection(
            "График",
            content,
            self,
            tooltip="Показывает накопленный NPV и точку окупаемости.",
            expanded=True,
        )

    def _table(self, model: RowTableModel, parent: QWidget, height: int) -> QTableView:  # type: ignore[valid-type]
        table = QTableView(parent)
        table.setModel(model)
        table.verticalHeader().setVisible(False)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table.setMinimumHeight(height)
        return table

    def _build_profitability_section(self) -> CollapsibleSection:
        content = QFrame(self)
        content.setObjectName("card")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        self.metrics_table = self._table(self.metrics_model, content, 190)
        layout.addWidget(self.metrics_table)
        return CollapsibleSection(
            "Доходность",
            content,
            self,
            tooltip="IRR, индекс доходности PI, простой и дисконтированный сроки окупаемости.",
            expanded=True,
        )

    def _build_risk_section(self) -> CollapsibleSection:
        content = QFrame(self)
        content.setObjectName("card")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(8)

        spreads = QGridLayout()
        spreads.setHorizontalSpacing(10)
        self.investment_spread_input = self._line("10")
        self.cash_flow_spread_input = self._line("20")
        self.rate_spread_input = self._line("2")
        self._add_field(spreads, "± вложения, %", self.investment_spread_input, 0, 0)
        self._add_field(spreads, "± потоки, %", self.cash_flow_spread_input, 0, 2)
        self._add_field(spreads, "± ставка, п. п.", self.rate_spread_input, 0, 4)
        for column in (1, 3, 5):
            spreads.setColumnStretch(column, 1)
        layout.addLayout(spreads)

        self.risk_verdict_label = QLabel("Нет расчёта", content)
        self.risk_verdict_label.setWordWrap(True)
        layout.addWidget(self.risk_verdict_label)

        self.tornado_chart = AnalysisChart(content)
        layout.addWidget(self.tornado_chart)
        self.tornado_table = self._table(self.tornado_model, content, 190)
        header = self.tornado_table.horizontalHeader()
        for column in range(4):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.tornado_table.setWordWrap(True)
        self.tornado_table.resizeRowsToContents()
        layout.addWidget(self.tornado_table)
        self.histogram_chart = AnalysisChart(content)
        layout.addWidget(self.histogram_chart)
        self.monte_carlo_table = self._table(self.monte_carlo_model, content, 280)
        layout.addWidget(self.monte_carlo_table)
        return CollapsibleSection(
            "Риск: торнадо и Монте-Карло",
            content,
            self,
            tooltip=(
                "Торнадо показывает, какой фактор сильнее всего двигает NPV. "
                "Монте-Карло 2000 раз случайно меняет вложения, потоки и ставку в заданных пределах."
            ),
            expanded=False,
        )

    def risk_settings(self) -> RiskSettings:
        return RiskSettings(
            investment_spread=max(self._float_value(self.investment_spread_input.text(), default=10.0), 0.0) / 100,
            cash_flow_spread=max(self._float_value(self.cash_flow_spread_input.text(), default=20.0), 0.0) / 100,
            rate_spread=max(self._float_value(self.rate_spread_input.text(), default=2.0), 0.0) / 100,
        )

    def _sync_risk(self, values: NpvInput | None) -> None:
        if values is None:
            self.last_risk_view = None
            for model in (self.metrics_model, self.monte_carlo_model, self.tornado_model):
                model.replace_rows([])
            self.risk_verdict_label.setText("Нет расчёта")
            self.tornado_chart.show_empty()
            self.histogram_chart.show_empty()
            return
        view = self.risk_presenter.build(values.investment, values.cash_flows, values.discount_rate, self.risk_settings())
        self.last_risk_view = view
        self.metrics_model.replace_rows(self.risk_presenter.metric_rows(view, values.discount_rate))
        self.monte_carlo_model.replace_rows(self.risk_presenter.monte_carlo_rows(view))
        self.tornado_model.replace_rows(self.risk_presenter.tornado_rows(view))
        self.tornado_table.resizeRowsToContents()
        self.risk_verdict_label.setText(self.risk_presenter.verdict(view))
        if view.tornado is not None:
            bars = view.tornado.bars
            self.tornado_chart.show_tornado(
                [bar.label for bar in bars],
                [bar.low for bar in bars],
                [bar.high for bar in bars],
                view.tornado.base_npv,
                "Торнадо: влияние факторов на NPV",
            )
        else:
            self.tornado_chart.show_empty()
        if view.monte_carlo is not None:
            bins = view.monte_carlo.bins
            self.histogram_chart.show_histogram(
                [item.low for item in bins],
                [item.high for item in bins],
                [item.count for item in bins],
                "Монте-Карло: распределение NPV",
            )
        else:
            self.histogram_chart.show_empty()

    def _build_cash_flow_section(self) -> CollapsibleSection:
        content = QFrame(self)
        content.setObjectName("card")
        layout = QGridLayout(content)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setHorizontalSpacing(10)
        layout.setVerticalSpacing(8)
        self.cash_flows_input = self._line("0, 0, 0, 0, 0")
        self._add_field(layout, "Потоки", self.cash_flows_input, 0, 0)
        layout.setColumnStretch(1, 1)
        return CollapsibleSection(
            "Потоки",
            content,
            self,
            tooltip="Введите денежные потоки по годам через запятую. Изменения пересчитываются автоматически.",
            expanded=True,
        )

    def _build_basis_section(self) -> CollapsibleSection:
        content = QFrame(self)
        content.setObjectName("card")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        self.basis_stack = QStackedLayout()
        self.basis_table = QTableView(content)
        self.basis_table.setModel(self.basis_model)
        self.basis_table.verticalHeader().setVisible(False)
        self.basis_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.basis_table.setMinimumHeight(120)
        self.basis_empty = EmptyState(
            "Нет основы",
            content,
            status="Нажмите Из TCO",
        )
        self.basis_empty.setMinimumHeight(120)
        self.basis_stack.addWidget(self.basis_table)
        self.basis_stack.addWidget(self.basis_empty)
        layout.addLayout(self.basis_stack)
        return CollapsibleSection(
            "Основа TCO",
            content,
            self,
            tooltip="CAPEX, OPEX и энергия используются как финансовая база.",
            expanded=False,
        )

    def _build_table_section(self) -> CollapsibleSection:
        content = QFrame(self)
        content.setObjectName("card")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        self.cash_flow_stack = QStackedLayout()
        self.cash_flow_table = QTableView(content)
        self.cash_flow_table.setModel(self.cash_flow_model)
        self.cash_flow_table.verticalHeader().setVisible(False)
        self.cash_flow_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.cash_flow_table.setMinimumHeight(160)
        self.cash_flow_empty = EmptyState(
            "Нет расчёта",
            content,
            status="Нажмите Рассчитать",
        )
        self.cash_flow_empty.setMinimumHeight(140)
        self.cash_flow_stack.addWidget(self.cash_flow_table)
        self.cash_flow_stack.addWidget(self.cash_flow_empty)
        layout.addLayout(self.cash_flow_stack)
        return CollapsibleSection(
            "Таблица",
            content,
            self,
            tooltip="Показывает дисконтированные значения и накопленный NPV.",
            expanded=False,
        )

    def _build_actions(self) -> QHBoxLayout:  # type: ignore[valid-type]
        row = QHBoxLayout()
        self.from_costs_button = QPushButton("Из TCO", self)
        self.from_costs_button.clicked.connect(self.load_from_costs)
        row.addWidget(self.from_costs_button, 0)
        row.addStretch(1)
        self.calculate_button = QPushButton("Рассчитать", self)
        self.calculate_button.setProperty("role", "primary")
        self.calculate_button.clicked.connect(self.calculate)
        row.addWidget(self.calculate_button, 0)
        return row

    def _line(self, text: str = "") -> QLineEdit:  # type: ignore[valid-type]
        line = QLineEdit(self)
        line.setText(text)
        line.setMinimumHeight(34)
        return line

    def _add_field(self, grid: QGridLayout, label: str, widget: QWidget, row: int, column: int) -> None:  # type: ignore[valid-type]
        grid.addWidget(CompactLabel(label, self), row, column)
        grid.addWidget(widget, row, column + 1)

    def _setup_auto_recalculation(self) -> None:
        if QTimer is None:
            return
        self._recalc_timer = QTimer(self)
        self._recalc_timer.setSingleShot(True)
        self._recalc_timer.setInterval(300)
        self._recalc_timer.timeout.connect(self._run_auto_recalculation)

        self.investment_input.textEdited.connect(self._mark_manual_financial_input)
        self.cash_flows_input.textEdited.connect(self._mark_manual_cash_flows)
        self.rate_input.textEdited.connect(self._schedule_recalculation)
        self.horizon_input.textEdited.connect(self._schedule_generated_flow_recalculation)
        self.effect_input.textEdited.connect(self._schedule_generated_flow_recalculation)
        for spread_input in (self.investment_spread_input, self.cash_flow_spread_input, self.rate_spread_input):
            spread_input.textEdited.connect(self._schedule_recalculation)

    def _mark_manual_financial_input(self, _text: str) -> None:
        self.presenter.clear_basis()
        self._basis_loaded = False
        self._flows_generated = False
        self._schedule_recalculation()

    def _mark_manual_cash_flows(self, _text: str) -> None:
        self.presenter.clear_basis()
        self._basis_loaded = False
        self._flows_generated = False
        self._schedule_recalculation()

    def _schedule_generated_flow_recalculation(self, _text: str) -> None:
        self._regenerate_flows_on_recalc = True
        self._schedule_recalculation()

    def _schedule_recalculation(self, _text: str = "") -> None:
        if hasattr(self, "_recalc_timer"):
            self._recalc_timer.start()

    def _run_auto_recalculation(self) -> None:
        if self._regenerate_flows_on_recalc and self._flows_generated:
            horizon = self._int_value(self.horizon_input.text(), default=5)
            effect = self._float_value(self.effect_input.text(), default=0.0)
            rate = self._float_value(self.rate_input.text(), default=0.1)
            if self._basis_loaded:
                try:
                    values = self.presenter.prepare_from_costs(
                        horizon_years=horizon,
                        annual_effect=effect,
                        discount_rate=rate,
                    )
                except Exception as exc:  # pragma: no cover - GUI status fallback
                    self.status_label.setText("Ошибка TCO")
                    self.setToolTip(str(exc))
                    self._regenerate_flows_on_recalc = False
                    return
                self._apply_input(values)
            else:
                self.cash_flows_input.setText(
                    format_cash_flows([effect] * horizon)
                )
        self._regenerate_flows_on_recalc = False
        self.calculate()

    def _sync_detail_state(self) -> None:
        self.basis_stack.setCurrentWidget(
            self.basis_empty if self.basis_model.is_empty() else self.basis_table,
        )
        self.cash_flow_stack.setCurrentWidget(
            self.cash_flow_empty if self.cash_flow_model.is_empty() else self.cash_flow_table,
        )

    def _load_defaults(self) -> None:
        self._basis_loaded = self.presenter.has_saved_basis()
        self._flows_generated = True
        values = self.presenter.default_input()
        self._apply_input(values)
        self.status_label.setText("Нет расчёта")
        self._sync_detail_state()
        self._sync_chart()

    def flush_pending_edit(self) -> None:
        if hasattr(self, "_recalc_timer") and self._recalc_timer.isActive():
            self._recalc_timer.stop()
            self._run_auto_recalculation()

    def refresh_data(self) -> None:
        if hasattr(self, "_recalc_timer"):
            self._recalc_timer.stop()
        self._regenerate_flows_on_recalc = False
        self.basis_model.replace_rows([])
        self.cash_flow_model.replace_rows([])
        self.presenter = NpvPresenter(self.presenter.app_presenter)
        self._load_defaults()
        self._restore_saved_state()

    def _restore_saved_state(self) -> None:
        report = self.presenter.saved_report()
        self._basis_loaded = self.presenter.has_saved_basis()
        if self._basis_loaded:
            self.basis_model.replace_rows(self.presenter.basis_rows(report or None))
        if report:
            self.cash_flow_model.replace_rows(self.presenter.table_rows(report))
            self._sync_summary(report)
            self._sync_chart(report)
            self._sync_risk(self._read_input())
            self.status_label.setText("Восстановлено")
        else:
            self._sync_summary()
            self._sync_chart()
            self._sync_risk(None)
        if self.presenter.basis_is_stale():
            self.status_label.setText("TCO изменён — загрузите заново")
        self._sync_detail_state()

    def load_from_costs(self) -> None:
        try:
            values = self.presenter.prepare_from_costs(
                horizon_years=self._int_value(self.horizon_input.text(), default=5),
                annual_effect=self._float_value(self.effect_input.text(), default=0.0),
                discount_rate=self._float_value(self.rate_input.text(), default=0.1),
            )
        except Exception as exc:  # pragma: no cover - GUI status fallback
            self.status_label.setText("Ошибка TCO")
            self.setToolTip(str(exc))
            return
        self._apply_input(values)
        self._basis_loaded = True
        self._flows_generated = True
        self.basis_model.replace_rows(self.presenter.basis_rows())
        self._sync_detail_state()
        self._sync_chart()
        self.status_label.setText(
            "TCO загружен" if self.presenter.basis_source_status() == "ok" else "Нет Hybrid"
        )

    def calculate(self) -> None:
        if hasattr(self, "_recalc_timer"):
            self._recalc_timer.stop()
        try:
            values = self._read_input()
            self.cash_flows_input.setText(format_cash_flows(values.cash_flows))
            report = self.presenter.calculate(values)
        except Exception as exc:  # pragma: no cover - GUI status fallback
            self.status_label.setText("Ошибка")
            self.setToolTip(str(exc))
            return
        self.cash_flow_model.replace_rows(self.presenter.table_rows(report))
        self.basis_model.replace_rows(self.presenter.basis_rows(report))
        self._sync_detail_state()
        self._sync_summary(report)
        self._sync_chart(report)
        self._sync_risk(values)
        warnings = self.presenter.warnings(report)
        self.status_label.setText("Есть риски" if warnings else "Рассчитано")
        if warnings:
            self.status_label.setToolTip("\n".join(warnings))

    def _apply_input(self, values: NpvInput) -> None:
        self.investment_input.setText(f"{values.investment:.2f}")
        self.rate_input.setText(f"{values.discount_rate:.4f}")
        self.horizon_input.setText(str(values.horizon_years))
        self.effect_input.setText(f"{values.annual_effect:.2f}")
        self.cash_flows_input.setText(format_cash_flows(values.cash_flows))

    def _read_input(self) -> NpvInput:
        horizon = self._int_value(self.horizon_input.text(), default=5)
        annual_effect = self._float_value(self.effect_input.text(), default=0.0)
        cash_flows = parse_cash_flows(
            self.cash_flows_input.text(),
            fallback_years=horizon,
            fallback_value=annual_effect,
        )
        return NpvInput(
            investment=self._float_value(self.investment_input.text(), default=0.0),
            discount_rate=self._float_value(self.rate_input.text(), default=0.1),
            cash_flows=fit_cash_flows_to_horizon(
                cash_flows,
                horizon_years=horizon,
                fallback_value=annual_effect,
            ),
            annual_effect=annual_effect,
            horizon_years=horizon,
        )


    def _sync_chart(self, report: dict | None = None) -> None:
        if not hasattr(self, "npv_chart"):
            return
        if report is None:
            self.npv_chart.update_points(
                [],
                discount_rate=self._float_value(self.rate_input.text(), default=0.0),
            )
            return
        summary = self.presenter.summary(report)
        self.npv_chart.update_points(
            self.presenter.chart_points(report),
            discount_rate=summary.rate,
        )

    def _sync_summary(self, report: dict | None = None) -> None:
        summary = self.presenter.summary(report)
        self._summary_labels["npv"].setText(f"{summary.npv:.2f} ₽")
        self._summary_labels["investment"].setText(f"{summary.investment:.2f} ₽")
        self._summary_labels["years"].setText(str(summary.years))
        self._summary_labels["status"].setText(summary.status)

    @staticmethod
    def _float_value(text: str, *, default: float) -> float:
        try:
            return float(text.replace(" ", "").replace(",", "."))
        except ValueError:
            return float(default)

    @staticmethod
    def _int_value(text: str, *, default: int) -> int:
        try:
            return max(int(float(text.replace(" ", "").replace(",", "."))), 1)
        except ValueError:
            return int(default)

    @staticmethod
    def _columns() -> tuple[str, ...]:
        return ("year", "cash_flow", "discount_factor", "present_value", "accumulated_npv")

    @staticmethod
    def _headers() -> dict[str, str]:
        return {
            "year": "Год",
            "cash_flow": "Поток",
            "discount_factor": "Коэф.",
            "present_value": "PV",
            "accumulated_npv": "NPV",
        }
