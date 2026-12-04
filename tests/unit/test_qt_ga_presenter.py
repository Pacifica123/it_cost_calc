from pathlib import Path

from ui_qt.presenters import GaInput, GaPresenter, QtAppPresenter


def _app(tmp_path: Path) -> QtAppPresenter:
    return QtAppPresenter(
        repo_root=Path(__file__).resolve().parents[2],
        runtime_entities_path=tmp_path / "runtime_entities.json",
    )


def test_ga_presenter_reports_empty_state(tmp_path: Path):
    app = _app(tmp_path)
    presenter = GaPresenter(app, scope="technical")

    summary = presenter.summary()

    assert summary.status == "Нет данных"
    assert summary.row_count == 0
    assert presenter.candidate_rows() == []


def test_ga_presenter_runs_technical_scope_and_updates_pool(tmp_path: Path):
    app = _app(tmp_path)
    app.replace_entities(
        {
            "server": [
                {
                    "name": "Server A",
                    "quantity": 1,
                    "price": 100,
                    "ram_gb": 16,
                    "cpu_cores": 4,
                    "storage_gb": 512,
                    "energy": 80,
                }
            ],
            "client": [
                {
                    "name": "Client A",
                    "quantity": 3,
                    "price": 50,
                    "ram_gb": 8,
                    "cpu_cores": 2,
                    "storage_gb": 256,
                    "energy": 30,
                    "client_seats": 3,
                }
            ],
            "network": [
                {
                    "name": "Router A",
                    "quantity": 1,
                    "price": 20,
                    "lan_ports": 8,
                    "lan_speed_mbps": 1000,
                    "ipv6_support": True,
                }
            ],
        }
    )
    presenter = GaPresenter(app, scope="technical")

    result = presenter.run(
        GaInput(
            population=10,
            generations=8,
            mutation_rate=0.02,
            seed=3,
            budget=1000,
            min_units=1,
            max_units=3,
        )
    )

    assert result["status"] == "ok"
    assert presenter.summary().status == "Готово"
    assert presenter.summary().pool_count >= 1
    assert presenter.candidate_rows()
    assert app.get_candidate_pool_snapshot("technical").source_method == "ga"


def test_ga_presenter_uses_software_scope_only(tmp_path: Path):
    app = _app(tmp_path)
    app.replace_entities(
        {
            "server": [{"name": "Server A", "quantity": 1, "price": 100}],
            "licenses": [
                {
                    "name": "License A",
                    "quantity": 5,
                    "price": 10,
                    "software_license_quantity": 5,
                    "functionality_score": 4,
                    "support_score": 4,
                    "reliability_score": 4,
                    "lifespan": 3,
                }
            ],
        }
    )
    presenter = GaPresenter(app, scope="software")

    result = presenter.run(
        GaInput(
            population=8,
            generations=5,
            mutation_rate=0.02,
            seed=5,
            budget=500,
            min_units=1,
            max_units=5,
        )
    )

    assert result["status"] == "ok"
    assert result["parameters"]["categories"] == ["licenses"]
    assert presenter.summary().label == "ПО"


def test_ga_screen_source_keeps_primary_action_outside_parameter_grid():
    source = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "ui_qt"
        / "screens"
        / "decision"
        / "ga_screen.py"
    ).read_text(encoding="utf-8")

    assert "layout.addLayout(self._build_run_actions(), 0)" in source
    assert "actions.addWidget(self.run_button, 0)" in source
    assert "layout.addWidget(self.run_button, 3, 3)" not in source
    assert "NoButtons" in source
    assert "Макс. мест" in source
    assert "max_units_input" in source


def test_ga_presenter_explains_failures_in_user_language(tmp_path: Path):
    presenter = GaPresenter(_app(tmp_path), scope="technical")

    assert presenter.user_error_message(
        {"status": "error", "error": "GA не запущен: список item-ов пуст."}
    ) == "Нет подходящих данных. Проверьте заполнение каталога."
    assert presenter.user_error_message(
        {"status": "error", "error": "GA не запущен: не найдено ни одного допустимого решения."}
    ) == "Нет подходящей конфигурации. Ослабьте бюджет или ограничения."
    assert "Runtime" not in presenter.user_error_message(
        RuntimeError("Runtime entities source is not configured")
    )


def test_ga_screen_shows_inline_error_and_opens_candidate_details():
    source = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "ui_qt"
        / "screens"
        / "decision"
        / "ga_screen.py"
    ).read_text(encoding="utf-8")

    assert "self.error_label.setVisible(bool(message))" in source
    assert "on_edit=self._show_configuration" in source
    assert "ConfigurationDetailsDialog(details, self).exec()" in source


def test_ga_screen_source_uses_separate_parameter_section():
    source = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "ui_qt"
        / "screens"
        / "decision"
        / "ga_screen.py"
    ).read_text(encoding="utf-8")

    assert "layout.addWidget(self._build_parameters_section(), 0)" in source
    assert "frame.setMinimumHeight(206)" not in source
    assert "self.parameters_section = CollapsibleSection(" in source
    assert "first_row = QHBoxLayout()" not in source
    assert "second_row = QHBoxLayout()" not in source


def test_workspace_ga_source_uses_scroll_and_hides_result_sections_before_run():
    repo = Path(__file__).resolve().parents[2]
    workspace_source = (repo / "src" / "ui_qt" / "screens" / "workspace_data.py").read_text(encoding="utf-8")
    ga_source = (repo / "src" / "ui_qt" / "screens" / "decision" / "ga_screen.py").read_text(encoding="utf-8")
    collapsible_source = (repo / "src" / "ui_qt" / "widgets" / "collapsible_section.py").read_text(encoding="utf-8")

    assert "QScrollArea" in workspace_source
    assert "_wrap_step_scroll" in workspace_source
    assert "layout.addWidget(self.step_stack, 1)" in workspace_source
    assert "result_hint" in ga_source
    assert "self.candidate_section.setVisible(False)" in ga_source
    assert "self.best_section.setVisible(False)" in ga_source
    assert "setMaximumHeight(self.sizeHint().height())" not in collapsible_source


def test_workspace_data_screen_does_not_show_catalog_cost_totals():
    source = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "ui_qt"
        / "screens"
        / "workspace_data.py"
    ).read_text(encoding="utf-8")

    assert "layout.addWidget(self._build_summary_cards(), 0)" not in source
    assert "_summary_labels" not in source


def test_hybrid_screen_hosts_final_finance_cards():
    source = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "ui_qt"
        / "screens"
        / "decision"
        / "hybrid_screen.py"
    ).read_text(encoding="utf-8")

    assert "layout.addWidget(self._build_finance_cards(), 0)" in source
    assert "self.presenter.financial_summary()" in source
    assert "format_money(finance.capex)" in source


def test_ga_exact_check_is_opt_in_and_does_not_change_ga_result(tmp_path):
    from dataclasses import replace
    app = _app(tmp_path)
    app.replace_entities({"licenses": [
        {"name": f"License {i}", "quantity": 1, "price": 10+i,
         "software_license_quantity": 1, "functionality_score": i+1, "support_score": 5-i}
        for i in range(3)
    ]})
    presenter = GaPresenter(app, scope="software")
    values = GaInput(population=8, generations=5, budget=500, min_units=1, max_units=3)
    regular = presenter.run(values)
    assert regular["ga_result"]["quality_check"]["reason"] == "disabled"
    assert presenter.quality_text() == ""
    exact = presenter.run(replace(values, exact_check=True))
    check = exact["ga_result"]["quality_check"]
    assert check["available"] and check["total_masks_checked"] == 8
    assert exact["ga_result"]["best_mask"] == regular["ga_result"]["best_mask"]
    assert exact["ga_result"]["best_agg"] == regular["ga_result"]["best_agg"]
    assert exact["candidate_solutions"] == regular["candidate_solutions"]
    assert "эталон=" in presenter.quality_text()


def test_ga_exact_check_skips_large_input(tmp_path):
    app = _app(tmp_path)
    app.replace_entities({"licenses": [
        {"name": f"License {i}", "quantity": 1, "price": 10+i,
         "software_license_quantity": 1, "functionality_score": 4, "support_score": 4}
        for i in range(13)
    ]})
    presenter = GaPresenter(app, scope="software")
    result = presenter.run(GaInput(population=8, generations=5, budget=500,
                                   min_units=1, max_units=3, exact_check=True))
    check = result["ga_result"]["quality_check"]
    assert result["status"] == "ok"
    assert check["reason"] == "too_many_items"
    assert check["max_items"] == 12
    assert "13 позиций, лимит 12" in presenter.quality_text()


def test_exact_ga_report_identifies_post_check_cost_tie_breaker():
    from infrastructure.exporters.decision_report_exporter import _analysis_methods_summary
    check = {"available": True, "feasible_count": 4, "total_masks_checked": 8,
             "ga_best_score": 0.9, "exact_best_score": 0.95,
             "top_overlap_count": 2, "top_solutions_limit": 4}
    result = {"ga_result": {"quality_check": check, "cost_tie_breaker": {"status": "replaced"}}}
    report = _analysis_methods_summary({"genetic_optimization": {"by_scope": {"software": result}}})
    assert any("точный максимум=0.95" in line for line in report)
    assert any("более дешёвый" in line for line in report)
