from __future__ import annotations

from pathlib import Path

from shared.constants import ANALYSIS_SCOPE_TECHNICAL
from ui_qt.presenters import (
    AhpPresenter,
    ConfigurationDetailsPresenter,
    ParetoPresenter,
    QtAppPresenter,
)


def _presenter(tmp_path: Path) -> QtAppPresenter:
    fixtures = tmp_path / "data" / "fixtures"
    generated = tmp_path / "data" / "generated"
    fixtures.mkdir(parents=True)
    generated.mkdir(parents=True)
    (fixtures / "demo_dataset.json").write_text("{}", encoding="utf-8")
    return QtAppPresenter(
        repo_root=tmp_path,
        runtime_entities_path=generated / "runtime_entities.json",
        demo_dataset_path=fixtures / "demo_dataset.json",
    )


def _candidate(candidate_id: str, *, rank: int, score: float, ram: float, power: float, cost: float):
    return {
        "id": candidate_id,
        "name": candidate_id,
        "scope": ANALYSIS_SCOPE_TECHNICAL,
        "components": [],
        "totals": {
            "capital_cost": cost,
            "ram_gb": ram,
            "client_seats": 3,
        },
        "metrics": {
            "ga_score": score,
            "raw_scores_by_criterion": {
                "total_ram_gb": ram,
                "total_power_watts": power,
            },
        },
        "source": "ga",
        "metadata": {"rank": rank},
    }


def test_qt_ahp_runs_only_current_candidate_pool(tmp_path: Path):
    app = _presenter(tmp_path)
    app.scoped_candidate_pool_service.replace(
        ANALYSIS_SCOPE_TECHNICAL,
        [
            _candidate("GA-1", rank=1, score=0.9, ram=16, power=80, cost=100),
            _candidate("GA-2", rank=2, score=0.7, ram=32, power=140, cost=120),
        ],
        source_label="test GA",
        source_method="ga",
    )

    report = app.run_ahp_for_candidate_pool(ANALYSIS_SCOPE_TECHNICAL)

    assert report["status"] == "ok"
    assert [row["id"] for row in report["final"]["ranking"]] == ["GA-2", "GA-1"]
    assert {row["id"] for row in report["final"]["ranking"]} == {"GA-1", "GA-2"}
    provenance = report["alternatives"]["comparison_provenance"]
    assert provenance["mode"] == "score_derived_ratio"
    assert provenance["saaty_cap"] is False
    assert provenance["expert_alternative_judgements"] is False
    assert all(
        abs(float(item["CR"])) < 1e-10
        for item in report["alternatives"]["consistency_per_criterion"]
    )
    assert app.get_ahp_result(ANALYSIS_SCOPE_TECHNICAL)["candidate_count"] == 2


def test_qt_pareto_handles_single_candidate_boundary(tmp_path: Path):
    app = _presenter(tmp_path)
    app.scoped_candidate_pool_service.replace(
        ANALYSIS_SCOPE_TECHNICAL,
        [_candidate("GA-1", rank=1, score=1.0, ram=16, power=80, cost=100)],
        source_label="single GA",
        source_method="ga",
    )

    report = app.run_pareto_for_candidate_pool(ANALYSIS_SCOPE_TECHNICAL)

    assert report["status"] == "ok"
    assert report["final_nondominated"] == ["GA-1"]
    assert report["ranking"][0]["nondominated"] is True


def test_qt_decision_presenters_return_compact_rows(tmp_path: Path):
    app = _presenter(tmp_path)
    app.scoped_candidate_pool_service.replace(
        ANALYSIS_SCOPE_TECHNICAL,
        [
            _candidate("GA-1", rank=1, score=0.9, ram=16, power=80, cost=100),
            _candidate("GA-2", rank=2, score=0.7, ram=32, power=140, cost=120),
        ],
        source_label="test GA",
        source_method="ga",
    )
    ahp = AhpPresenter(app, scope=ANALYSIS_SCOPE_TECHNICAL)
    pareto = ParetoPresenter(app, scope=ANALYSIS_SCOPE_TECHNICAL)

    ahp.run()
    pareto.run()

    assert ahp.summary().ranked_count == 2
    assert ahp.ranking_rows()[0]["name"]
    assert pareto.summary().ranked_count == 2
    assert pareto.nondominated_rows()
    assert ahp.ranking_rows()[0]["candidate_id"]
    assert pareto.ranking_rows()[0]["candidate_id"]


def test_configuration_details_uses_shared_pool_candidate(tmp_path: Path):
    app = _presenter(tmp_path)
    candidate = _candidate("GA-1", rank=1, score=0.9, ram=16, power=80, cost=125)
    candidate["components"] = [
        {
            "source_category": "server",
            "name": "Server A",
            "quantity": 2,
            "price": 50,
        }
    ]
    app.scoped_candidate_pool_service.replace(
        ANALYSIS_SCOPE_TECHNICAL,
        [candidate],
        source_label="test GA",
        source_method="ga",
    )

    details = ConfigurationDetailsPresenter(
        app,
        scope=ANALYSIS_SCOPE_TECHNICAL,
    ).details("GA-1")

    assert details is not None
    assert details.name == "GA-1"
    assert details.component_count == 1
    assert details.components[0]["category"] == "Серверы"
    assert details.components[0]["quantity"] == "2"
    assert details.components[0]["cost"] == "100.00 ₽"


def test_expert_ahp_reverses_ranking_and_preserves_pool(tmp_path):
    app = _presenter(tmp_path)
    scope = "software"
    app.scoped_candidate_pool_service.replace(scope, [
        {"id": "A", "name": "A", "metrics": {"functionality_score": 5, "support_score": 1}},
        {"id": "B", "name": "B", "metrics": {"functionality_score": 1, "support_score": 5}},
    ], source_label="test", source_method="ga")
    default = app.run_ahp_for_candidate_pool(scope)
    assert default["final"]["winner_id"] == "A"
    pool = app.get_candidate_pool_snapshot(scope)
    app.set_ahp_preferences(scope, [1/9])
    assert app.get_ahp_result(scope) == {}
    assert app.get_candidate_pool_snapshot(scope) == pool
    expert = app.run_ahp_for_candidate_pool(scope)
    assert expert["final"]["winner_id"] == "B"
    assert expert["criteria"]["weights_source"] == "expert_pairwise"
    assert expert["criteria"]["expert_matrix"]["CR"] == 0
    assert app.session_store.move_history()  # undo calculation
    assert app.session_store.move_history()  # undo expert preferences
    assert app.get_ahp_preferences(scope) is None
    assert app.get_ahp_result(scope) == default
    assert app.session_store.move_history(redo=True)
    assert app.get_ahp_preferences(scope)["pairs"] == [1/9]
    assert app.get_ahp_result(scope) == {}
    assert app.session_store.move_history(redo=True)
    assert app.get_ahp_result(scope) == expert
    app.set_ahp_preferences(scope, None)
    assert app.run_ahp_for_candidate_pool(scope)["final"]["winner_id"] == "A"


def test_expert_ahp_preferences_are_scoped_and_invalid_input_is_atomic(tmp_path):
    import pytest
    app = _presenter(tmp_path)
    app.set_ahp_preferences("software", [3])
    assert app.get_ahp_preferences("technical") is None
    before = app.session_store.session_state()
    with pytest.raises(ValueError):
        app.set_ahp_preferences("software", [0])
    assert app.session_store.session_state() == before
    reopened = QtAppPresenter(repo_root=tmp_path, runtime_entities_path=tmp_path / "data/generated/runtime_entities.json")
    assert reopened.get_ahp_preferences("software")["pairs"] == [3]
