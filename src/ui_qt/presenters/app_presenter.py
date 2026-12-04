from __future__ import annotations

from copy import deepcopy
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from application.services.analysis_scope_profile_service import AnalysisScopeProfileService
from application.services.cost_aggregation_service import CostAggregationService
from application.services.decision_report_service import DecisionReportService
from application.services.entity_catalog_service import EntityCatalogService
from application.services.genetic_optimization_service import GeneticOptimizationService
from application.services.hybrid_decision_assessment_service import HybridDecisionAssessmentService
from application.services.electricity_cost_service import ElectricityCostService
from application.services.equipment_service import EquipmentService
from application.services.runtime_entity_normalization_service import normalize_runtime_row
from application.services.npv_report_service import NPVReportService
from application.services.project_csv_service import CsvPlan, prepare_csv_plan
from application.services.scoped_candidate_pool_service import CandidatePoolSnapshot, ScopedCandidatePoolService
from application.services.solution_component_runtime_service import SolutionComponentRuntimeService
from domain.planning.project_passport import ProjectPassport
from domain.decision.ahp.expert_preferences import evaluate_preferences
from domain.decision.ahp.math_utils import ahp_priority_and_consistency, build_pairwise_matrix_from_scores
from domain.decision.criteria_importance.pipeline import run_importance_pipeline
from application.use_cases.build_decision_report import BuildDecisionReportUseCase
from application.use_cases.build_npv_report import BuildNpvReportUseCase
from application.use_cases.calculate_electricity_costs import CalculateElectricityCostsUseCase
from application.use_cases.load_demo_dataset import LoadDemoDatasetUseCase
from application.use_cases.run_genetic_optimization import RunGeneticOptimizationUseCase
from application.use_cases.export_cost_report import ExportCostReportUseCase
from application.use_cases.prepare_cost_summary import PrepareCostSummaryUseCase
from infrastructure.exporters.decision_report_exporter import (
    export_decision_report_csv,
    export_decision_report_json,
    export_decision_report_markdown,
    export_solution_component_csv,
)
from infrastructure.exporters.decision_report_docx import export_decision_report_docx
from infrastructure.exporters.interactive_dashboard_exporter import export_interactive_dashboard
from infrastructure.exporters.sensitivity_dashboard_exporter import (
    export_decision_sensitivity_dashboard,
    export_decision_sensitivity_json,
)
from infrastructure.storage import (
    ExportArtifact,
    JsonFileStorage,
    SessionEntityRepository,
    SessionInfo,
    SessionStore,
)
from shared.constants import ANALYSIS_SCOPE_SOFTWARE, ANALYSIS_SCOPE_TECHNICAL, TECHNICAL_CAPITAL_CATEGORIES
from shared.runtime import open_directory, resource_root, writable_runtime_root


@dataclass(frozen=True)
class QtRuntimePaths:
    """Filesystem paths used by the Qt adapter layer."""

    repo_root: Path
    resource_root: Path
    runtime_entities_path: Path
    session_db_path: Path
    demo_dataset_path: Path
    demo_profiles_path: Path

    @classmethod
    def from_repo_root(
        cls,
        repo_root: str | Path | None = None,
        *,
        runtime_entities_path: str | Path | None = None,
        session_db_path: str | Path | None = None,
        demo_dataset_path: str | Path | None = None,
        demo_profiles_path: str | Path | None = None,
    ) -> "QtRuntimePaths":
        root = Path(repo_root).resolve() if repo_root is not None else writable_runtime_root()
        resources_root = Path(repo_root).resolve() if repo_root is not None else resource_root()
        generated_data_root = root / "data"
        bundled_data_root = resources_root / "data"
        return cls(
            repo_root=root,
            resource_root=resources_root,
            runtime_entities_path=Path(
                runtime_entities_path
                or generated_data_root / "generated" / "runtime_entities.json"
            ),
            session_db_path=Path(
                session_db_path
                or (
                    Path(runtime_entities_path).with_name("runtime.sqlite3")
                    if runtime_entities_path is not None
                    else generated_data_root / "generated" / "runtime.sqlite3"
                )
            ),
            demo_dataset_path=Path(
                demo_dataset_path or bundled_data_root / "fixtures" / "demo_dataset.json"
            ),
            demo_profiles_path=Path(
                demo_profiles_path or bundled_data_root / "fixtures" / "demo_profiles.json"
            ),
        )


class QtAppPresenter:
    """Boundary between future Qt screens and existing application services.

    The presenter is deliberately free from QWidget, Treeview and tkinter types.
    SQLite is the canonical mutable runtime/session store. Screens use this
    boundary without knowing storage details; legacy JSON is import-only.
    """

    def __init__(
        self,
        *,
        repo_root: str | Path | None = None,
        runtime_entities_path: str | Path | None = None,
        session_db_path: str | Path | None = None,
        demo_dataset_path: str | Path | None = None,
        demo_profiles_path: str | Path | None = None,
        storage: JsonFileStorage | None = None,
        session_store: SessionStore | None = None,
        repository: SessionEntityRepository | None = None,
    ) -> None:
        self.paths = QtRuntimePaths.from_repo_root(
            repo_root,
            runtime_entities_path=runtime_entities_path,
            session_db_path=session_db_path,
            demo_dataset_path=demo_dataset_path,
            demo_profiles_path=demo_profiles_path,
        )
        self.storage = storage or JsonFileStorage()
        self.session_store = session_store or SessionStore(
            self.paths.session_db_path,
            legacy_runtime_path=self.paths.runtime_entities_path,
        )
        self.repository = repository or SessionEntityRepository(self.session_store)
        self.catalog_service = EntityCatalogService(self.repository)
        self.equipment_service = EquipmentService(self.repository)
        self.solution_component_runtime_service = SolutionComponentRuntimeService(self.repository)
        self.electricity_cost_service = ElectricityCostService()
        self.electricity_calculator = CalculateElectricityCostsUseCase(
            self.electricity_cost_service,
        )
        self.cost_aggregation_service = CostAggregationService()
        self.cost_summary_preparer = PrepareCostSummaryUseCase(
            self.cost_aggregation_service,
            self.equipment_service,
            solution_component_runtime_service=self.solution_component_runtime_service,
        )
        self.export_cost_report_use_case = ExportCostReportUseCase(
            self.cost_summary_preparer,
            self.cost_aggregation_service,
        )
        self.npv_report_builder = BuildNpvReportUseCase(NPVReportService())
        self.decision_report_builder = BuildDecisionReportUseCase(DecisionReportService())
        self.genetic_optimization_service = GeneticOptimizationService(self.repository)
        self.hybrid_assessment_service = HybridDecisionAssessmentService()
        self.genetic_optimizer = RunGeneticOptimizationUseCase(
            self.genetic_optimization_service,
        )
        self.analysis_scope_profile_service = AnalysisScopeProfileService()
        self.scoped_candidate_pool_service = ScopedCandidatePoolService(
            profile_service=self.analysis_scope_profile_service,
        )
        self.demo_loader = LoadDemoDatasetUseCase(self.storage, self.equipment_service)
        self._restore_candidate_pools()

    @property
    def entities(self) -> dict[str, list[dict[str, Any]]]:
        return self.repository.entities

    def entities_snapshot(self) -> dict[str, list[dict[str, Any]]]:
        return deepcopy(self.repository.entities)

    def list_entities(self, entity_name: str) -> list[dict[str, Any]]:
        return deepcopy(self.catalog_service.list_entities(entity_name))

    def get_entity(self, entity_name: str, row_index: int) -> dict[str, Any]:
        return deepcopy(self.catalog_service.get_entity(entity_name, row_index))

    def add_entity(self, entity_name: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        row = self.catalog_service.add_entity(entity_name, dict(payload))
        self._reset_derived_results()
        return deepcopy(row)

    def update_entity(
        self,
        entity_name: str,
        row_index: int,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        row = self.catalog_service.update_entity(entity_name, row_index, dict(payload))
        self._reset_derived_results()
        return deepcopy(row)

    def delete_entity(self, entity_name: str, row_index: int) -> dict[str, Any]:
        row = self.catalog_service.delete_entity(entity_name, row_index)
        self._reset_derived_results()
        return deepcopy(row)

    def replace_entities(self, payload: Mapping[str, list[Mapping[str, Any]]]) -> None:
        normalized_payload = {
            str(entity_name): [dict(row) for row in rows]
            for entity_name, rows in dict(payload).items()
        }
        self.equipment_service.replace_all(normalized_payload)
        self._reset_derived_results()

    def preview_project_csv(self, path: str | Path, *, mode: str) -> tuple[str, CsvPlan]:
        session_id = self.active_session().session_id
        state = self.session_store.session_state(session_id)
        plan = prepare_csv_plan(Path(path).read_text(encoding="utf-8-sig"), state["entities"], mode=mode)
        return session_id, plan

    def apply_project_csv(self, session_id: str, plan: CsvPlan) -> int:
        if self.active_session().session_id != session_id:
            raise ValueError("Активная сессия изменилась. Повторите предпросмотр.")
        label = "Импорт CAPEX/OPEX из CSV" if plan.mode == "append" else "Обновление цен из CSV"

        def apply(state: dict[str, Any]) -> None:
            if state.get("entities") != plan.before:
                raise ValueError("Данные изменились после предпросмотра. Повторите предпросмотр.")
            state["entities"] = deepcopy(plan.after)

        self.session_store.mutate_active_state(
            apply, session_id=session_id, input_change=True,
            history_label=label, checkpoint_label="Перед: " + label,
        )
        if plan.changed_count:
            self._reset_derived_results()
        return plan.changed_count

    def load_demo_dataset(self, path: str | Path | None = None) -> dict[str, list[dict[str, Any]]]:
        dataset = self.demo_loader.execute(path or self.paths.demo_dataset_path)
        self._reset_derived_results()
        return deepcopy(dataset)

    def list_demo_profiles(self) -> list[dict[str, Any]]:
        """Return selectable demo data profiles for the Qt shell."""

        registry_path = self.paths.demo_profiles_path
        if not registry_path.exists():
            return [
                {
                    "id": "default",
                    "title": "Обычный демо-набор",
                    "description": "Fallback profile for the default demo fixture.",
                    "path": str(self.paths.demo_dataset_path),
                }
            ]
        payload = self.storage.read(registry_path)
        profiles = payload.get("profiles", []) if isinstance(payload, Mapping) else []
        result: list[dict[str, Any]] = []
        for item in profiles:
            if not isinstance(item, Mapping):
                continue
            profile_id = str(item.get("id") or "").strip()
            raw_path = item.get("path")
            if not profile_id or not raw_path:
                continue
            result.append(
                {
                    "id": profile_id,
                    "title": str(item.get("title") or profile_id),
                    "description": str(item.get("description") or ""),
                    "path": str(raw_path),
                }
            )
        return result

    def load_demo_profile(self, profile_id: str) -> dict[str, list[dict[str, Any]]]:
        """Load one registered demo profile by id."""

        requested_id = str(profile_id or "default")
        for profile in self.list_demo_profiles():
            if profile.get("id") != requested_id:
                continue
            profile_path = Path(str(profile.get("path")))
            if not profile_path.is_absolute():
                profile_path = self.paths.resource_root / profile_path
            return self.load_demo_dataset(profile_path)
        available = ", ".join(profile["id"] for profile in self.list_demo_profiles())
        raise ValueError(f"Неизвестный demo-профиль: {requested_id}. Доступно: {available}")

    def save(self) -> Path:
        """Return the canonical SQLite path; mutations are committed eagerly."""

        return self.session_store.path

    def total_rows(self) -> int:
        return sum(len(rows) for rows in self.repository.entities.values())

    def has_runtime_data(self) -> bool:
        return self.total_rows() > 0

    # ---- Session lifecycle -------------------------------------------------
    def list_sessions(self) -> list[SessionInfo]:
        return self.session_store.list_sessions()

    def active_session(self) -> SessionInfo:
        return self.session_store.active_session()

    def create_session(
        self,
        name: str,
        *,
        context_type: str = "discussion",
        from_global: bool = True,
    ) -> SessionInfo:
        info = self.session_store.create_session(
            name, context_type=context_type, from_global=from_global, activate=True
        )
        self._restore_candidate_pools()
        return info

    def switch_session(self, session_id: str) -> SessionInfo:
        info = self.session_store.switch_session(session_id)
        self._restore_candidate_pools()
        return info

    def rename_session(self, session_id: str, name: str) -> SessionInfo:
        return self.session_store.rename_session(session_id, name)

    def duplicate_session(self, session_id: str, *, name: str | None = None) -> SessionInfo:
        info = self.session_store.duplicate_session(session_id, name=name, activate=True)
        self._restore_candidate_pools()
        return info

    def delete_session(self, session_id: str) -> None:
        self.session_store.delete_session(session_id)
        self._restore_candidate_pools()

    def project_passport(self, session_id: str | None = None) -> ProjectPassport:
        return self.session_store.project_passport(session_id)

    def save_project_passport(self, session_id: str, name: str, passport: ProjectPassport) -> None:
        self.session_store.save_project_passport(session_id, name, passport)

    def project_history(self) -> list[dict[str, Any]]:
        return self.session_store.history()

    def project_events(self) -> list[dict[str, Any]]:
        return self.session_store.project_events()

    def move_project_history(self, *, redo: bool = False) -> str | None:
        label = self.session_store.move_history(redo=redo)
        if label is not None:
            self._restore_candidate_pools()
        return label

    def create_checkpoint(self, label: str, session_id: str | None = None) -> str:
        return self.session_store.create_checkpoint(label, session_id)

    def list_checkpoints(self) -> list[dict[str, Any]]:
        return self.session_store.list_checkpoints()

    def restore_checkpoint(self, checkpoint_id: str) -> SessionInfo:
        info = self.session_store.restore_checkpoint(checkpoint_id)
        self._restore_candidate_pools()
        return info

    def backup_database(self, path: str | Path) -> Path:
        return self.session_store.backup_database(path)

    def delete_checkpoint(self, checkpoint_id: str) -> None:
        self.session_store.delete_checkpoint(checkpoint_id)

    # ---- Templates and backups ---------------------------------------------
    @property
    def project_template_service(self):
        from application.services.project_template_service import ProjectTemplateService

        return ProjectTemplateService(
            self.paths.resource_root / "data" / "templates" / "project_templates.json",
            self.paths.session_db_path.parent / "user_project_templates.json",
        )

    def list_project_templates(self) -> list[Any]:
        return self.project_template_service.list_templates()

    def create_session_from_template(self, template_id: str, *, name: str | None = None, context_type: str = "работа") -> SessionInfo:
        template = self.project_template_service.get(template_id)
        info = self.session_store.import_session(
            name or template.title,
            {"entities": deepcopy(template.entities)},
            context_type=context_type,
        )
        self._restore_candidate_pools()
        return info

    def save_active_as_template(self, title: str, description: str = "") -> Any:
        return self.project_template_service.save_user_template(title, description, self.entities_snapshot())

    def delete_project_template(self, template_id: str) -> None:
        self.project_template_service.delete_user_template(template_id)

    def _session_backup_payload(self, session_id: str) -> dict[str, Any]:
        from application.services.session_backup_service import build_backup_payload

        info = next((item for item in self.list_sessions() if item.session_id == session_id), None)
        if info is None:
            raise KeyError(f"Unknown session: {session_id}")
        return build_backup_payload(info.name, info.context_type, self.session_store.session_state(session_id))

    def export_session_backup(self, session_id: str | None = None, path: str | Path | None = None) -> Path:
        from application.services.session_backup_service import safe_file_stem, write_session_json

        session_id = session_id or self.active_session().session_id
        payload = self._session_backup_payload(session_id)
        target = Path(path) if path is not None else (
            self.paths.session_db_path.parent / "backups" / f"{safe_file_stem(payload['name'])}.itcost.json"
        )
        return write_session_json(target, payload)

    def export_all_sessions_backup(self, path: str | Path | None = None) -> Path:
        from application.services.session_backup_service import write_sessions_zip

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        target = Path(path) if path is not None else self.paths.session_db_path.parent / "backups" / f"sessions_{stamp}.zip"
        return write_sessions_zip(target, [self._session_backup_payload(info.session_id) for info in self.list_sessions()])

    def import_sessions_backup(self, path: str | Path) -> list[SessionInfo]:
        """Restores every session from a .json or .zip backup as new sessions; the last one becomes active."""
        from application.services.session_backup_service import read_backups

        restored = [
            self.session_store.import_session(item.name, item.state, context_type=item.context_type)
            for item in read_backups(path)
        ]
        self._restore_candidate_pools()
        return restored

    def save_active_entities_as_global(self) -> None:
        """Explicitly replace reusable global data from the active session."""

        self.session_store.replace_global_entities(self.entities_snapshot())

    def resync_active_from_global(self) -> None:
        """Explicitly deep-copy global reusable data into the active session."""

        self.session_store.resync_active_from_global()
        self._reset_derived_results()

    def get_workflow_position(self) -> dict[str, Any]:
        state = self.session_store.session_state()
        workflow = state.get("workflow", {})
        return deepcopy(dict(workflow)) if isinstance(workflow, Mapping) else {}

    def set_workflow_position(
        self,
        *,
        active_route: str | None = None,
        scope: str | None = None,
        step: str | None = None,
    ) -> None:
        def apply(state: dict[str, Any]) -> None:
            workflow = state.setdefault("workflow", {})
            if active_route is not None:
                workflow["active_route"] = str(active_route)
            if scope is not None and step is not None:
                workflow.setdefault("steps", {})[str(scope)] = str(step)

        self.session_store.mutate_active_state(apply, history_label=None)

    def _state_payload(
        self,
        container: str,
        key: str,
        *,
        artifact_key: str,
        current_only: bool = True,
    ) -> dict[str, Any]:
        state = self.session_store.session_state()
        if current_only and not self.session_store.artifact_is_current(state, artifact_key):
            return {}
        values = state.get(container, {})
        payload = values.get(key, {}) if isinstance(values, Mapping) else {}
        return deepcopy(dict(payload)) if isinstance(payload, Mapping) else {}

    def _artifact_meta(
        self,
        *,
        parameters: Mapping[str, Any] | None = None,
        provenance: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        session = self.active_session()
        return {
            "validity": "current",
            "input_revision": session.input_revision,
            "produced_from_session_revision": session.revision,
            "produced_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "parameters": deepcopy(dict(parameters or {})),
            "provenance": deepcopy(dict(provenance or {})),
        }

    def _restore_candidate_pools(self) -> None:
        for scope in (ANALYSIS_SCOPE_SOFTWARE, ANALYSIS_SCOPE_TECHNICAL):
            self.scoped_candidate_pool_service.clear(scope)
            state = self.session_store.session_state()
            key = f"pool:{scope}"
            if not self.session_store.artifact_is_current(state, key):
                continue
            pools = state.get("candidate_pools", {})
            payload = pools.get(scope, {}) if isinstance(pools, Mapping) else {}
            if not isinstance(payload, Mapping):
                continue
            candidates = payload.get("candidates", [])
            if not isinstance(candidates, list):
                continue
            self.scoped_candidate_pool_service.replace(
                scope,
                [item for item in candidates if isinstance(item, Mapping)],
                source_label=str(payload.get("source_label") or "сохранённый пул"),
                source_method=str(payload.get("source_method") or "session"),
            )

    def _reset_derived_results(self) -> None:
        """Drop only RAM projections; SQLite keeps old results as stale evidence."""

        self.scoped_candidate_pool_service.clear(ANALYSIS_SCOPE_TECHNICAL)
        self.scoped_candidate_pool_service.clear(ANALYSIS_SCOPE_SOFTWARE)

    def list_energy_rows(self) -> list[dict[str, Any]]:
        """Return energy rows from the final selected technical configuration.

        Runtime catalog rows are only input alternatives.  Electricity must be
        calculated for the Hybrid winner, otherwise the screen would sum every
        available device in the catalog instead of the chosen configuration.
        """

        return self.list_selected_energy_rows()

    def list_selected_energy_rows(self) -> list[dict[str, Any]]:
        """Return technical components of the current Hybrid winner for energy."""

        candidate = self.selected_hybrid_candidate(ANALYSIS_SCOPE_TECHNICAL)
        if not candidate:
            return []
        rows: list[dict[str, Any]] = []
        components = candidate.get("components", [])
        if not isinstance(components, list):
            return rows
        for component in components:
            if not isinstance(component, Mapping):
                continue
            row = self._selected_energy_row(component)
            if row is not None:
                rows.append(row)
        return rows

    def list_round_the_clock_equipment_names(self) -> set[str]:
        """Return 24/7 equipment names from the selected technical solution only."""

        names: set[str] = set()
        for row in self.list_selected_energy_rows():
            category = str(row.get("source_category") or row.get("category") or "")
            if category == "server" and row.get("name"):
                names.add(str(row.get("name")))
        return names

    def calculate_electricity_costs(
        self,
        *,
        hours_per_day: float,
        working_days: float,
        cost_per_kwh: float,
        equipment_rows: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Calculate electricity costs and keep the latest result for other screens."""

        rows = deepcopy(equipment_rows if equipment_rows is not None else self.list_energy_rows())
        report = self.electricity_calculator.execute(
            equipment_rows=rows,
            hours_per_day=float(hours_per_day),
            working_days=float(working_days),
            cost_per_kwh=float(cost_per_kwh),
            round_the_clock_names=self.list_round_the_clock_equipment_names(),
        )
        profile = {
            "hours_per_day": float(hours_per_day),
            "working_days": float(working_days),
            "cost_per_kwh": float(cost_per_kwh),
        }
        meta = self._artifact_meta(
            parameters=profile,
            provenance={"producer": "electricity_calculator", "row_count": len(rows)},
        )

        def persist(state: dict[str, Any]) -> None:
            state["electricity_profile"] = deepcopy(profile)
            state["electricity_report"] = deepcopy(report)
            state.setdefault("derived_meta", {})["electricity"] = meta

        self.session_store.mutate_active_state(persist, stale_keys=("npv", "npv_basis"), history_label="Расчёт электроэнергии")
        return deepcopy(report)

    def get_electricity_cost(self) -> float:
        return float(self.get_electricity_report().get("total_cost", 0.0) or 0.0)

    def get_electricity_profile(self) -> dict[str, float]:
        state = self.session_store.session_state()
        profile = state.get("electricity_profile", {})
        return {str(key): float(value) for key, value in dict(profile).items()} if isinstance(profile, Mapping) else {}

    def get_electricity_report(self) -> dict[str, Any]:
        state = self.session_store.session_state()
        if not self.session_store.artifact_is_current(state, "electricity"):
            return {"total_cost": 0.0, "items": []}
        report = state.get("electricity_report", {})
        return deepcopy(dict(report)) if isinstance(report, Mapping) else {"total_cost": 0.0, "items": []}

    def prepare_cost_summary(self) -> dict[str, Any]:
        """Build CAPEX/OPEX/TCO for the final selected Hybrid configuration.

        Source catalog rows are alternatives, not a purchase plan.  Until Hybrid
        selects a winner, finance screens receive an explicit zero summary rather
        than totals across every available input row.
        """

        return self.prepare_selected_cost_summary()

    def prepare_selected_scope_cost_summary(self, scope: str) -> dict[str, Any]:
        """Build finance totals for one scope winner, or an empty final-selection summary."""

        candidate = self.selected_hybrid_candidate(scope)
        return self._cost_summary_from_selected_candidates([candidate] if candidate else [])

    def prepare_selected_cost_summary(self) -> dict[str, Any]:
        """Build finance totals for all currently selected ПО/ТО Hybrid winners."""

        from application.services.spatial_finance_service import apply_review
        baseline, review = self.spatial_finance_context()
        if review is None:
            return baseline
        totals = apply_review(baseline, review, self.cost_aggregation_service.tco_model_service)
        totals["financial_source"]["spatial_finance"] = {
            key: review.get(key) for key in ("status", "token", "capex", "one_time", "energy_monthly")
        }
        return totals

    def spatial_finance_context(self):
        """Baseline and current reviewed increment; scoped Hybrid totals stay unchanged."""
        from application.services.spatial_finance_service import KEY, quote, evaluate
        from ui_qt.presenters.rooms_presenter import RoomsPresenter
        candidates = {scope: self.selected_hybrid_candidate(scope)
                      for scope in (ANALYSIS_SCOPE_TECHNICAL, ANALYSIS_SCOPE_SOFTWARE)}
        baseline = self._cost_summary_from_selected_candidates([c for c in candidates.values() if c is not None])
        rooms = RoomsPresenter(self)
        try:
            plan = rooms.saved_spatial_plan()
            if plan is None:
                return baseline, None
            current = quote(plan, rooms.saved_settings(), candidates, baseline, self.get_electricity_profile())
            saved = self.session_store.session_state().get(KEY)
            return baseline, evaluate(current, saved)
        except (ValueError, TypeError, OverflowError) as exc:
            return baseline, {"status": "invalid", "warnings": [str(exc)], "lines": [], "can_confirm": False}

    def confirm_spatial_finance(self, session_id, token, quantities, kwh):
        from application.services.spatial_finance_service import KEY, confirmation
        if self.active_session().session_id != session_id:
            raise RuntimeError("Активная сессия изменилась")
        before = self.session_store.session_state(session_id)
        _, review = self.spatial_finance_context()
        if not review or review.get("token") != token:
            raise RuntimeError("Исходные данные изменились. Откройте смету заново.")
        approved = confirmation(review, quantities, kwh)
        def persist(state):
            if state != before:
                raise RuntimeError("Состояние изменилось. Откройте смету заново.")
            state[KEY] = approved
        self.session_store.mutate_active_state(persist, session_id=session_id,
            stale_keys=("npv", "npv_basis"), history_label="Подтверждение расходов помещений")

    def clear_spatial_finance(self, session_id):
        from application.services.spatial_finance_service import KEY
        if self.active_session().session_id != session_id:
            raise RuntimeError("Активная сессия изменилась")
        self.session_store.mutate_active_state(lambda state: state.pop(KEY, None), session_id=session_id,
            stale_keys=("npv", "npv_basis"), history_label="Исключение расходов помещений")

    def prepare_npv_basis_from_current_costs(
        self,
        *,
        horizon_years: int = 5,
        annual_effect: float = 0.0,
        discount_rate: float | None = None,
    ) -> dict[str, Any]:
        totals = self.prepare_cost_summary()
        basis = self.npv_report_builder.prepare_from_totals(
            totals,
            horizon_years=horizon_years,
            annual_effect=annual_effect,
            discount_rate=discount_rate,
        )
        from application.services.spatial_finance_service import COST_KEYS, digest, status_text
        basis["cost_signature"] = digest({k: totals[k] for k in COST_KEYS})
        if "spatial_finance" in totals and totals["spatial_finance"].get("status") != "confirmed":
            basis.setdefault("warnings", []).append(status_text(totals["spatial_finance"]))
        financial_source = totals.get("financial_source")
        if isinstance(financial_source, Mapping):
            basis["financial_source"] = deepcopy(dict(financial_source))
            if financial_source.get("status") == "missing":
                warnings = list(basis.get("warnings", []))
                warnings.append("NPV ожидает итоговый Hybrid-выбор, поэтому TCO-основа пока нулевая.")
                basis["warnings"] = warnings
        draft = {
            "investment": float(basis.get("investment", 0.0) or 0.0),
            "discount_rate": float(discount_rate if discount_rate is not None else basis.get("discount_rate", 0.0) or 0.0),
            "cash_flows": [float(value) for value in basis.get("cash_flows", [])],
            "annual_effect": float(annual_effect),
            "horizon_years": int(basis.get("horizon_years", horizon_years) or horizon_years),
        }
        basis_meta = self._artifact_meta(
            parameters=draft,
            provenance={"producer": "npv_basis_from_current_costs"},
        )

        def persist(state: dict[str, Any]) -> None:
            state["npv_basis"] = deepcopy(basis)
            state["npv_inputs"] = deepcopy(draft)
            state.setdefault("derived_meta", {})["npv_basis"] = basis_meta

        self.session_store.mutate_active_state(persist, stale_keys=("npv",), history_label="Подготовка NPV")
        return basis

    def build_npv_report(
        self,
        *,
        investment: float,
        discount_rate: float,
        cash_flows: list[float],
        financial_basis: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self._financial_basis_current(financial_basis):
            raise ValueError("Финансовая основа изменилась. Загрузите текущий TCO.")
        report = self.npv_report_builder.execute(
            investment=float(investment),
            discount_rate=float(discount_rate),
            cash_flows=[float(value) for value in cash_flows],
            financial_basis=financial_basis,
        )
        report["discount_rate"] = float(discount_rate)
        meta = self._artifact_meta(
            parameters={
                "investment": float(investment),
                "discount_rate": float(discount_rate),
                "cash_flows": [float(value) for value in cash_flows],
            },
            provenance={"producer": "npv_report_builder"},
        )

        def persist(state: dict[str, Any]) -> None:
            state["npv_inputs"] = {
                "investment": float(investment),
                "discount_rate": float(discount_rate),
                "cash_flows": [float(value) for value in cash_flows],
                "annual_effect": float(
                    financial_basis.get("annual_effect", 0.0)
                    if isinstance(financial_basis, Mapping) else 0.0
                ),
                "horizon_years": len(cash_flows),
            }
            if isinstance(financial_basis, Mapping):
                state["npv_basis"] = deepcopy(dict(financial_basis))
            state["npv_report"] = deepcopy(report)
            state.setdefault("derived_meta", {})["npv"] = meta

        self.session_store.mutate_active_state(persist, history_label="Расчёт NPV")
        return deepcopy(report)

    def get_npv_inputs(self) -> dict[str, Any]:
        state = self.session_store.session_state()
        payload = state.get("npv_inputs", {})
        return deepcopy(dict(payload)) if isinstance(payload, Mapping) else {}

    def get_npv_basis(self) -> dict[str, Any]:
        state = self.session_store.session_state()
        if not self.session_store.artifact_is_current(state, "npv_basis"):
            return {}
        payload = state.get("npv_basis", {})
        if not self._financial_basis_current(payload):
            return {}
        return deepcopy(dict(payload)) if isinstance(payload, Mapping) else {}

    def save_npv_draft(
        self,
        *,
        investment: float,
        discount_rate: float,
        cash_flows: list[float],
        annual_effect: float,
        horizon_years: int,
        financial_basis: Mapping[str, Any] | None = None,
    ) -> None:
        draft = {
            "investment": float(investment),
            "discount_rate": float(discount_rate),
            "cash_flows": [float(value) for value in cash_flows],
            "annual_effect": float(annual_effect),
            "horizon_years": int(horizon_years),
        }

        def persist(state: dict[str, Any]) -> None:
            state["npv_inputs"] = draft
            if isinstance(financial_basis, Mapping):
                state["npv_basis"] = deepcopy(dict(financial_basis))
            else:
                state["npv_basis"] = {}

        stale_keys = ("npv",) if isinstance(financial_basis, Mapping) else ("npv", "npv_basis")
        self.session_store.mutate_active_state(persist, stale_keys=stale_keys, history_label="Параметры NPV")

    def get_npv_report(self) -> dict[str, Any]:
        state = self.session_store.session_state()
        if not self.session_store.artifact_is_current(state, "npv"):
            return {}
        report = state.get("npv_report", {})
        if isinstance(report, Mapping) and not self._financial_basis_current(report.get("financial_basis")):
            return {}
        return deepcopy(dict(report)) if isinstance(report, Mapping) else {}

    def _financial_basis_current(self, basis):
        if not isinstance(basis, Mapping) or "cost_signature" not in basis:
            return True
        from application.services.spatial_finance_service import COST_KEYS, digest
        totals = self.prepare_cost_summary()
        return basis["cost_signature"] == digest({k: totals[k] for k in COST_KEYS})


    def _persist_scoped_result(
        self,
        container: str,
        method: str,
        scope: str,
        payload: Mapping[str, Any],
        *,
        parameters: Mapping[str, Any] | None = None,
        provenance: Mapping[str, Any] | None = None,
        stale_keys: tuple[str, ...] = (),
    ) -> None:
        artifact_key = f"{method}:{scope}"
        meta = self._artifact_meta(parameters=parameters, provenance=provenance)

        def persist(state: dict[str, Any]) -> None:
            state.setdefault(container, {})[scope] = deepcopy(dict(payload))
            state.setdefault("derived_meta", {})[artifact_key] = meta

        self.session_store.mutate_active_state(persist, stale_keys=stale_keys, history_label=f"{method.upper()}: {scope}")

    def run_genetic_optimization(
        self,
        *,
        scope: str,
        max_budget: float | None = None,
        max_power: float | None = None,
        target_units: float | None = None,
        max_target_units: float | None = None,
        max_selected_items: int | None = None,
        ga_params: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run GA for one analysis scope and update the shared candidate pool."""

        result = self.genetic_optimizer.execute(
            source=self.repository,
            analysis_scope=scope,
            max_budget=max_budget,
            max_power=max_power,
            target_units=target_units,
            max_target_units=max_target_units,
            max_selected_items=max_selected_items,
            ga_params=dict(ga_params or {}),
        )
        scope_key = str(scope)
        snapshot = self.scoped_candidate_pool_service.replace_from_ga_result(
            scope_key,
            result,
            source_label=f"GA top-N {scope_key}",
        )
        ga_meta = self._artifact_meta(
            parameters={
                "max_budget": max_budget,
                "max_power": max_power,
                "target_units": target_units,
                "max_target_units": max_target_units,
                "max_selected_items": max_selected_items,
                "ga_params": dict(ga_params or {}),
            },
            provenance={"producer": "genetic_optimizer", "scope": scope_key},
        )
        pool_meta = self._artifact_meta(
            parameters={"candidate_count": len(snapshot.candidates)},
            provenance={"producer": "ga_candidate_pool", "scope": scope_key},
        )

        def persist(state: dict[str, Any]) -> None:
            state.setdefault("ga_results", {})[scope_key] = deepcopy(result)
            state.setdefault("candidate_pools", {})[scope_key] = {
                "scope": snapshot.scope,
                "candidates": deepcopy(snapshot.candidates),
                "source_label": snapshot.source_label,
                "source_method": snapshot.source_method,
            }
            meta = state.setdefault("derived_meta", {})
            meta[f"ga:{scope_key}"] = ga_meta
            meta[f"pool:{scope_key}"] = pool_meta

        stale = [f"ahp:{scope_key}", f"pareto:{scope_key}", f"hybrid:{scope_key}", "npv"]
        if scope_key == ANALYSIS_SCOPE_TECHNICAL:
            stale.append("electricity")
        self.session_store.mutate_active_state(persist, stale_keys=tuple(stale), history_label=f"ГА: {scope_key}")
        return deepcopy(result)

    def get_ga_result(self, scope: str) -> dict[str, Any]:
        """Return only the current GA result; stale payload remains in SQLite."""

        scope_key = str(scope)
        return self._state_payload(
            "ga_results", scope_key, artifact_key=f"ga:{scope_key}"
        )

    def get_candidate_pool_snapshot(self, scope: str) -> CandidatePoolSnapshot:
        """Return the current persisted shared candidate pool.

        A legacy/test caller may still inject a pool through the old in-memory
        service.  When no persisted pool has ever existed for this scope, that
        value is imported once into SQLite before it is used.  A persisted stale
        pool is never revived this way.
        """

        scope_key = str(scope)
        state = self.session_store.session_state()
        artifact_key = f"pool:{scope_key}"
        meta = state.get("derived_meta", {}) if isinstance(state, Mapping) else {}
        if artifact_key not in meta:
            legacy = self.scoped_candidate_pool_service.get(scope_key)
            if legacy.candidates:
                pool_meta = self._artifact_meta(
                    parameters={"candidate_count": len(legacy.candidates)},
                    provenance={"producer": "legacy_candidate_pool_bridge", "scope": scope_key},
                )

                def persist_legacy_pool(current: dict[str, Any]) -> None:
                    current.setdefault("candidate_pools", {})[scope_key] = {
                        "scope": legacy.scope,
                        "candidates": deepcopy(legacy.candidates),
                        "source_label": legacy.source_label,
                        "source_method": legacy.source_method,
                    }
                    current.setdefault("derived_meta", {})[artifact_key] = pool_meta

                self.session_store.mutate_active_state(persist_legacy_pool, history_label="Импорт пула кандидатов")
                state = self.session_store.session_state()
        if not self.session_store.artifact_is_current(state, artifact_key):
            return CandidatePoolSnapshot(scope=scope_key)
        pools = state.get("candidate_pools", {})
        payload = pools.get(scope_key, {}) if isinstance(pools, Mapping) else {}
        if not isinstance(payload, Mapping):
            return CandidatePoolSnapshot(scope=scope_key)
        return CandidatePoolSnapshot(
            scope=str(payload.get("scope") or scope_key),
            candidates=deepcopy(
                [item for item in payload.get("candidates", []) if isinstance(item, Mapping)]
            ),
            source_label=str(payload.get("source_label") or "сохранённый пул"),
            source_method=str(payload.get("source_method") or "session"),
        )

    def _restore_candidate_pool_scope(self, scope: str) -> CandidatePoolSnapshot:
        snapshot = self.get_candidate_pool_snapshot(scope)
        return self.scoped_candidate_pool_service.replace(
            snapshot.scope,
            snapshot.candidates,
            source_label=snapshot.source_label,
            source_method=snapshot.source_method,
        )

    def get_ahp_preferences(self, scope: str) -> dict[str, Any] | None:
        profile = self.analysis_scope_profile_service.get_profile(scope)
        state = self.session_store.session_state()
        settings = state.get("ahp_preferences", {}).get(scope)
        if settings is None:
            return None
        if not isinstance(settings, Mapping) or settings.get("criterion_ids") != list(profile.criterion_ids()):
            raise ValueError("Состав критериев изменился. Сбросьте экспертную матрицу.")
        if not isinstance(settings.get("pairs"), list):
            raise ValueError("Экспертная матрица повреждена. Сбросьте её.")
        evaluate_preferences(profile.criterion_ids(), settings["pairs"])
        return deepcopy(settings)

    def set_ahp_preferences(self, scope: str, pairs: list[float] | None) -> None:
        if scope not in (ANALYSIS_SCOPE_SOFTWARE, ANALYSIS_SCOPE_TECHNICAL):
            raise ValueError("Неизвестная область AHP.")
        ids = list(self.analysis_scope_profile_service.get_profile(scope).criterion_ids())
        if pairs is not None:
            evaluation = evaluate_preferences(ids, pairs)
            pairs = [evaluation["matrix"][i][j] for i in range(len(ids)) for j in range(i+1, len(ids))]

        def persist(state: dict[str, Any]) -> None:
            if pairs is None:
                state.get("ahp_preferences", {}).pop(scope, None)
            else:
                state.setdefault("ahp_preferences", {})[scope] = {"criterion_ids": ids, "pairs": pairs}

        stale = [f"ahp:{scope}", f"hybrid:{scope}", "npv", "npv_basis"]
        if scope == ANALYSIS_SCOPE_TECHNICAL:
            stale.append("electricity")
        self.session_store.mutate_active_state(persist, stale_keys=tuple(stale),
                                               history_label=f"Экспертные веса AHP: {scope}")

    def run_ahp_for_candidate_pool(self, scope: str) -> dict[str, Any]:
        """Rank the current scoped candidate pool with standalone AHP."""

        scope_key = str(scope)
        snapshot = self._restore_candidate_pool_scope(scope_key)
        case = self.scoped_candidate_pool_service.to_criteria_case(scope_key)
        alternatives = list(case.get("alternatives", []))
        criteria = list(case.get("criteria", []))
        scores = case.get("scores", {}) if isinstance(case.get("scores"), Mapping) else {}
        if not alternatives:
            report = {
                "status": "skipped",
                "reason": "Общий пул альтернатив пуст.",
                "candidate_count": 0,
                "final": {"ranking": []},
                "candidate_configurations": [],
            }
            self._persist_scoped_result(
                "ahp_results", "ahp", scope_key, report,
                parameters={"candidate_count": 0},
                provenance={"producer": "scoped_ahp", "status": "skipped"},
                stale_keys=(f"hybrid:{scope_key}", "npv"),
            )
            return deepcopy(report)
        if not criteria:
            report = {
                "status": "skipped",
                "reason": "Нет критериев AHP для текущей области.",
                "candidate_count": len(alternatives),
                "final": {"ranking": []},
                "candidate_configurations": deepcopy(snapshot.candidates),
            }
            self._persist_scoped_result(
                "ahp_results", "ahp", scope_key, report,
                parameters={"candidate_count": len(alternatives)},
                provenance={"producer": "scoped_ahp", "status": "skipped"},
                stale_keys=(f"hybrid:{scope_key}", "npv"),
            )
            return deepcopy(report)

        profile = self.analysis_scope_profile_service.get_profile(scope_key)
        weights_by_id = {
            str(criterion_id): float(value)
            for criterion_id, value in profile.default_weights.items()
        }
        raw_weights = [max(0.0, weights_by_id.get(str(item.get("id")), 1.0)) for item in criteria]
        weights_total = sum(raw_weights) or float(len(raw_weights) or 1)
        criteria_weights = [value / weights_total for value in raw_weights]

        expert = self.get_ahp_preferences(scope_key)
        expert_diagnostics = None
        weights_source = "analysis_scope_profile"
        if expert is not None:
            expert_diagnostics = evaluate_preferences([str(item["id"]) for item in criteria], expert["pairs"])
            criteria_weights = expert_diagnostics["weights"]
            weights_source = "expert_pairwise"

        alt_weights_per_criterion: list[list[float]] = []
        consistency_per_criterion: list[dict[str, Any]] = []
        for criterion in criteria:
            criterion_id = str(criterion.get("id"))
            criterion_scores = [
                self._finite_float(
                    scores.get(str(alternative.get("id")), {}).get(criterion_id)
                    if isinstance(scores.get(str(alternative.get("id"))), Mapping)
                    else 0.0
                )
                for alternative in alternatives
            ]
            matrix = build_pairwise_matrix_from_scores(criterion_scores, saaty_cap=False)
            weights, lam, ci_value, cr_value = ahp_priority_and_consistency(matrix)
            alt_weights_per_criterion.append([float(value) for value in weights.tolist()])
            consistency_per_criterion.append(
                {
                    "criterion": criterion_id,
                    "lambda": float(lam),
                    "CI": float(ci_value),
                    "CR": float(cr_value),
                }
            )

        final_scores = []
        for alt_index, _alternative in enumerate(alternatives):
            score = 0.0
            for criterion_index, criterion_weight in enumerate(criteria_weights):
                score += criterion_weight * alt_weights_per_criterion[criterion_index][alt_index]
            final_scores.append(score)
        score_total = sum(final_scores)
        if score_total > 0:
            final_scores = [value / score_total for value in final_scores]
        elif final_scores:
            final_scores = [1.0 / len(final_scores) for _value in final_scores]

        candidate_by_id = {str(candidate.get("id")): candidate for candidate in snapshot.candidates}
        ranking = []
        ordered = sorted(
            enumerate(alternatives),
            key=lambda item: (-final_scores[item[0]], str(item[1].get("name") or item[1].get("id"))),
        )
        for rank, (alt_index, alternative) in enumerate(ordered, start=1):
            candidate_id = str(alternative.get("id") or f"candidate_{alt_index + 1}")
            candidate = candidate_by_id.get(candidate_id, {})
            metadata = candidate.get("metadata", {}) if isinstance(candidate.get("metadata"), Mapping) else {}
            metrics = candidate.get("metrics", {}) if isinstance(candidate.get("metrics"), Mapping) else {}
            ranking.append(
                {
                    "rank": rank,
                    "id": candidate_id,
                    "name": str(alternative.get("name") or candidate.get("name") or candidate_id),
                    "score": float(final_scores[alt_index]),
                    "ga_rank": self._positive_int(metadata.get("rank"), fallback=alt_index + 1),
                    "ga_score": metrics.get("ga_score", metrics.get("score")),
                    "totals": deepcopy(candidate.get("totals", {})),
                    "selected_items": deepcopy(candidate.get("components", [])),
                }
            )

        report = {
            "status": "ok",
            "method": "scoped_pool_standalone_ahp",
            "candidate_count": len(alternatives),
            "source_label": snapshot.source_label,
            "criteria": {
                "names": [str(item.get("id")) for item in criteria],
                "labels": [str(item.get("name") or item.get("id")) for item in criteria],
                "directions": [str(item.get("direction") or "max") for item in criteria],
                "weights": criteria_weights,
                "weights_source": weights_source,
                **({"expert_matrix": expert_diagnostics} if expert_diagnostics is not None else {}),
            },
            "alternatives": {
                "ids": [str(item.get("id")) for item in alternatives],
                "weights_per_criterion": alt_weights_per_criterion,
                "consistency_per_criterion": consistency_per_criterion,
                "comparison_provenance": {
                    "mode": "score_derived_ratio",
                    "input_scale": "1..5 utility from current candidate pool",
                    "saaty_cap": False,
                    "expert_alternative_judgements": False,
                    "consistency_interpretation": (
                        "Alternative pairwise matrices are derived from numeric utility scores; "
                        "their CR is not a measure of expert judgement consistency."
                    ),
                },
            },
            "final": {
                "ranking": ranking,
                "winner_id": ranking[0]["id"] if ranking else None,
                "winner_name": ranking[0]["name"] if ranking else None,
                "winner": ranking[0] if ranking else None,
            },
            "candidate_configurations": deepcopy(snapshot.candidates),
            "metadata": {
                "analysis_scope": scope_key,
                "candidate_pool_source": snapshot.source_label,
                "source_method": snapshot.source_method,
                "note": (
                    "Scoped AHP uses profile or expert criterion weights and score-derived alternative ratios; "
                    "it is not an expert pairwise elicitation workflow for alternatives."
                ),
            },
        }
        self._persist_scoped_result(
            "ahp_results", "ahp", scope_key, report,
            parameters={"candidate_count": len(alternatives), "weights_source": weights_source},
            provenance={"producer": "scoped_ahp", "scope": scope_key},
            stale_keys=(f"hybrid:{scope_key}", "npv"),
        )
        return deepcopy(report)

    def get_ahp_result(self, scope: str) -> dict[str, Any]:
        scope_key = str(scope)
        return self._state_payload(
            "ahp_results", scope_key, artifact_key=f"ahp:{scope_key}"
        )

    def run_pareto_for_candidate_pool(self, scope: str) -> dict[str, Any]:
        """Run Pareto/criteria-importance over the current scoped candidate pool."""

        scope_key = str(scope)
        snapshot = self._restore_candidate_pool_scope(scope_key)
        if not snapshot.candidates:
            report = {
                "status": "skipped",
                "reason": "Общий пул альтернатив пуст.",
                "ranking": [],
                "final_nondominated": [],
                "candidate_configurations": [],
            }
            self._persist_scoped_result(
                "pareto_results", "pareto", scope_key, report,
                parameters={"candidate_count": 0},
                provenance={"producer": "criteria_importance_pipeline", "status": "skipped"},
                stale_keys=(f"hybrid:{scope_key}", "npv"),
            )
            return deepcopy(report)

        case = self.scoped_candidate_pool_service.to_criteria_case(scope_key)
        report = run_importance_pipeline(case)
        report["status"] = "ok"
        report.setdefault("metadata", {})
        if isinstance(report["metadata"], dict):
            report["metadata"].update(
                {
                    "analysis_scope": scope_key,
                    "candidate_pool_source": snapshot.source_label,
                    "source_method": snapshot.source_method,
                }
            )
        self._persist_scoped_result(
            "pareto_results", "pareto", scope_key, report,
            parameters={"candidate_count": len(snapshot.candidates)},
            provenance={"producer": "criteria_importance_pipeline", "scope": scope_key},
            stale_keys=(f"hybrid:{scope_key}", "npv"),
        )
        return deepcopy(report)

    def get_pareto_result(self, scope: str) -> dict[str, Any]:
        scope_key = str(scope)
        return self._state_payload(
            "pareto_results", scope_key, artifact_key=f"pareto:{scope_key}"
        )


    def run_hybrid_assessment(self, scope: str, *, lambda_value: float = 0.5) -> dict[str, Any]:
        """Build a Hybrid summary for the current scoped GA/AHP/Pareto state."""

        scope_key = str(scope)
        snapshot = self._restore_candidate_pool_scope(scope_key)
        result = self.hybrid_assessment_service.assess(
            snapshot.candidates,
            ahp_report=self.get_ahp_result(scope_key),
            pareto_report=self.get_pareto_result(scope_key) or None,
            lambda_value=lambda_value,
            source_label=snapshot.source_label,
        )
        result.setdefault("metadata", {})
        if isinstance(result["metadata"], dict):
            result["metadata"].update(
                {
                    "analysis_scope": scope_key,
                    "candidate_pool_source": snapshot.source_label,
                    "source_method": snapshot.source_method,
                }
            )
        stale = ["npv", "npv_basis"]
        if scope_key == ANALYSIS_SCOPE_TECHNICAL:
            stale.append("electricity")
        self._persist_scoped_result(
            "hybrid_results", "hybrid", scope_key, result,
            parameters={"lambda_value": float(lambda_value)},
            provenance={"producer": "hybrid_assessment_service", "scope": scope_key},
            stale_keys=tuple(stale),
        )
        return deepcopy(result)

    def get_hybrid_result(self, scope: str) -> dict[str, Any]:
        scope_key = str(scope)
        return self._state_payload(
            "hybrid_results", scope_key, artifact_key=f"hybrid:{scope_key}"
        )

    def selected_hybrid_candidate(self, scope: str) -> dict[str, Any] | None:
        """Return the current Hybrid winner from the scoped candidate pool.

        The Hybrid report contains presentation rows, while the candidate pool
        keeps the full selected component list.  Finance and energy screens use
        this method so they work from the final choice rather than from all
        source alternatives in the data catalog.
        """

        scope_key = str(scope)
        report = self.get_hybrid_result(scope_key)
        if report.get("status") != "ok":
            return None
        winner = report.get("winner") if isinstance(report.get("winner"), Mapping) else {}
        winner_id = str(report.get("winner_id") or winner.get("id") or "")
        if not winner_id:
            return None
        snapshot = self.get_candidate_pool_snapshot(scope_key)
        for candidate in snapshot.candidates:
            if str(candidate.get("id") or "") == winner_id:
                return deepcopy(candidate)
        if isinstance(winner, Mapping):
            return deepcopy(dict(winner))
        return None

    def _selected_energy_row(self, component: Mapping[str, Any]) -> dict[str, Any] | None:
        category = str(component.get("source_category") or component.get("category") or "")
        if category not in TECHNICAL_CAPITAL_CATEGORIES:
            return None
        row = normalize_runtime_row(component, category=category)
        if self._finite_float(row.get("max_power", row.get("max_power_watts")), 0.0) <= 0.0:
            return None
        row.setdefault("source_category", category)
        return row

    def _cost_summary_from_selected_candidates(
        self,
        candidates: list[dict[str, Any]],
    ) -> dict[str, Any]:
        electricity_profile = self.get_electricity_profile()
        if not candidates:
            return self._empty_final_selection_cost_summary()

        total_capital = 0.0
        total_one_time = 0.0
        total_monthly_without_energy = 0.0
        total_electricity = 0.0
        component_count = 0
        candidate_summaries: list[dict[str, Any]] = []
        for candidate in candidates:
            tco = self._candidate_tco_summary(
                candidate,
                electricity_profile=electricity_profile,
            )
            electricity = self._finite_float(tco.get("electricity_monthly_cost"), 0.0)
            monthly_opex = self._finite_float(tco.get("monthly_opex"), 0.0)
            total_capital += self._finite_float(tco.get("total_capex"), 0.0)
            total_one_time += self._finite_float(tco.get("one_time_costs"), 0.0)
            total_monthly_without_energy += max(monthly_opex - electricity, 0.0)
            total_electricity += electricity
            components = candidate.get("components", [])
            if isinstance(components, list) and components:
                component_count += len(components)
            else:
                candidate_totals = (
                    candidate.get("totals", {}) if isinstance(candidate.get("totals"), Mapping) else {}
                )
                component_count += int(self._first_number(candidate_totals, ("selected_count", "component_count")))
            candidate_summaries.append(
                {
                    "id": candidate.get("id"),
                    "name": candidate.get("name"),
                    "scope": candidate.get("scope"),
                    "tco": deepcopy(tco),
                }
            )

        totals: dict[str, Any] = {
            "total_capital": total_capital,
            "total_operational_one_time": total_one_time,
            "total_operational_monthly": total_monthly_without_energy,
            "electricity_costs": total_electricity,
        }
        totals["tco"] = self.cost_aggregation_service.tco_model_service.from_cost_totals(totals)
        totals["financial_source"] = {
            "mode": "final_hybrid_selection",
            "status": "ok",
            "component_count": component_count,
            "candidate_count": len(candidates),
            "candidates": candidate_summaries,
        }
        return totals

    def _candidate_tco_summary(
        self,
        candidate: Mapping[str, Any],
        *,
        electricity_profile: Mapping[str, Any],
    ) -> dict[str, Any]:
        components = candidate.get("components", [])
        if isinstance(components, list) and components:
            return self.cost_aggregation_service.tco_model_service.build_candidate_tco(
                candidate,
                electricity_profile=electricity_profile,
            )

        totals = candidate.get("totals", {}) if isinstance(candidate.get("totals"), Mapping) else {}
        tco = totals.get("tco") if isinstance(totals.get("tco"), Mapping) else None
        if tco is not None:
            return deepcopy(dict(tco))

        fallback_totals = {
            "total_capital": self._first_number(
                totals,
                ("capital_cost", "total_capital", "total_cost"),
            ),
            "total_operational_one_time": self._first_number(
                totals,
                ("one_time_cost", "total_operational_one_time", "one_time_costs"),
            ),
            "total_operational_monthly": self._first_number(
                totals,
                ("monthly_cost", "total_operational_monthly", "monthly_opex"),
            ),
            "electricity_costs": self._first_number(
                totals,
                ("electricity_monthly_cost", "electricity_costs"),
            ),
        }
        return self.cost_aggregation_service.tco_model_service.from_cost_totals(fallback_totals)

    def _empty_final_selection_cost_summary(self) -> dict[str, Any]:
        totals: dict[str, Any] = {
            "total_capital": 0.0,
            "total_operational_one_time": 0.0,
            "total_operational_monthly": 0.0,
            "electricity_costs": 0.0,
        }
        totals["tco"] = self.cost_aggregation_service.tco_model_service.from_cost_totals(totals)
        totals["financial_source"] = {
            "mode": "final_hybrid_selection",
            "status": "missing",
            "message": "Финансовая сводка появится после итогового Hybrid-выбора.",
            "component_count": 0,
            "candidate_count": 0,
            "candidates": [],
        }
        return totals

    def _first_number(self, payload: Mapping[str, Any], keys: tuple[str, ...]) -> float:
        for key in keys:
            if key in payload:
                return self._finite_float(payload.get(key), 0.0)
        return 0.0

    @staticmethod
    def _finite_float(value: Any, default: float = 0.0) -> float:
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return default
        return numeric if numeric == numeric and numeric not in {float("inf"), float("-inf")} else default

    @staticmethod
    def _positive_int(value: Any, *, fallback: int) -> int:
        try:
            numeric = int(value)
        except (TypeError, ValueError):
            return fallback
        return numeric if numeric > 0 else fallback


    def generated_reports_dir(self) -> Path:
        """Return disposable filesystem materialization root for the active session."""

        session_id = self.active_session().session_id
        export_root = self.paths.repo_root / "data" / "generated" / "reports" / session_id
        export_root.mkdir(parents=True, exist_ok=True)
        return export_root

    def list_export_artifacts(self) -> list[ExportArtifact]:
        return self.session_store.list_exports()

    def rematerialize_export(self, artifact_id: str, target: str | Path | None = None) -> Path:
        destination = Path(target) if target is not None else self.generated_reports_dir()
        return self.session_store.rematerialize_export(artifact_id, destination)

    def _record_export_paths(self, mode: str, paths: Mapping[str, Path]) -> None:
        for kind, path in paths.items():
            if not path.is_file():
                continue
            suffix = path.suffix.lower().lstrip(".") or str(kind)
            self.session_store.record_export(
                kind=str(kind),
                format=suffix,
                name=path.name,
                payload=path.read_bytes(),
                metadata={
                    "mode": str(mode),
                    "materialized_path": str(path),
                    "source": "qt_export",
                },
            )

    def build_export_dashboard_summary(self) -> str:
        totals = self.prepare_cost_summary()
        lines = [
            "Сводка экспорта",
            "==============",
            f"CAPEX: {self._format_money(totals.get('total_capital', 0.0))}",
            f"OPEX разовый: {self._format_money(totals.get('total_operational_one_time', 0.0))}",
            f"OPEX месяц: {self._format_money(totals.get('total_operational_monthly', 0.0))}",
            f"Энергия: {self._format_money(totals.get('electricity_costs', 0.0))}",
        ]
        tco = totals.get("tco")
        if isinstance(tco, Mapping):
            lines.extend(
                [
                    f"TCO: {self._format_money(tco.get('total_ownership_cost', 0.0))}",
                    f"OPEX год: {self._format_money(tco.get('annual_opex', 0.0))}",
                ]
            )

        if "spatial_finance" in totals:
            from application.services.spatial_finance_service import status_text
            lines.append("Помещения: " + status_text(totals["spatial_finance"]))
        npv_report = self.get_npv_report()
        lines.append("")
        if npv_report:
            lines.append(f"NPV: {self._format_money(npv_report.get('npv', 0.0))}")
        else:
            lines.append("NPV: нет расчёта")

        lines.append("")
        lines.append(self._decision_status_line())
        return "\n".join(lines)

    def export_selected_fragment(self, mode: str) -> dict[str, Path]:
        export_root = self.generated_reports_dir()
        if mode == "full_decision_report":
            return self.export_decision_report()
        if mode == "raw_costs_csv":
            paths = {"csv": self.export_costs_csv(export_root / "total_costs.csv")}
        elif mode == "cost_summary":
            paths = {
                "markdown": self._write_markdown_export(
                    export_root / "cost_summary_context.md",
                    "Сводка затрат",
                    self._cost_summary_markdown(),
                )
            }
        elif mode == "technical_analysis":
            paths = {
                "markdown": self._write_markdown_export(
                    export_root / "technical_analysis_context.md",
                    "Аналитика ТО",
                    self._scope_analysis_markdown("technical"),
                )
            }
        elif mode == "software_analysis":
            paths = {
                "markdown": self._write_markdown_export(
                    export_root / "software_analysis_context.md",
                    "Аналитика ПО",
                    self._scope_analysis_markdown("software"),
                )
            }
        elif mode == "npv":
            paths = {
                "markdown": self._write_markdown_export(
                    export_root / "npv_context.md",
                    "NPV-контекст",
                    self._npv_markdown(),
                )
            }
        elif mode == "licenses_ics":
            from ui_qt.presenters.licenses_presenter import LicensesPresenter
            from ui_qt.presenters.planning_presenter import PlanningPresenter

            planning = PlanningPresenter(self)
            values = planning.load_selection(planning.saved_input())
            licenses = LicensesPresenter(self)
            view = licenses.build(planning.components, values, licenses.saved_settings())
            target = export_root / "licenses.ics"
            target.write_bytes(licenses.ics_text(view).encode("utf-8"))
            paths = {"ics": target}
        elif mode == "word_report":
            report = self._build_decision_report_snapshot()
            paths = {"docx": self._export_decision_report_docx(report, export_root / "decision_report.docx")}
            paths.update(self._export_spatial_drawings(report, export_root))
        elif mode == "interactive_dashboard":
            report = self._build_decision_report_snapshot()
            paths = {
                "dashboard": export_interactive_dashboard(
                    report, export_root / "decision_dashboard.html"
                )
            }
        elif mode == "sensitivity_analysis":
            report = self._build_decision_report_snapshot()
            paths = {
                "sensitivity_dashboard": export_decision_sensitivity_dashboard(
                    report, export_root / "decision_sensitivity_dashboard.html"
                ),
                "sensitivity_json": export_decision_sensitivity_json(
                    report, export_root / "decision_sensitivity.json"
                ),
            }
        else:
            raise ValueError(f"Unknown export mode: {mode!r}")
        self._record_export_paths(mode, paths)
        return paths

    def export_costs_csv(self, filename: str | Path | None = None) -> Path:
        path = Path(filename) if filename is not None else self.generated_reports_dir() / "total_costs.csv"
        self.export_cost_report_use_case.execute(
            path,
            electricity_cost=self.get_electricity_cost(),
            electricity_profile=self.get_electricity_profile(),
        )
        return path

    def _build_decision_report_snapshot(self) -> dict[str, Any]:
        """Build one DecisionReport snapshot reused by static and interactive exports."""
        scoped_inputs = self._scoped_decision_report_inputs()
        report = self.decision_report_builder.execute(
            project={
                "id": "current-it-solution-choice",
                "title": "Итоговый отчёт выбора ИТ-решения",
                "goal": "Свести компоненты, стоимость, NPV и анализ ПО/ТО.",
            },
            entities=self.entities_snapshot(),
            cost_totals=self.prepare_cost_summary(),
            candidate_configurations=scoped_inputs["candidate_configurations"],
            ahp_result=scoped_inputs["ahp_result"],
            criteria_importance_result=scoped_inputs["criteria_importance_result"],
            genetic_result=scoped_inputs["genetic_result"],
            genetic_ahp_result=None,
            hybrid_assessment_result=scoped_inputs["hybrid_assessment_result"],
            npv_report=self.get_npv_report() or None,
            metadata={
                "source": "qt_export_screen",
                "qt_migration_stage": "hybrid_screen",
                "scoped_analysis_state": self._scoped_analysis_state(),
            },
        )
        from ui_qt.presenters.rooms_presenter import RoomsPresenter
        from domain.planning.spatial_visualization import compare_floors
        from dataclasses import asdict

        plan = RoomsPresenter(self).saved_spatial_plan()
        if plan is not None:
            report["spatial_plan"] = plan.to_mapping()
            report["spatial_comparison"] = asdict(compare_floors(plan))
        return report

    def export_decision_report(self) -> dict[str, Path]:
        export_root = self.generated_reports_dir()
        report = self._build_decision_report_snapshot()
        paths = {
            "json": export_decision_report_json(report, export_root / "decision_report.json"),
            "markdown": export_decision_report_markdown(report, export_root / "decision_report.md"),
            "csv": export_decision_report_csv(report, export_root / "decision_report_candidates.csv"),
            "components_csv": export_solution_component_csv(
                report,
                export_root / "decision_report_solution_components.csv",
            ),
            "dashboard": export_interactive_dashboard(
                report,
                export_root / "decision_dashboard.html",
            ),
            "sensitivity_dashboard": export_decision_sensitivity_dashboard(
                report,
                export_root / "decision_sensitivity_dashboard.html",
            ),
            "sensitivity_json": export_decision_sensitivity_json(
                report,
                export_root / "decision_sensitivity.json",
            ),
            "docx": self._export_decision_report_docx(report, export_root / "decision_report.docx"),
        }
        drawings = self._export_spatial_drawings(report, export_root)
        paths.update(drawings)
        if drawings:
            with paths["markdown"].open("a", encoding="utf-8") as stream:
                stream.write("\n\n### Графические приложения (SVG)\n")
                for path in drawings.values():
                    stream.write(f"- [{path.stem}]({path.name})\n")
        self._record_export_paths("full_decision_report", paths)
        return paths

    @staticmethod
    def _export_spatial_drawings(report: Mapping[str, Any], export_root: Path) -> dict[str, Path]:
        if report.get("spatial_plan") is None:
            return {}
        from domain.planning.spatial import SpatialPlan
        from infrastructure.exporters.spatial_drawings import export_drawings
        return export_drawings(SpatialPlan.from_mapping(report["spatial_plan"]), export_root)

    def _export_decision_report_docx(self, report: Mapping[str, Any], path: Path) -> Path:
        return export_decision_report_docx(
            report,
            path,
            risk_section=self.npv_risk_report_section(),
            plans_section=self.plans_report_section(),
            extra_sections=self.extra_report_sections(),
        )

    def npv_risk_report_section(self) -> dict[str, Any] | None:
        """IRR/PI/payback, tornado and Monte Carlo for the last saved NPV inputs."""
        if not self.get_npv_report():
            return None
        inputs = self.get_npv_inputs()
        cash_flows = [self._finite_float(value, 0.0) for value in inputs.get("cash_flows", [])]
        if not cash_flows:
            return None
        from ui_qt.presenters.npv_risk_presenter import NpvRiskPresenter

        rate = self._finite_float(inputs.get("discount_rate"), 0.1)
        presenter = NpvRiskPresenter()
        view = presenter.build(self._finite_float(inputs.get("investment"), 0.0), cash_flows, rate)
        return presenter.report_section(view, rate)

    def plans_report_section(self) -> dict[str, Any] | None:
        """TCO by years, amortization and replacement plan with the settings of the «Планы» screen."""
        from ui_qt.presenters.planning_presenter import PlanningPresenter

        presenter = PlanningPresenter(self)
        values = presenter.load_selection(presenter.saved_input())
        if presenter.source_status != "ok":
            return None
        return presenter.report_section(values)

    def extra_report_sections(self) -> list[tuple[str, dict[str, Any]]]:
        """Further report sections that live on the «Планы» screen (financing, licenses)."""
        from ui_qt.presenters.financing_presenter import FinancingPresenter
        from ui_qt.presenters.licenses_presenter import LicensesPresenter
        from ui_qt.presenters.planning_presenter import PlanningPresenter

        sections: list[tuple[str, dict[str, Any]]] = []
        planning = PlanningPresenter(self)
        values = planning.load_selection(planning.saved_input())
        if planning.source_status == "ok":
            financing = FinancingPresenter(self)
            view = financing.build(planning.components, values, financing.saved_settings())
            sections.append(("Варианты финансирования и эксплуатации", financing.report_section(view)))
            licenses = LicensesPresenter(self)
            license_view = licenses.build(planning.components, values, licenses.saved_settings())
            if license_view.sources:
                sections.append(("Календарь продления лицензий", licenses.report_section(license_view)))
        from ui_qt.presenters.implementation_presenter import ImplementationPresenter

        implementation = ImplementationPresenter(self)
        implementation_view = implementation.build(planning.components, values, implementation.saved_settings())
        sections.extend(implementation.report_sections(implementation_view))
        from ui_qt.presenters.rooms_presenter import RoomsPresenter, RoomsSettings

        rooms = RoomsPresenter(self)
        room_settings = rooms.saved_settings()
        if not room_settings.custom:
            room_settings = RoomsSettings(
                tuple(rooms.default_rooms(planning.components)),
                room_settings.ups_minutes,
                room_settings.ups_for_workstations,
                room_settings.tariff_per_kwh,
            )
        if rooms.saved_spatial_plan() is None and room_settings.rooms:
            sections.append(("Инфраструктура помещений — количественная оценка (вне финансовой модели)", rooms.report_section(rooms.build(room_settings))))
        return sections

    def open_generated_reports_folder(self) -> Path:
        export_root = self.generated_reports_dir()
        try:
            return open_directory(export_root)
        except Exception as exc:  # noqa: BLE001 - GUI needs a readable message.
            raise RuntimeError(f"Не удалось открыть папку: {export_root}") from exc


    def _scoped_decision_report_inputs(self) -> dict[str, Any]:
        scopes = ("software", "technical")
        ga_results: dict[str, dict[str, Any]] = {}
        ahp_results: dict[str, dict[str, Any]] = {}
        pareto_results: dict[str, dict[str, Any]] = {}
        hybrid_results: dict[str, dict[str, Any]] = {}
        candidates: list[dict[str, Any]] = []

        for scope in scopes:
            snapshot = self.get_candidate_pool_snapshot(scope)
            for index, candidate in enumerate(snapshot.candidates, start=1):
                exported = deepcopy(candidate)
                metadata = dict(exported.get("metadata") or {})
                metadata.setdefault("candidate_pool_scope", scope)
                metadata.setdefault("candidate_pool_source", snapshot.source_label)
                metadata.setdefault("candidate_pool_method", snapshot.source_method)
                metadata.setdefault("candidate_pool_position", index)
                exported["metadata"] = metadata
                exported.setdefault("scope", scope)
                candidates.append(exported)

            ga_result = self.get_ga_result(scope)
            if ga_result:
                ga_results[scope] = ga_result
            ahp_result = self.get_ahp_result(scope)
            if ahp_result:
                ahp_results[scope] = ahp_result
            pareto_result = self.get_pareto_result(scope)
            if pareto_result:
                pareto_results[scope] = pareto_result
            hybrid_result = self.get_hybrid_result(scope)
            if hybrid_result:
                hybrid_results[scope] = hybrid_result

        return {
            "candidate_configurations": candidates or None,
            "ahp_result": {"by_scope": ahp_results} if ahp_results else None,
            "criteria_importance_result": {"by_scope": pareto_results} if pareto_results else None,
            "genetic_result": {"by_scope": ga_results} if ga_results else None,
            "hybrid_assessment_result": {"by_scope": hybrid_results} if hybrid_results else None,
        }

    def _scoped_analysis_state(self) -> dict[str, Any]:
        state: dict[str, Any] = {}
        for scope in ("software", "technical"):
            snapshot = self.get_candidate_pool_snapshot(scope)
            state[scope] = {
                "candidate_pool_count": len(snapshot.candidates),
                "ga_status": self.get_ga_result(scope).get("status", "not_run"),
                "ahp_status": self.get_ahp_result(scope).get("status", "not_run"),
                "pareto_status": self.get_pareto_result(scope).get("status", "not_run"),
                "hybrid_status": self.get_hybrid_result(scope).get("status", "not_run"),
            }
        return state

    def _decision_status_line(self) -> str:
        parts = []
        for scope, label in (("software", "ПО"), ("technical", "ТО")):
            hybrid = self.get_hybrid_result(scope)
            if hybrid.get("status") == "ok":
                parts.append(f"{label}: Hybrid готов")
            elif self.get_pareto_result(scope).get("status") == "ok":
                parts.append(f"{label}: ждёт Hybrid")
        return "; ".join(parts) if parts else "ПО/ТО: нет итогового Hybrid."

    def _write_markdown_export(self, path: Path, title: str, body: str) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# {title}\n\n{body.rstrip()}\n", encoding="utf-8")
        return path

    def _cost_summary_markdown(self) -> str:
        totals = self.prepare_cost_summary()
        payload = json.dumps(totals, ensure_ascii=False, indent=2, default=str)
        return (
            "Фрагмент фиксирует только затраты. Полное обоснование требует GA, AHP, "
            "Pareto, Hybrid и NPV.\n\n"
            f"- CAPEX: {self._format_money(totals.get('total_capital', 0.0))}\n"
            f"- OPEX разовый: {self._format_money(totals.get('total_operational_one_time', 0.0))}\n"
            f"- OPEX месяц: {self._format_money(totals.get('total_operational_monthly', 0.0))}\n"
            f"- Энергия: {self._format_money(totals.get('electricity_costs', 0.0))}\n\n"
            "```json\n"
            f"{payload}\n"
            "```"
        )

    def _scope_analysis_markdown(self, scope: str) -> str:
        labels = {"technical": "ТО", "software": "ПО"}
        return (
            f"Аналитика {labels.get(scope, scope)} будет доступна после переноса маршрута "
            "Данные → GA → AHP → Pareto → Гибрид. Этот файл создан как маркер "
            "частичного экспорта в Qt-контуре."
        )

    def _npv_markdown(self) -> str:
        npv_report = self.get_npv_report()
        if not npv_report:
            return "NPV ещё не рассчитан. Сначала выполните NPV-анализ."
        return (
            "Экспортируется только NPV. Он не заменяет GA/AHP/Pareto/Hybrid.\n\n"
            "```json\n"
            f"{json.dumps(npv_report, ensure_ascii=False, indent=2, default=str)}\n"
            "```"
        )

    @staticmethod
    def _format_money(value: Any) -> str:
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = 0.0
        return f"{number:,.2f} ₽".replace(",", " ")

    def table_rows(self, entity_name: str) -> list[dict[str, Any]]:
        """Return plain rows ready for Qt table models."""

        return self.list_entities(entity_name)
