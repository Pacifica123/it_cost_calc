from pathlib import Path

from application.services.solution_component_normalization_service import (
    SolutionComponentNormalizationService,
)
from tools.catalog_parser.cli import build_parser
from ui_qt.navigation.routes import ROOT_ROUTES


def test_removed_provider_has_no_cli_or_dialog():
    import pytest

    parser = build_parser()
    assert "icecat" not in parser.format_help().lower()
    with pytest.raises(SystemExit) as error:
        parser.parse_args(["--mode", "icecat-enrich"])
    assert error.value.code == 2
    assert not Path("src/ui_qt/dialogs/catalog_icecat_enrichment_dialog.py").exists()
    assert not Path("src/application/services/solution_component_sandbox_conversion_service.py").exists()
    assert "sandbox" not in {route.route_id for route in ROOT_ROUTES}


def test_legacy_note_remains_excluded_from_analytics():
    service = SolutionComponentNormalizationService()
    row = {"id": "legacy_infrastructure:old", "name": "Old note", "scope": "technical",
           "component_type": "hardware", "metadata": {"_legacy_sandbox": True},
           "strict_analysis_participation": True}
    model = service.normalize(row)
    # The normalized object itself does not have to be discarded to deny analysis.
    assert not model.candidate_eligible
