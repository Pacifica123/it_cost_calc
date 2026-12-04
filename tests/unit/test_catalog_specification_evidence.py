from __future__ import annotations

import json
from pathlib import Path

from application.services.catalog_enrichment_service import (
    apply_specification_source,
    replace_specification_source,
)
from application.services.catalog_staging_service import (
    CatalogStagingService,
    STAGING_APPROVED,
    catalog_item_to_runtime_row,
)


def _catalog_payload(price: int = 65000) -> dict:
    return {
        "schema_version": 2,
        "items": [
            {
                "item_id": "supplier-pc-1",
                "title": "Vendor Office PC",
                "category": "prebuilt_pc",
                "source": "supplier-a",
                "source_product_id": "pc-1",
                "identity": {
                    "brand": "Vendor",
                    "mpn": "PC-16",
                    "gtin": "4601234567890",
                },
                "offer": {
                    "price": price,
                    "currency": "RUB",
                    "availability": "in_stock",
                    "observed_at": "2026-09-05T00:00:00+00:00",
                    "price_kind": "supplier_price",
                },
                "attributes": {"max_power_watts": 240},
            }
        ],
    }


def _specification():
    return {"source": "fixture_specs", "source_name": "Offline fixture",
            "observed_at": "2026-09-05T09:00:00+00:00",
            "identity": {"gtin": "4601234567890"},
            "metrics": {"ram_gb": 16, "max_power_watts": 250}}


def test_enrichment_fills_only_missing_metrics_and_records_conflict():
    item = _catalog_payload()["items"][0]
    specification = _specification()

    enriched = apply_specification_source(item, specification)

    assert enriched["attributes"]["ram_gb"] == 16
    assert enriched["attributes"]["max_power_watts"] == 240
    assert enriched["specification_sources"][0]["conflicts"]["attributes.max_power_watts"] == {
        "catalog": 240,
        "fixture_specs": 250,
    }
    assert enriched["field_provenance"]["specifications"]["ram_gb"]["source"] == "fixture_specs"
    assert "max_power_watts" not in enriched["field_provenance"]["specifications"]


def test_replace_specification_source_removes_previous_fixture_specs_owned_values():
    item = _catalog_payload()["items"][0]
    first = _specification()
    enriched = apply_specification_source(item, first)
    second = dict(first)
    second["metrics"] = {**first["metrics"], "ram_gb": 32}

    refreshed, changed = replace_specification_source(enriched, second)

    assert changed is True
    assert refreshed["attributes"]["ram_gb"] == 32
    assert len(refreshed["specification_sources"]) == 1


def test_staging_preserves_fixture_specs_enrichment_across_supplier_refresh(tmp_path: Path):
    source = tmp_path / "supplier.json"
    source.write_text(json.dumps(_catalog_payload()), encoding="utf-8")
    service = CatalogStagingService(tmp_path / "staging.json")
    record = service.stage_file(source)[0]
    service.set_status(record["staging_id"], STAGING_APPROVED)

    specification = _specification()
    enriched, _changed = replace_specification_source(record["source_catalog_item"], specification)
    updated = service.apply_source_item_updates({record["staging_id"]: enriched})[0]

    assert updated["status"] == "pending"
    assert updated["source_catalog_item"]["attributes"]["ram_gb"] == 16
    assert updated["source_catalog_item"]["attributes"]["max_power_watts"] == 240

    source.write_text(json.dumps(_catalog_payload(price=62000)), encoding="utf-8")
    refreshed = service.stage_file(source)[0]

    assert refreshed["catalog_item"]["offer"]["price"] == 62000
    assert refreshed["source_catalog_item"]["attributes"]["ram_gb"] == 16
    assert refreshed["source_catalog_item"]["attributes"]["max_power_watts"] == 240
    assert refreshed["source_catalog_item"]["specification_summary"]["sources"] == ["Offline fixture"]


def test_runtime_keeps_specification_provenance(tmp_path: Path):
    source = tmp_path / "supplier.json"
    source.write_text(json.dumps(_catalog_payload()), encoding="utf-8")
    service = CatalogStagingService(tmp_path / "staging.json")
    record = service.stage_file(source)[0]
    specification = _specification()
    enriched, _changed = replace_specification_source(record["source_catalog_item"], specification)
    updated = service.apply_source_item_updates({record["staging_id"]: enriched})[0]
    approved = service.set_status(updated["staging_id"], STAGING_APPROVED)

    _category, runtime = catalog_item_to_runtime_row(approved)

    assert runtime["ram_gb"] == 16
    assert runtime["catalog_metadata"]["specification_sources"][0]["source"] == "fixture_specs"
    assert runtime["catalog_metadata"]["specification_summary"]["filled_metrics"]


def test_legacy_evidence_survives_without_provider():
    from application.services.catalog_enrichment_service import carry_specification_sources

    item = _catalog_payload()["items"][0]
    source = {**_specification(), "source": "icecat", "icecat_id": 12345}
    previous = apply_specification_source(item, source)
    refreshed = carry_specification_sources(item, previous)
    assert refreshed["attributes"]["ram_gb"] == 16
    assert refreshed["field_provenance"]["specifications"]["ram_gb"]["icecat_id"] == 12345
    assert refreshed["attributes"]["max_power_watts"] == 240


def test_missing_source_is_not_silently_assigned_to_removed_provider():
    import pytest

    with pytest.raises(ValueError, match="source is required"):
        apply_specification_source({}, {"metrics": {"ram_gb": 16}})
