"""Provider-independent specification evidence and conflict handling."""

from __future__ import annotations

import re
from copy import deepcopy
from datetime import UTC, datetime
from typing import Any, Mapping

_METRIC_FIELDS = (
    "ram_gb",
    "cpu_cores",
    "storage_gb",
    "max_power_watts",
    "lan_ports",
    "lan_speed_mbps",
    "wifi_total_mbps",
    "ipv6_support",
)


def replace_specification_source(
    item: Mapping[str, Any],
    specification: Mapping[str, Any],
) -> tuple[dict[str, Any], bool]:
    """Replace one enrichment source, preserving supplier/manual fields."""

    source_id = _text(specification.get("source"))
    if not source_id:
        raise ValueError("Specification source is required.")
    base = _remove_specification_source(item, source_id)
    enriched = apply_specification_source(base, specification)
    return enriched, enriched != dict(item)


def apply_specification_source(
    item: Mapping[str, Any],
    specification: Mapping[str, Any],
) -> dict[str, Any]:
    """Fill missing identity/metrics and record conflicts without overwriting."""

    result = dict(deepcopy(item))
    source = dict(deepcopy(specification))
    source_id = _text(source.get("source"))
    if not source_id:
        raise ValueError("Specification source is required.")
    source_name = _text(source.get("source_name") or source_id)
    observed_at = _text(source.get("observed_at")) or datetime.now(UTC).isoformat()
    source["source"] = source_id
    source["source_name"] = source_name
    source["observed_at"] = observed_at

    provenance = _mapping(result.get("field_provenance"))
    spec_provenance = _mapping(provenance.get("specifications"))
    identity_provenance = _mapping(provenance.get("specification_identity"))

    identity = _mapping(result.get("identity"))
    source_identity = _mapping(source.get("identity"))
    conflicts: dict[str, dict[str, Any]] = {}
    applied_identity: list[str] = []
    for field in ("brand", "mpn", "gtin"):
        incoming = _identity_value(field, source_identity.get(field))
        if not incoming:
            continue
        current = _identity_value(field, identity.get(field))
        if not current:
            identity[field] = incoming
            identity_provenance[field] = _provenance_entry(source, kind="identity")
            applied_identity.append(field)
        elif not _identity_equal(field, current, incoming):
            conflicts[f"identity.{field}"] = {"catalog": current, source_id: incoming}
    result["identity"] = identity

    attributes = _mapping(result.get("attributes"))
    source_metrics = _mapping(source.get("metrics"))
    mapped_features = _mapping(source.get("mapped_features"))
    applied_metrics: list[str] = []
    for field in _METRIC_FIELDS:
        if field not in source_metrics or source_metrics[field] in (None, ""):
            continue
        incoming = source_metrics[field]
        current = attributes.get(field)
        if current in (None, ""):
            attributes[field] = incoming
            evidence = _provenance_entry(source, kind="metric")
            evidence["feature"] = deepcopy(_mapping(mapped_features.get(field)))
            spec_provenance[field] = evidence
            applied_metrics.append(field)
        elif not _metric_equal(current, incoming):
            conflicts[f"attributes.{field}"] = {"catalog": current, source_id: incoming}
    result["attributes"] = attributes

    sources = [
        deepcopy(value)
        for value in result.get("specification_sources", []) or []
        if isinstance(value, Mapping) and _text(value.get("source")) != source_id
    ]
    source["applied_metrics"] = applied_metrics
    source["applied_identity"] = applied_identity
    source["conflicts"] = conflicts
    sources.append(source)
    result["specification_sources"] = sources

    provenance["specifications"] = spec_provenance
    provenance["specification_identity"] = identity_provenance
    result["field_provenance"] = provenance
    result["specification_summary"] = _specification_summary(sources)

    review = _mapping(result.get("review"))
    warnings = [
        str(value)
        for value in review.get("warnings", []) or []
        if str(value) != "Источник характеристик расходится с каталогом."
    ]
    if conflicts:
        warnings.append("Источник характеристик расходится с каталогом.")
    review["warnings"] = list(dict.fromkeys(warnings))
    result["review"] = review
    return result


def carry_specification_sources(
    item: Mapping[str, Any],
    previous_item: Mapping[str, Any],
) -> dict[str, Any]:
    """Reapply enrichment after supplier federation was rebuilt by a refresh."""

    result = dict(deepcopy(item))
    for source in previous_item.get("specification_sources", []) or []:
        if isinstance(source, Mapping) and _text(source.get("source")):
            result = apply_specification_source(result, source)
    return result


def _remove_specification_source(item: Mapping[str, Any], source_id: str) -> dict[str, Any]:
    result = dict(deepcopy(item))
    sources = [
        deepcopy(value)
        for value in result.get("specification_sources", []) or []
        if isinstance(value, Mapping) and _text(value.get("source")) != source_id
    ]
    removed = [
        value
        for value in result.get("specification_sources", []) or []
        if isinstance(value, Mapping) and _text(value.get("source")) == source_id
    ]
    if not removed:
        return result

    provenance = _mapping(result.get("field_provenance"))
    spec_provenance = _mapping(provenance.get("specifications"))
    identity_provenance = _mapping(provenance.get("specification_identity"))
    attributes = _mapping(result.get("attributes"))
    identity = _mapping(result.get("identity"))

    for field in list(spec_provenance):
        field_source = _text(_mapping(spec_provenance.get(field)).get("source"))
        if field_source == source_id:
            attributes.pop(field, None)
            spec_provenance.pop(field, None)
    for field in list(identity_provenance):
        field_source = _text(_mapping(identity_provenance.get(field)).get("source"))
        if field_source == source_id:
            identity.pop(field, None)
            identity_provenance.pop(field, None)

    provenance["specifications"] = spec_provenance
    provenance["specification_identity"] = identity_provenance
    result["field_provenance"] = provenance
    result["attributes"] = attributes
    result["identity"] = identity
    result["specification_sources"] = sources
    result["specification_summary"] = _specification_summary(sources)

    review = _mapping(result.get("review"))
    review["warnings"] = [
        str(value)
        for value in review.get("warnings", []) or []
        if str(value) != "Источник характеристик расходится с каталогом."
    ]
    result["review"] = review
    return result


def _specification_summary(sources: list[dict[str, Any]]) -> dict[str, Any]:
    conflicts: dict[str, Any] = {}
    filled_fields: list[str] = []
    source_names: list[str] = []
    observed: list[str] = []
    for source in sources:
        source_names.append(_text(source.get("source_name") or source.get("source")))
        filled_fields.extend(str(value) for value in source.get("applied_metrics", []) or [])
        observed_at = _text(source.get("observed_at"))
        if observed_at:
            observed.append(observed_at)
        for field, value in _mapping(source.get("conflicts")).items():
            conflicts[field] = deepcopy(value)
    return {
        "source_count": len(sources),
        "sources": list(dict.fromkeys(value for value in source_names if value)),
        "filled_metrics": sorted(set(filled_fields)),
        "conflicts": conflicts,
        "last_observed_at": max(observed) if observed else None,
    }


def _boolean(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    text = _text(value).strip().lower()
    if text in {"1", "true", "yes", "y", "supported", "available", "да", "есть"}:
        return True
    if text in {"0", "false", "no", "n", "unsupported", "not supported", "нет"}:
        return False
    return None


def _metric_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right or _boolean(left) == _boolean(right)
    try:
        return abs(float(left) - float(right)) < 1e-9
    except (TypeError, ValueError):
        return _text(left) == _text(right)


def _identity_equal(field: str, left: Any, right: Any) -> bool:
    if field == "gtin":
        return _normalize_gtin(left) == _normalize_gtin(right)
    return _token(left) == _token(right)


def _identity_value(field: str, value: Any) -> str:
    return _normalize_gtin(value) if field == "gtin" else _text(value)


def _provenance_entry(source: Mapping[str, Any], *, kind: str) -> dict[str, Any]:
    return {
        "source": _text(source.get("source")),
        "source_name": _text(source.get("source_name")),
        "observed_at": _text(source.get("observed_at")) or None,
        **({"icecat_id": source["icecat_id"]} if "icecat_id" in source else {}),
        "matched_by": _text(source.get("matched_by")) or None,
        "kind": kind,
    }


def _normalize_gtin(value: Any) -> str:
    digits = re.sub(r"\D+", "", _text(value))
    return digits if 8 <= len(digits) <= 14 else ""


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _text(value: Any) -> str:
    return str(value or "").strip()


def _token(value: Any) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", _text(value).lower()))
