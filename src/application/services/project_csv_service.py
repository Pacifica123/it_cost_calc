"""Preview-only CSV operations on the existing CAPEX/OPEX runtime schema.

No matching by similarity, no catalog network access, no implicit replacement.
The caller commits a verified snapshot as one session transaction.
"""
from __future__ import annotations

import csv
import io
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from typing import Any, Mapping

from application.services.runtime_entity_normalization_service import normalize_runtime_row
from shared.constants import CAPITAL_COST_CATEGORIES, OPERATIONAL_COST_CATEGORIES

_CATEGORIES = (*CAPITAL_COST_CATEGORIES, *OPERATIONAL_COST_CATEGORIES)
_COSTS = {'price', 'monthly_cost', 'one_time_cost'}
_METRICS = {'max_power_watts', 'client_seats', 'ram_gb', 'cpu_cores', 'storage_gb',
            'lan_ports', 'lan_speed_mbps', 'wifi_total_mbps', 'functionality_score', 'support_score'}
_IMPORT_FIELDS = {'category', 'name', 'source', 'quantity', 'ipv6_support', 'component_type'} | _COSTS | _METRICS
_UPDATE_FIELDS = {'category', 'name', 'source'} | _COSTS
_TYPES = {'server': {'server'}, 'client': {'workstation', 'peripheral'},
          'network': {'network_device'}, 'licenses': {'software_license'}}


def nonnegative_number(value: str, field: str) -> float:
    try:
        number = float(value.strip().replace(',', '.'))
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError(f'{field}: требуется число') from exc
    if not isfinite(number) or number < 0:
        raise ValueError(f'{field}: требуется конечное неотрицательное число')
    return number


@dataclass(frozen=True)
class CsvPlan:
    before: dict[str, list[dict[str, Any]]]
    after: dict[str, list[dict[str, Any]]]
    changes: tuple[str, ...]
    warnings: tuple[str, ...]
    changed_count: int
    mode: str


def _rows(text: str, mode: str):
    text = text.lstrip('\ufeff')
    if not text.strip():
        raise ValueError('CSV пуст.')
    header = text.splitlines()[0]
    reader = csv.DictReader(io.StringIO(text, newline=''), delimiter=';' if ';' in header else ',', strict=True)
    names = [name.strip() for name in reader.fieldnames or []]
    allowed = _IMPORT_FIELDS if mode == 'append' else _UPDATE_FIELDS
    if len(names) != len(set(names)) or not {'category', 'name'} <= set(names):
        raise ValueError('CSV: нужны уникальные заголовки category и name.')
    unknown = set(names) - allowed
    if unknown:
        raise ValueError('Неизвестные столбцы: ' + ', '.join(sorted(unknown)))
    reader.fieldnames = names
    for row in reader:
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f'Строка {reader.line_num}: число ячеек не совпадает с заголовком.')
        yield reader.line_num, {key: value.strip() for key, value in row.items() if value.strip()}


def _cost_fields(category: str) -> set[str]:
    return {'price'} if category in CAPITAL_COST_CATEGORIES else {'monthly_cost', 'one_time_cost'}


def _new_row(data: dict[str, str], category: str) -> dict[str, Any]:
    capital = category in CAPITAL_COST_CATEGORIES
    allowed = {'category', 'name', 'source'} | _cost_fields(category)
    if capital:
        allowed |= {'quantity', 'component_type'} | (_METRICS | {'ipv6_support'} if category != 'licenses' else {'functionality_score', 'support_score'})
    extra = set(data) - allowed
    if extra:
        raise ValueError('Поля не применимы к категории: ' + ', '.join(sorted(extra)))
    row: dict[str, Any] = {'name': data['name'], 'origin': 'imported'}
    if capital:
        if 'price' not in data or 'quantity' not in data:
            raise ValueError('CAPEX: обязательны quantity и price.')
        quantity = nonnegative_number(data['quantity'], 'quantity')
        if not quantity.is_integer() or quantity <= 0:
            raise ValueError('quantity: требуется положительное целое число.')
        row['quantity'] = int(quantity)
        for field in _METRICS & data.keys():
            row[field] = nonnegative_number(data[field], field)
        if 'ipv6_support' in data:
            value = data['ipv6_support'].lower()
            if value not in {'true', 'false', '1', '0'}:
                raise ValueError('ipv6_support: true/false или 1/0.')
            row['ipv6_support'] = value in {'true', '1'}
        if 'component_type' in data:
            if data['component_type'] not in _TYPES[category]:
                raise ValueError('component_type не соответствует category.')
            row['component_type'] = data['component_type']
        if row.get('component_type') == 'peripheral' and row.get('client_seats', 0) > 0:
            raise ValueError('Периферия не может создавать рабочие места.')
    elif not (_cost_fields(category) & data.keys()):
        raise ValueError('OPEX: укажите monthly_cost и/или one_time_cost.')
    for field in _cost_fields(category) & data.keys():
        row[field] = nonnegative_number(data[field], field)
    if capital and not isfinite(row['quantity'] * row['price']):
        raise ValueError('Итоговая стоимость не является конечным числом.')
    if data.get('source'):
        row['csv_source'] = data['source']
    return normalize_runtime_row(row, category=category)


def _price_edit(row: dict[str, Any], data: dict[str, str], category: str) -> list[str]:
    allowed = _cost_fields(category)
    fields = _COSTS & data.keys()
    if not fields or not fields <= allowed:
        raise ValueError('Укажите применимые поля стоимости: ' + ', '.join(sorted(allowed)))
    changes = []
    for field in sorted(fields):
        new = nonnegative_number(data[field], field)
        old = row.get(field)
        if old is not None and old == new:
            continue
        if field == 'price':
            quantity = nonnegative_number(str(row.get('quantity', '')), 'quantity')
            if quantity <= 0 or not quantity.is_integer() or not isfinite(quantity * new):
                raise ValueError('Некорректное количество или итоговая стоимость существующей позиции.')
            # Keep explicit aliases consumed by GA/workspace in sync with price.
            for alias in ('unit_price', 'unit_cost', 'cost'):
                if alias in row:
                    row[alias] = new
            for alias in ('total_cost', 'capital_cost', 'purchase_cost'):
                if alias in row:
                    row[alias] = quantity * new
            metadata = row.get('catalog_metadata')
            if isinstance(metadata, dict):
                # Catalog offer remains historical evidence, not the new quote.
                overrides = metadata.setdefault('manual_overrides', {})
                overrides.setdefault('offer', {}).update(price=new, currency='RUB')
        if field == 'one_time_cost' and any(row.get(key) for key in ('implementation_cost', 'migration_cost', 'testing_cost')):
            raise ValueError('Разовые расходы разбиты на отдельные статьи; измените их вручную.')
        row[field] = new
        row.setdefault('csv_cost_overrides', {})[field] = {'previous': old, 'value': new, 'source': data.get('source', 'CSV')}
        changes.append(f'{field}: {old if old is not None else "не задано"} → {new:g} ₽')
    return changes


def prepare_csv_plan(text: str, entities: Mapping[str, list[dict[str, Any]]], *, mode: str) -> CsvPlan:
    if mode not in {'append', 'update'}:
        raise ValueError('Неизвестный режим CSV.')
    before = deepcopy(dict(entities))
    after = deepcopy(before)
    seen: set[tuple[str, str]] = set()
    changes, warnings = [], []
    count = 0
    try:
        for line, data in _rows(text, mode):
            try:
                category, name = data.get('category', ''), data.get('name', '')
                if category not in _CATEGORIES or not name:
                    raise ValueError('Нужны допустимая category и непустое name.')
                key = category, name
                if key in seen:
                    raise ValueError('Повтор позиции в CSV.')
                seen.add(key)
                matches = [row for row in after.get(category, []) if row.get('name') == name]
                prefix = f'{category} / {name}'
                if mode == 'append':
                    if matches:
                        raise ValueError('Позиция уже существует; используйте обновление цен.')
                    row = _new_row(data, category)
                    after.setdefault(category, []).append(row)
                    fields = ('quantity', 'price') if category in CAPITAL_COST_CATEGORIES else ('monthly_cost', 'one_time_cost')
                    changes.append(prefix + ': + ' + ', '.join(f'{f}={row[f]}' for f in fields if f in row))
                    warnings.extend(f'{prefix}: {msg}' for msg in row.get('metric_warnings', []))
                    count += 1
                else:
                    if len(matches) != 1:
                        raise ValueError('Позиция не найдена или имя неоднозначно; требуется точное совпадение.')
                    edits = _price_edit(matches[0], data, category)
                    changes.append(prefix + ': ' + ('; '.join(edits) if edits else 'без изменений'))
                    count += bool(edits)
            except ValueError as exc:
                raise ValueError(f'Строка {line}: {exc}') from exc
    except csv.Error as exc:
        raise ValueError(f'Некорректный CSV: {exc}') from exc
    if not seen:
        raise ValueError('CSV не содержит строк данных.')
    return CsvPlan(before, after, tuple(changes), tuple(warnings), count, mode)
