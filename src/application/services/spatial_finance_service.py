"""Explicit incremental premises budget; never purchase a drawing automatically."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
from math import isfinite
from typing import Mapping

from application.services.spatial_selection_service import reconcile_allocations, selected_inventory
from domain.planning.spatial_engineering import analyze
from domain.planning.rooms import RoomPrices

KEY = 'spatial_finance_review'
COST_KEYS = ('total_capital', 'total_operational_one_time', 'total_operational_monthly', 'electricity_costs')


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def quote(plan, settings, candidates, baseline, electricity_profile):
    """Use only saved plan; no quantities inferred from candidate catalogue."""
    prices = RoomPrices(tariff_per_kwh=settings.tariff_per_kwh)
    if not isfinite(prices.tariff_per_kwh) or prices.tariff_per_kwh < 0:
        raise ValueError('Некорректный тариф помещений')
    result = analyze(plan, prices, ups_minutes=settings.ups_minutes,
                     ups_for_workstations=settings.ups_for_workstations)
    merged = defaultdict(float)
    for line in result.lines:
        merged[line.group, line.name, line.unit, line.price] += line.quantity
    lines = [dict(group=g, name=n, unit=u, price=p, quantity=round(q, 8),
                  total=round(p*q, 2), role='one_time' if n == 'Монтаж линии' else 'capex')
             for (g,n,u,p),q in sorted(merged.items()) if q > 0]
    inventory = selected_inventory(candidates)
    allocations = reconcile_allocations(plan, inventory)
    selected_items = [dict(scope=scope, name=str(row.get('name') or 'Без названия'),
                           category=str(row.get('source_category') or row.get('category') or ''),
                           quantity=row.get('quantity',1), price=row.get('price'),
                           monthly_cost=row.get('monthly_cost'))
                      for scope,candidate in candidates.items() if isinstance(candidate, Mapping)
                      for row in (candidate.get('components') or []) if isinstance(row, Mapping)]
    warnings = list(inventory.issues)
    status_names = {'unplaced':'не полностью размещено', 'overallocated':'сверх выбранного количества',
                    'incompatible':'несовместимый тип', 'missing':'нет в выборе', 'ambiguous':'неоднозначная ссылка',
                    'unavailable':'нет актуального выбора'}
    for a in allocations:
        if a.status != 'matched' and a.ref.scope == 'technical':
            warnings.append(f'{a.ref.name}: {status_names.get(a.status,a.status)}; размещено {a.placed}, выбрано {a.selected_quantity}')
        elif a.ref.scope == 'software' and a.status not in ('matched', 'unplaced'):
            warnings.append(f'{a.ref.name}: связь ПО: {status_names.get(a.status,a.status)}')
    unbound = sum(o.hardware is None and o.kind in {'workstation','printer','server','switch','router','wifi','network_device','rack','peripheral'}
                  for r in plan.rooms for o in r.objects)
    if unbound:
        warnings.append(f'Объектов ТО без привязки: {unbound}; их закупка не добавляется автоматически.')
    if result.aggregate_rooms:
        warnings.append(f'Количественных помещений: {result.aggregate_rooms}; смета приблизительная.')
    if inventory.unavailable_scopes:
        warnings.append('Нет текущего выбора: ' + ', '.join(inventory.unavailable_scopes))
    if electricity_profile and electricity_profile.get('cost_per_kwh') != prices.tariff_per_kwh:
        warnings.append('Тариф помещений отличается от тарифа ТО; в итог входят две оценки по своим тарифам.')
    warnings.append('Лицензионные метрики не определены; привязка ПО не доказывает достаточность лицензий.')
    warnings.append('Проверьте пересечения с уже закупленным, выбранным ТО/ПО, услугами монтажа и энергией. Смета не доказывает отсутствие дублей.')
    base = {k: baseline.get(k, 0) for k in COST_KEYS}
    token = digest(dict(version=1, plan=plan.to_mapping(), settings=dict(ups_minutes=settings.ups_minutes,
                   ups_for_workstations=settings.ups_for_workstations, tariff=prices.tariff_per_kwh),
                   candidates=candidates, baseline=base, electricity_profile=electricity_profile,
                   lines=lines, kwh=result.monthly_kwh))
    return dict(token=token, lines=lines, estimate_total=round(sum(l['total'] for l in lines),2),
                monthly_kwh=result.monthly_kwh, monthly_energy_cost=result.monthly_energy_cost,
                tariff=prices.tariff_per_kwh, baseline=base,
                can_confirm=any(c is not None for c in candidates.values()) and bool(plan.rooms),
                allocations=[asdict(a) for a in allocations], selected_items=selected_items, warnings=warnings,
                engineering_issues=[asdict(i) for i in result.issues])


def _bounded(raw, limit):
    if isinstance(raw, bool):
        raise ValueError('Требуется число')
    value = float(raw)
    if not isfinite(value) or not 0 <= value <= limit:
        raise ValueError('Дополнительное количество вне сметы')
    return value


def confirmation(current, quantities, kwh):
    if not current['can_confirm']:
        raise ValueError('Нужны сохранённые помещения и актуальный Hybrid-выбор')
    if not isinstance(quantities, (list, tuple)) or len(quantities) != len(current['lines']):
        raise ValueError('Состав сметы изменился')
    values = [_bounded(q, line['quantity']) for q,line in zip(quantities,current['lines'])]
    for q,line in zip(values,current['lines']):
        if line['unit'] != 'м' and q != int(q):
            raise ValueError('Штучные позиции требуют целого количества')
    return dict(token=current['token'], quantities=values, kwh=_bounded(kwh,current['monthly_kwh']))


def evaluate(current, saved):
    result = dict(current, status='unconfirmed', capex=0., one_time=0., energy_monthly=0., included_kwh=0.)
    result['lines'] = [dict(line, included_quantity=0., included_total=0.) for line in current['lines']]
    if not current['can_confirm']:
        result['status'] = 'unavailable'
    elif saved is not None:
        result['status'] = 'stale'
        if isinstance(saved, Mapping) and saved.get('token') == current['token']:
            try:
                approved = confirmation(current,saved.get('quantities'),saved.get('kwh'))
            except (TypeError, ValueError, OverflowError):
                result['status'] = 'invalid'
            else:
                result['status'] = 'confirmed'
                for line,q in zip(result['lines'], approved['quantities']):
                    line['included_quantity'] = q
                    line['included_total'] = round(q*line['price'],2)
                for role in ('capex','one_time'):
                    result[role] = round(sum(l['included_total'] for l in result['lines'] if l['role']==role),2)
                result['included_kwh'] = approved['kwh']
                result['energy_monthly'] = round(approved['kwh']*current['tariff'],2)
    return result


def apply_review(totals, review, tco_service):
    """Add exactly once to *baseline* totals, never to an already augmented model."""
    if 'spatial_finance' in totals:
        raise ValueError('Инженерный вклад уже обработан')
    result = dict(totals, spatial_finance=review)
    for key, field in (('total_capital','capex'),('total_operational_one_time','one_time'),('electricity_costs','energy_monthly')):
        result[key] = totals[key] + review.get(field,0.)
    result['tco'] = tco_service.from_cost_totals(result)
    return result


def status_text(review):
    return {'confirmed':'Дополнительные расходы подтверждены', 'stale':'Смета или исходный выбор изменились: прежний вклад исключён до повторного подтверждения',
            'unconfirmed':'Смета не подтверждена', 'unavailable':'Нужны сохранённые помещения и актуальный Hybrid-выбор',
            'invalid':'Некорректное подтверждение или смета', 'absent':'Нет сохранённого плана'}.get(review.get('status'), 'Нет данных')
