from dataclasses import replace
import json
from zipfile import ZipFile

import pytest

from application.services.spatial_finance_service import KEY, confirmation, apply_review
from domain.planning.spatial import SpatialPlan
from ui_qt.presenters.app_presenter import QtAppPresenter
from ui_qt.presenters.rooms_presenter import RoomsPresenter
from ui_qt.presenters.planning_presenter import PlanningInput, PlanningPresenter
from ui_qt.presenters.npv_presenter import NpvPresenter
from tests.unit.test_spatial_engineering import plan
from tests.unit.test_qt_npv_presenter import _select_technical_candidate


@pytest.fixture
def project(tmp_path):
    app = QtAppPresenter(repo_root=tmp_path)
    _select_technical_candidate(app)
    app.calculate_electricity_costs(hours_per_day=8, working_days=20, cost_per_kwh=5)
    rooms = RoomsPresenter(app)
    rooms.save_spatial_plan(plan())
    return app, rooms


def review(app):
    return app.spatial_finance_context()[1]


def confirm(app, *, names=None, energy=0):
    q = review(app)
    quantities = [l['quantity'] if names is None or l['name'] in names else 0 for l in q['lines']]
    app.confirm_spatial_finance(app.active_session().session_id,q['token'],quantities,energy)
    return review(app)


def test_unconfirmed_plan_not_added_and_no_selection(tmp_path, project):
    app, _ = project
    base, q = app.spatial_finance_context()
    assert q['status'] == 'unconfirmed' and q['estimate_total'] > 0
    assert app.prepare_cost_summary()['tco'] == base['tco']
    empty = QtAppPresenter(repo_root=tmp_path/'empty')
    RoomsPresenter(empty).save_spatial_plan(plan())
    assert review(empty)['status'] == 'unavailable'
    with pytest.raises(ValueError): confirm(empty)
    assert empty.prepare_cost_summary()['tco']['total_ownership_cost'] == 0


def test_single_source_partial_quantity_and_energy(project):
    app, _ = project
    base, q = app.spatial_finance_context()
    names = {'Кабель LAN (оценка)', 'Монтаж линии'}
    q = confirm(app,names=names,energy=q['monthly_kwh']/2)
    totals = app.prepare_cost_summary()
    assert q['status']=='confirmed'
    assert q['capex']>0 and q['one_time']>0 and q['energy_monthly']>0
    assert totals['total_capital']==pytest.approx(base['total_capital']+q['capex'])
    assert totals['total_operational_one_time']==pytest.approx(base['total_operational_one_time']+q['one_time'])
    assert totals['total_operational_monthly']==base['total_operational_monthly']
    assert totals['electricity_costs']==pytest.approx(base['electricity_costs']+q['energy_monthly'])
    assert totals['tco']['total_ownership_cost'] == pytest.approx(base['tco']['total_ownership_cost']+q['capex']+q['one_time']+q['energy_monthly']*totals['tco']['horizon_months'])
    assert app.prepare_selected_scope_cost_summary('technical')['tco']==base['tco']
    assert app.prepare_cost_summary()==totals
    with pytest.raises(ValueError): apply_review(totals,q,app.cost_aggregation_service.tco_model_service)
    p = PlanningPresenter(app).load_selection(PlanningInput())
    assert p.cost_source=='selection' and PlanningInput.from_mapping({'cost_source':'selection'}).cost_source=='selection'
    assert p.one_time==pytest.approx(totals['tco']['initial_investment'])
    assert p.electricity_annual==pytest.approx(totals['electricity_costs']*12)
    basis = app.prepare_npv_basis_from_current_costs(horizon_years=3, annual_effect=5000, discount_rate=.1)
    assert basis['investment']==pytest.approx(p.one_time)
    assert basis['cash_flows']==pytest.approx([5000-totals['tco']['annual_opex']]*3)


def test_geometry_changes_require_review_and_restore_undo(project):
    app, rooms = project
    q = confirm(app,names={'Кабель LAN (оценка)'})
    base, _ = app.spatial_finance_context()
    original = rooms.saved_spatial_plan()
    obj = original.object_locations()['sw'][1]
    changed = original.with_object('r',replace(obj,x_m=5))
    rooms.save_spatial_plan(changed)
    assert review(app)['status']=='stale'
    assert app.prepare_cost_summary()['tco']==base['tco']
    with pytest.raises(RuntimeError): app.confirm_spatial_finance(app.active_session().session_id,q['token'],[0]*len(q['lines']),0)
    app.move_project_history()
    assert review(app)['status']=='confirmed'
    assert review(app)['capex']==q['capex']
    app.move_project_history(redo=True)
    new = confirm(app,names={'Кабель LAN (оценка)'})
    assert new['capex']-q['capex']==pytest.approx(1.1*35)


def test_npv_basis_invalidation_and_manual_path(project):
    app, rooms = project
    confirm(app,energy=10)
    presenter=NpvPresenter(app)
    values=presenter.prepare_from_costs(horizon_years=3,annual_effect=5000,discount_rate=.1)
    presenter.calculate(values)
    assert app.get_npv_report()
    rooms.save_settings(replace(rooms.saved_settings(),tariff_per_kwh=9))
    assert review(app)['status']=='stale'
    assert not app.get_npv_report() and not app.get_npv_basis()
    with pytest.raises(ValueError): presenter.calculate(values)
    fresh=NpvPresenter(app)
    assert fresh.basis_is_stale()
    with pytest.raises(ValueError): fresh.calculate(values)
    fresh.clear_basis()
    assert fresh.calculate(values)['npv'] is not None


def test_input_bounds_and_corrupt_review(project):
    app, _=project
    q=review(app); n=len(q['lines'])
    for quantities,kwh in [([0]*(n-1),0),([float('nan')]*n,0),([0]*n,q['monthly_kwh']+1),([True]*n,0),([l['quantity']+1 for l in q['lines']],0)]:
        with pytest.raises((ValueError,TypeError)): confirmation(q,quantities,kwh)
    app.session_store.mutate_active_state(lambda state:state.update({KEY:{'token':q['token'],'quantities':[0]*n,'kwh':-1}}))
    assert review(app)['status']=='invalid'
    assert review(app)['capex']==0


def test_history_and_persistence(project):
    app, _=project
    q=confirm(app,energy=10)
    before=app.active_session().revision
    confirm(app,energy=10)
    assert app.active_session().revision==before
    sid=app.active_session().session_id
    app.clear_spatial_finance(sid)
    assert review(app)['status']=='unconfirmed'
    app.move_project_history()
    assert review(app)['energy_monthly']==q['energy_monthly']
    app.session_store.duplicate_session(sid)
    assert review(app)['status']=='confirmed'


def test_selection_change_disables_approval(project):
    app, _=project
    confirm(app)
    app.replace_entities({'server':[{'name':'Other','price':123}]})
    assert review(app)['status']=='unavailable'
    assert app.prepare_cost_summary()['total_capital']==0


def test_energy_profile_change_disables_review(project):
    app, _=project
    confirm(app,energy=10)
    app.calculate_electricity_costs(hours_per_day=9,working_days=20,cost_per_kwh=5)
    assert review(app)['status']=='stale'


def test_report_exposes_increment_and_no_legacy_duplicate(project):
    app, _=project
    q=confirm(app,names={'Кабель LAN (оценка)'},energy=10)
    paths=app.export_decision_report()
    report=json.loads(paths['json'].read_text())['report']
    assert report['cost_model']['spatial_finance']['capex']==q['capex']
    assert report['cost_model']['tco']==app.prepare_cost_summary()['tco']
    assert 'Учёт расходов помещений' in paths['markdown'].read_text()
    with ZipFile(paths['docx']) as z:
        text=z.read('word/document.xml').decode()
        assert 'Учёт расходов помещений' in text
        assert 'Инфраструктура помещений — количественная оценка' not in text


def test_partial_cable_quantity_and_no_equipment_purchase(project):
    app, _ = project
    q = review(app)
    i = next(i for i,l in enumerate(q['lines']) if l['name']=='Кабель LAN (оценка)')
    values = [0]*len(q['lines']); values[i] = 1.25
    app.confirm_spatial_finance(app.active_session().session_id,q['token'],values,0)
    result=review(app)
    assert result['capex']==43.75
    assert result['one_time']==result['energy_monthly']==0
    assert result['selected_items'] and result['selected_items'][0]['name']=='srv'
    assert app.prepare_cost_summary()['total_capital']==1043.75
    assert all(l['group'] in ('СКС','Электрика','Климат','Освещение','ИБП') for l in q['lines'])


def test_selection_settings_refresh_and_manual_unchanged(project):
    app, rooms = project
    p = PlanningPresenter(app)
    manual=PlanningInput(one_time=999,opex_annual=10)
    p.save_input(manual)
    q=confirm(app,energy=10)
    assert p.saved_input()==manual
    loaded=p.load_selection(p.saved_input())
    p.save_input(loaded)
    assert p.saved_input().cost_source=='selection'
    rooms.save_settings(replace(rooms.saved_settings(),tariff_per_kwh=9))
    assert p.load_selection(p.saved_input()).electricity_annual == pytest.approx(loaded.electricity_annual-q['energy_monthly']*12)


def test_npv_change_equals_discounted_increment(project):
    app, _ = project
    before=app.prepare_npv_basis_from_current_costs(horizon_years=3,annual_effect=5000,discount_rate=.1)
    old=app.build_npv_report(investment=before['investment'],discount_rate=.1,cash_flows=before['cash_flows'],financial_basis=before)
    q=confirm(app,names={'Кабель LAN (оценка)','Монтаж линии'},energy=10)
    after=app.prepare_npv_basis_from_current_costs(horizon_years=3,annual_effect=5000,discount_rate=.1)
    new=app.build_npv_report(investment=after['investment'],discount_rate=.1,cash_flows=after['cash_flows'],financial_basis=after)
    delta=-q['capex']-q['one_time']-12*q['energy_monthly']*sum(1/1.1**y for y in range(1,4))
    assert new['npv']-old['npv']==pytest.approx(delta)
