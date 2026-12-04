import pytest

from application.services.project_csv_service import prepare_csv_plan
from ui_qt.presenters.app_presenter import QtAppPresenter
from ui_qt.presenters.component_editor_presenter import build_solution_component_payload


def test_append_capex_opex_with_metrics_and_decimal_comma():
    text = ('category;name;quantity;price;monthly_cost;one_time_cost;max_power_watts;client_seats\n'
            'client;ПК;2;100,25;;;65;2\n'
            'backup;Копии;;;45,5;12;;\n'
            'licenses;ПО;2;50;;;;\n')
    base = {'other': [{'x': 1}]}
    plan = prepare_csv_plan(text, base, mode='append')
    assert base == {'other': [{'x': 1}]}
    assert plan.changed_count == 3
    assert plan.after['client'][0]['price'] == 100.25
    assert plan.after['client'][0]['component_type'] == 'workstation'
    assert plan.after['client'][0]['max_power'] == 65
    assert plan.after['backup'][0]['monthly_cost'] == 45.5
    assert plan.warnings
    assert plan.after['other'] == base['other']


@pytest.mark.parametrize('text', [
    'category;name;quantity;price\nclient;A;1;nan',
    'category;name;quantity;price\nclient;A;1;inf',
    'category;name;quantity;price\nclient;A;1;-1',
    'category;name;quantity;price\nclient;A;1.5;1',
    'category;name;quantity;price\nclient;A;0;1',
    'category;name;quantity;price\nclient;A;1;1\nclient;A;1;1',
    'category;name;quantity;price\nclient;A;1',
    'category;name;quantity;price;typo\nclient;A;1;2;x',
    'category;name;quantity;price\nclient;A;1;1\nunknown;B;1;1',
    'category;name;quantity;price;component_type\nclient;A;1;1;server',
])
def test_reject_invalid_batch(text):
    base = {}
    with pytest.raises(ValueError):
        prepare_csv_plan(text, base, mode='append')
    assert base == {}


def test_price_updates_exact_and_keep_catalog_evidence():
    base = {'server': [{'name': 'A', 'quantity': 2, 'price': 3, 'total_cost': 6,
                       'catalog_metadata': {'offer': {'price': 3, 'observed_at': 'old'}},
                       'ram_gb': 64}], 'licenses': [{'name': 'A', 'quantity': 1, 'price': 99}]}
    plan = prepare_csv_plan('category,name,price,source\nserver,A,10,КП', base, mode='update')
    row = plan.after['server'][0]
    assert row['price'] == 10 and row['total_cost'] == 20 and row['ram_gb'] == 64
    assert row['catalog_metadata']['offer'] == base['server'][0]['catalog_metadata']['offer']
    assert row['catalog_metadata']['manual_overrides']['offer']['price'] == 10
    assert row['csv_cost_overrides']['price']['source'] == 'КП'
    assert plan.after['licenses'] == base['licenses']
    assert base['server'][0]['price'] == 3
    for name in ('a', 'AB'):
        with pytest.raises(ValueError):
            prepare_csv_plan(f'category,name,price\nserver,{name},8', base, mode='update')
    base['server'].append(dict(base['server'][0]))
    with pytest.raises(ValueError):
        prepare_csv_plan('category,name,price\nserver,A,8', base, mode='update')


def test_atomic_session_import_undo_stale_and_preview_conflict(tmp_path):
    app = QtAppPresenter(repo_root=tmp_path)
    path = tmp_path / 'input.csv'
    path.write_text('category,name,quantity,price\nlicenses,A,2,100\nlicenses,B,1,20', encoding='utf-8')
    app.session_store.mutate_active_state(lambda state: state.setdefault('derived_meta', {}).update({'example': {'validity': 'current'}}))
    sid, plan = app.preview_project_csv(path, mode='append')
    before = app.entities_snapshot()
    count = len(app.project_history())
    assert app.entities_snapshot() == before
    assert app.apply_project_csv(sid, plan) == 2
    assert len(app.project_history()) == count + 1
    assert app.session_store.session_state()['derived_meta']['example']['validity'] == 'stale'
    assert app.list_checkpoints()
    assert app.move_project_history() is not None
    assert app.entities_snapshot() == before
    assert app.session_store.session_state()['derived_meta']['example']['validity'] == 'current'
    assert app.move_project_history(redo=True)
    assert app.list_entities('licenses')[0]['price'] == 100
    with pytest.raises(ValueError):
        app.apply_project_csv(sid, plan)
    path.write_text('category,name,price\nlicenses,A,200', encoding='utf-8')
    sid, plan = app.preview_project_csv(path, mode='update')
    app.add_entity('licenses', {'name': 'C', 'quantity': 1, 'price': 2})
    with pytest.raises(ValueError):
        app.apply_project_csv(sid, plan)
    assert app.list_entities('licenses')[0]['price'] == 100


def test_noop_update_preserves_history(tmp_path):
    app = QtAppPresenter(repo_root=tmp_path)
    app.add_entity('licenses', {'name': 'A', 'quantity': 1, 'price': 5})
    path = tmp_path / 'prices.csv'
    path.write_text('category,name,price\nlicenses,A,5', encoding='utf-8')
    sid, plan = app.preview_project_csv(path, mode='update')
    rev = app.active_session().revision
    assert app.apply_project_csv(sid, plan) == 0
    assert app.active_session().revision == rev


@pytest.mark.parametrize('field,value', [('purchase_cost','nan'), ('monthly_cost','-2'), ('quantity','0'), ('quantity','inf')])
def test_component_form_rejects_bad_cost_or_quantity(field, value):
    with pytest.raises(ValueError):
        build_solution_component_payload({'name': 'A', field: value})


def test_price_delta_reaches_ga_tco_and_workspace(tmp_path):
    from application.services.tco_model_service import TCOModelService
    from ui_qt.presenters.workspace_presenter import WorkspacePresenter

    app = QtAppPresenter(repo_root=tmp_path)
    app.add_entity('licenses', {'name': 'A', 'quantity': 3, 'price': 10,
                                'total_cost': 30, 'capital_cost': 30, 'purchase_cost': 30})
    path = tmp_path / 'prices.csv'
    path.write_text('category,name,price\nlicenses,A,25', encoding='utf-8')
    app.apply_project_csv(*app.preview_project_csv(path, mode='update'))
    row = app.list_entities('licenses')[0]
    ga = app.genetic_optimization_service.build_candidates(categories=['licenses'])[0].properties
    assert ga['total_cost'] == 75
    assert WorkspacePresenter(app, scope='software').summary().capex_total == 75
    assert TCOModelService().build_component_cost_model(row).purchase_cost == 75
    assert app.move_project_history() is not None
    assert app.list_entities('licenses')[0]['purchase_cost'] == 30


def test_opex_empty_keeps_value_zero_is_explicit_and_ambiguous_split_rejected():
    base = {'backup': [{'name': 'A', 'monthly_cost': 10, 'one_time_cost': 2}]}
    plan = prepare_csv_plan('category,name,monthly_cost,one_time_cost\nbackup,A,0,', base, mode='update')
    assert plan.after['backup'][0]['monthly_cost'] == 0
    assert plan.after['backup'][0]['one_time_cost'] == 2
    base['backup'][0]['implementation_cost'] = 2
    with pytest.raises(ValueError):
        prepare_csv_plan('category,name,one_time_cost\nbackup,A,4', base, mode='update')


def test_nonfinite_metric_rejected():
    with pytest.raises(ValueError):
        build_solution_component_payload({'name': 'A', 'metrics': {'max_power': 'nan'}})
