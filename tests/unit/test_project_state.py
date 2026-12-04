from __future__ import annotations

import sqlite3
import json

import pytest

from domain.planning.project_passport import ProjectPassport
from infrastructure.storage.session_store import (
    AUTO_CHECKPOINT_LIMIT, HISTORY_LIMIT, SessionEntityRepository, SessionStore,
)
from ui_qt.presenters.app_presenter import QtAppPresenter
from ui_qt.presenters.session_extras import save_extras


def test_undo_redo_persists_and_forks_without_replaying_navigation(tmp_path):
    path = tmp_path / 'runtime.sqlite3'
    store = SessionStore(path)
    repo = SessionEntityRepository(store)
    repo.add('server', {'name': 'A'})
    repo.update('server', 0, {'name': 'B'})
    store.mutate_active_state(lambda state: state['workflow'].update(active_route='energy'), history_label=None)
    revision = store.active_session().revision
    assert store.move_history() == 'Изменение: server'
    assert repo.list('server') == [{'name': 'A'}]
    assert store.active_session().revision > revision
    store = SessionStore(path)
    repo = SessionEntityRepository(store)
    assert store.move_history(redo=True) == 'Изменение: server'
    assert repo.list('server') == [{'name': 'B'}]
    assert store.session_state()['workflow']['active_route'] == 'energy'
    store.move_history()
    repo.update('server', 0, {'name': 'C'})
    assert store.move_history(redo=True) is None
    assert repo.list('server') == [{'name': 'C'}]
    assert all(row['applied'] for row in store.history())
    assert [row['kind'] for row in store.project_events()[:4]] == ['edit', 'undo', 'redo', 'undo']


def test_history_isolation_and_duplicate_starts_new_branch(tmp_path):
    store = SessionStore(tmp_path / 'runtime.sqlite3')
    repo = SessionEntityRepository(store)
    repo.add('server', {'name': 'A'})
    original = store.active_session().session_id
    duplicate = store.duplicate_session(original)
    assert store.history() == []
    assert store.move_history() is None
    repo.update('server', 0, {'name': 'B'})
    store.switch_session(original)
    assert repo.list('server') == [{'name': 'A'}]
    store.move_history()
    assert repo.list('server') == []
    store.switch_session(duplicate.session_id)
    assert repo.list('server') == [{'name': 'B'}]


def test_passport_and_name_are_one_operation_and_portable(tmp_path):
    app = QtAppPresenter(repo_root=tmp_path)
    sid = app.active_session().session_id
    old_name = app.active_session().name
    passport = ProjectPassport('Организация', 12500.5, 23, 'Комментарий')
    app.save_project_passport(sid, 'Проект', passport)
    assert app.active_session().name == 'Проект'
    assert app.project_passport() == passport
    assert len(app.project_history()) == 1
    app.move_project_history()
    assert app.active_session().name == old_name
    assert app.project_passport() == ProjectPassport()
    app.move_project_history(redo=True)
    path = app.export_session_backup(path=tmp_path / 'project.json')
    app.import_sessions_backup(path)
    assert app.project_passport() == passport
    assert app.active_session().name == 'Проект'
    assert app.project_history() == []
    with pytest.raises(ValueError):
        ProjectPassport(budget=float('nan'))
    with pytest.raises(ValueError):
        ProjectPassport(target_client_seats=-1)


def test_noop_preserves_redo_and_failed_transaction_keeps_state(tmp_path):
    store = SessionStore(tmp_path / 'runtime.sqlite3')
    repo = SessionEntityRepository(store)
    repo.add('server', {'name': 'A'})
    repo.update('server', 0, {'name': 'B'})
    store.move_history()
    revision = store.active_session().revision
    repo.update('server', 0, {'name': 'A'})
    assert store.active_session().revision == revision
    assert store.move_history(redo=True)
    before = store.session_state()
    history = store.history()
    checkpoints = store.list_checkpoints()
    def fail(state):
        state['entities'] = {}
        raise ValueError('bad input')
    with pytest.raises(ValueError):
        store.mutate_active_state(fail, input_change=True, checkpoint_label='Before failure')
    assert store.session_state() == before
    assert store.history() == history
    assert store.list_checkpoints() == checkpoints


def test_checkpoint_survives_deletion_with_exports_and_restores_as_new(tmp_path):
    store = SessionStore(tmp_path / 'runtime.sqlite3')
    repo = SessionEntityRepository(store)
    repo.add('server', {'name': 'A'})
    source = store.active_session()
    artifact = store.record_export(kind='report', format='txt', name='report.txt', payload=b'original bytes')
    manual = store.create_checkpoint('Manual')
    store.create_session('Other', from_global=False)
    store.delete_session(source.session_id)
    assert all(row.session_id != source.session_id for row in store.list_sessions())
    automatic = next(row for row in store.list_checkpoints() if row['automatic'])
    assert automatic['source_id'] == source.session_id
    new = store.restore_checkpoint(automatic['id'])
    assert new.session_id != source.session_id
    assert repo.list('server') == [{'name': 'A'}]
    assert store.history() == []
    restored = store.list_exports()[0]
    assert restored.artifact_id != artifact.artifact_id
    assert restored.source_hash == artifact.source_hash
    assert store.rematerialize_export(restored.artifact_id, tmp_path / 'exports').read_bytes() == b'original bytes'
    store.delete_checkpoint(automatic['id'])
    assert store.list_exports()[0] == restored
    assert manual in {row['id'] for row in store.list_checkpoints()}


def test_bulk_edit_checkpoint_is_previous_state_and_limits_are_bounded(tmp_path):
    store = SessionStore(tmp_path / 'runtime.sqlite3')
    repo = SessionEntityRepository(store)
    repo.add('server', {'name': 'Initial'})
    manual = store.create_checkpoint('Keep')
    repo.replace_all({'server': [{'name': 'Replacement'}]})
    cid = next(row['id'] for row in store.list_checkpoints() if row['automatic'])
    assert store.move_history()
    assert repo.list('server') == [{'name': 'Initial'}]
    assert store.move_history(redo=True)
    assert repo.list('server') == [{'name': 'Replacement'}]
    store.restore_checkpoint(cid)
    assert repo.list('server') == [{'name': 'Initial'}]
    for i in range(max(HISTORY_LIMIT, AUTO_CHECKPOINT_LIMIT) + 2):
        repo.replace_all({'server': [{'name': str(i)}]})
    assert len(store.history()) == HISTORY_LIMIT
    assert sum(row['automatic'] for row in store.list_checkpoints()) == AUTO_CHECKPOINT_LIMIT
    assert manual in {row['id'] for row in store.list_checkpoints()}


def test_undo_restores_consistent_derived_payload_and_cache(tmp_path):
    app = QtAppPresenter(repo_root=tmp_path)
    app.replace_entities({'server': [{'name': 'old', 'quantity': 1, 'price': 100}]})
    report = app.build_npv_report(investment=1000, discount_rate=.1, cash_flows=[500, 500])
    before = app.session_store.session_state()
    app.update_entity('server', 0, {'name': 'new', 'quantity': 1, 'price': 200})
    assert app.get_npv_report() == {}
    revision = app.active_session().input_revision
    app.move_project_history()
    assert app.get_npv_report() == report
    assert app.session_store.session_state()['derived_meta'] == before['derived_meta']
    assert app.active_session().input_revision > revision
    app.move_project_history(redo=True)
    assert app.get_npv_report() == {}


def test_planning_commit_is_atomic(tmp_path):
    app = QtAppPresenter(repo_root=tmp_path)
    inputs = {'plans_settings': {'one_time': 10}, 'rooms_settings': {'custom': True}}
    save_extras(app, inputs, label='Планы')
    assert len(app.project_history()) == 1
    app.move_project_history()
    assert all(key not in app.session_store.session_state() for key in inputs)
    app.move_project_history(redo=True)
    assert all(app.session_store.session_state()[key] == value for key, value in inputs.items())


def test_schema_1_migration_preserves_existing_data(tmp_path):
    path = tmp_path / 'runtime.sqlite3'
    old = SessionStore(path)
    repo = SessionEntityRepository(old)
    repo.add('server', {'name': 'legacy'})
    old.record_export(kind='report', format='txt', name='legacy.txt', payload=b'legacy')
    sid = old.active_session().session_id
    # Reconstruct the v1 table layout (v2 is purely additive).
    with sqlite3.connect(path) as con:
        con.execute('DROP TABLE checkpoint_exports')
        con.execute('DROP TABLE session_checkpoints')
        con.execute('DROP TABLE session_history')
        con.execute('DROP TABLE session_events')
        con.execute('DELETE FROM schema_migrations WHERE version=2')
        for row_id, raw in con.execute("SELECT id,state_json FROM sessions").fetchall():
            state = json.loads(raw)
            state.pop("project_passport", None)
            con.execute("UPDATE sessions SET state_json=? WHERE id=?", (json.dumps(state, ensure_ascii=False, sort_keys=True, separators=(",", ":")), row_id))
    migrated = SessionStore(path)
    assert migrated.active_session().session_id == sid
    assert SessionEntityRepository(migrated).list('server') == [{'name': 'legacy'}]
    assert migrated.project_passport() == ProjectPassport()
    assert migrated.history() == []
    assert migrated.project_events() == []
    copies = list(tmp_path.glob('runtime.pre-v2-*.sqlite3'))
    assert len(copies) == 1
    with sqlite3.connect(copies[0]) as con:
        assert con.execute('SELECT MAX(version) FROM schema_migrations').fetchone()[0] == 1
        assert con.execute('SELECT COUNT(*) FROM export_artifacts').fetchone()[0] == 1
    assert migrated.list_exports()[0].size_bytes == len(b'legacy')
    assert len(SessionStore(path).list_sessions()) == 1
    with sqlite3.connect(path) as con:
        assert con.execute('SELECT MAX(version) FROM schema_migrations').fetchone()[0] == 2
        assert con.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'


def test_full_backup_copies_history_checkpoints_exports_and_global_data(tmp_path):
    store = SessionStore(tmp_path / 'runtime.sqlite3')
    repo = SessionEntityRepository(store)
    store.replace_global_entities({'server': [{'name': 'global'}]})
    repo.add('server', {'name': 'first'})
    store.record_export(kind='report', format='txt', name='report.txt', payload=b'abc')
    store.create_checkpoint('Keep')
    backup = store.backup_database(tmp_path / 'copy.sqlite3')
    repo.update('server', 0, {'name': 'second'})
    copied = SessionStore(backup)
    assert SessionEntityRepository(copied).list('server') == [{'name': 'first'}]
    assert copied.global_entities() == {'server': [{'name': 'global'}]}
    assert len(copied.history()) == 1
    assert len(copied.list_checkpoints()) == 1
    assert copied.list_exports()[0].size_bytes == 3
    with pytest.raises(ValueError):
        store.backup_database(store.path)
