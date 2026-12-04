from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout,
    QInputDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox,
    QPlainTextEdit, QPushButton, QTabWidget, QVBoxLayout,
)

from domain.planning.project_passport import ProjectPassport


class PassportDialog(QDialog):
    def __init__(self, presenter, session_id: str, parent=None):
        super().__init__(parent)
        self.presenter = presenter
        self.session_id = session_id
        info = next(item for item in presenter.list_sessions() if item.session_id == session_id)
        passport = presenter.project_passport(session_id)
        self.setWindowTitle("Паспорт проекта")
        self.resize(520, 360)
        layout = QFormLayout(self)
        self.name = QLineEdit(info.name)
        self.organization = QLineEdit(passport.organization)
        # Text inputs avoid truncation of values imported from older files.
        self.budget = QLineEdit(str(passport.budget))
        self.seats = QLineEdit(str(passport.target_client_seats))
        self.note = QPlainTextEdit(passport.note)
        for label, field in (("Название", self.name), ("Организация", self.organization),
                             ("Бюджет, ₽", self.budget), ("Рабочих мест", self.seats), ("Комментарий", self.note)):
            layout.addRow(label, field)
        hint = QLabel("Бюджет и число мест — целевые данные паспорта, не автоматические ограничения ГА.")
        hint.setWordWrap(True)
        layout.addRow(hint)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def _save(self):
        try:
            passport = ProjectPassport(self.organization.text().strip(),
                                       float(self.budget.text().replace(" ", "").replace(",", ".")),
                                       int(self.seats.text().strip()), self.note.toPlainText())
            self.presenter.save_project_passport(self.session_id, self.name.text(), passport)
        except Exception as exc:
            QMessageBox.warning(self, "Паспорт проекта", str(exc))
            return
        self.accept()


class ProjectHistoryDialog(QDialog):
    def __init__(self, presenter, parent=None):
        super().__init__(parent)
        self.presenter = presenter
        self.setWindowTitle("История активной сессии")
        self.resize(600, 430)
        layout = QVBoxLayout(self)
        hint = QLabel("Последние сохранённые изменения. Навигация и файлы экспорта не отменяются.")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.items = QListWidget()
        self.events = QListWidget()
        tabs = QTabWidget()
        tabs.addTab(self.items, "Отмена / повтор")
        tabs.addTab(self.events, "Журнал действий")
        layout.addWidget(tabs, 1)
        row = QHBoxLayout()
        self.undo = QPushButton("Отменить")
        self.redo = QPushButton("Повторить")
        self.undo.clicked.connect(lambda: self._move(False))
        self.redo.clicked.connect(lambda: self._move(True))
        row.addWidget(self.undo)
        row.addWidget(self.redo)
        layout.addLayout(row)
        self.status = QLabel()
        layout.addWidget(self.status)
        close = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close.rejected.connect(self.reject)
        layout.addWidget(close)
        self.refresh()

    def refresh(self):
        rows = self.presenter.project_history()
        self.items.clear()
        for item in rows:
            marker = "Применено" if item["applied"] else "Отменено"
            self.items.addItem(f"{item['created_at']} · {marker} · {item['label']}")
        self.events.clear()
        event_labels = {"edit": "Правка", "undo": "Отмена", "redo": "Повтор",
                        "checkpoint": "Снимок", "lifecycle": "Сессия", "export": "Экспорт"}
        for item in self.presenter.project_events():
            kind = event_labels.get(item["kind"], item["kind"])
            self.events.addItem(f"{item['created_at']} · {kind} · {item['label']}")
        self.undo.setEnabled(any(item["applied"] for item in rows))
        self.redo.setEnabled(any(not item["applied"] for item in rows))

    def _move(self, redo):
        try:
            label = self.presenter.move_project_history(redo=redo)
            self.status.setText(label or "Нет изменений")
            self.refresh()
        except Exception as exc:
            QMessageBox.warning(self, "История", str(exc))


class CheckpointsDialog(QDialog):
    def __init__(self, presenter, session_id=None, parent=None):
        super().__init__(parent)
        self.presenter = presenter
        self.session_id = session_id
        self.setWindowTitle("Контрольные снимки")
        self.resize(680, 460)
        layout = QVBoxLayout(self)
        hint = QLabel("Снимки сохраняют данные и экспортные артефакты. Восстановление создаёт новую сессию. "
                      "Для защиты от потери базы используйте внешний экспорт.")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.items = QListWidget()
        layout.addWidget(self.items, 1)
        row = QHBoxLayout()
        for title, action in (("Создать…", self._create), ("Восстановить", self._restore), ("Удалить", self._delete), ("Копия базы…", self._backup_database)):
            button = QPushButton(title)
            button.clicked.connect(action)
            row.addWidget(button)
        layout.addLayout(row)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        close = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close.rejected.connect(self.reject)
        layout.addWidget(close)
        self.refresh()

    def refresh(self):
        self.items.clear()
        for row in self.presenter.list_checkpoints():
            kind = "Авто" if row["automatic"] else "Ручной"
            item = QListWidgetItem(f"{row['created_at']} · {kind} · {row['name']} · r{row['revision']} — {row['label']}")
            item.setData(Qt.ItemDataRole.UserRole, row["id"])
            self.items.addItem(item)

    def _selected(self):
        item = self.items.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def _run(self, action):
        try:
            action()
            self.refresh()
        except Exception as exc:
            QMessageBox.warning(self, "Контрольные снимки", str(exc))

    def _create(self):
        label, ok = QInputDialog.getText(self, "Новый снимок", "Название:")
        if ok and label.strip():
            self._run(lambda: self.presenter.create_checkpoint(label, self.session_id))

    def _restore(self):
        cid = self._selected()
        if cid:
            def restore():
                info = self.presenter.restore_checkpoint(cid)
                self.status.setText(f"Создана и открыта: {info.name}")
            self._run(restore)

    def _backup_database(self):
        path, _ = QFileDialog.getSaveFileName(self, "Полная резервная копия SQLite", "itcost-backup.sqlite3", "SQLite (*.sqlite3)")
        if path:
            self._run(lambda: self.status.setText(f"Копия сохранена: {self.presenter.backup_database(path)}"))

    def _delete(self):
        cid = self._selected()
        if cid and QMessageBox.question(self, "Удалить снимок?", "Удалить выбранный снимок безвозвратно?",
                                        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                        QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes:
            self._run(lambda: self.presenter.delete_checkpoint(cid))
