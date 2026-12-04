"""One modal preview/commit flow for bulk input and price corrections."""
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout, QLabel,
    QMessageBox, QPlainTextEdit, QPushButton, QVBoxLayout,
)


class ProjectCsvDialog(QDialog):
    def __init__(self, presenter, parent=None):
        super().__init__(parent)
        self.presenter = presenter
        self.plan = None
        self.setWindowTitle('CAPEX/OPEX из CSV')
        self.resize(720, 500)
        layout = QVBoxLayout(self)
        self.mode = QComboBox(self)
        self.mode.addItem('Добавить позиции', 'append')
        self.mode.addItem('Обновить цены', 'update')
        self.mode.currentIndexChanged.connect(self._clear)
        layout.addWidget(self.mode)
        hint = QLabel('CSV UTF-8, разделитель ; или запятая. Совпадение по category + name. '
                      'CAPEX: quantity, price; OPEX: monthly_cost, one_time_cost. Суммы в ₽. '
                      'Пустые поля обновления не меняются.', self)
        hint.setWordWrap(True)
        layout.addWidget(hint)
        actions = QHBoxLayout()
        select = QPushButton('Выбрать CSV…', self)
        select.clicked.connect(self._preview)
        actions.addWidget(select)
        actions.addStretch(1)
        layout.addLayout(actions)
        self.preview = QPlainTextEdit(self)
        self.preview.setReadOnly(True)
        layout.addWidget(self.preview, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self)
        self.apply_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.apply_button.setText('Применить')
        self.apply_button.setEnabled(False)
        buttons.accepted.connect(self._apply)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _clear(self):
        self.plan = None
        self.preview.clear()
        self.apply_button.setEnabled(False)

    def _preview(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Выбрать CSV', '', 'CSV (*.csv);;Все файлы (*)')
        if not path:
            return
        self._clear()
        try:
            self.plan = self.presenter.preview_project_csv(path, mode=self.mode.currentData())
        except (ValueError, OSError) as exc:
            self.preview.setPlainText(str(exc))
            return
        _, plan = self.plan
        lines = [f'Позиций с изменениями: {plan.changed_count}', '', *plan.changes]
        if plan.warnings:
            lines += ['', 'Предупреждения о неполных метриках:', *plan.warnings]
        self.preview.setPlainText('\n'.join(lines))
        self.apply_button.setEnabled(plan.changed_count > 0)

    def _apply(self):
        if self.plan is None:
            return
        try:
            self.presenter.apply_project_csv(*self.plan)
        except (ValueError, OSError, RuntimeError) as exc:
            self._clear()
            QMessageBox.warning(self, 'CSV не применён', str(exc))
            return
        self.accept()
