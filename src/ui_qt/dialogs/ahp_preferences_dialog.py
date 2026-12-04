from __future__ import annotations

from domain.decision.ahp.expert_preferences import SAATY_SCALE, evaluate_preferences, suggested_pairs

try:
    from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFormLayout,
                                   QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget,
                                   QMessageBox)
except ModuleNotFoundError as exc:
    if exc.name != "PySide6":
        raise
    QDialog = object


class AhpPreferencesDialog(QDialog):
    """Edit one reciprocal matrix through its independent upper-triangle entries."""

    def __init__(self, profile, saved, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"AHP — важность критериев ({profile.label})")
        self.resize(690, 590)
        self.ids = list(profile.criterion_ids())
        self.labels = {c.id: c.label for c in profile.criteria}
        self.result_pairs = None
        self.fields = []
        layout = QVBoxLayout(self)
        intro = QLabel("Оценка > 1: левый критерий важнее правого; 1: равноценны. "
                       "1/9…9 — шкала Саати. Направление min/max не изменяется. "
                       "При первом открытии показано приближение профильных весов; "
                       "они заменяются только при сохранении.", self)
        intro.setWordWrap(True)
        layout.addWidget(intro)
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        body = QWidget(scroll)
        form = QFormLayout(body)
        initial = saved["pairs"] if saved else suggested_pairs(
            [float(profile.default_weights[c]) for c in self.ids])
        for i, left in enumerate(self.ids):
            for right in self.ids[i+1:]:
                field = QComboBox(body)
                for value in SAATY_SCALE:
                    field.addItem(f"1/{round(1/value)}" if value < 1 else str(int(value)), value)
                value = initial[len(self.fields)]
                field.setCurrentIndex(min(range(len(SAATY_SCALE)), key=lambda k: abs(SAATY_SCALE[k]-value)))
                self.fields.append(field)
                label = QLabel(f"{self.labels[left]} / {self.labels[right]}", body)
                label.setWordWrap(True)
                form.addRow(label, field)
                field.currentIndexChanged.connect(self._refresh)
        scroll.setWidget(body)
        layout.addWidget(scroll, 1)
        self.preview = QLabel(self)
        self.preview.setWordWrap(True)
        layout.addWidget(self.preview)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel, self)
        reset = QPushButton("Вернуть веса профиля", self)
        buttons.addButton(reset, QDialogButtonBox.ButtonRole.ResetRole)
        reset.clicked.connect(self._reset)
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._refresh()

    def _evaluate(self):
        return evaluate_preferences(self.ids, [field.currentData() for field in self.fields])

    def _refresh(self, *_):
        result = self._evaluate()
        weights = "; ".join(f"{self.labels[key]}: {weight:.1%}" for key, weight in zip(self.ids, result["weights"]))
        text = f"CR = {result['CR']:.4f}; порог 0,10. "
        text += "Согласовано. " if result["consistent"] else "Высокая несогласованность. "
        if len(self.ids) < 3:
            text += "При двух критериях CR не выявляет противоречий. "
        if result["largest_deviations"]:
            text += "Проверить пары (не единственные причины): " + "; ".join(
                f"{self.labels[p['left']]} / {self.labels[p['right']]}: {p['judgement']:.3g} против {p['implied_ratio']:.3g} по итоговым весам"
                for p in result["largest_deviations"])
        self.preview.setText(text + "\n" + weights)

    def _save(self):
        if not self._evaluate()["consistent"]:
            if QMessageBox.question(self, "Несогласованность", "CR выше 0,10. Сохранить матрицу с предупреждением?",
                                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                    QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
                return
        self.result_pairs = [field.currentData() for field in self.fields]
        self.accept()

    def _reset(self):
        self.result_pairs = None
        self.accept()
