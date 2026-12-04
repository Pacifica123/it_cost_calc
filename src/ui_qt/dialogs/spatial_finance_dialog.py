"""Review incremental costs against the chosen configuration, not against the catalogue."""
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QHeaderView, QLabel, QMessageBox, QTableWidget, QTableWidgetItem, QTextEdit, QVBoxLayout)
from PySide6.QtCore import Qt

from application.services.spatial_finance_service import status_text
from ui_qt.presenters.planning_presenter import money


class SpatialFinanceDialog(QDialog):
    def __init__(self, app, review, parent=None):
        super().__init__(parent)
        self.app, self.review = app, review
        self.session_id = app.active_session().session_id
        self.setWindowTitle('Учёт расходов помещений в проекте')
        self.resize(1060, 720)
        layout = QVBoxLayout(self)
        base = review['baseline']
        label = QLabel(status_text(review) + '\nHybrid уже учитывает: CAPEX ' + money(base['total_capital']) +
            ', разово ' + money(base['total_operational_one_time']) + ', OPEX без энергии ' +
            money(base['total_operational_monthly']) + '/мес, энергия ' + money(base['electricity_costs']) + '/мес.\n'
            'Введите только дополнительное количество: не включайте купленное, учтённое в ТО/ПО, договорах или иных расходах. Ноль — не добавлять.')
        label.setWordWrap(True)
        layout.addWidget(label)
        table = QTableWidget(len(review['lines']), 7, self)
        table.setHorizontalHeaderLabels(['Раздел', 'Позиция', 'Ед.', 'Требуется', 'Цена, ₽', 'Добавить', 'Доп. сумма, ₽'])
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        table.horizontalHeader().setSectionResizeMode(1,QHeaderView.ResizeMode.Stretch)
        self.quantities, self.amounts = [], []
        for i,line in enumerate(review['lines']):
            for j,text in enumerate((line['group'],line['name'],line['unit'],f"{line['quantity']:g}",f"{line['price']:g}")):
                item = QTableWidgetItem(str(text)); item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable); table.setItem(i,j,item)
            spin = QDoubleSpinBox(table)
            spin.setDecimals(2 if line['unit']=='м' else 0)
            spin.setRange(0,line['quantity']); spin.setValue(line['included_quantity']); spin.valueChanged.connect(self.update_total)
            self.quantities.append(spin); table.setCellWidget(i,5,spin)
            amount = QTableWidgetItem(''); amount.setFlags(amount.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.amounts.append(amount); table.setItem(i,6,amount)
        layout.addWidget(table, 1)
        self.energy = QDoubleSpinBox(self)
        self.energy.setDecimals(1); self.energy.setRange(0,review['monthly_kwh']); self.energy.setValue(review['included_kwh'])
        self.energy.setPrefix('Доп. энергия: '); self.energy.setSuffix(' кВт·ч/мес')
        self.energy.setToolTip(f"Оценка света и климата {review['monthly_kwh']:g} кВт·ч/мес; не добавляйте энергию, уже учтённую в расходах.")
        self.energy.valueChanged.connect(self.update_total)
        layout.addWidget(QLabel(f"Свет и климат: {review['monthly_kwh']:g} кВт·ч/мес × {review['tariff']:g} ₽/кВт·ч. Введите только ещё не учтённую часть."))
        layout.addWidget(self.energy)
        warnings = QTextEdit(self); warnings.setReadOnly(True); warnings.setMaximumHeight(120)
        selected = ['Уже выбранные позиции (для сверки):'] + [
            f"{item['name']} [{item['category']}] × {item['quantity']}" +
            (f" · цена {item['price']} ₽" if item['price'] is not None else '') +
            (f" · ежемесячно {item['monthly_cost']} ₽" if item['monthly_cost'] is not None else '')
            for item in review['selected_items']]
        warnings.setPlainText('\n'.join(selected + ['','Проверки и допущения:'] + review['warnings'] + [i['text'] for i in review['engineering_issues']]))
        layout.addWidget(warnings)
        self.total = QLabel(self); self.total.setWordWrap(True); layout.addWidget(self.total)
        self.ack = QCheckBox('Проверил пересечения: выбранные количества и энергия ещё не учтены в других расходах проекта.', self)
        layout.addWidget(self.ack)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self)
        ok = buttons.button(QDialogButtonBox.StandardButton.Ok); ok.setText('Подтвердить расходы'); ok.setEnabled(False)
        self.ack.toggled.connect(ok.setEnabled)
        buttons.accepted.connect(self.confirm); buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.update_total()

    def update_total(self, *_):
        capex = one_time = 0.
        for line,spin,amount in zip(self.review['lines'],self.quantities,self.amounts):
            value = round(line['price']*spin.value(),2)
            amount.setText(money(value))
            if line['role']=='capex': capex += value
            else: one_time += value
        self.total.setText(f'Дополнительно: CAPEX {money(capex)}, монтаж разово {money(one_time)}, энергия {money(self.energy.value()*self.review["tariff"])}/мес. Неподтверждённая часть не входит в итог.')

    def confirm(self):
        if not self.ack.isChecked():
            return
        try:
            self.app.confirm_spatial_finance(self.session_id,self.review['token'],[s.value() for s in self.quantities],self.energy.value())
        except (ValueError,RuntimeError) as exc:
            QMessageBox.warning(self,'Подтверждение расходов',str(exc)); return
        self.accept()
