"""Read-only inspection of a single plan revision; no state writes."""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QFileDialog, QHBoxLayout, QLabel, QMessageBox,
    QPlainTextEdit, QPushButton, QTabWidget, QTableWidget, QTableWidgetItem, QTreeWidget, QTreeWidgetItem, QVBoxLayout,
)

from domain.planning.spatial_engineering import ASSUMPTIONS
from ui_qt.presenters.planning_presenter import money

CABLE_HEADERS = ('Маркировка (ID)', 'Тип', 'Начало', 'Порт', 'Конец', 'Порт', 'XY, м', 'ΔZ, м', 'Длина с запасом, м')


def cable_rows(result):
    return [(c.id, 'LAN' if c.kind == 'lan' else 'Питание', c.source, c.source_port or 'Не задан',
             c.target, c.target_port or 'Не задан', f'{c.horizontal_m:g}', f'{c.vertical_m:g}', f'{c.length_m:g}') for c in result.cables]


def table(headers, rows):
    widget = QTableWidget(len(rows), len(headers))
    widget.setHorizontalHeaderLabels(headers)
    widget.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    widget.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    widget.setAlternatingRowColors(True)
    widget.verticalHeader().hide()
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            cell = QTableWidgetItem(str(value))
            cell.setToolTip(str(value))
            widget.setItem(i,j,cell)
    widget.resizeColumnsToContents()
    for j in range(len(headers)):
        widget.setColumnWidth(j, min(320, max(75, widget.columnWidth(j))))
    widget.horizontalHeader().setStretchLastSection(True)
    return widget


class SpatialEngineeringDialog(QDialog):
    def __init__(self, result, parent=None):
        super().__init__(parent)
        self.result = result
        self.target = None
        self.setWindowTitle('Инженерный анализ плана')
        self.resize(1100, 680)
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        layout = QVBoxLayout(self)
        warnings = sum(i.severity != 'info' for i in result.issues)
        top = QLabel(f'Ориентировочная смета: {money(result.total)}   |   LAN: {result.lan_m:g} м   |   Питание: {result.power_m:g} м   |   Замечания: {warnings}')
        top.setWordWrap(True)
        layout.addWidget(top)
        note = QLabel(f'Свет и климат: {result.monthly_kwh:g} кВт·ч/мес. ({money(result.monthly_energy_cost)}/мес.). '
                      f'Количественных помещений: {result.aggregate_rooms}. Это полная оценка. Учёт недостающих расходов — «Планы → Помещения → Учесть расходы…».')
        note.setWordWrap(True)
        layout.addWidget(note)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)
        issues = table(('Уровень','Замечание'), [('Справка' if i.severity == 'info' else 'Проверить',i.text) for i in result.issues])
        issues.cellDoubleClicked.connect(lambda row, _col: self.go_to(result.issues[row].target))
        self.tabs.addTab(issues, 'Проверки (двойной щелчок → план)')
        journal = table(CABLE_HEADERS, cable_rows(result))
        journal.cellDoubleClicked.connect(lambda row, _col: self.go_to(('cable', result.cables[row].id)))
        self.tabs.addTab(journal, 'Кабельный журнал')
        edges = [(c.source, c.source_port or '—', c.target, c.target_port or '—') for c in result.cables if c.kind == 'lan']
        topology = QTabWidget()
        tree = QTreeWidget()
        tree.setHeaderLabels(['Сегмент / устройство / сосед', 'Порты (этот → сосед)'])
        tree.setColumnWidth(0, 620)
        neighbors = defaultdict(list)
        for a,ap,b,bp in edges:
            neighbors[a].append((b,ap,bp))
            neighbors[b].append((a,bp,ap))
        for i,nodes in enumerate(result.networks):
            root = QTreeWidgetItem(tree,[f'Сегмент {i+1} · {len(nodes)} узл.',''])
            for node in nodes:
                current = QTreeWidgetItem(root,[node,''])
                current.setToolTip(0,node)
                for peer,ap,bp in neighbors[node]:
                    # Do not silently hide invalid links; they remain visible in edges and checks.
                    child = QTreeWidgetItem(current,[peer, f'{ap} → {bp}'])
                    child.setToolTip(0,peer)
            root.setExpanded(True)
        topology.addTab(tree,'Сегменты и соседи')
        topology.addTab(table(('От','Порт','К','Порт'),edges),'Связи LAN')
        self.tabs.addTab(topology,'Топология')
        self.tabs.addTab(table(('Помещение','Тепло, Вт','Охлаждение, Вт','Сплит-системы','Светильники','Лк (расчёт / цель)','кВт·ч/мес.'),
                              [(r.room.name,r.heat_w,r.required_cooling_w,r.aircons,r.luminaires,f'{r.achieved_lux} / {r.lux}',r.monthly_kwh) for r in result.rooms]),'Климат и свет')
        self.tabs.addTab(table(('ИБП / нагрузка','Источник оценки','Вт','Модель','Блоки','Мин.','Цена'),
                              [(u.name,u.source,u.choice.load_w,f'{u.choice.model.va} ВА / {u.choice.model.watts} Вт' if u.choice.model else ('Не требуется' if not u.choice.load_w else 'Нет типовой модели'),u.choice.packs,u.choice.runtime_min,money(u.choice.price)) for u in result.ups]),'ИБП')
        self.tabs.addTab(table(('Группа','Материал / работа','Количество','Цена','Сумма'),
                              [(l.group,l.name,f'{l.quantity:g} {l.unit}',money(l.price),money(l.total)) for l in result.lines]),'Смета')
        assumptions = QPlainTextEdit('\n\n'.join(ASSUMPTIONS))
        assumptions.setReadOnly(True)
        self.tabs.addTab(assumptions,'Допущения')
        bottom = QHBoxLayout()
        save = QPushButton('Сохранить кабельный журнал CSV…')
        save.setToolTip('Экспорт всех нанесённых линий LAN и питания, без изменения проекта')
        save.clicked.connect(self.save_csv)
        bottom.addWidget(save)
        bottom.addStretch(1)
        close = QPushButton('Закрыть')
        close.clicked.connect(self.reject)
        bottom.addWidget(close)
        layout.addLayout(bottom)

    def go_to(self, target):
        if target is not None:
            self.target = target
            self.accept()

    def save_csv(self):
        path, _ = QFileDialog.getSaveFileName(self,'Кабельный журнал','cable-journal.csv','CSV (*.csv)')
        if not path:
            return
        try:
            # Neutralize spreadsheet formula prefixes in user-provided labels.
            def safe(value):
                return "'"+value if value.lstrip().startswith(('=', '+', '-', '@')) else value
            with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
                writer = csv.writer(stream, delimiter=';')
                writer.writerow(CABLE_HEADERS)
                writer.writerows(tuple(safe(v) for v in row) for row in cable_rows(self.result))
        except OSError as exc:
            QMessageBox.warning(self,'Экспорт CSV',str(exc))
