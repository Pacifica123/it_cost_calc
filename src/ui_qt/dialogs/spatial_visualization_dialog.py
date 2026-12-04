"""Read-only interactive view and floor comparison; no edits to the session."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QByteArray, Qt, Signal
from PySide6.QtSvgWidgets import QSvgWidget
from PySide6.QtWidgets import (QApplication,QCheckBox,QComboBox,QDialog,QDialogButtonBox,
    QFileDialog,QHBoxLayout,QHeaderView,QAbstractItemView,QLabel,QMessageBox,QPushButton,QSlider,QTabWidget,
    QTableWidget,QTableWidgetItem,QVBoxLayout,QWidget)

from domain.planning.spatial_visualization import compare_floors, project
from infrastructure.exporters.spatial_drawings import svg


class CameraView(QSvgWidget):
    rotated = Signal(int, int)
    zoomed = Signal(int)

    def __init__(self):
        super().__init__()
        self.spatial = True
        self._last = None
        self.setToolTip("ЛКМ + движение — поворот 3D; колесо — масштаб вокруг центра")

    def mousePressEvent(self, event):
        if self.spatial and event.button() == Qt.MouseButton.LeftButton:
            self._last = event.position().toPoint()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._last is not None:
            pos = event.position().toPoint()
            delta = pos - self._last
            self._last = pos
            self.rotated.emit(delta.x(), delta.y())
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._last is not None and event.button() == Qt.MouseButton.LeftButton:
            self._last = None
            self.unsetCursor()
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        if event.angleDelta().y():
            self.zoomed.emit(10 if event.angleDelta().y() > 0 else -10)
            event.accept()
        else:
            super().wheelEvent(event)


class SpatialVisualizationDialog(QDialog):
    def __init__(self, plan, floor_id=None, parent=None):
        super().__init__(parent)
        self.plan=plan
        self.setWindowTitle('Пространственная визуализация · 3D / сравнение этажей')
        self.resize(1100,760)
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint,True)
        layout=QVBoxLayout(self)
        self.tabs=QTabWidget(); layout.addWidget(self.tabs,1)
        view=QWidget(); box=QVBoxLayout(view); self.tabs.addTab(view,'3D / 2D')
        controls=QHBoxLayout(); box.addLayout(controls)
        self.mode=QComboBox(); self.mode.addItem('3D — обзор','3d'); self.mode.addItem('2D — чертёж','2d')
        controls.addWidget(self.mode)
        self.floors=QComboBox(); self.floors.addItem('Все этажи',None)
        for f in sorted(plan.floors,key=lambda f:(f.level,f.elevation_m,f.id)):
            self.floors.addItem(f'{f.name} ({f.elevation_m:g} м)',f.id)
        self.floors.setCurrentIndex(max(0,self.floors.findData(floor_id)))
        controls.addWidget(self.floors,1)
        self.labels=QCheckBox('Подписи'); self.labels.setChecked(True); controls.addWidget(self.labels)
        self.lan=QCheckBox('LAN'); self.lan.setChecked(True); controls.addWidget(self.lan)
        self.power=QCheckBox('Питание'); self.power.setChecked(True); controls.addWidget(self.power)
        self.angle,self.angle_value=self._slider(box,'Поворот',-180,180,35,'°')
        self.tilt,self.tilt_value=self._slider(box,'Наклон',10,90,35,'°')
        self.separation,self.separation_value=self._slider(box,'Разнесение этажей',0,50,15,' дм')
        self.zoom,self.zoom_value=self._slider(box,'Масштаб',50,200,100,'%')
        self.canvas=CameraView(); self.canvas.setMinimumSize(420,290); box.addWidget(self.canvas,1)
        self.canvas.rotated.connect(self.rotate_camera)
        self.canvas.zoomed.connect(lambda delta: self.zoom.setValue(self.zoom.value()+delta))
        actions=QHBoxLayout(); box.addLayout(actions)
        reset=QPushButton('Исходный вид'); reset.clicked.connect(self.reset); actions.addWidget(reset)
        actions.addStretch(1)
        export=QPushButton('Сохранить текущий SVG…'); export.clicked.connect(self.export_svg); actions.addWidget(export)
        note=QLabel('ЛКМ + движение — поворот 3D; колесо — масштаб. Только просмотр. Высоты оборудования условны; разнесение этажей не меняет расчёт кабелей. Для редактирования вернитесь к плану 2D.')
        note.setWordWrap(True); box.addWidget(note)
        self._comparison()
        close=QDialogButtonBox(QDialogButtonBox.StandardButton.Close); close.rejected.connect(self.reject); layout.addWidget(close)
        for widget in (self.mode,self.floors): widget.currentIndexChanged.connect(self.render)
        for widget in (self.labels,self.lan,self.power): widget.toggled.connect(self.render)
        for widget in (self.angle,self.tilt,self.separation,self.zoom): widget.valueChanged.connect(self.render)
        self.render()

    def _slider(self, layout, title, low, high, value, suffix):
        row=QHBoxLayout(); label=QLabel(title); label.setMinimumWidth(140); row.addWidget(label)
        slider=QSlider(Qt.Orientation.Horizontal); slider.setRange(low,high); slider.setValue(value)
        slider.setAccessibleName(title); row.addWidget(slider,1)
        readout=QLabel(f'{value}{suffix}'); readout.setMinimumWidth(55); row.addWidget(readout)
        slider.valueChanged.connect(lambda v: readout.setText(f'{v}{suffix}'))
        layout.addLayout(row); return slider,readout

    def reset(self):
        for slider,v in ((self.angle,35),(self.tilt,35),(self.separation,15),(self.zoom,100)): slider.setValue(v)

    def rotate_camera(self, dx, dy):
        if self.mode.currentData() == '3d':
            self.angle.setValue((self.angle.value()+dx+180)%360-180)
            self.tilt.setValue(self.tilt.value()+dy)

    def render(self, *_):
        spatial=self.mode.currentData()=='3d'
        self.canvas.spatial=spatial
        if not spatial and self.floors.currentData() is None and self.floors.count()>1:
            self.floors.blockSignals(True); self.floors.setCurrentIndex(1); self.floors.blockSignals(False)
        # All-floor 2D has no meaning; prevent selecting it in this mode.
        self.floors.model().item(0).setEnabled(spatial or self.floors.count()==1)
        for widget in (self.angle,self.tilt,self.separation): widget.setEnabled(spatial)
        self.separation.setEnabled(spatial and self.floors.currentData() is None)
        self.drawing=project(self.plan,self.floors.currentData(),spatial=spatial,azimuth=self.angle.value(),
            tilt=self.tilt.value(),separation=self.separation.value()/10,zoom=self.zoom.value()/100,
            labels=self.labels.isChecked(),lan=self.lan.isChecked(),power=self.power.isChecked())
        dark=QApplication.instance().property('itCostTheme')=='dark'
        self.canvas.load(QByteArray(svg(self.drawing,dark=dark).encode('utf-8')))

    def export_svg(self):
        path,_=QFileDialog.getSaveFileName(self,'Сохранить текущий чертёж','plan.svg','SVG (*.svg)')
        if not path: return
        path=Path(path)
        if path.suffix.lower()!='.svg': path=path.with_suffix('.svg')
        try: path.write_text(svg(self.drawing),encoding='utf-8')
        except OSError as exc: QMessageBox.warning(self,'Экспорт SVG',str(exc))

    def _comparison(self):
        panel=QWidget(); box=QVBoxLayout(panel); self.tabs.addTab(panel,'Сравнение этажей')
        result=compare_floors(self.plan)
        self.comparison=QTableWidget(len(result.floors),10)
        self.comparison.setHorizontalHeaderLabels(['Этаж','Отметка, м','Помещения','Площадь, м²','Раб. места','Объекты','Без расстановки','LAN, м','Питание, м','Межэтажные связи'])
        self.comparison.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.comparison.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        for i,f in enumerate(result.floors):
            for j,v in enumerate((f.name,f.elevation_m,f.rooms,f.area_m2,f.workstations,f.placed,f.declared_rooms,f.lan_m,f.power_m,f.cross_links)):
                self.comparison.setItem(i,j,QTableWidgetItem(str(v)))
        box.addWidget(self.comparison)
        note=QLabel(f'Межэтажные линии отдельно: LAN {result.cross_lan_m:g} м, питание {result.cross_power_m:g} м. В таблице — длины внутри этажей; межэтажная связь видна на обоих концах. Количественные комнаты не имеют нанесённых кабелей.')
        note.setWordWrap(True); box.addWidget(note)
        # Side-by-side previews on a common scale, not independently fitted.
        row=QHBoxLayout(); box.addLayout(row,2)
        self.pair=[]
        for i in range(2):
            col=QVBoxLayout(); row.addLayout(col,1); selector=QComboBox(); col.addWidget(selector)
            for f in result.floors: selector.addItem(f.name,f.id)
            if selector.count(): selector.setCurrentIndex(min(i,selector.count()-1))
            canvas=QSvgWidget(); canvas.setMinimumSize(220,155); col.addWidget(canvas,1)
            self.pair.append((selector,canvas)); selector.currentIndexChanged.connect(self._render_pair)
        self._render_pair()

    def _render_pair(self,*_):
        if not self.plan.floors or len(self.pair)!=2: return
        ids=[s.currentData() for s,c in self.pair]
        drafts=[project(self.plan,f) for f in ids]
        limit=min((100/d.metres_per_100px for d in drafts if d.elements),default=100.)
        for (selector,canvas),f in zip(self.pair,ids):
            canvas.load(QByteArray(svg(project(self.plan,f,scale_limit=limit),dark=QApplication.instance().property('itCostTheme')=='dark').encode('utf-8')))
