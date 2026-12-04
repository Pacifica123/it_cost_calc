"""Native 2D floor plan editor. P04 owns geometry; P01 owns persistence/history."""
from __future__ import annotations

from dataclasses import replace
from math import floor, ceil

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetrics, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout,
    QGraphicsScene, QGraphicsView, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QMessageBox, QPushButton, QPlainTextEdit,
    QSplitter, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget, QStyle,
)

from domain.planning.spatial import (
    Cable, GRID_STEP_M, OBJECT_SPECS, Opening, SpatialObject, SpatialPlan, new_id,
)
from ui_qt.design.tokens import THEMES, normalize_theme_name
from ui_qt.design.spatial_icons import icon, pictogram
from domain.planning.spatial_engineering import suggest_connections, coordinates, length_m
from ui_qt.presenters.spatial_editor import (
    SpatialEditor, initial_object, opening_points, position_object, room_of, suggest_detail,
)

METRE = 80.0
WALLS = (("Верхняя", "top"), ("Правая", "right"), ("Нижняя", "bottom"), ("Левая", "left"))
OPENINGS = (("Дверь", "door"), ("Окно", "window"))
CABLES = (("Сеть LAN (Ethernet)", "lan"), ("Питание", "power"))
WALL_NAMES = {key: title for title, key in WALLS}
ACTION_HINTS = {
    "floor_add": "Создать этаж с собственной высотной отметкой",
    "floor_edit": "Название, номер и высота выбранного этажа",
    "floor_delete": "Удалить пустой этаж",
    "room_add": "Добавить прямоугольное помещение на выбранный этаж",
    "object_add": "Добавить оборудование или мебель в выбранное помещение",
    "opening_add": "Добавить дверь или окно на стену выбранного помещения",
    "cable_add": "Соединить два существующих объекта вручную, в том числе на разных этажах",
    "edit": "Изменить свойства выбранного элемента (также двойной щелчок)",
    "duplicate": "Скопировать объект без кабелей и привязок к закупкам",
    "rotate": "Повернуть выбранный объект на 90 градусов",
    "binding": "Связать выбранный объект с оборудованием или ПО из результата Hybrid",
    "detail": "Перейти от количеств к размещению объектов",
    "delete": "Удалить выбранный элемент и его связанные кабели после подтверждения",
    "allocations": "Сравнить размещённое оборудование с выбранной конфигурацией",
    "auto_wire": "Предложить недостающие LAN и/или силовые связи, не меняя существующие",
    "visualization": "Просмотр 3D, сравнение этажей и экспорт SVG без изменения плана",
    "engineering": "Рассчитать смету, кабельный журнал, топологию, ИБП, климат, свет и проверки",
    "fit": "Показать весь выбранный этаж",
    "save_draft": "Сохранить текущий черновик как план сессии",
    "empty": "Создать пустой план отдельно от количественной сметы",
}
STANDARD_ICONS = {"floor_add":"SP_FileDialogNewFolder", "floor_edit":"SP_FileDialogDetailedView",
    "floor_delete":"SP_TrashIcon", "room_add":"SP_FileDialogNewFolder", "object_add":"SP_FileIcon",
    "edit":"SP_FileDialogDetailedView", "duplicate":"SP_FileDialogListView", "delete":"SP_TrashIcon",
    "fit":"SP_TitleBarMaxButton", "save_draft":"SP_DialogSaveButton", "close":"SP_DialogCloseButton",
    "visualization":"SP_ComputerIcon", "engineering":"SP_FileDialogDetailedView", "undo":"SP_ArrowBack", "redo":"SP_ArrowForward"}

STATUS = {"matched": "Согласовано", "unplaced": "Не всё размещено", "overallocated": "Избыток",
          "incompatible": "Несовместимо", "missing": "Нет в выборе", "ambiguous": "Неоднозначно",
          "unavailable": "Выбор недоступен"}


def colors():
    return THEMES[normalize_theme_name(QApplication.instance().property("itCostTheme"))].colors


def pen(color, width=1.0, style=Qt.PenStyle.SolidLine):
    p = QPen(QBrush(QColor(color)), width, style)
    p.setCosmetic(True)
    return p


def rect_m(x, y, w, h):
    return QRectF(x * METRE, y * METRE, w * METRE, h * METRE)


def object_name(item):
    return item.label or OBJECT_SPECS[item.kind].title


def choice(options, value):
    combo = QComboBox()
    for title, data in options:
        combo.addItem(title, data)
        if isinstance(data, str) and (data in OBJECT_SPECS or data in ("door", "window", "lan", "power")):
            combo.setItemIcon(combo.count()-1, icon(data, colors().text))
    i = combo.findData(value)
    if i >= 0:
        combo.setCurrentIndex(i)
    return combo


class FloorView(QGraphicsView):
    selected = Signal(object)
    moved = Signal(object, float, float)
    edited = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setMinimumSize(360, 300)
        self.grid = True
        self.show_lan = True
        self.show_power = True
        self.show_labels = True
        self.rects = {}
        self._drag = None
        self._ghost = None
        self._pan = None

    def drawBackground(self, painter, rect):
        c = colors()
        painter.fillRect(rect, QColor(c.background))
        if not self.grid:
            return
        step = GRID_STEP_M * METRE
        while step * abs(self.transform().m11()) < 8:
            step *= 2
        # Bound work to the visible area rather than total floor dimensions.
        painter.setPen(pen(c.border))
        for i in range(floor(rect.left() / step), ceil(rect.right() / step) + 1):
            painter.drawLine(QPointF(i * step, rect.top()), QPointF(i * step, rect.bottom()))
        for i in range(floor(rect.top() / step), ceil(rect.bottom() / step) + 1):
            painter.drawLine(QPointF(rect.left(), i * step), QPointF(rect.right(), i * step))

    def _mark(self, item, key, z):
        item.setData(0, key)
        item.setZValue(z)
        return item

    def _text(self, text, x, y, color, key, z, max_width=180):
        font = QFont(self.font())
        font.setPixelSize(12)
        short = QFontMetrics(font).elidedText(text, Qt.TextElideMode.ElideRight, max(1, min(600, int(max_width))))
        item = self.scene().addSimpleText(short, font)
        item.setBrush(QBrush(QColor(color)))
        item.setPos(x, y)
        item.setToolTip(text)
        return self._mark(item, key, z)

    def render(self, plan, floor_id, selected_key):
        self._drag = self._ghost = None
        scene = self.scene()
        scene.clear()
        self.rects.clear()
        c = colors()
        rooms = [r for r in plan.rooms if r.floor_id == floor_id]
        locations = plan.object_locations()
        floor_names = {f.id: f.name for f in plan.floors}
        positions = coordinates(plan)
        for room in rooms:
            key = ("room", room.id)
            rect = rect_m(room.x_m, room.y_m, room.width_m, room.length_m)
            self.rects[key] = rect
            fill = QColor(c.surface_alt if room.server_room else c.surface)
            fill.setAlpha(145)  # Keep the coordinate grid visible through the room fill.
            item = scene.addRect(rect, pen(c.accent if key == selected_key else c.text_muted,
                                           3 if key == selected_key else 1.5), QBrush(fill))
            self._mark(item, key, 0).setToolTip(f"{room.name}\n{room.width_m:g} × {room.length_m:g} × {room.height_m:g} м")
            label = f"{room.name} · {room.width_m:g}×{room.length_m:g} м"
            if room.declared is not None:
                label += " · количества"
            self._text(label, rect.x() + 4, rect.y() + 3, c.text, key, 4, rect.width() - 8)
            for opening in room.openings:
                key_o = ("opening", opening.id)
                (x1, y1), (x2, y2) = opening_points(room, opening)
                style = Qt.PenStyle.DashLine if opening.kind == "door" else Qt.PenStyle.SolidLine
                if key_o == selected_key:
                    color, width = c.accent_hover, 7
                else:
                    color, width = (c.text_muted, 5) if opening.kind == "door" else (c.accent, 5)
                line = scene.addLine(x1 * METRE, y1 * METRE, x2 * METRE, y2 * METRE, pen(color, width, style))
                self._mark(line, key_o, 5).setToolTip(f"{dict((v,k) for k,v in OPENINGS)[opening.kind]} · {opening.width_m:g} м")
        # Orthogonal XY projection of the estimate; cross-floor stubs are not physical routes.
        for cable in plan.cables:
            if not (self.show_lan if cable.kind == "lan" else self.show_power) and ("cable", cable.id) != selected_key:
                continue
            r1, o1 = locations[cable.from_id]
            r2, o2 = locations[cable.to_id]
            if floor_id not in (r1.floor_id, r2.floor_id):
                continue
            if r1.floor_id != floor_id:
                r1, o1, r2, o2 = r2, o2, r1, o1
            x1, y1 = (r1.x_m + o1.x_m) * METRE, (r1.y_m + o1.y_m) * METRE
            same = r2.floor_id == floor_id
            x2, y2 = ((r2.x_m + o2.x_m) * METRE, (r2.y_m + o2.y_m) * METRE) if same else (x1 + 36, y1 - 36)
            key = ("cable", cable.id)
            color = c.accent if cable.kind == "lan" else c.text_muted
            style = Qt.PenStyle.DashLine if cable.kind == "lan" else Qt.PenStyle.DotLine
            tooltip = (f"{'LAN' if cable.kind == 'lan' else 'Питание'} · {object_name(o1)} ↔ {object_name(o2)}"
                       f"\nОценка длины: {length_m(positions[cable.from_id], positions[cable.to_id]):g} м (с запасом)")
            points = ((x1, y1, x2, y1), (x2, y1, x2, y2)) if same else ((x1,y1,x2,y2),)
            for ax,ay,bx,by in points:
                if (ax,ay) != (bx,by):
                    line = scene.addLine(ax,ay,bx,by,pen(color, 3 if key == selected_key else 1.5, style))
                    self._mark(line,key,2).setToolTip(tooltip)
            if not same:
                self._text(f"→ {floor_names[r2.floor_id]}", x2, y2 - 12, color, key, 4)
        for room in rooms:
            for item in room.objects:
                key = ("object", item.id)
                x0, y0, x1, y1 = item.bounds
                rect = rect_m(room.x_m + x0, room.y_m + y0, x1 - x0, y1 - y0)
                self.rects[key] = rect
                fill = QColor(c.accent if item.hardware else c.text_muted)
                fill.setAlpha(70)
                node = scene.addRect(rect, pen(c.accent if key == selected_key else c.text_muted,
                                               3 if key == selected_key else 1), QBrush(fill))
                self._mark(node, key, 6).setToolTip(f"{object_name(item)}\n{item.x_m:g}; {item.y_m:g} м · {item.rotation}°"
                                                  + (f"\nТО: {item.hardware.name}" if item.hardware else ""))
                # Pictograms distinguish even square footprints; full labels remain in the tree.
                centre = rect.center()
                show_label = self.show_labels and rect.height() >= 34 and rect.width() >= 45
                size = max(1., min(30., rect.width()-4, rect.height()-(17 if show_label else 4)))
                symbol = scene.addPixmap(pictogram(item.kind, c.text))
                symbol.setScale(size / 48.)
                symbol.setPos(centre.x()-size/2, rect.y()+2 if show_label else centre.y()-size/2)
                self._mark(symbol,key,7).setToolTip(node.toolTip())
                # Small orientation mark on the corresponding edge, not over the icon.
                if item.rotation in (0,180):
                    y = rect.top() if item.rotation == 0 else rect.bottom()
                    tick = (centre.x()-min(5.,rect.width()/4), y, centre.x()+min(5.,rect.width()/4), y)
                else:
                    x = rect.right() if item.rotation == 90 else rect.left()
                    tick = (x,centre.y()-min(5.,rect.height()/4),x,centre.y()+min(5.,rect.height()/4))
                self._mark(scene.addLine(*tick,pen(c.accent,2)),key,8).setToolTip(node.toolTip())
                if show_label:
                    self._text(object_name(item), rect.x()+2, rect.bottom()-15, c.text, key, 8, max(rect.width()-4,1))
        bounds = scene.itemsBoundingRect()
        if not rooms:
            bounds = rect_m(0, 0, 5, 4)
        scene.setSceneRect(bounds.adjusted(-METRE/2, -METRE/2, METRE/2, METRE/2))
        self.viewport().update()

    def fit_plan(self):
        self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def wheelEvent(self, event):
        factor = 1.2 if event.angleDelta().y() > 0 else 1 / 1.2
        scale = abs(self.transform().m11())
        if (factor > 1 and scale < 12) or (factor < 1 and scale > .005):
            self.scale(factor, factor)
        event.accept()

    def _key_at(self, pos):
        item = self.itemAt(pos)
        key = item.data(0) if item else None
        return tuple(key) if key else None

    def mousePressEvent(self, event):
        pos = event.position().toPoint()
        if event.button() == Qt.MouseButton.MiddleButton:
            self._pan = pos
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        key = self._key_at(pos)
        self.selected.emit(key)
        if key in self.rects:
            self._drag = (key, self.mapToScene(pos), pos, self.rects[key])
        event.accept()

    def mouseMoveEvent(self, event):
        pos = event.position().toPoint()
        if self._pan is not None:
            delta = pos - self._pan
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            self._pan = pos
            return
        if self._drag is not None:
            _, start, screen_start, rect = self._drag
            if (pos - screen_start).manhattanLength() >= QApplication.startDragDistance():
                if self._ghost is None:
                    self._ghost = self.scene().addRect(rect, pen(colors().accent, 2, Qt.PenStyle.DashLine))
                    self._ghost.setZValue(100)
                self._ghost.setPos(self.mapToScene(pos) - start)
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._pan is not None and event.button() == Qt.MouseButton.MiddleButton:
            self._pan = None
            self.unsetCursor()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            drag, self._drag = self._drag, None
            ghost, self._ghost = self._ghost, None
            if ghost is not None:
                self.scene().removeItem(ghost)
            if drag is not None:
                key, start, screen_start, _ = drag
                pos = event.position().toPoint()
                if (pos - screen_start).manhattanLength() >= QApplication.startDragDistance():
                    delta = self.mapToScene(pos) - start
                    self.moved.emit(key, delta.x() / METRE, delta.y() / METRE)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        key = self._key_at(event.position().toPoint())
        if key:
            self.edited.emit(key)
        event.accept()


class EditForm(QDialog):
    """Keep the dialog open on invalid input; never truncate imported coordinates."""
    def __init__(self, title, parent):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(420)
        self.layout_ = QFormLayout(self)

    def line(self, title, value):
        field = QLineEdit(str(value))
        self.layout_.addRow(title, field)
        return field

    def combo(self, title, options, value):
        field = choice(options, value)
        self.layout_.addRow(title, field)
        return field

    def check(self, title, value):
        field = QCheckBox()
        field.setChecked(value)
        self.layout_.addRow(title, field)
        return field

    def run(self, action):
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        self.layout_.addRow(buttons)
        def save():
            try:
                action()
            except Exception as exc:
                QMessageBox.warning(self, "Редактор плана", str(exc))
                return
            self.accept()
        buttons.accepted.connect(save)
        buttons.rejected.connect(self.reject)
        return self.exec() == QDialog.DialogCode.Accepted


def number(field):
    return float(field.text().strip().replace(",", "."))


class SpatialPlanDialog(QDialog):
    def __init__(self, presenter, parent=None):
        super().__init__(parent)
        self.editor = SpatialEditor(presenter)
        self.setWindowTitle("План помещений · 2D")
        self.resize(1160, 760)
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self.setSizeGripEnabled(True)
        self._key = None
        self._tree_items = {}
        self._buttons = {}
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        row.addWidget(QLabel("Этаж"))
        self.floors = QComboBox()
        row.addWidget(self.floors, 1)
        self._button(row, "floor_add", "+ Этаж", self.add_floor)
        self._button(row, "floor_edit", "Свойства этажа", self.edit_floor)
        self._button(row, "floor_delete", "Удалить этаж", self.delete_floor).setProperty("role", "danger")
        self.grid = QCheckBox("Привязка 0,25 м")
        self.grid.setToolTip("Показывать сетку и привязывать новые координаты к шагу 0,25 м")
        self.grid.setChecked(True)
        self.grid.toggled.connect(self._grid_changed)
        row.addWidget(self.grid)
        self._button(row, "fit", "Весь этаж", lambda: self.view.fit_plan())
        layout.addLayout(row)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.view = FloorView()
        splitter.addWidget(self.view)
        sidebar = QWidget()
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(0, 0, 0, 0)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Элементы этажа"])
        self.tree.setMinimumWidth(220)
        side.addWidget(self.tree, 1)
        side.addWidget(QLabel("Создание элементов"))
        actions = QGridLayout()
        edits = QGridLayout()
        for i, (key, text, fn) in enumerate((
            ("room_add", "+ Помещение", self.add_room), ("object_add", "+ Объект", self.add_object),
            ("opening_add", "+ Дверь / окно", self.add_opening), ("cable_add", "+ Соединение", self.add_cable),
            ("edit", "Свойства", self.edit_selected), ("duplicate", "Дублировать", self.duplicate_object),
            ("rotate", "Поворот 90°", self.rotate_object), ("binding", "Привязать ТО / ПО…", self.bind_object),
            ("detail", "Детализировать…", self.detail_room), ("delete", "Удалить", self.delete_selected),
        )):
            button = QPushButton(text)
            self._decorate(button, key)
            if key == "delete":
                button.setProperty("role", "danger")
            button.clicked.connect(fn)
            self._buttons[key] = button
            if i < 4:
                actions.addWidget(button, i // 2, i % 2)
            else:
                edits.addWidget(button, (i-4) // 2, (i-4) % 2)
        side.addLayout(actions)
        side.addWidget(QLabel("Выбранный элемент"))
        side.addLayout(edits)
        side.addWidget(QLabel("Анализ всего плана"))
        self._button(side, "auto_wire", "Автосоединения…", self.auto_wire)
        self._button(side, "engineering", "Инженерный анализ…", self.engineering).setProperty("role", "primary")
        self._button(side, "visualization", "3D / сравнение / SVG…", self.visualization)
        self._button(side, "allocations", "Сверка с выбором Hybrid…", self.allocations)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setTextFormat(Qt.TextFormat.PlainText)
        self.info.setObjectName("mutedText")
        side.addWidget(self.info)
        splitter.addWidget(sidebar)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([850, 300])
        layout.addWidget(splitter, 1)
        legend_row = QHBoxLayout()
        for attr, text, tip in (("show_lan", "LAN — штрих", "Показать сетевые линии"),
                                ("show_power", "Питание — точки", "Показать силовые линии"),
                                ("show_labels", "Подписи объектов", "Показать названия на крупных объектах")):
            check = QCheckBox(text)
            check.setChecked(True)
            check.setToolTip(tip)
            check.toggled.connect(lambda value, a=attr: self._visibility(a,value))
            legend_row.addWidget(check)
        legend_row.addStretch(1)
        layout.addLayout(legend_row)
        legend = QLabel("ЛКМ — выбрать / переместить · двойной щелчок — свойства · колесо — масштаб · средняя кнопка — панорама. "
                        "Окна — сплошной синий отрезок, двери — толстый штрих. Малые объекты подписаны в дереве.")
        legend.setWordWrap(True)
        legend.setObjectName("mutedText")
        layout.addWidget(legend)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.status)
        row2 = QHBoxLayout()
        self._button(row2, "save_draft", "Сохранить черновик", self.save_draft)
        self._button(row2, "empty", "Пустой план", self.empty_plan)
        self._button(row2, "undo", "Отмена плана", lambda: self.history(False))
        self._button(row2, "redo", "Повтор плана", lambda: self.history(True))
        self.undo_shortcut = QShortcut(QKeySequence("Ctrl+Alt+Z"), self)
        self.redo_shortcut = QShortcut(QKeySequence("Ctrl+Alt+Y"), self)
        self.undo_shortcut.activated.connect(lambda: self.history(False))
        self.redo_shortcut.activated.connect(lambda: self.history(True))
        row2.addStretch(1)
        self._button(row2, "close", "Закрыть", self.accept)
        layout.addLayout(row2)
        self.view.setToolTip("ЛКМ: выбор и перенос объекта/комнаты; двойной щелчок: свойства; колесо: масштаб; средняя кнопка: панорама. Длина кабеля — ортогональная оценка, не реальная трасса.")
        self.floors.currentIndexChanged.connect(self._floor_changed)
        self.tree.currentItemChanged.connect(self._tree_changed)
        self.tree.itemDoubleClicked.connect(lambda _item, _column: self.edit_selected())
        self.view.selected.connect(self.select_key)
        self.view.moved.connect(self.drag)
        self.view.edited.connect(self._edit_key)
        self.refresh()
        QTimer.singleShot(0, self.view.fit_plan)

    @property
    def plan(self):
        return self.editor.plan

    def _decorate(self, button, key):
        if key in STANDARD_ICONS:
            button.setIcon(self.style().standardIcon(getattr(QStyle.StandardPixmap, STANDARD_ICONS[key])))
        elif key in {"opening_add", "cable_add", "auto_wire", "rotate", "binding", "detail"}:
            glyph = {"opening_add":"door", "rotate":"rotate", "binding":"binding", "detail":"room"}.get(key,"lan")
            button.setIcon(icon(glyph, colors().text))
        button.setToolTip(ACTION_HINTS.get(key, button.text()))
        button.setAccessibleName(button.text())

    def _visibility(self, attr, value):
        setattr(self.view, attr, value)
        self._render()

    def _button(self, layout, key, text, callback):
        button = QPushButton(text)
        self._decorate(button, key)
        button.clicked.connect(callback)
        self._buttons[key] = button
        layout.addWidget(button)
        return button

    def floor_id(self):
        return self.floors.currentData()

    def _tree_item(self, parent, key, text, tooltip="", glyph=None):
        item = QTreeWidgetItem(parent, [text])
        if key:
            item.setData(0, Qt.ItemDataRole.UserRole, key)
            self._tree_items[key] = item
        if glyph:
            item.setIcon(0, icon(glyph, colors().text))
        if tooltip:
            item.setToolTip(0, tooltip)
        return item

    def refresh(self, *, floor_id=None, key=None, fit=False):
        old_floor = self.floor_id()
        floor_id = floor_id or old_floor
        self._key = key if key is not None else self._key
        self.floors.blockSignals(True)
        self.floors.clear()
        for f in sorted(self.plan.floors, key=lambda x: (x.level, x.elevation_m, x.name)):
            self.floors.addItem(f"{f.name} ({f.level}; {f.elevation_m:g} м)", f.id)
        index = self.floors.findData(floor_id)
        if index >= 0:
            self.floors.setCurrentIndex(index)
        self.floors.blockSignals(False)
        self._rebuild_tree()
        self._render()
        if fit or old_floor != self.floor_id():
            self.view.fit_plan()

    def _rebuild_tree(self):
        self.tree.blockSignals(True)
        self.tree.clear()
        self._tree_items = {}
        floor_id = self.floor_id()
        for room in self.plan.rooms:
            if room.floor_id != floor_id:
                continue
            title = room.name + (" [количества]" if room.declared is not None else "")
            parent = self._tree_item(self.tree, ("room", room.id), title, glyph="room")
            for item in room.objects:
                self._tree_item(parent, ("object", item.id), object_name(item),
                                f"{OBJECT_SPECS[item.kind].title} · " + (item.hardware.name if item.hardware else "Без привязки ТО"), glyph=item.kind)
            for opening in room.openings:
                self._tree_item(parent, ("opening", opening.id), f"{'Дверь' if opening.kind == 'door' else 'Окно'} · {WALL_NAMES[opening.wall]}", glyph=opening.kind)
        locations = self.plan.object_locations()
        group = self._tree_item(self.tree, None, "Соединения")
        for cable in self.plan.cables:
            r1, o1 = locations[cable.from_id]
            r2, o2 = locations[cable.to_id]
            if floor_id in (r1.floor_id, r2.floor_id):
                text = f"{'LAN' if cable.kind == 'lan' else 'Питание'}: {object_name(o1)} → {object_name(o2)}"
                self._tree_item(group, ("cable", cable.id), text, text, glyph=cable.kind)
        self.tree.expandAll()
        if self._key not in self._tree_items:
            self._key = next((k for k in self._tree_items if k[0] == "room"), None)
        if self._key is not None:
            self.tree.setCurrentItem(self._tree_items[self._key])
        self.tree.blockSignals(False)

    def _floor_changed(self):
        self._key = None
        self._rebuild_tree()
        self._render()
        self.view.fit_plan()

    def _tree_changed(self, current, _previous):
        key = current.data(0, Qt.ItemDataRole.UserRole) if current else None
        self._key = tuple(key) if key else None
        self._render()

    def select_key(self, key):
        self._key = tuple(key) if key else None
        self.tree.blockSignals(True)
        self.tree.clearSelection()
        if self._key in self._tree_items:
            self.tree.setCurrentItem(self._tree_items[self._key])
        else:
            self.tree.setCurrentItem(None)
        self.tree.blockSignals(False)
        self._render()

    def _grid_changed(self, value):
        self.view.grid = value
        self.view.viewport().update()

    def _room(self):
        if not self._key:
            return None
        kind, ident = self._key
        if kind == "room":
            return room_of(self.plan, ident)
        if kind == "object":
            return self.plan.object_locations()[ident][0]
        if kind == "opening":
            return next(r for r in self.plan.rooms if any(o.id == ident for o in r.openings))
        return None

    def _render(self):
        self.view.render(self.plan, self.floor_id(), self._key)
        kind = self._key[0] if self._key else None
        room = self._room()
        has_floor = self.floor_id() is not None
        enabled = {
            "floor_edit": has_floor, "floor_delete": has_floor, "room_add": has_floor,
            "object_add": room is not None and room.declared is None,
            "opening_add": room is not None and room.declared is None,
            "cable_add": len(self.plan.object_locations()) >= 2,
            "auto_wire": len(self.plan.object_locations()) >= 2,
            "engineering": bool(self.plan.rooms),
            "edit": kind is not None, "delete": kind is not None,
            "duplicate": kind == "object", "rotate": kind == "object", "binding": kind == "object",
            "detail": room is not None and room.declared is not None,
            "save_draft": self.editor.stored is None, "empty": self.editor.stored is None,
        }
        for direction, key, shortcut in ((False, "undo", self.undo_shortcut), (True, "redo", self.redo_shortcut)):
            entry = self.editor.history_target(redo=direction)
            enabled[key] = self.editor.is_plan_action(entry)
            self._buttons[key].setToolTip((entry if enabled[key] else f"Следующее действие вне редактора: {entry}") if entry else "Нет действий")
            shortcut.setEnabled(enabled[key])
        for key, value in enabled.items():
            self._buttons[key].setEnabled(value)
        self.info.setText(self._selection_text(room))
        count = len(self.plan.rooms)
        mode = "Черновик; первая правка сохранит план" if self.editor.stored is None else "Изменения сохраняются сразу"
        self.status.setText(f"{mode} · {len(self.plan.floors)} эт. · {count} пом. · {len(self.plan.cables)} связей. "
                            "Инженерная смета доступна отдельно; в CAPEX/TCO не перенесена.")

    def _selection_text(self, room):
        if self._key and self._key[0] == "cable":
            c = next(c for c in self.plan.cables if c.id == self._key[1])
            loc = self.plan.object_locations()
            pos = coordinates(self.plan)
            return (f"{'LAN' if c.kind == 'lan' else 'Питание'}: {object_name(loc[c.from_id][1])} ↔ {object_name(loc[c.to_id][1])}"
                    f"\nПорты: {c.from_port or 'не задан'} / {c.to_port or 'не задан'} · {length_m(pos[c.from_id],pos[c.to_id]):g} м (оценка)")
        if room is None:
            return "Выберите помещение для добавления объектов. Чтобы начать с нуля, создайте этаж и помещение."
        if room.declared is not None:
            d = room.declared
            return (f"{room.name}: ПК {d.workstations}, МФУ {d.printers}, серверы {d.servers}, "
                    f"сеть {d.network_devices}, Wi-Fi {d.wifi_points}. Координаты не заданы. Нажмите «Детализировать…», чтобы разместить оборудование.")
        if self._key and self._key[0] == "object":
            _, item = self.plan.object_locations()[self._key[1]]
            return f"{object_name(item)} · {item.x_m:g}; {item.y_m:g} м · {item.rotation}°\nТО: {item.hardware.name if item.hardware else '—'}\nПО: {', '.join(r.name for r in item.software) or '—'}"
        if self._key and self._key[0] == "opening":
            o = next(o for o in room.openings if o.id == self._key[1])
            return f"{room.name} · {'Дверь' if o.kind == 'door' else 'Окно'} · {WALL_NAMES[o.wall]} стена · {o.width_m:g} м"
        return f"{room.name} · {room.area:g} м² · объектов: {len(room.objects)}"

    def _commit(self, plan, label, *, floor_id=None, key=None, checkpoint=False, fit=False):
        self.editor.commit(plan, label, checkpoint=checkpoint)
        self.refresh(floor_id=floor_id, key=key, fit=fit)

    def _safe(self, fn):
        try:
            fn()
        except Exception as exc:
            QMessageBox.warning(self, "Редактор плана", str(exc))

    def _confirm(self, text):
        return QMessageBox.question(self, "Подтверждение", text,
                                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                    QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes

    def save_draft(self):
        self._safe(lambda: self._commit(self.plan, "создание черновика"))

    def empty_plan(self):
        if self._confirm("Начать пустой план? Количественная смета сохранится отдельно."):
            self._safe(lambda: self._commit(SpatialPlan(), "пустой план", fit=True))

    def history(self, redo):
        def apply():
            if self.editor.history(redo=redo):
                self.refresh(fit=True)
        self._safe(apply)

    def add_floor(self):
        self._floor_form(self.editor.new_floor())

    def edit_floor(self):
        if self.floor_id():
            self._floor_form(next(f for f in self.plan.floors if f.id == self.floor_id()))

    def _floor_form(self, item):
        form = EditForm("Этаж", self)
        name = form.line("Имя", item.name)
        level = form.line("Номер", item.level)
        elevation = form.line("Высотная отметка, м", item.elevation_m)
        form.run(lambda: self._commit(self.plan.with_floor(replace(item, name=name.text().strip(),
                      level=int(level.text()), elevation_m=number(elevation))), "этаж", floor_id=item.id, fit=True))

    def delete_floor(self):
        if not self.floor_id():
            return
        if any(r.floor_id == self.floor_id() for r in self.plan.rooms):
            QMessageBox.information(self, "Этаж", "Сначала перенесите или удалите помещения этажа.")
        elif self._confirm("Удалить пустой этаж?"):
            self._safe(lambda: self._commit(self.plan.without_floor(self.floor_id()), "удаление этажа", fit=True))

    def add_room(self):
        if self.floor_id():
            self._room_form(self.editor.new_room(self.floor_id()))

    def _room_form(self, room):
        form = EditForm("Помещение", self)
        target = form.combo("Этаж", [(f.name, f.id) for f in self.plan.floors], room.floor_id)
        name = form.line("Название", room.name)
        fields = {k: form.line(title, getattr(room, k)) for k, title in (
            ("x_m", "X на этаже, м"), ("y_m", "Y на этаже, м"), ("width_m", "Ширина, м"),
            ("length_m", "Длина, м"), ("height_m", "Высота, м"))}
        server = form.check("Серверная", room.server_room)
        def save():
            item = replace(room, name=name.text().strip(), floor_id=target.currentData(),
                           server_room=server.isChecked(), **{k: number(v) for k, v in fields.items()})
            self._commit(self.plan.with_room(item), "помещение", floor_id=item.floor_id, key=("room", item.id), fit=True)
        form.run(save)

    def detail_room(self):
        room = self._room()
        if room is None or room.declared is None:
            return
        form = EditForm("Детализация помещения", self)
        mode = form.combo("Начальное размещение", [("Условно расставить по количествам", "suggest"),
                          ("Начать без объектов", "empty")], "suggest")
        note = QLabel("Расстановка — черновая, без проверки проходов и реальных габаритов. "
                      "Положение окон из флага не выводится; задайте проёмы вручную. "
                      "Старая количественная смета не изменится. Перед заменой создаётся снимок.")
        note.setWordWrap(True)
        form.layout_.addRow(note)
        def save():
            detail = suggest_detail(room, grid=self.grid.isChecked()) if mode.currentData() == "suggest" else replace(room, declared=None)
            self._commit(self.plan.with_room(detail), "детализация", key=("room", room.id), checkpoint=True)
        form.run(save)

    def add_object(self):
        room = self._room()
        if room is None or room.declared is not None:
            return
        form = EditForm("Новый объект", self)
        kind = form.combo("Вид", [(s.title, k) for k, s in OBJECT_SPECS.items()], "workstation")
        def save():
            item = initial_object(room, kind.currentData(), grid=self.grid.isChecked())
            self._commit(self.plan.with_object(room.id, item), "добавление объекта", key=("object", item.id))
        # Provide explicit placement when a free automatic starting position is unavailable.
        manual = QPushButton("Задать координаты…")
        form.layout_.addRow(manual)
        chosen = []
        def pick_manual():
            chosen.append(kind.currentData())
            form.reject()
        manual.clicked.connect(pick_manual)
        form.run(save)
        if chosen:
            self._object_form(room, SpatialObject(new_id(), chosen[0], room.width_m / 2, room.length_m / 2))

    def _object_form(self, room, item):
        form = EditForm("Объект", self)
        floor_names = {f.id: f.name for f in self.plan.floors}
        target = form.combo("Помещение", [(f"{floor_names[r.floor_id]} / {r.name}", r.id)
                    for r in self.plan.rooms if r.declared is None], room.id)
        kind = form.combo("Вид", [(s.title, k) for k, s in OBJECT_SPECS.items()], item.kind)
        name = form.line("Подпись", item.label)
        x = form.line("X от левой стены, м", item.x_m)
        y = form.line("Y от верхней стены, м", item.y_m)
        angle = form.combo("Поворот", [(f"{v}°", v) for v in (0, 90, 180, 270)], item.rotation)
        def save():
            r = room_of(self.plan, target.currentData())
            new = replace(item, kind=kind.currentData(), label=name.text(), x_m=number(x), y_m=number(y), rotation=angle.currentData())
            self._commit(self.plan.with_object(r.id, new), "свойства объекта", floor_id=r.floor_id, key=("object", item.id))
        form.run(save)

    def duplicate_object(self):
        if not self._key or self._key[0] != "object":
            return
        room, item = self.plan.object_locations()[self._key[1]]
        def apply():
            clone = initial_object(room, item.kind, original=replace(item, hardware=None, software=()), grid=self.grid.isChecked())
            self._commit(self.plan.with_object(room.id, clone), "копирование объекта", key=("object", clone.id))
        self._safe(apply)

    def rotate_object(self):
        if not self._key or self._key[0] != "object":
            return
        room, item = self.plan.object_locations()[self._key[1]]
        def apply():
            rotated = position_object(room, replace(item, rotation=(item.rotation + 90) % 360), item.x_m, item.y_m,
                                      grid=False)
            self._commit(self.plan.with_object(room.id, rotated), "поворот объекта")
        self._safe(apply)

    def add_opening(self):
        room = self._room()
        if room is not None and room.declared is None:
            self._opening_form(room, Opening(new_id(), "door", "bottom", room.width_m / 2, min(.9, room.width_m)))

    def _opening_form(self, room, opening):
        form = EditForm("Проём", self)
        kind = form.combo("Вид", OPENINGS, opening.kind)
        wall = form.combo("Стена", WALLS, opening.wall)
        offset = form.line("Смещение центра, м", opening.offset_m)
        width = form.line("Ширина, м", opening.width_m)
        def save():
            item = replace(opening, kind=kind.currentData(), wall=wall.currentData(), offset_m=number(offset), width_m=number(width))
            items = tuple(o for o in room.openings if o.id != item.id) + (item,)
            # Keep list order when editing existing items (no-op stays a no-op).
            if any(o.id == item.id for o in room.openings):
                items = tuple(item if o.id == item.id else o for o in room.openings)
            self._commit(self.plan.with_room(replace(room, openings=items)), "проём", key=("opening", item.id))
        form.run(save)

    def _endpoint_options(self):
        names = {f.id: f.name for f in self.plan.floors}
        return [(f"{names[r.floor_id]} / {r.name} / {object_name(o)} · {o.id[:6]}", o.id)
                for r in self.plan.rooms for o in r.objects]

    def add_cable(self):
        options = self._endpoint_options()
        if len(options) >= 2:
            start = self._key[1] if self._key and self._key[0] == "object" else options[0][1]
            end = next(ident for _, ident in options if ident != start)
            self._cable_form(Cable(new_id(), "lan", start, end))

    def auto_wire(self):
        form = EditForm("Автоматические соединения", self)
        lan = form.check("Добавить LAN к ближайшим коммутаторам / роутерам", True)
        power = form.check("Добавить питание от розеток / ИБП", True)
        note = QLabel("Существующие линии и порты сохраняются. Новые устройства не создаются. "
                      "Уточните тип общих сетевых устройств (коммутатор или роутер). "
                      "Используются типовые ёмкости портов; препятствия и реальная электрика не моделируются.")
        note.setWordWrap(True)
        form.layout_.addRow(note)
        def save():
            proposed = suggest_connections(self.plan, lan=lan.isChecked(), power=power.isChecked())
            added = proposed.cables[len(self.plan.cables):]
            if not added:
                QMessageBox.information(form, "Автосоединения", "Новых допустимых по условным портам соединений нет. Проверьте инженерные замечания.")
                return
            counts = {k: sum(c.kind == k for c in added) for k in ("lan","power")}
            pos = coordinates(proposed)
            metres = {k: sum(length_m(pos[c.from_id],pos[c.to_id]) for c in added if c.kind == k) for k in counts}
            text = (f"Добавить LAN: {counts['lan']} линий ({metres['lan']:.2f} м); "
                    f"питание: {counts['power']} линий ({metres['power']:.2f} м)?\n"
                    "Существующие связи останутся. Одна операция Undo. После добавления проверьте инженерные замечания.")
            if QMessageBox.question(form,"Автосоединения",text,QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                    QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes:
                self._commit(proposed,"автосоединения")
        form.run(save)

    def visualization(self):
        from ui_qt.dialogs.spatial_visualization_dialog import SpatialVisualizationDialog
        def show():
            self.editor.check_session()
            SpatialVisualizationDialog(self.plan, self.floor_id(), self).exec()
        self._safe(show)

    def engineering(self):
        from ui_qt.dialogs.spatial_engineering_dialog import SpatialEngineeringDialog
        def show():
            self.editor.check_session()
            result = self.editor.presenter.spatial_engineering(self.plan)
            dialog = SpatialEngineeringDialog(result,self)
            dialog.exec()
            key = dialog.target
            if not key:
                return
            kind, ident = key
            if kind == "cable":
                cable = next(c for c in self.plan.cables if c.id == ident)
                room = self.plan.object_locations()[cable.from_id][0]
            elif kind == "object":
                room = self.plan.object_locations()[ident][0]
            elif kind == "room":
                room = room_of(self.plan, ident)
            else:
                room = next(r for r in self.plan.rooms if any(o.id == ident for o in r.openings))
            self.refresh(floor_id=room.floor_id,key=key,fit=True)
        self._safe(show)

    def _cable_form(self, cable):
        form = EditForm("Соединение", self)
        kind = form.combo("Тип", CABLES, cable.kind)
        options = self._endpoint_options()
        a = form.combo("От объекта", options, cable.from_id)
        b = form.combo("К объекту", options, cable.to_id)
        p1 = form.line("Порт первого объекта", cable.from_port)
        p2 = form.line("Порт второго объекта", cable.to_port)
        p1.setPlaceholderText("Например: 1 / OUT-1")
        p2.setPlaceholderText("Например: 2 / IN-1")
        note = QLabel("LAN и питание различаются типом. Пустой порт означает неизвестный номер. Инженерный анализ проверит совместимость.")
        note.setWordWrap(True)
        form.layout_.addRow(note)
        def save():
            item = replace(cable, kind=kind.currentData(), from_id=a.currentData(), to_id=b.currentData(),
                           from_port=p1.text().strip(), to_port=p2.text().strip())
            room, _ = self.plan.object_locations()[item.from_id]
            self._commit(self.plan.with_cable(item), "соединение", floor_id=room.floor_id, key=("cable", item.id))
        form.run(save)

    def bind_object(self):
        if not self._key or self._key[0] != "object":
            return
        room, item = self.plan.object_locations()[self._key[1]]
        inventory = self.editor.presenter.spatial_inventory()
        hardware = [c for c in inventory.components if c.ref.scope == "technical" and item.kind in c.allowed_kinds]
        software = [c for c in inventory.components if c.ref.scope == "software"]
        hw_refs = [None] + [c.ref for c in hardware]
        hw_options = [("Без привязки", 0)] + [(f"{c.ref.name} [{c.ref.category}/{c.ref.component_id}] · {c.quantity:g} шт.", i+1) for i, c in enumerate(hardware)]
        if item.hardware is not None and item.hardware not in hw_refs:
            hw_options.append((f"{item.hardware.name} [прежняя связь]", len(hw_refs)))
            hw_refs.append(item.hardware)
        form = EditForm("Привязки Hybrid", self)
        hw = form.combo("ТО", hw_options, hw_refs.index(item.hardware))
        list_ = QListWidget()
        refs = [c.ref for c in software]
        refs.extend(ref for ref in item.software if ref not in refs)
        current = {c.ref for c in software}
        for ref in refs:
            row = QListWidgetItem(f"{ref.name} [{ref.category}/{ref.component_id}]" + (" [прежняя связь]" if ref not in current else ""), list_)
            row.setFlags(row.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            row.setCheckState(Qt.CheckState.Checked if ref in item.software else Qt.CheckState.Unchecked)
        form.layout_.addRow("ПО (назначения)", list_)
        note = QLabel("Привязки относятся к текущему Hybrid. ПО — назначения, не проверка лицензий.")
        note.setWordWrap(True)
        form.layout_.addRow(note)
        def save():
            checked = {r for i, r in enumerate(refs) if list_.item(i).checkState() == Qt.CheckState.Checked}
            # Preserve ordering of unchanged refs; selecting nothing new is a no-op.
            ordered = tuple(r for r in item.software if r in checked) + tuple(r for r in refs if r in checked and r not in item.software)
            obj = replace(item, hardware=hw_refs[hw.currentData()], software=ordered)
            self._commit(self.plan.with_object(room.id, obj), "привязки ТО/ПО")
        form.run(save)

    def allocations(self):
        def show():
            inv = self.editor.presenter.spatial_inventory()
            allocations = self.editor.presenter.spatial_allocations(self.plan)
            dialog = QDialog(self)
            dialog.setWindowTitle("Сверка с выбранной конфигурацией")
            dialog.resize(690, 480)
            layout = QVBoxLayout(dialog)
            text = QPlainTextEdit()
            text.setReadOnly(True)
            lines = ["ТО: размещено / выбрано. ПО: назначения, без проверки лицензий.", ""]
            for a in allocations:
                qty = f"{a.selected_quantity:g}" if a.selected_quantity is not None else "—"
                if a.ref.scope == "software":
                    detail = f"назначений {a.placed}; выбрано {qty}"
                    status = "Есть назначения" if a.status == "matched" else "Нет назначений" if a.status == "unplaced" else STATUS[a.status]
                else:
                    detail = f"{a.placed} / {qty}"
                    status = STATUS[a.status]
                lines.append(f"{'ТО' if a.ref.scope == 'technical' else 'ПО'} · {a.ref.name} [{a.ref.category}/{a.ref.component_id}]\n  {detail} · {status}")
            if inv.unavailable_scopes:
                lines += ["", "Нет актуального Hybrid: " + ", ".join("ТО" if s == "technical" else "ПО" for s in inv.unavailable_scopes)]
            lines.extend(inv.issues)
            text.setPlainText("\n".join(lines))
            layout.addWidget(text)
            btn = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
            btn.rejected.connect(dialog.reject)
            layout.addWidget(btn)
            dialog.exec()
        self._safe(show)

    def _edit_key(self, key):
        self.select_key(key)
        self.edit_selected()

    def edit_selected(self):
        if not self._key:
            return
        kind, ident = self._key
        if kind == "room":
            self._room_form(room_of(self.plan, ident))
        elif kind == "object":
            self._object_form(*self.plan.object_locations()[ident])
        elif kind == "opening":
            room = self._room()
            self._opening_form(room, next(o for o in room.openings if o.id == ident))
        elif kind == "cable":
            self._cable_form(next(c for c in self.plan.cables if c.id == ident))

    def delete_selected(self):
        if not self._key:
            return
        kind, ident = self._key
        room = self._room()
        ids = {ident} if kind == "object" else {o.id for o in room.objects} if kind == "room" else set()
        count = sum(c.from_id in ids or c.to_id in ids for c in self.plan.cables)
        text = f"Удалить элемент? Связанных кабелей будет удалено: {count}. Действие обратимо."
        if not self._confirm(text):
            return
        def apply():
            if kind == "object":
                new = self.plan.without_object(ident)
            elif kind == "room":
                new = self.plan.without_room(ident)
            elif kind == "cable":
                new = self.plan.without_cable(ident)
            else:
                new = self.plan.with_room(replace(room, openings=tuple(o for o in room.openings if o.id != ident)))
            self._commit(new, "удаление", checkpoint=kind == "room")
        self._safe(apply)

    def drag(self, key, dx, dy):
        def apply():
            target = None
            if key[0] == "object":
                room, item = self.plan.object_locations()[key[1]]
                x, y = room.x_m + item.x_m + dx, room.y_m + item.y_m + dy
                # Stay in the source room for ambiguous overlaps; otherwise transfer to
                # the unique destination whose rectangle contains the released centre.
                candidates = [r for r in self.plan.rooms if r.floor_id == room.floor_id and
                              r.x_m <= x <= r.x_m + r.width_m and r.y_m <= y <= r.y_m + r.length_m]
                if len(candidates) == 1:
                    target = candidates[0].id
            self.editor.move(key, dx, dy, grid=self.grid.isChecked(), target_room_id=target)
            self.refresh(key=key)
        self._safe(apply)
