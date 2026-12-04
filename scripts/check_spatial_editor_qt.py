"""Optional real Qt smoke test, outside the dependency-independent devctl gate.

Run: python -B scripts/check_spatial_editor_qt.py
Uses offscreen rendering and an isolated temporary database. No user files.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from domain.planning.spatial import Cable, Floor, OBJECT_SPECS, Opening, SpatialObject, SpatialPlan, SpatialRoom
from ui_qt.dialogs.spatial_plan_dialog import METRE, SpatialPlanDialog
from ui_qt.dialogs.spatial_engineering_dialog import SpatialEngineeringDialog
from ui_qt.dialogs.spatial_visualization_dialog import SpatialVisualizationDialog
from ui_qt.design.spatial_icons import pictogram
from ui_qt.design.theme_manager import ThemeManager
from ui_qt.presenters.app_presenter import QtAppPresenter
from ui_qt.presenters.rooms_presenter import RoomsPresenter


def main():
    qt = QApplication.instance() or QApplication([])
    ThemeManager().apply_to_application(qt, "light")
    with TemporaryDirectory() as tmp:
        app = QtAppPresenter(repo_root=tmp)
        presenter = RoomsPresenter(app)
        plan = SpatialPlan((Floor("f1", "Этаж 1", 1), Floor("f2", "Этаж 2", 2, 3.)), (
            SpatialRoom("r1", "f1", "Офис", 5, 4,
                        objects=(SpatialObject("pc", "workstation", 1, 1),),
                        openings=(Opening("w", "window", "top", 2, 1.2),)),
            SpatialRoom("r2", "f2", "Серверная", 4, 4,
                        objects=(SpatialObject("sw", "switch", 1, 1),)),
        ), (Cable("c", "lan", "pc", "sw"),))
        presenter.save_spatial_plan(plan)
        revision = app.active_session().revision
        dialog = SpatialPlanDialog(presenter)
        dialog.show()
        qt.processEvents()
        dialog.view.fit_plan()
        qt.processEvents()
        assert dialog.floors.count() == 2
        assert ("object", "pc") in dialog._tree_items
        assert ("cable", "c") in dialog._tree_items
        assert dialog.view.scene().items()
        assert not dialog._tree_items[("object", "pc")].icon(0).isNull()
        assert all(not pictogram(kind, "#17212f").isNull() for kind in OBJECT_SPECS)
        assert dialog._buttons["auto_wire"].toolTip() and dialog._buttons["engineering"].isEnabled()
        dialog._visibility("show_lan",False)
        assert not any(tuple(item.data(0) or ()) == ("cable","c") for item in dialog.view.scene().items())
        dialog._visibility("show_lan",True)
        assert any(tuple(item.data(0) or ()) == ("cable","c") for item in dialog.view.scene().items())
        report = SpatialEngineeringDialog(presenter.spatial_engineering(dialog.plan),dialog)
        assert report.tabs.count()==7
        assert report.tabs.widget(1).rowCount()==1
        report.tabs.widget(1).cellDoubleClicked.emit(0,0)
        assert report.target==("cable","c")
        report.close()
        viz = SpatialVisualizationDialog(dialog.plan, "f1", dialog)
        viz.show()
        qt.processEvents()
        assert viz.canvas.renderer().isValid()
        first = viz.drawing
        viz.angle.setValue(95)
        assert viz.drawing != first and viz.canvas.renderer().isValid()
        viz.floors.setCurrentIndex(0)
        assert viz.drawing.spatial and any(e.key == "c" for e in viz.drawing.elements)
        viz.mode.setCurrentIndex(1)
        assert not viz.drawing.spatial and viz.floors.currentData() is not None
        assert viz.comparison.rowCount() == 2
        assert all(canvas.renderer().isValid() for _, canvas in viz.pair)
        viz.close()
        assert app.active_session().revision == revision
        viewport = dialog.view.viewport()
        p = dialog.view.mapFromScene(QPointF(METRE, METRE))
        end = dialog.view.mapFromScene(QPointF(1.75 * METRE, 1.5 * METRE))
        QTest.mousePress(viewport, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, p)
        QTest.mouseMove(viewport, end, 20)
        qt.processEvents()
        assert app.active_session().revision == revision, "Preview wrote to storage"
        QTest.mouseRelease(viewport, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, end)
        qt.processEvents()
        assert app.active_session().revision == revision + 1
        moved = presenter.saved_spatial_plan()
        item = moved.object_locations()["pc"][1]
        assert (item.x_m, item.y_m) == (1.75, 1.5), item
        assert moved.cables == plan.cables
        dialog._buttons["undo"].click()
        assert presenter.saved_spatial_plan() == plan
        dialog._buttons["redo"].click()
        assert presenter.saved_spatial_plan() == moved
        current_revision = app.active_session().revision
        dialog.floors.setCurrentIndex(dialog.floors.findData("f2"))
        qt.processEvents()
        assert ("object", "sw") in dialog._tree_items and ("cable", "c") in dialog._tree_items
        assert app.active_session().revision == current_revision
        ThemeManager().apply_to_application(qt, "dark")
        dialog.refresh(fit=True)
        qt.processEvents()
        dialog.close()
        qt.processEvents()
    print("Spatial editor: render, icons, visibility, engineering tabs, 3D, comparison, drag, persistence, history, floors, theme OK")


if __name__ == "__main__":
    main()
