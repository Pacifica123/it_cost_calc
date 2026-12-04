"""Theme-aware vector pictograms, shared by plan, tree and exports."""
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF

from shared.spatial_glyphs import glyph_paths


def pictogram(kind, color, size=48):
    pix = QPixmap(size, size)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.scale(size / 24, size / 24)
    stroke = QPen(QColor(color), 1.65)
    stroke.setCapStyle(Qt.PenCapStyle.RoundCap)
    stroke.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(stroke)
    for path in glyph_paths(kind):
        p.drawPolyline(QPolygonF([QPointF(x,y) for x,y in path]))
    p.end()
    return pix


def icon(kind, color):
    return QIcon(pictogram(kind, color))
