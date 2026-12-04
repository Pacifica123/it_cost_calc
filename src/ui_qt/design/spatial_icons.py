"""Theme-aware vector pictograms, shared by plan, tree and object picker."""
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap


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
    def line(x,y,a,b):
        p.drawLine(QPointF(x,y), QPointF(a,b))
    def rect(x,y,w,h):
        p.drawRoundedRect(QRectF(x,y,w,h), 1.2, 1.2)
    def dot(x,y):
        p.drawEllipse(QRectF(x-.7,y-.7,1.4,1.4))
    if kind == 'workstation':
        rect(3,3,18,12); line(12,15,12,20); line(7,20,17,20)
    elif kind == 'desk':
        rect(2,5,20,4); line(4,9,4,21); line(20,9,20,21)
    elif kind == 'printer':
        rect(3,8,18,10); rect(7,2,10,6); rect(7,14,10,8); dot(18,11)
    elif kind == 'peripheral':
        rect(5,3,14,18); line(12,3,12,10); line(5,10,19,10)
    elif kind in ('server','rack'):
        rect(5,2,14,20)
        for y in (6,12,18):
            line(7,y,17,y); dot(8,y-2)
        if kind == 'rack':
            line(2,2,2,22); line(22,2,22,22)
    elif kind in ('switch','network_device'):
        rect(2,6,20,12)
        for x in (5,10,15):
            rect(x,10,3,4)
        if kind == 'network_device':
            line(7,3,17,3)
    elif kind == 'router':
        rect(3,10,18,9); line(6,10,6,3); line(18,10,18,3)
        for x in (8,12,16): dot(x,15)
    elif kind == 'wifi':
        for i in (0,4,8):
            p.drawArc(QRectF(2+i/2,6+i/2,20-i,20-i),45*16,90*16)
        dot(12,18)
    elif kind == 'ups':
        rect(3,6,17,12); line(20,10,22,10); line(20,14,22,14)
        line(12,8,8,12); line(8,12,14,12); line(14,12,10,16)
    elif kind == 'aircon':
        rect(2,3,20,11); line(5,10,19,10)
        for x in (6,12,18): line(x,17,x-2,21)
    elif kind == 'lanSocket':
        rect(3,3,18,18); rect(7,7,10,8); line(10,15,10,18); line(14,15,14,18)
    elif kind == 'powerSocket':
        p.drawEllipse(QRectF(3,3,18,18)); dot(8,12); dot(16,12); line(12,16,12,18)
    elif kind == 'room':
        line(3,3,21,3); line(21,3,21,21); line(21,21,13,21); line(3,21,7,21); line(3,3,3,21)
        line(7,21,7,15); p.drawArc(QRectF(1,15,12,12),0,90*16)
    elif kind == 'door':
        line(3,3,3,21); line(3,21,21,21); p.drawArc(QRectF(3,3,18,18),0,90*16)
    elif kind == 'window':
        rect(3,5,18,14); line(12,5,12,19); line(3,12,21,12)
    elif kind == 'rotate':
        p.drawArc(QRectF(4,4,16,16), 30*16, 280*16); line(20,5,20,11); line(20,5,14,5)
    elif kind == 'binding':
        rect(2,5,11,8); rect(11,11,11,8); line(8,12,16,12)
    elif kind in ('lan','power'):
        rect(2,3,7,7); rect(15,14,7,7); line(9,6,18,6); line(18,6,18,14)
        if kind == 'power': line(5,10,5,17); line(5,17,15,17)
    else:
        rect(4,4,16,16)
    p.end()
    return pix


def icon(kind, color):
    return QIcon(pictogram(kind, color))
