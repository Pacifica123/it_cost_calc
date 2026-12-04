"""Shared 24-unit glyph geometry for Qt, SVG and raster drawings."""
from math import cos, sin, radians


def glyph_paths(kind):
    paths=[]
    def line(x,y,a,b): paths.append(((x,y),(a,b)))
    def rect(x,y,w,h): paths.append(((x,y),(x+w,y),(x+w,y+h),(x,y+h),(x,y)))
    def arc(x,y,w,h,start,span):
        n=max(4,round(abs(span)/12))
        paths.append(tuple((x+w/2+w/2*cos(radians(start+span*i/n)), y+h/2-h/2*sin(radians(start+span*i/n))) for i in range(n+1)))
    def dot(x,y): arc(x-.7,y-.7,1.4,1.4,0,360)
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
            arc(2+i/2,6+i/2,20-i,20-i,45,90)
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
        arc(3,3,18,18,0,360); dot(8,12); dot(16,12); line(12,16,12,18)
    elif kind == 'room':
        line(3,3,21,3); line(21,3,21,21); line(21,21,13,21); line(3,21,7,21); line(3,3,3,21)
        line(7,21,7,15); arc(1,15,12,12,0,90)
    elif kind == 'door':
        line(3,3,3,21); line(3,21,21,21); arc(3,3,18,18,0,90)
    elif kind == 'window':
        rect(3,5,18,14); line(12,5,12,19); line(3,12,21,12)
    elif kind == 'rotate':
        arc(4,4,16,16,30,280); line(20,5,20,11); line(20,5,14,5)
    elif kind == 'binding':
        rect(2,5,11,8); rect(11,11,11,8); line(8,12,16,12)
    elif kind in ('lan','power'):
        rect(2,3,7,7); rect(15,14,7,7); line(9,6,18,6); line(18,6,18,14)
        if kind == 'power': line(5,10,5,17); line(5,17,15,17)
    else:
        rect(4,4,16,16)
    return tuple(paths)
