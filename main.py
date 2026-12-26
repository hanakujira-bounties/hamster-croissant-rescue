"""Draws a wordless one-panel comic: a tiny hamster hauling a giant croissant
back from the edge of a kitchen counter.  Standard library only."""

import math
import random
import struct
import zlib
from pathlib import Path

W, H = 1024, 768
SS = 2  # supersampling factor


# ---------------------------------------------------------------- raster core
# A "region" is {row: [(x0, x1), ...]} with sorted, non-overlapping spans.
def _merge(spans):
    spans.sort()
    out = [spans[0]]
    for a, b in spans[1:]:
        if a <= out[-1][1]:
            if b > out[-1][1]:
                out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


class Canvas:
    def __init__(self, w, h, scale):
        self.w, self.h, self.k = w * scale, h * scale, scale
        self.ch = [bytearray(self.w * self.h) for _ in range(3)]
        self._lut = {}

    def poly(self, pts):
        """Rasterise a polygon given in logical coordinates."""
        k = self.k
        p = [(x * k, y * k) for x, y in pts]
        rows = {}
        for (x0, y0), (x1, y1) in zip(p, p[1:] + p[:1]):
            if y0 == y1:
                continue
            if y0 > y1:
                x0, y0, x1, y1 = x1, y1, x0, y0
            slope = (x1 - x0) / (y1 - y0)
            for y in range(max(0, math.ceil(y0 - 0.5)), min(self.h, math.ceil(y1 - 0.5))):
                rows.setdefault(y, []).append(x0 + (y + 0.5 - y0) * slope)
        region = {}
        for y, xs in rows.items():
            xs.sort()
            spans = []
            for a, b in zip(xs[::2], xs[1::2]):
                a, b = max(0, round(a)), min(self.w, round(b))
                if b > a:
                    spans.append((a, b))
            if spans:
                region[y] = spans
        return region

    def paint(self, region, color, alpha=1.0):
        """color is an (r,g,b) tuple or a function of logical y."""
        if alpha <= 0:
            return
        fn = color if callable(color) else None
        w = self.w
        for y, spans in region.items():
            if not 0 <= y < self.h:
                continue
            col = fn(y / self.k) if fn else color
            row = y * w
            for c in range(3):
                buf = self.ch[c]
                v = min(255, max(0, int(col[c])))
                if alpha >= 1:
                    for a, b in spans:
                        buf[row + a:row + b] = bytes((v,)) * (b - a)
                else:
                    key = (v, int(alpha * 255))
                    lut = self._lut.get(key)
                    if lut is None:
                        t = key[1] / 255
                        lut = bytes(int(i + (v - i) * t + 0.5) for i in range(256))
                        self._lut[key] = lut
                    for a, b in spans:
                        buf[row + a:row + b] = buf[row + a:row + b].translate(lut)


def union(*regions):
    out = {}
    for r in regions:
        for y, s in r.items():
            out.setdefault(y, []).extend(s)
    return {y: _merge(s) for y, s in out.items()}


def inter(a, b):
    out = {}
    for y in a.keys() & b.keys():
        s = [(max(p, r), min(q, t)) for p, q in a[y] for r, t in b[y] if max(p, r) < min(q, t)]
        if s:
            out[y] = sorted(s)
    return out


def minus(a, b):
    out = {}
    for y, spans in a.items():
        cur = list(spans)
        for r, t in b.get(y, ()):
            nxt = []
            for p, q in cur:
                if t <= p or r >= q:
                    nxt.append((p, q))
                    continue
                if p < r:
                    nxt.append((p, r))
                if t < q:
                    nxt.append((t, q))
            cur = nxt
        if cur:
            out[y] = cur
    return out


def shift(region, dx, dy, k=SS):
    dx, dy = int(dx * k), int(dy * k)
    return {y + dy: [(a + dx, b + dx) for a, b in s] for y, s in region.items()}


# ---------------------------------------------------------------- geometry
def ellipse(cx, cy, rx, ry, ang=0.0, n=72):
    c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    pts = []
    for i in range(n):
        t = 2 * math.pi * i / n
        x, y = rx * math.cos(t), ry * math.sin(t)
        pts.append((cx + x * c - y * s, cy + x * s + y * c))
    return pts


def spline(ctrl, closed=True, steps=14):
    """Catmull-Rom through the control points."""
    n = len(ctrl)
    out = []
    for i in range(n if closed else n - 1):
        if closed:
            p0, p1, p2, p3 = (ctrl[(i + j - 1) % n] for j in range(4))
        else:
            p0, p1 = ctrl[max(i - 1, 0)], ctrl[i]
            p2, p3 = ctrl[i + 1], ctrl[min(i + 2, n - 1)]
        for s in range(steps):
            t = s / steps
            out.append(tuple(
                0.5 * (2 * p1[d] + (p2[d] - p0[d]) * t
                       + (2 * p0[d] - 5 * p1[d] + 4 * p2[d] - p3[d]) * t * t
                       + (3 * p1[d] - p0[d] - 3 * p2[d] + p3[d]) * t ** 3)
                for d in (0, 1)))
    if not closed:
        out.append(ctrl[-1])
    return out


def stroke(cv, pts, width, closed=False, taper=False):
    """Region covering a round-capped thick polyline."""
    if closed:
        pts = pts + pts[:1]
    parts = []
    n = len(pts) - 1
    for i, ((x0, y0), (x1, y1)) in enumerate(zip(pts, pts[1:])):
        r = width / 2
        if taper:
            r *= 0.25 + 0.75 * math.sin(math.pi * (i + 0.5) / n)
        d = math.hypot(x1 - x0, y1 - y0) or 1e-6
        nx, ny = -(y1 - y0) / d * r, (x1 - x0) / d * r
        parts.append(cv.poly([(x0 + nx, y0 + ny), (x1 + nx, y1 + ny),
                              (x1 - nx, y1 - ny), (x0 - nx, y0 - ny)]))
        parts.append(cv.poly(ellipse(x1, y1, r, r, n=12)))
        if i == 0:
            parts.append(cv.poly(ellipse(x0, y0, r, r, n=12)))
    return union(*parts)


def vgrad(*stops):
    def f(y):
        if y <= stops[0][0]:
            return stops[0][1]
        for (y0, c0), (y1, c1) in zip(stops, stops[1:]):
            if y <= y1:
                t = (y - y0) / (y1 - y0)
                return tuple(a + (b - a) * t for a, b in zip(c0, c1))
        return stops[-1][1]
    return f


def glow(cv, cx, cy, rx, ry, color, alpha, layers=12):
    for i in range(layers):
        f = 1 - i / (layers + 1)
        cv.paint(cv.poly(ellipse(cx, cy, rx * f, ry * f)), color, alpha / layers * 1.6)


def rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def rrect(x0, y0, x1, y1, r):
    pts = []
    for cx, cy, a0 in ((x1 - r, y0 + r, -90), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180)):
        for i in range(9):
            a = math.radians(a0 + i * 90 / 8)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


# ---------------------------------------------------------------- background
def blur(buf, w, h, r):
    d = 2 * r + 1
    for length, count, step, stride in ((w, h, 1, w), (h, w, w, 1)):
        for j in range(count):
            line = buf[j * stride: j * stride + length * step: step]
            ext = line[:1] * r + line + line[-1:] * (r + 1)
            acc = sum(ext[:d])
            out = bytearray(length)
            for i in range(length):
                out[i] = acc // d
                acc += ext[i + d] - ext[i]
            buf[j * stride: j * stride + length * step: step] = out


def background():
    """A soft-focus cosy kitchen, drawn small, blurred, then enlarged."""
    b = Canvas(W // 2, H // 2, 1)

    def P(pts, col, a=1.0):
        b.paint(b.poly([(x / 2, y / 2) for x, y in pts]), col, a)

    P(rect(0, 0, W, H), vgrad((0, (236, 176, 122)), (190, (250, 214, 160))))
    # tiled splashback
    for row, y in enumerate(range(318, 560, 62)):
        for x in range(-90 + (row % 2) * 48, W, 96):
            P(rrect(x, y, x + 90, y + 56, 8), (249, 226, 190) if (x // 96 + row) % 3 else (244, 214, 172))
    # window with morning sky
    P(rrect(96, 40, 452, 330, 20), (150, 96, 62))
    P(rect(114, 58, 434, 312), vgrad((29, (158, 208, 232)), (156, (255, 238, 196))))
    P(ellipse(180, 320, 130, 90), (150, 186, 120))
    P(ellipse(370, 330, 150, 80), (126, 168, 104))
    P(ellipse(355, 125, 38, 38), (255, 250, 214))
    P(rect(267, 58, 281, 312), (150, 96, 62))
    P(rect(114, 178, 434, 190), (150, 96, 62))
    # curtains
    for side in (1, -1):
        cx = 274
        P(spline([(cx - side * 205, 28), (cx - side * 105, 34), (cx - side * 140, 140),
                  (cx - side * 172, 232), (cx - side * 130, 330), (cx - side * 215, 340)]), (214, 96, 82))
    P(rect(58, 24, 490, 42), (132, 84, 56))
    P(rrect(80, 326, 468, 350, 8), (170, 112, 72))
    # shelf with jars and a plant
    P(rrect(600, 196, 990, 216, 6), (160, 104, 66))
    for x, wd, ht, col in ((628, 66, 92, (232, 168, 104)), (714, 54, 70, (150, 182, 168)), (786, 60, 108, (206, 120, 96))):
        P(rrect(x, 196 - ht, x + wd, 196, 14), col)
        P(rrect(x + 5, 196 - ht - 14, x + wd - 5, 196 - ht + 4, 5), (130, 86, 60))
    P([(884, 140), (954, 140), (942, 196), (896, 196)], (190, 100, 70))
    for dx, dy, ang in ((-34, -20, 35), (0, -42, 90), (32, -22, -35), (-12, -18, 70), (16, -12, -65)):
        P(ellipse(919 + dx, 140 + dy, 34, 15, ang), (112, 152, 90))
    # hanging lamp
    P(rect(548, 0, 554, 70), (110, 74, 54))
    P(spline([(496, 122), (514, 80), (551, 66), (588, 80), (606, 122), (551, 130)]), (196, 92, 74))
    # sunlight
    for i in range(10):
        r = 300 - i * 26
        P(ellipse(330, 150, r * 1.25, r), (255, 236, 180), 0.035)
    for i in range(8):
        r = 120 - i * 13
        P(ellipse(551, 136, r, r * 0.8), (255, 226, 150), 0.07)
    # the long way down: far floor to the right of the counter
    P(rect(680, 560, W, H), vgrad((280, (132, 88, 72)), (384, (62, 38, 42))))
    ys = [584, 600, 620, 646, 680, 722, 768]
    for j, (y0, y1) in enumerate(zip(ys, ys[1:])):
        for i in range(-12, 12):
            if (i + j) % 2 == 0:
                fx = lambda i, y: 850 + i * (y - 450) * 0.3
                P([(fx(i, y0), y0), (fx(i + 1, y0), y0), (fx(i + 1, y1), y1), (fx(i, y1), y1)], (188, 146, 112), 0.65)
    for r, a in ((1.0, 0.25), (0.75, 0.3), (0.5, 0.3)):
        P(ellipse(900, 738, 100 * r, 24 * r), (30, 14, 20), a)
    P([(680, 640), (772, 640), (828, H), (680, H)], (34, 18, 24), 0.45)
    for buf in b.ch:
        blur(buf, b.w, b.h, 2)
        blur(buf, b.w, b.h, 1)
    return b


def mean(a, b):
    """Byte-wise average of two equal-length rows, computed as big integers."""
    n = len(a)
    x, y = int.from_bytes(a, "little"), int.from_bytes(b, "little")
    half = int.from_bytes(b"\x7f" * n, "little")
    return ((x & y) + (((x ^ y) >> 1) & half)).to_bytes(n, "little")


def difference(a, b):
    """Byte-wise (a - b) mod 256."""
    n = len(a)
    x, y = int.from_bytes(a, "little"), int.from_bytes(b, "little")
    high = int.from_bytes(b"\x80" * n, "little")
    low = high - (high >> 7)
    return (((x | high) - (y & low)) ^ ((x ^ y ^ high) & high)).to_bytes(n, "little")


def enlarge(small, cv):
    """Bilinear-ish 4x enlargement of the background into the main canvas."""
    f = cv.w // small.w
    for c in range(3):
        src, dst = small.ch[c], cv.ch[c]
        wide = []
        for y in range(small.h):
            s = src[y * small.w:(y + 1) * small.w]
            nxt = s[1:] + s[-1:]
            line = bytearray(cv.w)
            for i in range(f):
                line[i::f] = bytes((a * (f - i) + b * i) // f for a, b in zip(s, nxt))
            wide.append(line)
        for y in range(cv.h):
            j, i = divmod(y, f)
            a, b = wide[j], wide[min(j + 1, small.h - 1)]
            mid = mean(a, b)
            dst[y * cv.w:(y + 1) * cv.w] = (a, mean(a, mid), mid, mean(mid, b))[i]


# ---------------------------------------------------------------- foreground
EDGE = 718          # where the counter ends
INK = (92, 48, 28)


def counter(cv):
    rng = random.Random(7)
    top = cv.poly([(0, 548), (EDGE - 14, 548), (EDGE + 22, 668), (0, 668)])
    cv.paint(top, vgrad((548, (198, 138, 86)), (668, (232, 176, 112))))
    for _ in range(46):  # wood grain
        y = rng.uniform(554, 662)
        x = rng.uniform(-60, EDGE - 60)
        ln = rng.uniform(60, 220)
        g = stroke(cv, spline([(x, y), (x + ln / 2, y + rng.uniform(-4, 4)), (x + ln, y)], False, 8),
                   rng.uniform(1.5, 3.5), taper=True)
        cv.paint(inter(g, top), (146, 92, 54), 0.35)
    cv.paint(stroke(cv, [(0, 548), (EDGE - 14, 548)], 4), (255, 222, 170), 0.8)
    # thickness of the worktop and the cabinet under it
    cv.paint(cv.poly(rect(0, 668, EDGE + 22, 702)), vgrad((668, (170, 108, 66)), (702, (126, 76, 48))))
    cv.paint(cv.poly(rect(0, 668, EDGE + 22, 673)), (255, 214, 158), 0.85)
    cv.paint(cv.poly(rect(0, 702, EDGE - 6, H)), (112, 152, 146))
    cv.paint(cv.poly(rect(0, 702, EDGE - 6, 716)), (50, 56, 58), 0.45)
    for x in (24, 366):
        cv.paint(cv.poly(rrect(x, 724, x + 322, 800, 12)), (134, 174, 165))
        cv.paint(cv.poly(rrect(x + 133, 740, x + 189, 752, 6)), (236, 196, 120))
    # end grain at the brink
    side = cv.poly([(EDGE - 14, 548), (EDGE + 22, 668), (EDGE + 22, 702), (EDGE - 14, 576)])
    cv.paint(side, (138, 84, 50), 0.55)
    cv.paint(stroke(cv, [(EDGE - 14, 548), (EDGE + 22, 668), (EDGE + 22, 702)], 4), INK, 0.8)


def flour(cv):
    rng = random.Random(11)
    # two long heel skids showing the hamster losing, then winning, ground
    for y, x1 in ((631, 236), (653, 262)):
        for wd, a in ((17, 0.35), (8, 0.7)):
            cv.paint(stroke(cv, spline([(x1 + 92, y - 3), (x1 + 40, y), (x1 - 8, y + 1)], False), wd, taper=True),
                     (255, 246, 228), a)
    for _ in range(230):
        x = rng.gauss(300, 130)
        y = rng.uniform(588, 664)
        r = rng.uniform(1, 3.2)
        if 0 < x < EDGE:
            cv.paint(cv.poly(ellipse(x, y, r, r * 0.6, n=10)), (255, 244, 222), rng.uniform(0.4, 0.85))


# croissant, in its own coordinates, then tipped toward the drop
CX, CY, TILT = 682, 476, 18.0


def T(pts, ox=CX, oy=CY):
    c, s = math.cos(math.radians(TILT)), math.sin(math.radians(TILT))
    return [(ox + x * c - y * s, oy + x * s + y * c) for x, y in pts]


SEGMENTS = [  # (outline, lamination lines) drawn back to front
    ([(-318, 112), (-292, 72), (-240, 26), (-190, 30), (-176, 84), (-222, 114), (-276, 124)],
     [[(-262, 58), (-240, 82), (-236, 112)]]),
    ([(318, 118), (294, 70), (240, 20), (188, 24), (172, 84), (222, 114), (278, 128)],
     [[(262, 54), (242, 80), (238, 114)]]),
    ([(-252, 34), (-204, -56), (-132, -88), (-92, -30), (-102, 96), (-164, 124), (-228, 96)],
     [[(-200, -30), (-172, 30), (-180, 108)], [(-162, -60), (-134, 6), (-140, 90)]]),
    ([(252, 30), (206, -60), (134, -90), (92, -30), (100, 96), (164, 124), (230, 94)],
     [[(200, -34), (172, 28), (182, 108)], [(162, -62), (134, 4), (142, 92)]]),
    ([(-160, -62), (-100, -138), (-28, -150), (6, -70), (-12, 100), (-72, 134), (-138, 108), (-166, 24)],
     [[(-106, -108), (-78, -20), (-94, 112)], [(-58, -130), (-34, -40), (-46, 122)]]),
    ([(160, -64), (104, -138), (30, -150), (-6, -70), (10, 100), (72, 134), (140, 108), (168, 22)],
     [[(108, -108), (80, -22), (96, 112)], [(60, -130), (38, -42), (50, 122)]]),
    ([(-92, -134), (-42, -178), (44, -180), (94, -134), (66, -8), (44, 110), (0, 144), (-46, 108), (-68, -10)],
     [[(-66, -118), (0, -98), (68, -120)], [(-52, -52), (2, -28), (56, -56)], [(-38, 20), (2, 44), (42, 16)]]),
]


def croissant(cv):
    shapes = [cv.poly(T(spline(o))) for o, _ in SEGMENTS]
    whole = union(*shapes)
    # shadow on the counter (only where there is counter)
    board = cv.poly([(0, 548), (EDGE - 14, 548), (EDGE + 22, 668), (0, 668)])
    # wide and faint under the lifted end, dark where it rests on the brink
    for rx, a in ((200, 0.12), (160, 0.14), (115, 0.16)):
        cv.paint(inter(cv.poly(ellipse(585, 622, rx, rx * 0.15)), board), (84, 42, 22), a)
    for rx, a in ((90, 0.25), (58, 0.3)):
        cv.paint(inter(cv.poly(ellipse(714, 612, rx, rx * 0.2)), board), (70, 34, 18), a)
    cv.paint(stroke(cv, T(spline(SEGMENTS[0][0])), 10, True), INK)
    for (outline, lines), shape in zip(SEGMENTS, shapes):
        pts = T(spline(outline))
        ys = [p[1] for p in pts]
        lo, hi = min(ys), max(ys)
        cv.paint(stroke(cv, pts, 9, True), INK)
        cv.paint(shape, vgrad((lo, (232, 150, 52)), (lo + (hi - lo) * 0.45, (246, 182, 78)),
                              (hi, (250, 208, 124))))
        # baked crown, side shading, glossy rim
        for d, a in ((74, 0.22), (48, 0.3), (26, 0.35)):
            cv.paint(minus(shape, shift(shape, 0, d)), (168, 78, 24), a)
        for d, a in ((34, 0.18), (18, 0.24)):
            cv.paint(minus(shape, shift(shape, -d, -d * 0.6)), (160, 80, 30), a)
        gloss = minus(shift(shape, 7, 12), shift(shape, 7, 27))
        cv.paint(inter(gloss, shift(shape, 0, 0)), (255, 214, 128), 0.55)
        for ln in lines:
            path = T(spline(ln, False))
            cv.paint(inter(stroke(cv, path, 13, taper=True), shape), (150, 68, 22), 0.75)
            cv.paint(inter(stroke(cv, [(x + 9, y + 6) for x, y in path], 8, taper=True), shape),
                     (255, 224, 146), 0.85)
    # sparkle flecks on the crust
    rng = random.Random(3)
    for _ in range(150):
        x, y = rng.uniform(-260, 260), rng.uniform(-170, 60)
        (px, py), = T([(x, y)])
        dot = cv.poly(ellipse(px, py, rng.uniform(1, 2.6), rng.uniform(1, 2), n=8))
        cv.paint(inter(dot, whole), (255, 238, 186), 0.8)


def flakes(cv):
    """Crumbs tumbling over the brink."""
    rng = random.Random(21)
    for x, y, r in ((842, 636, 11), (878, 668, 8), (850, 706, 6), (912, 702, 10),
                    (886, 742, 5), (932, 746, 7), (788, 650, 9),
                    (774, 712, 6), (800, 752, 4)):
        pts = [(x + r * (0.7 + rng.random() * 0.6) * math.cos(a),
                y + r * (0.5 + rng.random() * 0.5) * math.sin(a))
               for a in (0, 1.2, 2.5, 3.6, 5.0)]
        cv.paint(stroke(cv, pts, 4, True), INK)
        cv.paint(cv.poly(pts), (242, 174, 76))
        cv.paint(stroke(cv, [(x - 2, y - r - 8), (x - 6, y - r - 24)], 3.5, taper=False), (255, 236, 200), 0.6)


def blob(cv, pts, fill, line=7, ink=INK):
    cv.paint(stroke(cv, pts, line, True), ink)
    region = cv.poly(pts)
    cv.paint(region, fill)
    return region


FUR = (226, 146, 76)
FUR_DARK = (190, 110, 56)
CREAM = (255, 240, 214)
PINK = (244, 150, 140)

PAWS = (292, 530)


def twine(cv):
    """Baker's twine: looped round the near horn and stretched bar-tight."""
    end = T([(-236, 70)])[0]
    taut = [(PAWS[0] - 6, PAWS[1] - 2), end]
    loop = T(spline([(-236, 70), (-222, 30), (-206, 36), (-204, 80), (-218, 114), (-238, 112)], False))
    tail = spline([(PAWS[0] - 6, PAWS[1] - 2), (246, 536), (222, 578), (184, 624), (132, 634), (98, 620)], False)
    for path in (tail, taut, loop):
        fine = []
        for (x0, y0), (x1, y1) in zip(path, path[1:]):
            n = max(1, int(math.hypot(x1 - x0, y1 - y0) / 3))
            fine += [(x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n) for i in range(n)]
        fine.append(path[-1])
        cv.paint(stroke(cv, fine, 14), INK)
        cv.paint(stroke(cv, fine, 8.5), (255, 248, 236))
        reds = [stroke(cv, fine[i:i + 4], 8.5) for i in range(0, len(fine) - 3, 8)]
        cv.paint(union(*reds), (214, 62, 60))


def hamster(cv):
    # contact shadow
    for rx, a in ((112, 0.16), (84, 0.2)):
        cv.paint(cv.poly(ellipse(222, 634, rx, rx * 0.16)), (84, 42, 22), a)
    # tail nub and far leg
    blob(cv, ellipse(112, 584, 17, 13, -30), PINK, 7)
    blob(cv, spline([(176, 576), (232, 588), (284, 610), (306, 600), (316, 620), (288, 632), (218, 620), (168, 606)]),
         FUR_DARK)
    # body: leaning hard away from the load
    body = blob(cv, spline([(116, 566), (112, 500), (140, 462), (196, 456), (240, 492), (262, 552),
                            (244, 602), (192, 622), (140, 608)]), FUR)
    cv.paint(inter(body, cv.poly(ellipse(230, 562, 46, 66, -25))), CREAM)
    cv.paint(minus(body, shift(body, 14, -10)), (150, 72, 36), 0.3)
    # near leg, heel dug in
    leg = blob(cv, spline([(146, 570), (192, 562), (230, 596), (282, 624), (296, 646), (250, 650),
                           (190, 634), (148, 610)]), FUR)
    cv.paint(minus(leg, shift(leg, 4, -9)), (150, 72, 36), 0.3)
    foot = blob(cv, ellipse(292, 636, 24, 16, -38), PINK, 6)
    for dx, dy in ((10, -12), (19, -3)):
        cv.paint(inter(stroke(cv, [(292 + dx, 636 + dy), (292 + dx - 9, 636 + dy + 7)], 3), foot), INK, 0.7)
    # far arm
    blob(cv, stroke_outline((214, 512), (PAWS[0] + 4, PAWS[1] - 12), 15, 10), FUR_DARK, 7)

    # ---- head, thrown back with effort
    hx, hy, tilt = 180, 434, -14

    def R(pts):
        c, s = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
        return [(hx + x * c - y * s, hy + x * s + y * c) for x, y in pts]

    for ex, ey, a in ((-60, -54, -35), (30, -76, 15)):  # ears
        blob(cv, R(ellipse(ex, ey, 25, 30, a)), FUR, 8)
        cv.paint(cv.poly(R(ellipse(ex + 2, ey + 3, 14, 19, a))), PINK)
    head = blob(cv, R(spline([(-78, -8), (-58, -54), (-6, -74), (50, -62), (78, -20), (96, 18),
                              (76, 54), (28, 66), (-28, 62), (-74, 38)])), FUR, 8)
    # white blaze, muzzle and stuffed cheeks
    face = union(cv.poly(R(spline([(12, -74), (30, -68), (28, -34), (44, 0), (12, 8), (8, -36)]))),
                 cv.poly(R(ellipse(50, 34, 54, 34))), cv.poly(R(ellipse(-22, 42, 46, 28))))
    cv.paint(inter(face, head), CREAM)
    cv.paint(minus(head, shift(head, 10, -12)), (150, 72, 36), 0.25)
    cv.paint(minus(head, shift(head, -6, 9)), (255, 208, 140), 0.7)
    # eyes screwed shut  > <  (no brows: the two chevrons read better alone)
    for pts in (((-16, -36), (12, -20), (-18, -7)), ((76, -42), (50, -24), (78, -13))):
        cv.paint(stroke(cv, R(list(pts)), 9.5), INK)
    # blush
    for x, y, rx in ((-28, 16, 22), (76, 12, 14)):
        for f, a in ((1.0, 0.4), (0.65, 0.45)):
            cv.paint(inter(cv.poly(R(ellipse(x, y, rx * f, 12 * f))), head), (240, 92, 90), a)
    # nose and gritted teeth
    blob(cv, R(spline([(36, 6), (50, 2), (62, 7), (50, 18)])), (226, 96, 100), 4)
    mouth = R(spline([(22, 30), (50, 26), (76, 30), (68, 50), (48, 54), (30, 48)]))
    blob(cv, mouth, (255, 253, 246), 6)
    cv.paint(stroke(cv, R([(24, 40), (50, 38), (73, 40)]), 3.5), INK)
    for x in (39, 51, 63):
        cv.paint(stroke(cv, R([(x, 29), (x, 50)]), 2.5), INK, 0.75)
    # whiskers
    for a, b in (((82, 24), (122, 14)), ((80, 36), (118, 40)), ((2, 28), (-40, 26)), ((4, 40), (-34, 52))):
        cv.paint(stroke(cv, R([a, b]), 2.6), INK, 0.75)

    # near arm and both paws clenched on the twine
    arm = blob(cv, stroke_outline((180, 522), (PAWS[0] - 16, PAWS[1] + 8), 19, 12), FUR, 7)
    cv.paint(minus(arm, shift(arm, 0, -9)), (150, 72, 36), 0.3)
    for px, py in ((PAWS[0] + 6, PAWS[1] - 4), (PAWS[0] - 18, PAWS[1] + 6)):
        blob(cv, ellipse(px, py, 14, 17, 18), PINK, 6)
        for dy in (-5, 5):
            cv.paint(stroke(cv, [(px + 2, py + dy), (px + 12, py + dy + 2)], 2.6), INK, 0.7)


def stroke_outline(a, b, ra, rb):
    """Outline of a tapered limb from a to b."""
    ang = math.atan2(b[1] - a[1], b[0] - a[0])
    pts = []
    for (x, y), r, start in ((b, rb, -90), (a, ra, 90)):
        for i in range(9):
            t = ang + math.radians(start + i * 22.5)
            pts.append((x + r * math.cos(t), y + r * math.sin(t)))
    return pts


def drop_shape(cv, x, y, r, ang):
    c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    local = spline([(0, -r * 2.1), (r * 0.7, -r * 0.6), (r, r * 0.3), (0, r), (-r, r * 0.3), (-r * 0.7, -r * 0.6)])
    blob(cv, [(x + px * c - py * s, y + px * s + py * c) for px, py in local], (176, 224, 250), 5, (66, 110, 150))
    cv.paint(cv.poly(ellipse(x - r * 0.35, y + r * 0.05, r * 0.22, r * 0.34)), (255, 255, 255))


def effects(cv):
    drop_shape(cv, 92, 372, 13, -50)
    drop_shape(cv, 72, 430, 9, -75)
    drop_shape(cv, 258, 340, 10, 35)
    # strain ticks along the twine
    for a, b in (((328, 492), (320, 470)), ((350, 494), (354, 470)), ((322, 560), (312, 580))):
        s = stroke(cv, [a, b], 10)
        cv.paint(s, INK)
        cv.paint(stroke(cv, [a, b], 5), (255, 250, 232))
    # dust kicked up by the heels
    for x, y, r in ((326, 640, 17), (350, 648, 12), (318, 654, 11)):
        cv.paint(cv.poly(ellipse(x, y, r, r * 0.75)), (255, 244, 224), 0.75)
    # shudder lines where the croissant teeters
    for r, a0, a1 in ((26, -30, 60), (46, -20, 52)):
        arc = [(944 + r * math.cos(math.radians(a)), 674 + r * math.sin(math.radians(a)))
               for a in range(a0, a1 + 1, 7)]
        cv.paint(stroke(cv, arc, 9, taper=True), INK)
        cv.paint(stroke(cv, arc, 4, taper=True), (255, 248, 230))


# ---------------------------------------------------------------- output
def downsample(cv):
    w, h = cv.w // 2, cv.h // 2
    planes = []
    for buf in cv.ch:
        out = bytearray(w * h)
        for y in range(h):
            a = buf[2 * y * cv.w:(2 * y + 1) * cv.w]
            b = buf[(2 * y + 1) * cv.w:(2 * y + 2) * cv.w]
            out[y * w:(y + 1) * w] = mean(mean(a[::2], a[1::2]), mean(b[::2], b[1::2]))
        planes.append(out)
    return w, h, planes


def write_png(path, w, h, planes):
    rgb = bytearray(w * h * 3)
    for c in range(3):
        rgb[c::3] = planes[c]
    raw = bytearray()
    prev = bytes(w * 3)
    for y in range(h):
        line = bytes(rgb[y * w * 3:(y + 1) * w * 3])
        raw.append(2)  # "up" filter
        raw += difference(line, prev)
        prev = line

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    path.write_bytes(b"\x89PNG\r\n\x1a\n"
                     + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
                     + chunk(b"IEND", b""))


def main():
    cv = Canvas(W, H, SS)
    enlarge(background(), cv)
    counter(cv)
    flour(cv)
    croissant(cv)
    flakes(cv)
    twine(cv)
    hamster(cv)
    effects(cv)
    folder = Path("/output")
    if not folder.is_dir():
        folder = Path(__file__).resolve().parent.parent / "out"
        folder.mkdir(exist_ok=True)
    write_png(folder / "entry.png", *downsample(cv))


if __name__ == "__main__":
    main()
