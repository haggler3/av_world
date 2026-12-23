"""A tiny SVG charting kit for the paper's figures: real-size pages (CSS px at 96/in), Inter type, one palette, recessive
grids, thin marks, direct labels. Each figure is an HTML page that Chromium prints to a vector PDF (render.py)."""
import math
from html import escape

PX_IN = 96.0
COL_W = 3.25 * PX_IN       # ICML single column
FULL_W = 6.75 * PX_IN      # ICML full text width

# palette: validated categorical slots (scripts/validate_palette.js, light surface): blue, orange, aqua; gray = context
INK, INK2, INK3 = "#191919", "#5c5c5c", "#8a8a8a"
GRID, AXIS, SURF = "#ececec", "#bdbdbd", "#ffffff"
BLUE, ORANGE, AQUA, YELLOW, VIOLET, RED = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2", "#ec4647"
GRAY, LIGHTGRAY = "#a3a3a3", "#d9d9d9"
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]

FS_TICK, FS_LABEL, FS_TITLE, FS_NOTE = 9.0, 9.5, 10.0, 8.5   # px (9 px = 6.75 pt at print size)


def fmt(v, digits=3):
    if v == 0:
        return "0"
    a = abs(v)
    if a >= 1e6:
        return f"{v / 1e6:g}M"
    if a >= 1e3:
        return f"{v / 1e3:g}k"
    if a >= 1:
        return f"{v:g}"
    return f"{v:.{digits}g}"


class Lin:
    def __init__(self, d0, d1, r0, r1):
        self.d0, self.d1, self.r0, self.r1 = d0, d1, r0, r1

    def __call__(self, v):
        return self.r0 + (v - self.d0) / (self.d1 - self.d0) * (self.r1 - self.r0)

    def ticks(self, n=5):
        span = self.d1 - self.d0
        step = 10 ** math.floor(math.log10(span / n))
        for m in (1, 2, 2.5, 5, 10):
            if span / (step * m) <= n:
                step *= m
                break
        t = math.ceil(self.d0 / step) * step
        out = []
        while t <= self.d1 + 1e-9 * span:
            out.append(round(t, 10))
            t += step
        return out


class Log:
    def __init__(self, d0, d1, r0, r1, base=10):
        self.d0, self.d1, self.r0, self.r1, self.base = d0, d1, r0, r1, base

    def __call__(self, v):
        v = max(v, 1e-300)
        return self.r0 + (math.log(v) - math.log(self.d0)) / (math.log(self.d1) - math.log(self.d0)) * (self.r1 - self.r0)

    def ticks(self, n=None):
        b = self.base
        lo, hi = math.floor(math.log(self.d0, b) + 1e-9), math.ceil(math.log(self.d1, b) - 1e-9)
        return [b ** k for k in range(lo, hi + 1) if self.d0 * 0.999 <= b ** k <= self.d1 * 1.001]


class Fig:
    def __init__(self, w, h):
        self.w, self.h, self.el = w, h, []

    def add(self, s):
        self.el.append(s)

    def text(self, x, y, s, size=FS_TICK, fill=INK2, anchor="start", weight=400, baseline="auto", rotate=None, italic=False, raw=False):
        tr = f' transform="rotate({rotate} {x:.1f} {y:.1f})"' if rotate else ""
        st = ' font-style="italic"' if italic else ""
        s = s if raw else escape(s)
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}" '
                 f'dominant-baseline="{baseline}"{tr}{st}>{s}</text>')

    def line(self, x1, y1, x2, y2, stroke=AXIS, width=1.0, dash=None, cap="butt", opacity=1.0):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{stroke}" stroke-width="{width}"{d} '
                 f'stroke-linecap="{cap}" opacity="{opacity}"/>')

    def path(self, pts, stroke=BLUE, width=2.0, fill="none", dash=None, opacity=1.0, close=False, join="round"):
        if not pts:
            return
        d = "M" + " L".join(f"{x:.2f},{y:.2f}" for x, y in pts) + (" Z" if close else "")
        da = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<path d="{d}" stroke="{stroke}" stroke-width="{width}" fill="{fill}"{da} stroke-linejoin="{join}" '
                 f'stroke-linecap="round" opacity="{opacity}"/>')

    def circle(self, x, y, r, fill=BLUE, stroke=SURF, width=1.5, opacity=1.0):
        self.add(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{width}" opacity="{opacity}"/>')

    def rect(self, x, y, w, h, fill=BLUE, rx=0, stroke="none", width=0, opacity=1.0):
        if h < 0:
            y, h = y + h, -h
        self.add(f'<rect x="{x:.2f}" y="{y:.2f}" width="{max(w, 0):.2f}" height="{max(h, 0):.2f}" rx="{rx}" fill="{fill}" '
                 f'stroke="{stroke}" stroke-width="{width}" opacity="{opacity}"/>')

    def bar(self, x, y0, w, y1, fill=BLUE, r=2.0):
        """A vertical bar from baseline y0 to y1 with rounded data end only."""
        top, bot = min(y0, y1), max(y0, y1)
        h = bot - top
        r = min(r, h / 2, w / 2)
        if y1 < y0:  # grows upward: round the top
            d = (f"M{x:.2f},{bot:.2f} L{x:.2f},{top + r:.2f} Q{x:.2f},{top:.2f} {x + r:.2f},{top:.2f} L{x + w - r:.2f},{top:.2f} "
                 f"Q{x + w:.2f},{top:.2f} {x + w:.2f},{top + r:.2f} L{x + w:.2f},{bot:.2f} Z")
        else:
            d = (f"M{x:.2f},{top:.2f} L{x + w:.2f},{top:.2f} L{x + w:.2f},{bot - r:.2f} Q{x + w:.2f},{bot:.2f} {x + w - r:.2f},{bot:.2f} "
                 f"L{x + r:.2f},{bot:.2f} Q{x:.2f},{bot:.2f} {x:.2f},{bot - r:.2f} Z")
        self.add(f'<path d="{d}" fill="{fill}"/>')

    def hbar(self, x0, y, x1, h, fill=BLUE, r=2.0):
        left, right = min(x0, x1), max(x0, x1)
        w = right - left
        r = min(r, w / 2, h / 2)
        d = (f"M{left:.2f},{y:.2f} L{right - r:.2f},{y:.2f} Q{right:.2f},{y:.2f} {right:.2f},{y + r:.2f} L{right:.2f},{y + h - r:.2f} "
             f"Q{right:.2f},{y + h:.2f} {right - r:.2f},{y + h:.2f} L{left:.2f},{y + h:.2f} Z")
        self.add(f'<path d="{d}" fill="{fill}"/>')

    def html(self):
        body = "\n".join(self.el)
        return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
@page {{ size: {self.w / PX_IN:.4f}in {self.h / PX_IN:.4f}in; margin: 0 }}
html, body {{ margin: 0; padding: 0; background: {SURF}; }}
svg {{ display: block; font-family: Inter, 'DejaVu Sans', sans-serif; font-feature-settings: 'tnum' 1, 'cv11' 1; }}
</style></head><body>
<svg xmlns="http://www.w3.org/2000/svg" width="{self.w:.1f}" height="{self.h:.1f}" viewBox="0 0 {self.w:.1f} {self.h:.1f}">
{body}
</svg></body></html>"""


class Panel:
    """A plot area at (x, y, w, h) in figure px with x and y scales."""

    def __init__(self, fig, x, y, w, h, xs, ys):
        self.f, self.x, self.y, self.w, self.h = fig, x, y, w, h
        self.xs, self.ys = xs, ys
        xs.r0, xs.r1 = x, x + w
        ys.r0, ys.r1 = y + h, y

    def X(self, v):
        return self.xs(v)

    def Y(self, v):
        return self.ys(v)

    def grid(self, xticks=None, yticks=None, xgrid=False, ygrid=True):
        f = self.f
        if ygrid:
            for t in (yticks if yticks is not None else self.ys.ticks()):
                f.line(self.x, self.Y(t), self.x + self.w, self.Y(t), stroke=GRID, width=0.75)
        if xgrid:
            for t in (xticks if xticks is not None else self.xs.ticks()):
                f.line(self.X(t), self.y, self.X(t), self.y + self.h, stroke=GRID, width=0.75)

    def axes(self, xticks=None, yticks=None, xlab=None, ylab=None, xfmt=fmt, yfmt=fmt, xaxis=True, yaxis=False, ylab_dx=34, xlab_dy=26,
             yminor=False):
        f = self.f
        if xaxis:
            f.line(self.x, self.y + self.h, self.x + self.w, self.y + self.h, stroke=AXIS, width=1.0)
        if yaxis:
            f.line(self.x, self.y, self.x, self.y + self.h, stroke=AXIS, width=1.0)
        for t in (xticks if xticks is not None else self.xs.ticks()):
            xx = self.X(t)
            f.line(xx, self.y + self.h, xx, self.y + self.h + 3, stroke=AXIS, width=1.0)
            f.text(xx, self.y + self.h + 13, xfmt(t), anchor="middle")
        for t in (yticks if yticks is not None else self.ys.ticks()):
            f.text(self.x - 5, self.Y(t) + 3.2, yfmt(t), anchor="end")
        if yminor and isinstance(self.ys, Log):
            for k in self.ys.ticks():
                for m in range(2, 10):
                    v = k * m
                    if self.ys.d0 <= v <= self.ys.d1:
                        f.line(self.x - 2, self.Y(v), self.x, self.Y(v), stroke=AXIS, width=0.6)
        if xlab:
            f.text(self.x + self.w / 2, self.y + self.h + xlab_dy, xlab, size=FS_LABEL, fill=INK2, anchor="middle")
        if ylab:
            f.text(self.x - ylab_dx, self.y + self.h / 2, ylab, size=FS_LABEL, fill=INK2, anchor="middle", rotate=-90)

    def title(self, letter, s, dy=-10):
        self.f.text(self.x - 2, self.y + dy, f'<tspan font-weight="700" fill="{INK}">{letter}</tspan>  {escape(s)}', size=FS_TITLE,
                    fill=INK, weight=500, raw=True)

    def series(self, xs, ys, color=BLUE, width=2.0, dash=None, markers=True, r=3.2, opacity=1.0):
        pts = [(self.X(a), self.Y(b)) for a, b in zip(xs, ys) if b is not None]
        self.f.path(pts, stroke=color, width=width, dash=dash, opacity=opacity)
        if markers:
            for x, y in pts:
                self.f.circle(x, y, r, fill=color, stroke=SURF, width=1.2, opacity=opacity)
        return pts

    def band(self, xs, lo, hi, color=BLUE, opacity=0.14):
        top = [(self.X(a), self.Y(b)) for a, b in zip(xs, hi)]
        bot = [(self.X(a), self.Y(b)) for a, b in zip(xs, lo)][::-1]
        self.f.path(top + bot, stroke="none", width=0, fill=color, opacity=opacity, close=True)

    def errbar(self, x, lo, hi, color=INK2, width=1.2, cap=3):
        X, a, b = self.X(x), self.Y(lo), self.Y(hi)
        self.f.line(X, a, X, b, stroke=color, width=width)
        self.f.line(X - cap, a, X + cap, a, stroke=color, width=width)
        self.f.line(X - cap, b, X + cap, b, stroke=color, width=width)


def label_end(fig, x, y, s, color=INK, dx=6, dy=3.2, size=FS_NOTE, weight=600, anchor="start"):
    """Direct label next to a series end: a short key line in the series colour, the name in ink."""
    fig.text(x + dx, y + dy, s, size=size, fill=color if color != INK else INK, weight=weight, anchor=anchor)
