"""Nibbler's mark (mark D, the user's pick of 2026-12-14): a brain seen from the side, facing right, with a Pac-Man
mouth, in one colour. The one place its geometry lives: docs/readme/banner.py and tools/release/make_icon.py import
this file; src/server/dashboard.html and tools/banner.ps1 hold what --html and --console print.

usage: python -I docs/brand/mark.py            writes nibbler-mark.svg (256 px design), -mid.svg (32), -small.svg (16)
       python -I docs/brand/mark.py --html     prints the dashboard's tab icon and title mark
       python -I docs/brand/mark.py --console  prints the block-character rows of tools/banner.ps1
"""
import math, os, sys
from urllib.parse import quote

# ---- The geometry: a unit box, x right, y up ------------------------------------------------------------------------
# Silhouette: the union of an ellipse, nine bumps along its top and back (the gyri) and the cerebellum. Cut out of it:
# the mouth (a wedge opening right) and the grooves (cubic Beziers stroked GROOVE_W wide with round caps). No eye.
ELLIPSE = (0.0, 0.06, 0.95, 0.76)                 # cx, cy, rx, ry
BUMPS = (                                         # cx, cy, r
    (0.704279, 0.185243, 0.3), (0.572483, 0.385671, 0.3), (0.322846, 0.537985, 0.3),
    (0.0, 0.595, 0.3), (-0.322846, 0.537985, 0.3), (-0.572483, 0.385671, 0.3),
    (-0.704279, 0.185243, 0.3), (-0.715841, -0.023543, 0.3), (-0.608886, -0.22773, 0.3),
)
CEREBELLUM = (-0.5, -0.5, 0.3)
MOUTH = (0.16, -0.03, 31.0)                       # apex x, apex y, half angle in degrees
GROOVE_W = 0.075

LATERAL = ((0.18, 0.08), (-0.10, 0.02), (-0.36, 0.08), (-0.50, 0.34))       # from the upper lip, curling up
CENTRAL = ((-0.06, 0.88), (-0.22, 0.66), (0.06, 0.52), (-0.10, 0.28))       # an S down from the top
FRONTAL = ((0.46, 0.74), (0.30, 0.62), (0.52, 0.48), (0.40, 0.34))
PARIETAL = ((-0.58, 0.74), (-0.42, 0.60), (-0.74, 0.50), (-0.66, 0.26))
TEMPORAL = ((0.36, -0.34), (0.16, -0.42), (-0.02, -0.30), (-0.16, -0.33))   # along the lower lip
CEREBELLAR = ((-0.36, -0.44), (-0.46, -0.30), (-0.66, -0.28), (-0.82, -0.36))
# Fewer grooves as the mark gets smaller: below 24 px three would close the silhouette up.
LEVELS = {
    'big': (LATERAL, CENTRAL, FRONTAL, PARIETAL, TEMPORAL, CEREBELLAR),    # 48 px and up
    'mid': (LATERAL, CENTRAL, TEMPORAL),                                  # 24 to 40 px
    'small': (LATERAL,),                                                  # 20 px and below
}


def level_for(px):
    return 'big' if px >= 48 else 'mid' if px > 20 else 'small'


def bounds():
    """the silhouette's box: x0, y0, x1, y1"""
    ex, ey, rx, ry = ELLIPSE
    discs = BUMPS + (CEREBELLUM,)
    return (min([ex - rx] + [c[0] - c[2] for c in discs]), min([ey - ry] + [c[1] - c[2] for c in discs]),
            max([ex + rx] + [c[0] + c[2] for c in discs]), max([ey + ry] + [c[1] + c[2] for c in discs]))


def margin_for(px):
    return px / 32 if px > 40 else 1.0


class Fit:
    """The box centred in a w x h canvas (y down), scaled until its larger side fills it less the margin."""
    def __init__(self, w, h, margin, x0=0.0, y0=0.0):
        bx0, by0, bx1, by1 = bounds()
        self.sc = min((w - 2 * margin) / (bx1 - bx0), (h - 2 * margin) / (by1 - by0))
        self.mx, self.my = (bx0 + bx1) / 2, (by0 + by1) / 2
        self.cx, self.cy = x0 + w / 2, y0 + h / 2

    def __call__(self, x, y):
        return self.cx + (x - self.mx) * self.sc, self.cy - (y - self.my) * self.sc


# ---- SVG ------------------------------------------------------------------------------------------------------------
def svg_parts(px, level=None, x0=0.0, y0=0.0, color='#ffffff', mask_id='nibbler-mark', digits=None):
    """(the mask for <defs>, the masked rect): the mark in a px x px square at x0, y0 of a bigger drawing"""
    level = level or level_for(px)
    T = Fit(px, px, margin_for(px), x0, y0)
    nd = digits if digits is not None else (1 if px >= 100 else 2)
    f = lambda v: f'{v:.{nd}f}'.rstrip('0').rstrip('.')
    m = [f'<rect x="{f(x0)}" y="{f(y0)}" width="{f(px)}" height="{f(px)}" fill="black"/>']
    ex, ey, rx, ry = ELLIPSE
    X, Y = T(ex, ey)
    m.append(f'<ellipse cx="{f(X)}" cy="{f(Y)}" rx="{f(rx * T.sc)}" ry="{f(ry * T.sc)}" fill="white"/>')
    for cx, cy, r in BUMPS + (CEREBELLUM,):
        X, Y = T(cx, cy)
        m.append(f'<circle cx="{f(X)}" cy="{f(Y)}" r="{f(r * T.sc)}" fill="white"/>')
    ax, ay, half = MOUTH
    a = math.radians(half)
    wedge = [T(ax, ay), T(ax + 3 * math.cos(a), ay + 3 * math.sin(a)), T(ax + 3 * math.cos(a), ay - 3 * math.sin(a))]
    m.append('<polygon points="' + ' '.join(f'{f(X)},{f(Y)}' for X, Y in wedge) + '" fill="black"/>')
    for g in LEVELS[level]:
        p = [T(*q) for q in g]
        m.append(f'<path d="M{f(p[0][0])} {f(p[0][1])}C{f(p[1][0])} {f(p[1][1])} {f(p[2][0])} {f(p[2][1])} '
                 f'{f(p[3][0])} {f(p[3][1])}" fill="none" stroke="black" stroke-width="{f(GROOVE_W * T.sc)}" '
                 'stroke-linecap="round"/>')
    mask = f'<mask id="{mask_id}">' + ''.join(m) + '</mask>'
    rect = f'<rect x="{f(x0)}" y="{f(y0)}" width="{f(px)}" height="{f(px)}" fill="{color}" mask="url(#{mask_id})"/>'
    return mask, rect


def svg(px, level=None, color='#ffffff', mask_id='nibbler-mark', standalone=True, attrs=''):
    mask, rect = svg_parts(px, level, color=color, mask_id=mask_id)
    ns = ' xmlns="http://www.w3.org/2000/svg"' if standalone else ''
    return f'<svg{ns} viewBox="0 0 {px} {px}"{attrs}><defs>{mask}</defs>{rect}</svg>'


# ---- Raster ---------------------------------------------------------------------------------------------------------
def coverage(w, h, level=None, margin=None, ss=None):
    """h rows of w floats, 0..1: how much of each pixel the mark covers (ss x ss samples a pixel, box filter)"""
    import numpy as np
    level = level or level_for(max(w, h))
    margin = margin_for(max(w, h)) if margin is None else margin
    ss = ss or min(16, max(4, -(-1024 // max(w, h))))
    T = Fit(w, h, margin)
    # sample centres, in the unit box
    sx = (np.arange(w * ss) + 0.5) / ss
    sy = (np.arange(h * ss) + 0.5) / ss
    X, Y = np.meshgrid((sx - T.cx) / T.sc + T.mx, T.my - (sy - T.cy) / T.sc)
    ex, ey, rx, ry = ELLIPSE
    inside = ((X - ex) / rx) ** 2 + ((Y - ey) / ry) ** 2 <= 1
    for cx, cy, r in BUMPS + (CEREBELLUM,):
        inside |= (X - cx) ** 2 + (Y - cy) ** 2 <= r * r
    ax, ay, half = MOUTH
    inside &= ~((X > ax) & (np.abs(Y - ay) <= (X - ax) * math.tan(math.radians(half))))
    r2 = (GROOVE_W / 2) ** 2
    for g in LEVELS[level]:
        pts = bezier(g, 64)
        gx0, gy0 = min(p[0] for p in pts) - GROOVE_W, min(p[1] for p in pts) - GROOVE_W
        gx1, gy1 = max(p[0] for p in pts) + GROOVE_W, max(p[1] for p in pts) + GROOVE_W
        sel = inside & (X >= gx0) & (X <= gx1) & (Y >= gy0) & (Y <= gy1)
        px_, py_ = X[sel], Y[sel]
        best = np.full(px_.shape, np.inf)
        for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
            dx, dy = x2 - x1, y2 - y1
            t = np.clip(((px_ - x1) * dx + (py_ - y1) * dy) / (dx * dx + dy * dy), 0, 1)
            best = np.minimum(best, (px_ - x1 - t * dx) ** 2 + (py_ - y1 - t * dy) ** 2)
        cut = np.zeros_like(inside)
        cut[sel] = best <= r2
        inside &= ~cut
    return inside.reshape(h, ss, w, ss).mean(axis=(1, 3))


def bezier(g, n):
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = g
    out = []
    for i in range(n + 1):
        t = i / n
        u = 1 - t
        out.append((u ** 3 * x0 + 3 * u * u * t * x1 + 3 * u * t * t * x2 + t ** 3 * x3,
                    u ** 3 * y0 + 3 * u * u * t * y1 + 3 * u * t * t * y2 + t ** 3 * y3))
    return out


# ---- What the other files hold --------------------------------------------------------------------------------------
TAB_ICON_PX = 16      # the dashboard's tab icon: the mark on a dark tile, so it reads on light and dark tab bars
TITLE_PX = 30         # the dashboard's title mark, in the page's text colour
CONSOLE_ROWS = 14     # the server window's banner: half blocks, two pixel rows a text row


def html():
    mask, rect = svg_parts(TAB_ICON_PX, color='#ffffff', mask_id='m')
    tile = f'<rect width="{TAB_ICON_PX}" height="{TAB_ICON_PX}" rx="3" fill="#111111"/>'
    icon = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {TAB_ICON_PX} {TAB_ICON_PX}"><defs>{mask}</defs>'
            f'{tile}{rect}</svg>')
    link = '<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,' + quote(icon, safe='/:=,.-') + '">'
    title = svg(TITLE_PX, color='currentColor', mask_id='mark-m', standalone=False,
                attrs=f' class="mark" width="{TITLE_PX}" height="{TITLE_PX}" aria-hidden="true"')
    return link + '\n' + title


def console():
    """rows for tools/banner.ps1: # full block, ^ upper half, _ lower half (pixels are half a text row tall)"""
    h = 2 * CONSOLE_ROWS
    bx0, by0, bx1, by1 = bounds()
    w = round(h * (bx1 - bx0) / (by1 - by0))
    on = coverage(w, h, margin=0) >= 0.5
    rows = []
    for r in range(CONSOLE_ROWS):
        rows.append(''.join({(1, 1): '#', (1, 0): '^', (0, 1): '_', (0, 0): ' '}[(int(on[2 * r][c]), int(on[2 * r + 1][c]))]
                            for c in range(w)))
    return rows


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    if '--html' in sys.argv:
        print(html())
        return
    if '--console' in sys.argv:
        for row in console():
            print(f"    '{row}'")
        return
    for name, px in (('nibbler-mark.svg', 256), ('nibbler-mark-mid.svg', 32), ('nibbler-mark-small.svg', 16)):
        text = svg(px, attrs=f' width="{px}" height="{px}" role="img" aria-label="Nibbler"')
        with open(os.path.join(here, name), 'w', encoding='utf-8', newline='\n') as f:
            f.write(text + '\n')
        print(f'{name}: {level_for(px)} grooves, {len(text):,} bytes')


if __name__ == '__main__':
    main()
