# Writes Nibbler's README scoreboard (stats.svg): the best numbers of the latest speed test, as flat tiles on the
# banner's dark band, each keyed by its series colour as on the dashboard (writing blue, reading orange).
# The numbers are the user's speed test of 2026-12-10 (master 114d7d9); change them here and run it again.
import sys
from xml.sax.saxutils import escape

out = sys.argv[1]
TILES = [  # big number, unit, what, detail, series
    ("832", "tok/s", "rewriting a C++ file", "prompt lookup: up to 31 drafts per round", "write"),
    ("544", "tok/s", "editing a file like an agent", "a few changes, then the whole file back", "write"),
    ("257", "tok/s", "writing new code, one request", "about 3x llama.cpp, 1.6x Basalt", "write"),
    ("589", "tok/s", "8 requests at once, in total", "peak 676 tok/s", "write"),
    ("6,232", "tok/s", "reading a 32K-token prompt", "peak 6,476 tok/s", "read"),
    ("272", "tok/s", "average of 15 writing tests", "C++, C# and JS", "write"),
]
SERIES = {"write": "#338ced", "read": "#e76624"}   # src/server/dashboard.html --write, --read
BAND, SURFACE, INK, INK2 = "#111111", "#191919", "#efefef", "#9c9c9c"
W, H = 1120, 316
COLS, PAD, GAP = 3, 24, 16
TW = (W - 2 * PAD - (COLS - 1) * GAP) / COLS
TH = (H - 2 * PAD - GAP) / 2
SANS = "system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"

s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" '
     'aria-label="Nibbler speeds: ' + escape("; ".join(f"{n} {u} {w}" for n, u, w, _, _ in TILES)) + '">']
s.append(f'<rect width="{W}" height="{H}" rx="14" fill="{BAND}"/>')
s.append(f'<g font-family="{SANS}">')
for i, (num, unit, what, detail, series) in enumerate(TILES):
    c, r = i % COLS, i // COLS
    x, y = PAD + c * (TW + GAP), PAD + r * (TH + GAP)
    s.append(f'<rect x="{x + 0.5:.1f}" y="{y + 0.5:.1f}" width="{TW - 1:.1f}" height="{TH - 1:.1f}" rx="8" fill="{SURFACE}" '
             'stroke="#ffffff" stroke-opacity="0.1"/>')
    s.append(f'<rect x="{x:.1f}" y="{y + 14:.1f}" width="3" height="{TH - 28:.1f}" fill="{SERIES[series]}"/>')
    s.append(f'<text x="{x + 22:.1f}" y="{y + 60:.1f}" font-size="44" font-weight="600" fill="{INK}">{escape(num)}'
             f'<tspan font-size="18" font-weight="400" fill="{INK2}" dx="8">{unit}</tspan></text>')
    s.append(f'<text x="{x + 22:.1f}" y="{y + 90:.1f}" font-size="15" fill="{INK}">{escape(what)}</text>')
    s.append(f'<text x="{x + 22:.1f}" y="{y + 113:.1f}" font-size="13" fill="{INK2}">{escape(detail)}</text>')
s.append('</g>')
s.append('</svg>')
open(out, 'w', encoding='utf-8', newline='\n').write("\n".join(s) + "\n")
