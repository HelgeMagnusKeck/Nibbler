# Writes Nibbler's README scoreboard (stats.svg): the best numbers of the latest speed test, as tiles.
# The numbers are the user's speed test of 2026-12-10 (master 114d7d9); change them here and run it again.
import sys
from xml.sax.saxutils import escape

out = sys.argv[1]
TILES = [  # big number, unit, what, detail
    ("832", "tok/s", "rewriting a C++ file", "prompt lookup: up to 31 drafts per round"),
    ("544", "tok/s", "editing a file like an agent", "a few changes, then the whole file back"),
    ("257", "tok/s", "writing new code, one request", "about 3x llama.cpp, 1.6x Basalt"),
    ("589", "tok/s", "8 requests at once, in total", "peak 676 tok/s"),
    ("6,232", "tok/s", "reading a 32K-token prompt", "peak 6,476 tok/s"),
    ("272", "tok/s", "average of 15 writing tests", "C++, C# and JS"),
]
W, H = 1120, 316
COLS, PAD, GAP = 3, 24, 16
TW = (W - 2 * PAD - (COLS - 1) * GAP) / COLS
TH = (H - 2 * PAD - GAP) / 2
MONO = "Cascadia Mono, Consolas, Menlo, 'DejaVu Sans Mono', monospace"

s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" '
     'aria-label="Nibbler speeds: ' + escape("; ".join(f"{n} {u} {w}" for n, u, w, _ in TILES)) + '">']
s.append('<defs>'
         '<linearGradient id="n" x1="0" y1="0" x2="1" y2="0">'
         '<stop offset="0" stop-color="#5eead4"/><stop offset="0.45" stop-color="#60a5fa"/>'
         '<stop offset="1" stop-color="#a78bfa"/></linearGradient>'
         '<linearGradient id="n2" x1="0" y1="0" x2="1" y2="0">'
         '<stop offset="0" stop-color="#a78bfa"/><stop offset="1" stop-color="#f472b6"/></linearGradient>'
         '<linearGradient id="bg" x1="0" y1="0" x2="0" y2="1">'
         '<stop offset="0" stop-color="#151a2b"/><stop offset="1" stop-color="#0b0d14"/></linearGradient>'
         '</defs>')
s.append(f'<rect width="{W}" height="{H}" rx="14" fill="url(#bg)"/>')
for i, (num, unit, what, detail) in enumerate(TILES):
    c, r = i % COLS, i // COLS
    x, y = PAD + c * (TW + GAP), PAD + r * (TH + GAP)
    grad = 'url(#n)' if (c + r) % 2 == 0 else 'url(#n2)'
    s.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{TW:.1f}" height="{TH:.1f}" rx="10" fill="#111626" stroke="#232a40"/>')
    s.append(f'<rect x="{x:.1f}" y="{y + 14:.1f}" width="3" height="{TH - 28:.1f}" rx="1.5" fill="{grad}"/>')
    s.append(f'<text x="{x + 22:.1f}" y="{y + 60:.1f}" font-family="{MONO}" font-size="44" font-weight="700" '
             f'fill="{grad}">{escape(num)}<tspan font-size="18" font-weight="400" fill="#8b93a7" dx="8">{unit}</tspan></text>')
    s.append(f'<text x="{x + 22:.1f}" y="{y + 90:.1f}" font-family="{MONO}" font-size="15" fill="#e5e7eb">{escape(what)}</text>')
    s.append(f'<text x="{x + 22:.1f}" y="{y + 113:.1f}" font-family="{MONO}" font-size="12.5" fill="#6b7389">{escape(detail)}</text>')
s.append('</svg>')
open(out, 'w', encoding='utf-8', newline='\n').write("\n".join(s) + "\n")
