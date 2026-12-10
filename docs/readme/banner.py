# Writes Nibbler's README banner: a colour ASCII-art SVG (block-letter logo, a pixel critter eating nibbles).
import sys
from xml.sax.saxutils import escape

out = sys.argv[1]
FS = 16                 # font size
CW = 9.6                # one character cell, forced with textLength so every font lines up
LH = 17                 # line advance of the critter's pixels
LL = 20                 # line advance of the logo (box glyphs meet at about 1.2 em)

LOGO = {
 'N': ["███╗   ██╗", "████╗  ██║", "██╔██╗ ██║", "██║╚██╗██║", "██║ ╚████║", "╚═╝  ╚═══╝"],
 'I': ["██╗", "██║", "██║", "██║", "██║", "╚═╝"],
 'B': ["██████╗ ", "██╔══██╗", "██████╔╝", "██╔══██╗", "██████╔╝", "╚═════╝ "],
 'L': ["██╗     ", "██║     ", "██║     ", "██║     ", "███████╗", "╚══════╝"],
 'E': ["███████╗", "██╔════╝", "█████╗  ", "██╔══╝  ", "███████╗", "╚══════╝"],
 'R': ["██████╗ ", "██╔══██╗", "██████╔╝", "██╔══██╗", "██║  ██║", "╚═╝  ╚═╝"],
}
word = "NIBBLER"
logo = [" ".join(LOGO[c][r] for c in word) for r in range(6)]
assert len({len(l) for l in logo}) == 1

SPRITE = [
    "...Y......Y...",
    "....D....D....",
    "...DDDDDDDD...",
    "..DPPPPPPPPD..",
    ".DPWWPPPWWPPD.",
    ".DPWKPPPWKPPD.",
    ".DPPPPPPPPP...",
    ".DPCCPPPPP....",
    ".DPPPPPPPPP...",
    "..DPPPPPPPPD..",
    "...DDDDDDDD...",
    "....FF..FF....",
]
COL = {'Y': '#facc15', 'D': '#6d28d9', 'P': '#a78bfa', 'W': '#f8fafc', 'K': '#0f0a1e', 'C': '#f472b6', 'F': '#7c3aed'}
assert len({len(r) for r in SPRITE}) == 1

W, H = 1120, 300
bg = '#0b0d14'
s = []
s.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" '
         'aria-label="Nibbler: a small critter eating 4-bit nibbles next to the word NIBBLER">')
s.append('<defs>'
         '<linearGradient id="g" gradientUnits="userSpaceOnUse" x1="400" y1="0" x2="970" y2="0">'
         '<stop offset="0" stop-color="#5eead4"/><stop offset="0.35" stop-color="#60a5fa"/>'
         '<stop offset="0.7" stop-color="#a78bfa"/><stop offset="1" stop-color="#f472b6"/></linearGradient>'
         '<linearGradient id="shade" x1="0" y1="0" x2="0" y2="1">'
         '<stop offset="0" stop-color="#151a2b"/><stop offset="1" stop-color="#0b0d14"/></linearGradient>'
         '</defs>')
s.append(f'<rect width="{W}" height="{H}" rx="14" fill="url(#shade)"/>')
font = 'font-family="Cascadia Mono, Consolas, Menlo, \'DejaVu Sans Mono\', monospace" font-size="%d"' % FS
s.append(f'<g {font} xml:space="preserve">')

def cells(x0, y, text, cw, attrs=''):
    xs = [f"{x0 + i * cw:.1f}" for i, ch in enumerate(text) if ch != ' ']
    t = ''.join(ch for ch in text if ch != ' ')
    return f'<text x="{" ".join(xs)}" y="{y}" {attrs}>{escape(t)}</text>' if t else ''

# Faint binary rain in the background.
rain = "0110 1011 0011 1110 0101 1001 0111 1100 1010 0001 1101 0100"
for i, y in enumerate(range(28, H - 10, 34)):
    off = (i * 7) % 12
    txt = (rain[off * 5:] + " " + rain)[:64]
    s.append(f'<text x="{W - 64 * CW * 0.75 - 16}" y="{y}" font-size="{FS * 0.75}" fill="#171c2f" '
             f'textLength="{64 * CW * 0.75}" lengthAdjust="spacingAndGlyphs">{escape(txt)}</text>')

# The critter: every pixel two block characters, runs of one colour in one tspan.
cx, cy = 40, 60
for r, row in enumerate(SPRITE):
    y = cy + r * LH
    for c in set(row) - {'.'}:
        line = ''.join('██' if ch == c else '  ' for ch in row)
        s.append(cells(cx, y, line, CW, f'fill="{COL[c]}"'))

# Nibbles flying into the mouth (rows 6-8 of the sprite are the open mouth).
mouth_y = cy + 7 * LH
mx = cx + 12 * 2 * CW
crumbs = [("·", '#facc15', 0, -9), ("˙", '#fde68a', 14, 11), ("·", '#f472b6', 26, -4)]
for ch, c, dx, dy in crumbs:
    s.append(f'<text x="{mx + dx}" y="{mouth_y + dy}" fill="{c}">{ch}</text>')
nib = ["1011", "0110", "1101", "0011", "1110", "1001", "0101"]
ncol = ['#f472b6', '#a78bfa', '#60a5fa', '#5eead4', '#60a5fa', '#a78bfa', '#f472b6']
x = mx + 44
for k, (t, c) in enumerate(zip(nib, ncol)):
    op = 0.35 + 0.65 * (len(nib) - k) / len(nib)
    s.append(f'<text x="{x:.1f}" y="{mouth_y}" fill="{c}" opacity="{op:.2f}" textLength="{4 * CW}" '
             f'lengthAdjust="spacingAndGlyphs">{t}</text>')
    x += 6 * CW

# The logo.
lx, ly = 400, 52
for r, line in enumerate(logo):
    s.append(cells(lx, ly + r * LL, line, CW, 'fill="url(#g)"'))

# Taglines.
s.append(f'<text x="{lx}" y="{ly + 6 * LL + 50}" fill="#e5e7eb" font-size="20">streams 4-bit weights at memory speed</text>')
s.append(f'<text x="{lx}" y="{ly + 6 * LL + 80}" fill="#8b93a7" font-size="14">'
         'Qwen4-35B-A3B  ·  NVFP4  ·  DFlash 2  ·  C++ &amp; CUDA, nothing else  ·  one GPU</text>')
s.append('</g></svg>')
open(out, 'w', encoding='utf-8', newline='\n').write("\n".join(s) + "\n")
print("logo width", len(logo[0]) * CW + lx, "of", W)
