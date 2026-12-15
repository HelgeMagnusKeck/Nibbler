# Writes Nibbler's README banner (banner.svg): the mark (docs/brand/mark.py, all six grooves), the word NIBBLER and
# the tagline, white and grey on a dark band, so it reads on GitHub's light and dark themes alike. Flat, one colour.
#   python -I docs/readme/banner.py docs/readme/banner.svg
import importlib.util, os, sys
from xml.sax.saxutils import escape

out = sys.argv[1]
sys.dont_write_bytecode = True                        # no __pycache__ left in docs/brand
spec =importlib.util.spec_from_file_location(
    'mark', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'brand', 'mark.py'))
mark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mark)

W, H = 1120, 240
BAND, WHITE, GREY = '#111111', '#ffffff', '#9c9c9c'
SANS = "system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"
MARK = 200                    # the mark's square; the brain fills its width less 1/32 a side
WORD, WORD_W = 96, 490        # the word's size and its width, forced (lengthAdjust spacing) so every font lines up
GAP = 32
TAG = 'streams 4-bit weights at memory speed'

x0 = (W - (MARK + GAP + WORD_W)) / 2
mx, my = x0, (H - MARK) / 2
tx = x0 + MARK + GAP
mask, rect = mark.svg_parts(MARK, 'big', mx, my, WHITE, 'mark')
s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" '
     'aria-label="Nibbler: a brain with a Pac-Man mouth next to the word NIBBLER">',
     f'<defs>{mask}</defs>',
     f'<rect width="{W}" height="{H}" rx="14" fill="{BAND}"/>',
     rect,
     f'<text x="{tx:.0f}" y="132" font-family="{SANS}" font-size="{WORD}" font-weight="700" fill="{WHITE}" '
     f'textLength="{WORD_W}" lengthAdjust="spacing">NIBBLER</text>',
     f'<text x="{tx + 4:.0f}" y="176" font-family="{SANS}" font-size="24" fill="{GREY}">{escape(TAG)}</text>',
     '</svg>']
open(out, 'w', encoding='utf-8', newline='\n').write("\n".join(s) + "\n")
print(out, f'{W} x {H}, mark at {mx:.0f}, {my:.0f}, word at {tx:.0f}')
