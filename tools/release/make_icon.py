"""Writes installer/nibbler.ico: the README's pixel critter (docs/readme/banner.py SPRITE and COL, read as literals,
never run) on a transparent 16 x 16 grid, nearest-neighbour scaled to 16, 24, 32, 48, 64, 128 and 256 pixels, each
stored as PNG inside the ICO (Windows Vista and later). Standard library only.

usage: python -I tools/release/make_icon.py [out.ico]
"""
import ast, os, struct, sys, zlib

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SIZES = (16, 24, 32, 48, 64, 128, 256)
GRID = 16


def banner_literals():
    """SPRITE and COL from docs/readme/banner.py"""
    tree = ast.parse(open(os.path.join(REPO, 'docs', 'readme', 'banner.py'), encoding='utf-8').read())
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and getattr(node.targets[0], 'id', '') in ('SPRITE', 'COL'):
            found[node.targets[0].id] = ast.literal_eval(node.value)
    return found['SPRITE'], found['COL']


def grid():
    """GRID x GRID cells of RGBA, the sprite centred (transparent around it)"""
    sprite, col = banner_literals()
    h, w = len(sprite), len(sprite[0])
    y0, x0 = (GRID - h) // 2, (GRID - w) // 2
    cells = [[(0, 0, 0, 0)] * GRID for _ in range(GRID)]
    for y, row in enumerate(sprite):
        for x, c in enumerate(row):
            if c in col:
                v = col[c].lstrip('#')
                cells[y0 + y][x0 + x] = (int(v[0:2], 16), int(v[2:4], 16), int(v[4:6], 16), 255)
    return cells


def png(cells, size):
    rows = []
    for py in range(size):
        cy = py * GRID // size
        row = bytearray(b'\x00')                       # filter type 0
        for px in range(size):
            row += bytes(cells[cy][px * GRID // size])
        rows.append(bytes(row))

    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data) & 0xFFFFFFFF)
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', size, size, 8, 6, 0, 0, 0)) +
            chunk(b'IDAT', zlib.compress(b''.join(rows), 9)) + chunk(b'IEND', b''))


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, 'installer', 'nibbler.ico')
    cells = grid()
    images = [png(cells, s) for s in SIZES]
    head = struct.pack('<HHH', 0, 1, len(images))
    offset = len(head) + 16 * len(images)
    entries, data = b'', b''
    for s, im in zip(SIZES, images):
        entries += struct.pack('<BBBBHHII', s % 256, s % 256, 0, 0, 1, 32, len(im), offset + len(data))
        data += im
    with open(out, 'wb') as f:
        f.write(head + entries + data)
    print(f'{out}: {len(SIZES)} sizes ({", ".join(map(str, SIZES))} px), {len(head + entries + data):,} bytes')


if __name__ == '__main__':
    main()
