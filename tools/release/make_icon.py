"""Writes installer/nibbler.ico, the shortcuts' icon: Nibbler's mark (docs/brand/mark.py), white on transparent, at
16, 24, 32, 48, 64, 128 and 256 pixels. Every size is drawn at its own size with the grooves the mark has there (six
from 48 px, three from 24, one below), not scaled from another; each is stored as PNG inside the ICO (Windows Vista
and later). Needs numpy (mark.py's coverage).

usage: python -I tools/release/make_icon.py [out.ico]
"""
import importlib.util, os, struct, sys, zlib

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SIZES = (16, 24, 32, 48, 64, 128, 256)


def load_mark():
    sys.dont_write_bytecode = True                    # no __pycache__ left in docs/brand
    spec =importlib.util.spec_from_file_location('mark', os.path.join(REPO, 'docs', 'brand', 'mark.py'))
    mark = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mark)
    return mark


def png(mark, size):
    cov = mark.coverage(size, size)
    rows = []
    for y in range(size):
        row = bytearray(b'\x00')                       # filter type 0
        for x in range(size):
            row += bytes((255, 255, 255, int(round(255 * float(cov[y][x])))))
        rows.append(bytes(row))

    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data) & 0xFFFFFFFF)
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', size, size, 8, 6, 0, 0, 0)) +
            chunk(b'IDAT', zlib.compress(b''.join(rows), 9)) + chunk(b'IEND', b''))


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, 'installer', 'nibbler.ico')
    mark = load_mark()
    images = [png(mark, s) for s in SIZES]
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
