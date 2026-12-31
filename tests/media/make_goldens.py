"""make_goldens.py - writes data/decoded.bin, the pixels Pillow gives for the pictures in data/: what the server's own
decoders are held against. Needs Pillow; run it only when a picture is added.

usage: python make_goldens.py

The file: for each picture a line "<name> <width> <height>\n" and then its pixels, R G B, row by row, turned upright and
laid on white.
"""
import pathlib

from PIL import Image, ImageOps

DATA = pathlib.Path(__file__).resolve().parent / "data"
NAMES = ["alpha_48x40.png", "small_24x16.bmp", "small_24x16.gif", "small_24x16.tiff", "lossless_72x56.webp",
         "photo_120x80.jpg"] + [f"exif_{i}.jpg" for i in range(1, 9)]

with open(DATA / "decoded.bin", "wb") as out:
    for name in NAMES:
        with Image.open(DATA / name) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode in ("RGBA", "LA") or "transparency" in im.info:
                rgba = im.convert("RGBA")
                im = Image.new("RGB", rgba.size, (255, 255, 255))
                im.paste(rgba, mask=rgba.getchannel("A"))
            im = im.convert("RGB")
            out.write(f"{name} {im.width} {im.height}\n".encode())
            out.write(im.tobytes())
print("wrote", DATA / "decoded.bin")
