"""Writes tests/text/golden.bin: texts and the token ids the reference tokenizer (tools/ref/tokenizer_ref.py) gives for
them, for text_tests to reproduce. Deterministic (fixed seeds); takes about a minute.

    python -I tests/text/make_golden.py

Texts: this repository's own source and documents (C++, CUDA, Python, PowerShell, CMake, Markdown), the chat prompts of
tests/golden/basalt (with control-token text), prose made of the letters of 24 scripts, emoji sequences, combining
marks, white-space runs, contractions, long runs of one character, many short random strings over an alphabet of the
characters the pre-split pattern tells apart, special-token text, invalid UTF-8 and random bytes, and a sample of every
32nd code point. Each text is encoded both ways (special-token text as text, and as special tokens); bytes that are not
valid UTF-8 are read as Python's bytes.decode("utf-8", "replace") reads them.

Also written: token-id sequences with the text Python's bytes.decode("utf-8", "replace") makes of their bytes (for the
UTF-8 stream), and the class of every code point by the regex module as runs (for the scanner's table).

Format, little-endian: b"FP4TOKG1"; u32 case count; per case: u8 flags (1: ids with special tokens follow), u32 name
length, name, u32 text length, text, u32 id count, ids as LEB128, [u32 id count, ids]; u32 stream count; per stream:
u32 id count, ids, u32 length, text; u32 run count; per run: u32 first code point, u8 class (0 other, 1 L, 2 M, 3 N,
4 \\s).
"""
from __future__ import annotations

import json
import random
import struct
import sys
import time
from pathlib import Path

import regex

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "ref"))
from tokenizer_ref import Tokenizer  # noqa: E402

OUT = Path(__file__).resolve().parent / "golden.bin"
SOURCE_SUFFIXES = {".cpp", ".h", ".cu", ".cuh", ".py", ".ps1", ".md", ".cmd", ".txt", ".cmake"}
SOURCE_BUDGET = 1_200_000


def leb128(ids: list[int]) -> bytes:
    out = bytearray()
    for v in ids:
        while v >= 0x80:
            out.append(v & 0x7F | 0x80)
            v >>= 7
        out.append(v)
    return bytes(out)


def repo_sources() -> list[tuple[str, bytes]]:
    files = []
    for top in ("src", "tools", "docs", "lab", "probe"):
        for p in sorted((REPO / top).rglob("*")):
            if p.is_file() and (p.suffix in SOURCE_SUFFIXES or p.name == "CMakeLists.txt") and p.stat().st_size <= 150_000:
                if "__pycache__" in p.parts or p.name == "unicode_tables.inc":
                    continue
                files.append(p)
    files.sort(key=lambda p: (p.suffix, str(p)))
    out, total = [], 0
    rng = random.Random(1)
    rng.shuffle(files)
    for p in files:
        data = p.read_bytes()
        if total + len(data) > SOURCE_BUDGET:
            continue
        total += len(data)
        out.append(("file:" + p.relative_to(REPO).as_posix(), data))
    return out


def basalt_prompts() -> list[tuple[str, bytes]]:
    out = []
    for p in sorted((REPO / "tests" / "golden" / "basalt").glob("*/*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        text = (d.get("prompt") or {}).get("text")
        if isinstance(text, str) and text:
            out.append(("prompt:" + p.parent.name + "/" + p.stem, text.encode("utf-8")))
    return out


def letters(lo: int, hi: int, cls: str = "L") -> list[str]:
    rx = regex.compile(r"\p{%s}" % cls)
    return [chr(c) for c in range(lo, hi + 1) if rx.match(chr(c))]


SCRIPTS = {
    "latin": (letters(0x41, 0x5A) + letters(0x61, 0x7A) * 4 + letters(0xC0, 0x17F), [], "0123456789"),
    "latin_ext": (letters(0x180, 0x24F) + letters(0x1E00, 0x1EFF), letters(0x300, 0x36F, "M"), "0123456789"),
    "greek": (letters(0x391, 0x3C9) + letters(0x1F00, 0x1FBC), [], "0123456789"),
    "cyrillic": (letters(0x400, 0x4FF), [], "0123456789"),
    "armenian": (letters(0x531, 0x587), [], "0123456789"),
    "hebrew": (letters(0x5D0, 0x5EA), letters(0x591, 0x5C7, "M"), "0123456789"),
    "arabic": (letters(0x620, 0x64A) + letters(0x671, 0x6D3), letters(0x64B, 0x65F, "M"), "٠١٢٣٤٥٦٧٨٩"),
    "devanagari": (letters(0x904, 0x939), letters(0x93E, 0x94D, "M"), "०१२३४५६७८९"),
    "bengali": (letters(0x985, 0x9B9), letters(0x9BE, 0x9CD, "M"), "০১২৩৪৫৬৭৮৯"),
    "tamil": (letters(0xB85, 0xBB9), letters(0xBBE, 0xBCD, "M"), "௦௧௨௩௪௫௬௭௮௯"),
    "thai": (letters(0xE01, 0xE30), letters(0xE31, 0xE4E, "M"), "๐๑๒๓๔๕๖๗๘๙"),
    "georgian": (letters(0x10D0, 0x10FA), [], "0123456789"),
    "ethiopic": (letters(0x1200, 0x135A), letters(0x135D, 0x135F, "M"), "፩፪፫፬፭፮፯፰፱"),
    "hangul": (letters(0xAC00, 0xD7A3), [], "0123456789"),
    "kana": (letters(0x3041, 0x3096) + letters(0x30A1, 0x30FA), letters(0x3099, 0x309A, "M"), "０１２３４５６７８９"),
    "cjk": (letters(0x4E00, 0x9FFF), [], "0123456789一二三"),
    "cjk_ext": (letters(0x20000, 0x2A6DF) + letters(0x30000, 0x3134A), [], "0123456789"),
    "khmer": (letters(0x1780, 0x17B3), letters(0x17B6, 0x17D3, "M"), "០១២៣៤៥៦៧៨៩"),
    "myanmar": (letters(0x1000, 0x102A), letters(0x102B, 0x103E, "M"), "၀၁၂၃၄၅၆၇၈၉"),
    "tibetan": (letters(0xF40, 0xF6C), letters(0xF71, 0xF84, "M"), "༠༡༢༣༤༥༦༧༨༩"),
    "sinhala": (letters(0xD85, 0xDC6), letters(0xDCA, 0xDDF, "M"), "0123456789"),
    "mongolian": (letters(0x1820, 0x1878), [], "᠐᠑᠒᠓᠔᠕᠖᠗᠘᠙"),
    "cherokee": (letters(0x13A0, 0x13F5), [], "0123456789"),
    "math_alnum": (letters(0x1D400, 0x1D7CB), [], "𝟎𝟏𝟐𝟑𝟒𝟓𝟔𝟕𝟖𝟗"),
}
PUNCT = list(".,;:!?-()\"'«»“”‘’—…/") + ["。", "、", "，", "「", "」", "،", "؟", "।", "॥", "፡", "።", "·"]
SPACES = [" "] * 30 + ["\n", "\n\n", "\t", " ", "　", " \n", "\r\n"]


def prose(rng: random.Random, script: str, size: int) -> str:
    alpha, marks, digits = SCRIPTS[script]
    out, n = [], 0
    while n < size:
        k = rng.randint(1, 12)
        w = []
        for _ in range(k):
            w.append(rng.choice(alpha))
            if marks and rng.random() < 0.35:
                w.append(rng.choice(marks))
        if rng.random() < 0.05:
            w = [rng.choice(digits) for _ in range(rng.randint(1, 6))]
        if rng.random() < 0.03:
            w = [rng.choice(letters(0x61, 0x7A)) for _ in range(rng.randint(2, 9))]  # a Latin word inside
        word = "".join(w)
        if rng.random() < 0.15:
            word += rng.choice(PUNCT)
        if rng.random() < 0.05:
            word = rng.choice(PUNCT) + word
        out.append(word)
        out.append(rng.choice(SPACES))
        n += len(word) + 1
    return "".join(out)


EMOJI = ["😀", "👍", "👍🏽", "👨‍👩‍👧‍👦", "🏳️‍🌈", "🇩🇪", "🇯🇵", "🇺🇸", "❤️", "❤", "1️⃣", "#️⃣", "*️⃣", "🧑🏿‍💻", "👩‍❤️‍👨",
         "🫠", "🦀", "🐍", "✅", "⚠️", "©️", "™", "🔥🔥🔥", "🏴󠁧󠁢󠁳󠁣󠁴󠁿", "🤷‍♂️", "☺︎", "🀄", "🃏", "‍", "️", "︎"]


def emoji_text(rng: random.Random, size: int) -> str:
    out, n = [], 0
    words = ["ok", "done", "Fix", "build", "test", "x", "über", "日本", "42", "", ""]
    while n < size:
        piece = rng.choice(EMOJI) if rng.random() < 0.6 else rng.choice(words)
        out.append(piece)
        out.append(rng.choice(["", "", " ", " ", "\n", "!", ", "]))
        n += len(piece) + 1
    return "".join(out)


MARKS = letters(0x300, 0x36F, "M") + ["⃣", "ั", "ि", "॑", "ִ", "᪰", "︠", "\U0001e000"]


def combining_text(rng: random.Random, size: int) -> str:
    bases = list("aeiouAZnN09 .!-_'\n\t") + ["é", "中", "😀", "ß", " ", "٣", "Ⅻ", "½"]
    out, n = [], 0
    while n < size:
        out.append(rng.choice(bases) if rng.random() < 0.7 else "")
        for _ in range(rng.choice([0, 1, 1, 2, 3, 8])):
            out.append(rng.choice(MARKS))
        n += 3
    return "".join(out)


# characters the pattern tells apart: letters (ASCII, Latin-1, CJK, new in Unicode 16/17), marks, digits and other
# numbers, each kind of white space, \r and \n, the apostrophes, punctuation and symbols, ZWJ, emoji, U+FFFD
ALPHABET = (["a", "b", "s", "S", "t", "T", "r", "R", "e", "E", "v", "V", "m", "M", "l", "L", "d", "D", "k", "K", "ſ",
             "é", "ß", "中", "ㄱ", "한", "ж", "࢈", "Ᲊ", "\U0001e5d0"] +
            ["́", "̈", "ि", "️", "⃣", "ࢗ"] +
            ["0", "7", "٣", "५", "Ⅻ", "½", "²", "\U00010d40"] +
            [" ", " ", " ", "  ", "\t", "\n", "\n", "\r", "\r\n", "\x0b", "\x0c", "\x1c", "\x85", " ", " ",
             " ", " ", " ", " ", "　"] +
            ["'", "'", "’", "!", ".", ",", "-", "_", "(", ")", "<", ">", "|", "/", "\\", "{", "}", "\"", "#", "@", "$",
             "€", "©", "‍", "​", "😀", "🇩🇪", "�", "\x00", "\x7f", ""])


def short_random(rng: random.Random, alphabet: list[str], lo: int, hi: int) -> str:
    return "".join(rng.choice(alphabet) for _ in range(rng.randint(lo, hi)))


def whitespace_text(rng: random.Random) -> str:
    ws = [" ", "\t", "\n", "\r", "\r\n", "\x0b", "\x0c", "\x85", " ", " ", "　", " "]
    tail = ["", "x", "Word", "1", "!", "'s", "é", "́", "中", " x", "  ", "<|im_end|>"]
    return rng.choice(tail) + "".join(rng.choice(ws) for _ in range(rng.randint(1, 12))) + rng.choice(tail)


CONTRACTION_ALPHABET = ["'", "'", "'", "s", "S", "ſ", "t", "T", "r", "R", "e", "E", "v", "V", "m", "M", "l", "L", "d",
                        "D", "’", " ", "x", "1", "\n", "K", "K", "́"]


def specials_text(rng: random.Random, names: list[str]) -> str:
    near = ["<|im_end", "<|im_end|", "im_end|>", "<think", "</think >", "<<|im_start|>>", "<|reserved_token_248319|>",
            "<|reserved_token_248320|>", "<|reserved_token_1|>", "<tool_call>>", "<|IM_END|>", "< think>", "<>", "<|>",
            "<|endoftext|><|endoftext|>", "<tts_text_bos_single>", "<tts_text_bos>_single>"]
    parts = []
    for _ in range(rng.randint(1, 12)):
        r = rng.random()
        if r < 0.35:
            parts.append(rng.choice(names))
        elif r < 0.55:
            parts.append(rng.choice(near))
        else:
            parts.append(short_random(rng, ALPHABET, 0, 8))
    return "".join(parts)


def corrupt(rng: random.Random, data: bytes) -> bytes:
    bad = [b"\x80", b"\xbf", b"\xc0", b"\xc1\xbf", b"\xc2", b"\xe0\x80", b"\xe0\x9f\xbf", b"\xe2\x82", b"\xed\xa0\x80",
           b"\xed\xbf\xbf", b"\xef\xbf", b"\xf0\x8f\xbf\xbf", b"\xf0\x9f", b"\xf0\x9f\x98", b"\xf4\x90\x80\x80",
           b"\xf5", b"\xf8\x88\x80\x80\x80", b"\xfe", b"\xff", b"\xc3\x28", b"\xe2\x28\xa1", b"\xf0\x28\x8c\xbc"]
    out = bytearray(data)
    for _ in range(rng.randint(1, 6)):
        at = rng.randint(0, len(out))
        out[at:at] = rng.choice(bad)
    if rng.random() < 0.3 and out:
        del out[rng.randint(0, len(out) - 1)]  # may cut a character in two
    return bytes(out)


def build_cases(tok: Tokenizer) -> list[tuple[str, bytes]]:
    rng = random.Random(20261207)
    cases: list[tuple[str, bytes]] = []
    cases += repo_sources()
    cases += basalt_prompts()
    for script in SCRIPTS:
        cases.append(("prose:" + script, prose(rng, script, 6000 if script != "latin" else 30000).encode("utf-8")))
    cases.append(("emoji", emoji_text(rng, 20000).encode("utf-8")))
    cases.append(("combining", combining_text(rng, 20000).encode("utf-8")))
    for i in range(8000):
        cases.append((f"alphabet:{i}", short_random(rng, ALPHABET, 1, 24).encode("utf-8")))
    for i in range(1500):
        cases.append((f"whitespace:{i}", whitespace_text(rng).encode("utf-8")))
    for i in range(1500):
        cases.append((f"contraction:{i}", short_random(rng, CONTRACTION_ALPHABET, 1, 10).encode("utf-8")))
    names = list(tok.special)
    for i in range(800):
        cases.append((f"special:{i}", specials_text(rng, names).encode("utf-8")))
    cases.append(("special:all", "".join(names).encode("utf-8")))
    runs = ["a", "Z", "é", "中", " ", "\n", "\t", "\r\n", "!", "1", "ab", "́", "ſ", "xyz ", "😀", " a", "'s", "　",
            "-", "0x", "<|", "á"]
    for ch in runs:
        for count in (63, 64, 65, 129, 1000, 2500):
            cases.append((f"run:{count}x{ch!r}", (ch * count).encode("utf-8")))
    for n in (65, 100, 300, 1000, 2000, 4000):  # one long piece of random letters each: the heap merge
        cases.append((f"letters:{n}", "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(n)).encode()))
        cases.append((f"Letters:{n}", "".join(rng.choice("aAbBeEiInNoOsStT") for _ in range(n)).encode()))
        cases.append((f"hanzi:{n}", "".join(rng.choice("的一是不了人我在有他这中大来上国个到说们为子和你地出道") for _ in range(n)).encode()))
        cases.append((f"symbols:{n}", "".join(rng.choice("=-+*/<>!&|^~%") for _ in range(n)).encode()))
    # every 32nd code point, separated by nothing or a space (surrogates left out: not encodable)
    cps = [c for c in range(0, 0x110000, 32) if not 0xD800 <= c < 0xE000]
    for sep in ("", " "):
        cases.append((f"codepoints:{sep!r}", sep.join(chr(c) for c in cps).encode("utf-8")))
    # invalid UTF-8
    valid = [d for _, d in cases if len(d) < 400]
    for i in range(1500):
        cases.append((f"invalid:{i}", corrupt(rng, rng.choice(valid))))
    for i in range(500):
        n = rng.randint(1, 300)
        if i % 2:
            data = bytes(rng.randrange(256) for _ in range(n))
        else:  # mostly ASCII with some high bytes
            data = bytes(rng.randrange(128) if rng.random() < 0.8 else rng.randrange(128, 256) for _ in range(n))
        cases.append((f"bytes:{i}", data))
    cases.append(("bytes:64k", bytes(rng.randrange(256) for _ in range(65536))))
    return cases


def build_streams(tok: Tokenizer) -> list[tuple[list[int], bytes]]:
    rng = random.Random(7)
    high = [tok.rank[bytes([b])] for b in range(0x80, 0x100)]
    out = []
    for i in range(3000):
        n = rng.randint(1, 40)
        ids = []
        for _ in range(n):
            r = rng.random()
            if r < 0.4:
                ids.append(rng.choice(high))
            elif r < 0.9:
                ids.append(rng.randrange(len(tok.token)))
            elif r < 0.95:
                ids.append(rng.randrange(len(tok.token), len(tok.token) + 276))
            else:
                ids.append(tok.rank[bytes([rng.randrange(128)])])
        data = b"".join(tok.token_bytes(t) for t in ids)
        out.append((ids, data.decode("utf-8", "replace").encode("utf-8")))
    return out


def class_runs() -> list[tuple[int, int]]:
    rx = [(1, regex.compile(r"\p{L}")), (2, regex.compile(r"\p{M}")), (3, regex.compile(r"\p{N}")), (4, regex.compile(r"\s"))]
    runs, last = [], -1
    for c in range(0x110000):
        ch = chr(c)
        k = next((k for k, r in rx if r.match(ch)), 0)
        if k != last:
            runs.append((c, k))
            last = k
    return runs


def main() -> int:
    t0 = time.perf_counter()
    tok = Tokenizer()
    cases = build_cases(tok)
    blob = bytearray(b"FP4TOKG1")
    blob += struct.pack("<I", len(cases))
    n_text = n_ids = n_special = 0
    for name, data in cases:
        plain = tok.encode_bytes(data, allow_special=False)
        special = tok.encode_bytes(data, allow_special=True)
        differ = special != plain
        nb = name.encode("utf-8")
        blob += struct.pack("<BI", 1 if differ else 0, len(nb)) + nb + struct.pack("<I", len(data)) + data
        blob += struct.pack("<I", len(plain)) + leb128(plain)
        if differ:
            blob += struct.pack("<I", len(special)) + leb128(special)
            n_special += 1
        n_text += len(data)
        n_ids += len(plain)
    streams = build_streams(tok)
    blob += struct.pack("<I", len(streams))
    for ids, text in streams:
        blob += struct.pack("<I", len(ids)) + leb128(ids) + struct.pack("<I", len(text)) + text
    runs = class_runs()
    blob += struct.pack("<I", len(runs))
    for c, k in runs:
        blob += struct.pack("<IB", c, k)
    OUT.write_bytes(bytes(blob))
    print(f"{len(cases)} texts, {n_text} bytes, {n_ids} tokens ({n_special} texts differ with special tokens), "
          f"{len(streams)} id streams, {len(runs)} class runs -> {OUT.name} {len(blob)} bytes, "
          f"{time.perf_counter() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
