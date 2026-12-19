#!/usr/bin/env python3
"""Prepare chatterbox-ja.dict, the dictionary the Chatterbox multilingual tokenizer
reads Japanese kanji with (src/framework/text/pronunciation/japanese_kanji.cpp).

Input: the source files of IPAdic as distributed with MeCab
(github.com/taku910/mecab, folder mecab-ipadic: the *.csv word lists, matrix.def,
char.def, unk.def; EUC-JP). Its licence (NAIST and ICOT terms: use, reproduction
and distribution permitted, the notice kept) is LICENSE.ipadic next to this
script; it must travel with the dictionary.

    python tools/gguf/chatterbox/chatterbox_ja_dict_prepare.py --ipadic path/to/mecab-ipadic --output chatterbox-ja.dict
    python tools/gguf/chatterbox/chatterbox_ja_dict_prepare.py --fetch path/to/cache --output chatterbox-ja.dict

--fetch downloads the source files of the pinned commit (about 50 MB) into the
given cache directory, once, and checks that the dictionary built from them is
the expected one (SHA-256). No dependency beyond the Python standard library.

Install the result next to the Chatterbox model file (or in a safetensors
package directory) as chatterbox-ja.dict; without it Japanese is accepted in
kana only.

The file holds what a MeCab-style lattice search needs, and nothing else: each
word's surface, connection ids and cost, the connection matrix, the character
categories and the unknown-word templates; and the reading, in hiragana, of the
words written with kanji (the only ones the tokenizer rewrites). Words that
differ only by features the search does not use are merged, keeping the lowest
cost.

Layout (little-endian), read by engine::text::IpadicKanjiReader:
    char[8]  "CBJADIC1"
    u32      n_ids, n_surfaces, n_entries, surface_bytes, reading_bytes,
             n_categories, n_ranges, n_unknown
    i16      matrix[n_ids * n_ids]        cost of (right id of the left word,
                                          left id of the right word)
    u32      surface_offset[n_surfaces + 1]   into the surface blob; surfaces
                                              sorted by their UTF-8 bytes
    u32      first_entry[n_surfaces + 1]
    u16      left_id[n_entries]
    u16      right_id[n_entries]
    i16      cost[n_entries]
    u32      reading_offset[n_entries]    into the reading blob, or 0xFFFFFFFF
    bytes    surface blob
    bytes    reading blob (NUL-terminated strings)
    u8[4]    per category: invoke, group, length, 0
    u32[4]   per range: first codepoint, last, category bit mask, default
             category; sorted, not overlapping (elsewhere: category 0)
    u16[3], i16   per unknown template: category, left id, right id, cost

--analysis uses magic IPADIC02. Reading offsets instead address NUL-terminated
IPADIC features (S for system or U for user, POS and five fields separated
by ASCII unit separators). Word costs are signed 32-bit for user dictionaries.
The unknown templates are followed by their NUL-terminated POS strings in order.
"""
import argparse
import hashlib
import csv
import struct
import sys
from array import array
from pathlib import Path

NO_READING = 0xFFFFFFFF

# What --fetch downloads, and the dictionary it must give.
SOURCE = "https://raw.githubusercontent.com/taku910/mecab/61b90ba6e669dc2d7d533d4a80d206f3b31d52b1/mecab-ipadic/"
SOURCE_FILES = [
    "Adj.csv", "Adnominal.csv", "Adverb.csv", "Auxil.csv", "Conjunction.csv", "Filler.csv",
    "Interjection.csv", "Noun.adjv.csv", "Noun.adverbal.csv", "Noun.csv", "Noun.demonst.csv",
    "Noun.nai.csv", "Noun.name.csv", "Noun.number.csv", "Noun.org.csv", "Noun.others.csv",
    "Noun.place.csv", "Noun.proper.csv", "Noun.verbal.csv", "Others.csv", "Postp-col.csv",
    "Postp.csv", "Prefix.csv", "Suffix.csv", "Symbol.csv", "Verb.csv",
    "matrix.def", "char.def", "unk.def", "COPYING",
]
EXPECTED_SHA256 = "808df70449e6868059dc1c62e50b7cd073a183c3ccbaecbe00bde3d4a841d42f"


def fetch(cache: Path) -> Path:
    import urllib.request
    cache.mkdir(parents=True, exist_ok=True)
    for name in SOURCE_FILES:
        target = cache / name
        if target.exists():
            continue
        print(f"fetching {name}")
        with urllib.request.urlopen(SOURCE + name) as r:
            data = r.read()
        part = target.with_name(name + ".part")
        part.write_bytes(data)
        part.replace(target)
    digest = hashlib.sha256()
    for name in SOURCE_FILES:
        digest.update((cache / name).read_bytes())
    if digest.hexdigest() != "6f5b78de94f436ab78e2a85331b50674f6f5209dca4325dd29ec57cd9edfdd88":
        sys.exit(f"Unexpected IPADIC sources in {cache}")
    return cache


def is_kanji(ch: str) -> bool:
    return 0x4E00 <= ord(ch) <= 0x9FFF


def to_hiragana(katakana: str) -> str:
    return "".join(chr(ord(c) - 0x60) if 0x30A1 <= ord(c) <= 0x30F6 else c for c in katakana)


def read_lines(path: Path):
    return path.read_text(encoding="euc_jp").splitlines()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--ipadic", type=Path, help="a mecab-ipadic source directory")
    source.add_argument("--fetch", type=Path, metavar="CACHE",
                        help="download the pinned IPAdic sources into CACHE and check the result")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--analysis", action="store_true",
                        help="Write IPADIC02 with full lexical features for native morphological analysis")
    parser.add_argument("--user-dictionary", type=Path, help="Additional UTF-8 IPADIC or simple CSV for --analysis")
    args = parser.parse_args()
    if args.user_dictionary and not args.analysis:
        parser.error("--user-dictionary requires --analysis")
    fetched = args.fetch is not None
    src = fetch(args.fetch) if fetched else args.ipadic
    out = args.output
    if fetched and sorted(p.name for p in src.glob("*.csv")) != sorted(n for n in SOURCE_FILES if n.endswith(".csv")):
        sys.exit(f"{src} holds other word lists than the pinned ones: empty it and run again")

    # Connection matrix: "<right id of the left word> <left id of the right word> <cost>".
    lines = read_lines(src / "matrix.def")
    lsize, rsize = map(int, lines[0].split())
    if lsize != rsize:
        sys.exit("matrix.def is not square")
    n_ids = lsize
    matrix = array("h", [0]) * (n_ids * n_ids)
    for line in lines[1:]:
        if not line.strip():
            continue
        r, l, cost = map(int, line.split())
        matrix[r * n_ids + l] = cost

    # Character categories. A later line of char.def replaces an earlier one
    # for the codepoints it names.
    categories = []  # (name, invoke, group, length)
    index = {}
    per_cp = {}
    for line in read_lines(src / "char.def"):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if parts[0].startswith("0x"):
            lo, _, hi = parts[0].partition("..")
            lo, hi = int(lo, 16), int(hi or lo, 16)
            cats = [index[name] for name in parts[1:]]
            mask = 0
            for c in cats:
                mask |= 1 << c
            for cp in range(lo, hi + 1):
                per_cp[cp] = (mask, cats[0])
        else:
            index[parts[0]] = len(categories)
            categories.append((parts[0], int(parts[1]), int(parts[2]), int(parts[3])))
    if [c[0] for c in categories[:2]] != ["DEFAULT", "SPACE"] or len(categories) > 32:
        sys.exit("unexpected categories in char.def")
    ranges = []
    for cp in sorted(per_cp):
        mask, default = per_cp[cp]
        if ranges and ranges[-1][1] == cp - 1 and ranges[-1][2:] == [mask, default]:
            ranges[-1][1] = cp
        else:
            ranges.append([cp, cp, mask, default])

    unknown = []
    unknown_pos = []
    for row in csv.reader(read_lines(src / "unk.def")):
        unknown_pos.append(",".join(row[4:8]))
        unknown.append((index[row[0]], int(row[1]), int(row[2]), int(row[3])))

    # Words: surface, left id, right id, cost, ..., reading at field 11.
    words = {}  # surface -> {(lid, rid, reading): cost}
    def add(row, user=False):
        if user and len(row) == 3:
            surface, pos, reading = row
            row = [surface, "0", "0", "-100000", pos, "*", "*", "*", "*", "*", surface, reading, reading]
        surface, lid, rid, cost = row[0], int(row[1]), int(row[2]), int(row[3])
        reading = None
        if args.analysis:
            if len(row) != 13:
                raise ValueError(f"Expected 13 IPADIC columns for {surface}")
            if any("\0" in field or "\x1f" in field for field in row):
                raise ValueError("Invalid delimiter in IPADIC entry")
            reading = ("U" if user else "S") + "\x1f".join([",".join(row[4:8]), *row[8:]])
        elif any(is_kanji(c) for c in surface) and len(row) > 11 and row[11] != "*":
            reading = to_hiragana(row[11])
        key = (lid, rid, reading)
        entries = words.setdefault(surface, {})
        if key not in entries or cost < entries[key]:
            entries[key] = cost

    files = (src / f for f in SOURCE_FILES if f.endswith(".csv")) if fetched else src.glob("*.csv")
    for path in sorted(files):
        for row in csv.reader(read_lines(path)):
            add(row)
    if args.user_dictionary:
        with args.user_dictionary.open(encoding="utf-8", newline="") as stream:
            for row in csv.reader(stream):
                add(row, user=True)

    surfaces = sorted(words, key=lambda s: s.encode("utf-8"))
    surface_blob = bytearray()
    surface_offset = array("I")
    first_entry = array("I")
    left_id, right_id, costs, reading_offset = array("H"), array("H"), array("i" if args.analysis else "h"), array("I")
    reading_blob = bytearray()
    reading_at = {}
    for surface in surfaces:
        surface_offset.append(len(surface_blob))
        surface_blob += surface.encode("utf-8")
        first_entry.append(len(left_id))
        for (lid, rid, reading), cost in sorted(words[surface].items(), key=lambda kv: kv[1]):
            left_id.append(lid)
            right_id.append(rid)
            costs.append(cost)
            if reading is None:
                reading_offset.append(NO_READING)
            else:
                if reading not in reading_at:
                    reading_at[reading] = len(reading_blob)
                    reading_blob += reading.encode("utf-8") + b"\0"
                reading_offset.append(reading_at[reading])
    surface_offset.append(len(surface_blob))
    first_entry.append(len(left_id))

    if sys.byteorder != "little":
        for a in (matrix, surface_offset, first_entry, left_id, right_id, costs, reading_offset):
            a.byteswap()
    with out.open("wb") as f:
        f.write(b"IPADIC02" if args.analysis else b"CBJADIC1")
        f.write(struct.pack("<8I", n_ids, len(surfaces), len(left_id), len(surface_blob),
                            len(reading_blob), len(categories), len(ranges), len(unknown)))
        for a in (matrix, surface_offset, first_entry, left_id, right_id, costs, reading_offset):
            f.write(a.tobytes())
        f.write(surface_blob)
        f.write(reading_blob)
        for _, invoke, group, length in categories:
            f.write(struct.pack("<4B", invoke, group, length, 0))
        for lo, hi, mask, default in ranges:
            f.write(struct.pack("<4I", lo, hi, mask, default))
        for cat, lid, rid, cost in unknown:
            f.write(struct.pack("<3Hh", cat, lid, rid, cost))
        if args.analysis:
            for pos in unknown_pos:
                f.write(pos.encode("utf-8") + b"\0")
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"Wrote {out}: {out.stat().st_size} bytes, {len(surfaces)} surfaces, "
          f"{len(left_id)} entries, {len(reading_at)} readings, {len(ranges)} ranges, sha256 {digest}")
    if fetched and not args.analysis and digest != EXPECTED_SHA256:
        out.unlink()
        sys.exit(f"the dictionary is not the expected one ({EXPECTED_SHA256}): a download is damaged; "
                 f"empty {src} and run again")


if __name__ == "__main__":
    main()
