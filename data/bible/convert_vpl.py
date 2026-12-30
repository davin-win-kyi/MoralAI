"""Convert ebible.org's engwebp_vpl.txt (BibleWorks abbreviations) to verse-per-line JSONL."""
import gzip, json, re, sys

BOOKS = [("GEN","Genesis"),("EXO","Exodus"),("LEV","Leviticus"),("NUM","Numbers"),("DEU","Deuteronomy"),
 ("JOS","Joshua"),("JDG","Judges"),("RUT","Ruth"),("1SA","1 Samuel"),("2SA","2 Samuel"),("1KI","1 Kings"),
 ("2KI","2 Kings"),("1CH","1 Chronicles"),("2CH","2 Chronicles"),("EZR","Ezra"),("NEH","Nehemiah"),
 ("EST","Esther"),("JOB","Job"),("PSA","Psalms"),("PRO","Proverbs"),("ECC","Ecclesiastes"),
 ("SOL","Song of Songs"),("ISA","Isaiah"),("JER","Jeremiah"),("LAM","Lamentations"),("EZE","Ezekiel"),
 ("DAN","Daniel"),("HOS","Hosea"),("JOE","Joel"),("AMO","Amos"),("OBA","Obadiah"),("JON","Jonah"),
 ("MIC","Micah"),("NAH","Nahum"),("HAB","Habakkuk"),("ZEP","Zephaniah"),("HAG","Haggai"),("ZEC","Zechariah"),
 ("MAL","Malachi"),("MAT","Matthew"),("MAR","Mark"),("LUK","Luke"),("JOH","John"),("ACT","Acts"),
 ("ROM","Romans"),("1CO","1 Corinthians"),("2CO","2 Corinthians"),("GAL","Galatians"),("EPH","Ephesians"),
 ("PHI","Philippians"),("COL","Colossians"),("1TH","1 Thessalonians"),("2TH","2 Thessalonians"),
 ("1TI","1 Timothy"),("2TI","2 Timothy"),("TIT","Titus"),("PHM","Philemon"),("HEB","Hebrews"),("JAM","James"),
 ("1PE","1 Peter"),("2PE","2 Peter"),("1JO","1 John"),("2JO","2 John"),("3JO","3 John"),("JUD","Jude"),
 ("REV","Revelation")]
NAME = dict(BOOKS)
src, dst = sys.argv[1], sys.argv[2]
pat = re.compile(r"^([1-3]?[A-Z]{2,3}) (\d+):(\d+) (.*)$")
rows, bad, seen = [], [], set()
for line in open(src, encoding="utf-8"):
    line = line.rstrip("\n")
    if not line.strip():
        continue
    m = pat.match(line)
    if not m or m.group(1) not in NAME:
        bad.append(line[:80]); continue
    code, ch, vs, text = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4).strip()
    book = NAME[code]
    ref = f"{book} {ch}:{vs}"
    assert ref not in seen, ref
    seen.add(ref)
    rows.append({"ref": ref, "book": book, "chapter": ch, "verse": vs, "text": text})
order = [n for _, n in BOOKS]
assert [r["book"] for r in rows] == sorted((r["book"] for r in rows), key=order.index), "books out of order"
with gzip.open(dst, "wt", encoding="utf-8", compresslevel=9) as fh:
    for r in rows:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(rows), "verses;", len({r["book"] for r in rows}), "books; unparsed lines:", len(bad), bad[:3])
print("empty texts:", sum(1 for r in rows if not r["text"]))
