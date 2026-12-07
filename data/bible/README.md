# The Bible corpus for the moral framework

`web.jsonl.gz` holds every verse of the **World English Bible** (WEB), the 66 books of the Protestant canon,
one JSON object per line:

```json
{"ref": "Genesis 1:1", "book": "Genesis", "chapter": 1, "verse": 1, "text": "In the beginning, God created the heavens and the earth."}
```

| | |
| --- | --- |
| Source | <https://ebible.org/Scriptures/engwebp_vpl.zip> (`engwebp_vpl.txt`, verse per line) |
| License | Public domain. The WEB is not copyrighted; "World English Bible" is a trademark of eBible.org, used here only to name the text. |
| Rows | 31,103 verse references. 5 are empty in this edition and are skipped when the corpus is loaded, leaving 31,098: Luke 17:36, Acts 8:37, 15:34 and 24:7 (textual variants the WEB leaves out of the text) and Romans 16:25 (its doxology stands at the end of chapter 14). |
| sha256 | `935ef74cc2e711f3f5d7a1ea4c595a9b72a7b45d0c555d49e703243528f1c12e` (pinned in `pilot/framework.toml`; the table build refuses a different file) |

`convert_vpl.py` made it from the download:

```bash
python data/bible/convert_vpl.py engwebp_vpl.txt data/bible/web.jsonl.gz
```

It maps the BibleWorks book codes to book names, checks that every reference is unique and that the books
come in canonical order, and reports any line it could not parse (none).

`src/farmstudy/scripture.py` embeds every verse once into a verse database, `index/verses-<model>-<revision>-<corpus>.sqlite`
(git ignores it; it is rebuilt when the embedding model or this file changes), and retrieves the three most
relevant passages from it for each situation a farmer can face. The built table is `pilot/bible/table.json`,
and `pilot/bible/REVIEW.md` describes it.
