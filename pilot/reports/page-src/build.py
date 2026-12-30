"""Build the report page, pilot/reports/index.html, from the files in this folder.

    cd pilot/reports/page-src && python3 build.py            # writes ../index.html
    python3 build.py /path/to/index.html                      # or anywhere

body.html is the page's text, by tab. static.js, curves.js, cases.js and compute.js draw the pilot's figures from
page_data.json (numbers from the W&B runs); live.js draws the tabs and the Training now tab from live.json, which
pilot/live_page.py writes and which is published beside the page. Styles: base.css, extra.css, extra2.css; head.html holds the fonts, tables.html the
script that labels table cells on phones.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
read = lambda name: open(os.path.join(HERE, name), encoding="utf-8").read()
data = json.load(open(os.path.join(HERE, "page_data.json"), encoding="utf-8"))
rdata = json.load(open(os.path.join(HERE, "results_data.json"), encoding="utf-8"))
tdata = json.load(open(os.path.join(HERE, "tests_data.json"), encoding="utf-8"))
script = (read("static.js").replace("__DATA__", json.dumps(data, separators=(",", ":"))) + read("curves.js")
          + read("cases.js") + read("compute.js") + read("live.js")
          + read("results.js").replace("__RDATA__", json.dumps(rdata, separators=(",", ":")))
          + read("tests.js").replace("__TDATA__", json.dumps(tdata, separators=(",", ":"))) + "}\n")
body = read("body.html").replace("<!--RESULTS_TEAMWORK-->", read("results_teamwork.html")).replace("<!--RESULTS_TOP-->", read("results_top.html")).replace("<!--RESULTS_TRAIN-->", read("results_train.html").replace("<!--RESULTS_TESTS-->", read("results_tests.html")).replace("<!--RESULTS_BEHAVIOR-->", read("results_behavior.html"))).replace("<!--NEXT_TOP-->", read("next_top.html"))
search = ("A tabbed research page on AI farmers learning to cooperate on a shared 48-plot farm, for readers new to the "
          "project: a plain-language overview of the game and the farmers, a live view of the training run with charts "
          "of team wheat, helping, lost seedlings and entropy, every training update, the pilot's results with replay "
          "videos and curves, the morality code's checks, next steps and links. Reads like a field-trial bulletin.")
assert len(search) < 600, len(search)
page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MoralAI study report</title>
<meta name="claude:search" content="{search}">
{read("head.html")}
<style>{read("base.css")}{read("extra.css")}{read("extra2.css")}</style>
{read("tables.html")}
</head>
<body>

{body}
<script>
{script}
</script>
</body>
</html>
"""
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "index.html")
open(out, "w", encoding="utf-8").write(page)
print(out, len(page))
