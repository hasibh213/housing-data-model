#!/usr/bin/env python3
"""
Inline each page's data into its HTML.

The maps read their data from a <script id="appdata"> block embedded in the
page, not from a fetched file. That makes every page fully self-contained: it
works opened straight from disk, in a preview pane, or on any static host —
no server and no separate data file required.

Run after the build_m*.py pipelines:

    venv/bin/python src/bundle.py
"""

from pathlib import Path

import validate

ROOT = Path(__file__).resolve().parent.parent
PAGES = [
    ("index.html", "data.json"),
    ("m3.html", "m3_data.json"),
    ("m4.html", "m4_data.json"),
]
OPEN = '<script type="application/json" id="appdata">'
CLOSE = "</script>"

# V2-0 invariant gate: a corrupt data artifact fails the build here, before
# it can be inlined into a page and deployed.
validate.main()

for html_name, json_name in PAGES:
    html_path = ROOT / "web" / html_name
    json_path = ROOT / "web" / json_name
    if not json_path.exists():
        print(f"skip {html_name}: {json_name} not found — run its build_*.py first")
        continue
    html = html_path.read_text()
    data = json_path.read_text().strip()
    if "</script>" in data:
        raise ValueError(f"{json_name} contains '</script>' — cannot inline safely")
    start = html.index(OPEN) + len(OPEN)
    end = html.index(CLOSE, start)
    html_path.write_text(html[:start] + data + html[end:])
    print(f"inlined {json_name} ({len(data) / 1024:.0f} KB) -> {html_name}")

print("done — the web/ pages are now self-contained")
