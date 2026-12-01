#!/usr/bin/env python3
import pathlib, urllib.request, re

UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/126.0 Safari/537.36"}
OUT = pathlib.Path("/workspace/ai-handbook/code/data")
OUT.mkdir(parents=True, exist_ok=True)

CANDIDATES = [
    ("gutenberg-cache", "https://www.gutenberg.org/cache/epub/35/pg35.txt"),
    ("gutenberg-files",  "https://www.gutenberg.org/files/35/35.txt"),
    ("gutenberg-ebooks", "https://gutenberg.org/ebooks/35.txt.utf-8"),
    ("wikisource",       "https://en.wikisource.org/wiki/The_Time_Machine"),
]

body = None
for name, url in CANDIDATES:
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=45) as r:
            raw = r.read().decode("utf-8", "replace")
        print("  %-16s OK  %d bytes" % (name, len(raw)))
        s = raw.find("*** START OF THE PROJECT GUTENBERG EBOOK")
        e = raw.find("*** END OF THE PROJECT GUTENBERG EBOOK")
        if s > 0 and e > s:
            raw = raw[s:e]
        if len(raw) > 20000:
            body = raw
            break
    except Exception as exc:
        print("  %-16s FAIL %s" % (name, str(exc)[:70]))

if body is None:
    print("  no external corpus obtained")
else:
    body = body.replace("\r\n", "\n")
    # drop the PG licence block that follows the START marker
    body = body.split("\n", 3)[-1] if body.startswith("***") else body
    (OUT / "plain.txt").write_text(body[:260000], encoding="utf-8")
    print("  wrote plain.txt", (OUT / "plain.txt").stat().st_size, "bytes")
    print("  head:", repr(body[:120]))
