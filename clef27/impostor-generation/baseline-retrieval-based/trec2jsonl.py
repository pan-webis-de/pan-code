#!/usr/bin/env python3
"""Converts MS MARCO documents in TREC format (stdin) to {"docno", "text"} JSON lines (stdout) for build_index.py.

The text is the title and the body of the web page (the URL is dropped), as ir_datasets' default_text(). A truncated
stream is fine (the incomplete last document is skipped), so it can convert just the start of msmarco-docs.trec.gz,
here the first 1 GB (about 377,000 documents):

    curl -s -H "X-Ms-Version: 2019-12-12" https://msmarco.z22.web.core.windows.net/msmarcoranking/msmarco-docs.trec.gz | head -c 1000000000 | gunzip 2>/dev/null | ../.venv/bin/python trec2jsonl.py > msmarco-1gb.jsonl
"""
import json
import sys

docno, lines = None, None
for line in sys.stdin:
    line = line.rstrip("\n")
    if line.startswith("<DOCNO>"):
        docno = line[len("<DOCNO>"):-len("</DOCNO>")]
    elif line == "<TEXT>":  # the lines up to </TEXT> are: URL, title, body
        lines = []
    elif line == "</TEXT>":
        print(json.dumps({"docno": docno, "text": " ".join(lines[1:])}))
        lines = None
    elif lines is not None:
        lines.append(line)
