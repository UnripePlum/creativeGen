"""Static ``index.html`` for a run: summary tables, then the contact sheets.

Contract
--------
``write_index(path, title, tables, sheets)``: ``tables`` maps a heading to summary entries (as
produced by ``report.summary.summarize``); ``sheets`` is a list of (caption, relative image
path). Writes one self-contained HTML file (images referenced relatively).
"""
from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Mapping, Sequence

STAT_KEYS = ("mean", "std", "min", "max")
STYLE = (
    "body{font-family:sans-serif;margin:16px;max-width:100%}"
    "table{border-collapse:collapse;margin:8px 0 24px}"
    "td,th{border:1px solid #ccc;padding:3px 8px;text-align:right}"
    "img{max-width:100%;border:1px solid #ddd}figure{margin:0 0 24px}"
)


def _table(entries: Sequence[Mapping[str, Any]]) -> str:
    if not entries:
        return "<p>(empty)</p>"
    first = entries[0]
    keys = [k for k in first if not isinstance(first[k], Mapping)]
    metrics = [k for k in first if isinstance(first[k], Mapping)]
    head = "".join(f"<th>{html.escape(k)}</th>" for k in keys)
    head += "".join(f"<th>{html.escape(m)} {s}</th>" for m in metrics for s in STAT_KEYS)
    body = []
    for e in entries:
        cells = "".join(f"<td>{html.escape(str(e[k]))}</td>" for k in keys)
        cells += "".join(f"<td>{e[m][s]:.2f}</td>" for m in metrics for s in STAT_KEYS)
        body.append(f"<tr>{cells}</tr>")
    return f"<table><tr>{head}</tr>{''.join(body)}</table>"


def write_index(
    path: Path,
    title: str,
    tables: Mapping[str, Sequence[Mapping[str, Any]]],
    sheets: Sequence[tuple[str, str]],
) -> None:
    parts = [f"<!doctype html><meta charset='utf-8'><title>{html.escape(title)}</title>",
             f"<style>{STYLE}</style><h1>{html.escape(title)}</h1>"]
    for heading, entries in tables.items():
        parts.append(f"<h2>{html.escape(heading)}</h2>{_table(entries)}")
    parts.append("<h2>Contact sheets</h2>")
    for caption, rel in sheets:
        parts.append(
            f"<figure><figcaption>{html.escape(caption)}</figcaption>"
            f"<a href='{html.escape(rel)}'><img src='{html.escape(rel)}'></a></figure>"
        )
    path.write_text("\n".join(parts), encoding="utf-8")
