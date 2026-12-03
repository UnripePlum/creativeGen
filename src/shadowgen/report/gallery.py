"""One scrollable page of saved shadow drawings.

Contract
--------
``collect_cards(root) -> list[GalleryCard]`` finds every ``*composite.png`` under ``root``
except files inside a ``sheets`` directory, and pairs each with the ``lines`` file of the
same name. Paths on a card are relative to ``root``.
``write_shadow_gallery(path, cards)`` writes one self-contained HTML file. Image paths in
the file are relative to the page, so opening the file shows the pictures.
"""

from __future__ import annotations

import html
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

_SKIP_DIR = "sheets"
_DROP = {"images", "draw"}
_FOLDER_KO = {
    "drawing_place": "배치",
    "drawing_bird": "새",
    "drawing_swan": "백조",
    "drawing_pig": "블록 돼지",
    "drawing_corner": "구석",
    "drawing_trainfree": "1차 선",
    "drawing_v2": "선 2",
    "drawing_v3": "맞추기 3",
    "drawing_v3b": "맞추기 3b",
}
_FOLDER_ORDER = list(_FOLDER_KO)


@dataclass(frozen=True)
class GalleryCard:
    """One picture. ``composite`` and ``lines`` are paths relative to the scan root."""

    group: str
    title: str
    composite: str
    lines: str


def collect_cards(root: Path) -> list[GalleryCard]:
    """Cards sorted by folder, then by title. A composite with no lines file is skipped."""
    cards: list[GalleryCard] = []
    for composite in sorted(root.glob("drawing_*/**/*composite.png")):
        if _SKIP_DIR in composite.parts:
            continue
        lines = Path(str(composite).replace("composite.png", "lines.png"))
        if not lines.is_file():
            continue
        rel = composite.relative_to(root)
        group, title = _split(rel.parts)
        cards.append(GalleryCard(group, title, rel.as_posix(), lines.relative_to(root).as_posix()))
    cards.sort(key=lambda card: (_group_key(card.group), card.title))
    return cards


def write_shadow_gallery(path: Path, cards: Sequence[GalleryCard]) -> None:
    """Write ``path``. The page must sit in the scan root, so card paths are the image URLs."""
    groups: list[str] = []
    for card in cards:
        if card.group not in groups:
            groups.append(card.group)
    parts = [_HEAD, _nav(groups), '<main>']
    current = None
    for card in cards:
        if card.group != current:
            if current is not None:
                parts.append("</section>")
            current = card.group
            parts.append(f'<section id="{html.escape(card.group, quote=True)}">')
            parts.append(f"<h2>{html.escape(_heading(card.group))}</h2>")
        parts.append(_card(card))
    if current is not None:
        parts.append("</section>")
    parts.append("</main></body></html>\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(parts), encoding="utf-8")


def _split(parts: tuple[str, ...]) -> tuple[str, str]:
    if "images" in parts:
        cut = parts.index("images")
        group_parts = parts[:cut]
        title_parts = [p for p in parts[cut + 1 : -1] if p not in _DROP]
    else:
        group_parts = parts[:-1]
        title_parts = []
    stem = parts[-1].replace("_composite.png", "").replace("composite.png", "").strip("_")
    if stem:
        title_parts.append(stem)
    title = " / ".join(title_parts) if title_parts else group_parts[-1]
    return "/".join(group_parts), title


def _group_key(group: str) -> tuple[int, str]:
    folder = group.split("/", 1)[0]
    order = _FOLDER_ORDER.index(folder) if folder in _FOLDER_ORDER else len(_FOLDER_ORDER)
    return order, group


def _heading(group: str) -> str:
    folder, _, rest = group.partition("/")
    name = _FOLDER_KO.get(folder, folder)
    return f"{name} · {rest}" if rest else name


def _card(card: GalleryCard) -> str:
    title = html.escape(card.title)
    composite = html.escape(card.composite, quote=True)
    lines = html.escape(card.lines, quote=True)
    return (
        '<article class="card">'
        f"<h3>{title}</h3>"
        '<div class="pair">'
        f'<figure><figcaption>합친 그림</figcaption><a href="{composite}"><img src="{composite}" alt="{title}" loading="lazy"></a></figure>'
        f'<figure class="lines"><figcaption>선만</figcaption><a href="{lines}"><img src="{lines}" alt="{title} 선" loading="lazy"></a></figure>'
        "</div></article>"
    )


def _nav(groups: Sequence[str]) -> str:
    links = "".join(
        f'<a href="#{html.escape(group, quote=True)}">{html.escape(_heading(group))}</a>'
        for group in groups
    )
    return (
        "<header><h1>그림자 그림</h1>"
        '<label><input id="hide-lines" type="checkbox"> 선 숨기기</label>'
        f'<nav>{links}</nav></header><script>'
        'document.getElementById("hide-lines").addEventListener("change", (e) => {'
        'document.body.classList.toggle("nolines", e.target.checked);});'
        "</script>"
    )


_HEAD = """<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>그림자 그림</title>
<style>
body{margin:0;background:#f6f6f6;color:#111;font-family:system-ui,sans-serif}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:12px 16px;z-index:1}
h1{font-size:1.15rem;margin:0 0 8px}
nav{display:flex;flex-wrap:wrap;gap:6px}
nav a{color:#2457c5;font-size:.85rem;text-decoration:none;border:1px solid #ddd;border-radius:999px;padding:4px 8px;background:#fff}
main{padding:16px;max-width:1100px;margin:0 auto}
h2{font-size:1.05rem;margin:28px 0 12px}
.card{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px;margin:0 0 16px}
h3{font-size:.95rem;margin:0 0 8px;font-weight:600}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:8px}
figure{margin:0}
figcaption{color:#666;font-size:.8rem;margin-bottom:4px}
img{width:100%;height:auto;background:#fff;border:1px solid #eee}
body.nolines .lines{display:none}
body.nolines .pair{grid-template-columns:1fr}
@media(max-width:700px){.pair{grid-template-columns:1fr}}
</style></head><body>
"""
