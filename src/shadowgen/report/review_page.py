"""Static blind-rating page.

Contract
--------
``write_review_page(path, run_label, items, strings)`` writes one self-contained HTML file.
``items`` are shown in the given order (the caller shuffles); each has an opaque ``sample_id``
and image paths relative to the page. The method name is never written into the page.
All visible text comes from ``strings`` (keys: see ``REQUIRED_STRINGS``; ``progress`` may use
{done} {total} {pos}, ``current_rating`` may use {rating}).
Behaviour: one sample at a time (composite beside lines); keys 2/1/0 rate and advance, arrow
keys move; progress and the rater name persist in localStorage under a key derived from
``run_label`` (every access wrapped in try/catch; the page works without it). Export downloads
``{run, rater, timestamp, labels: [{sample_id, rating}]}`` as JSON.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

REQUIRED_STRINGS = (
    "title", "rater_label", "rater_placeholder", "composite_caption", "lines_caption", "question",
    "rating_2", "rating_1", "rating_0", "prev", "next", "progress", "current_rating", "unrated",
    "export", "keys_help", "storage_off", "need_rater",
)
STORAGE_PREFIX = "shadowgen-review:"
RATINGS = (2, 1, 0)


@dataclass(frozen=True)
class ReviewItem:
    sample_id: str
    composite: str  # path relative to the page
    lines: str


_TEMPLATE = """<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title id="t"></title>
<style>
:root{--bg:#fafafa;--fg:#111;--muted:#666;--line:#ccc;--accent:#2457c5;--sel:#dfe8fb}
body{margin:0;padding:16px;background:var(--bg);color:var(--fg);font-family:system-ui,sans-serif}
header{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin-bottom:12px}
h1{font-size:1.2rem;margin:0 16px 0 0}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}
@media(max-width:700px){.pair{grid-template-columns:1fr}}
figure{margin:0}img{width:100%;height:auto;border:1px solid var(--line);background:#fff}
figcaption{color:var(--muted);font-size:.9rem;margin-bottom:4px}
.controls{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0}
button{font-size:1rem;padding:8px 12px;border:1px solid var(--line);border-radius:6px;background:#fff;cursor:pointer}
button.on{background:var(--sel);border-color:var(--accent)}
#status,#help,#warn{color:var(--muted);font-size:.9rem;margin:4px 0}
#warn{color:#a33}
input{font-size:1rem;padding:6px}
</style></head><body>
<header><h1 id="h"></h1><label><span id="rl"></span> <input id="rater"></label>
<button id="export"></button></header>
<p id="warn" hidden></p>
<p id="status"></p>
<p id="q"></p>
<div class="controls" id="rate"></div>
<div class="pair">
<figure><figcaption id="cc"></figcaption><img id="ic" alt=""></figure>
<figure><figcaption id="lc"></figcaption><img id="il" alt=""></figure>
</div>
<div class="controls"><button id="prev"></button><button id="next"></button></div>
<p id="help"></p>
<script>
const RUN = __RUN__, ITEMS = __ITEMS__, S = __STRINGS__, KEY = __KEY__, RATINGS = __RATINGS__;
const $ = id => document.getElementById(id);
const fmt = (s, v) => s.replace(/\\{(\\w+)\\}/g, (_, k) => v[k]);
let storageOk = true;
function load() {
  try { const raw = localStorage.getItem(KEY); return raw ? JSON.parse(raw) : null; }
  catch (e) { storageOk = false; return null; }
}
const saved = load() || {};
const state = {pos: Number.isInteger(saved.pos) ? saved.pos : 0, rater: saved.rater || "", ratings: saved.ratings || {}};
function save() {
  try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) { storageOk = false; }
  $("warn").hidden = storageOk;
}
function render() {
  state.pos = Math.max(0, Math.min(ITEMS.length - 1, state.pos));
  const it = ITEMS[state.pos], r = state.ratings[it.sample_id];
  $("ic").src = it.composite; $("il").src = it.lines;
  const done = ITEMS.filter(x => x.sample_id in state.ratings).length;
  $("status").textContent = fmt(S.progress, {done, total: ITEMS.length, pos: state.pos + 1}) + " · " +
    (r === undefined ? S.unrated : fmt(S.current_rating, {rating: r}));
  for (const v of RATINGS) $("r" + v).classList.toggle("on", r === v);
  save();
}
function rate(v) { state.ratings[ITEMS[state.pos].sample_id] = v; if (state.pos < ITEMS.length - 1) state.pos++; render(); }
function move(d) { state.pos += d; render(); }
function exportLabels() {
  if (!state.rater.trim()) { alert(S.need_rater); $("rater").focus(); return; }
  const out = {run: RUN, rater: state.rater.trim(), timestamp: new Date().toISOString(),
    labels: ITEMS.filter(x => x.sample_id in state.ratings).map(x => ({sample_id: x.sample_id, rating: state.ratings[x.sample_id]}))};
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 2)], {type: "application/json"}));
  a.download = "labels_" + RUN.replace(/[^\\w.-]+/g, "_") + "_" + out.rater.replace(/[^\\w.-]+/g, "_") + ".json";
  document.body.appendChild(a); a.click(); a.remove();
}
document.title = S.title; $("h").textContent = S.title; $("rl").textContent = S.rater_label;
$("rater").placeholder = S.rater_placeholder; $("rater").value = state.rater;
$("rater").addEventListener("input", e => { state.rater = e.target.value; save(); });
$("cc").textContent = S.composite_caption; $("lc").textContent = S.lines_caption; $("q").textContent = S.question;
$("prev").textContent = S.prev; $("next").textContent = S.next; $("export").textContent = S.export;
$("help").textContent = S.keys_help; $("warn").textContent = S.storage_off;
for (const v of RATINGS) {
  const b = document.createElement("button"); b.id = "r" + v; b.textContent = S["rating_" + v];
  b.onclick = () => rate(v); $("rate").appendChild(b);
}
$("prev").onclick = () => move(-1); $("next").onclick = () => move(1); $("export").onclick = exportLabels;
document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT") return;
  const v = Number(e.key);
  if (e.key.length === 1 && RATINGS.includes(v)) rate(v);
  else if (e.key === "ArrowLeft") move(-1);
  else if (e.key === "ArrowRight") move(1);
});
render();
</script></body></html>
"""


def _js(value: object) -> str:
    """JSON safe to embed inside a <script> element."""
    return json.dumps(value, ensure_ascii=False).replace("</", "<\\/")


def write_review_page(
    path: Path, run_label: str, items: Sequence[ReviewItem], strings: Mapping[str, str]
) -> Path:
    missing = [k for k in REQUIRED_STRINGS if k not in strings]
    if missing:
        raise KeyError(f"review strings missing: {missing}")
    page = (
        _TEMPLATE.replace("__RUN__", _js(run_label))
        .replace("__ITEMS__", _js([asdict(i) for i in items]))
        .replace("__STRINGS__", _js(dict(strings)))
        .replace("__KEY__", _js(STORAGE_PREFIX + run_label))
        .replace("__RATINGS__", _js(list(RATINGS)))
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    return path
