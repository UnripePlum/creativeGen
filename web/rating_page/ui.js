// The rating screen: builds the controls, renders from the session, turns input into session calls.
// Holds only screen state (position, which images have loaded); every rating is read from the session.
//
// Interface
//   mountRatingPage({ doc, win, config, text, samples, session, prefs, clock, clipboard }) -> { render() }
//     doc, win    the page's document and window
//     samples     { run, items } from parseSamples
//     session     a Session (rating-session.js)
//     prefs       createValueStore(...) for position and rater name, keyed by session.prefsKey(kind)
//     clock       { now() -> ms } for the export timestamp
//     clipboard   navigator.clipboard or null
//   render() is called by the session's onChange.

import { keyAction, createImageGate } from "./input-rules.js";

const fill = (template, vars) => template.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

export function mountRatingPage({ doc, win, config, text, samples, session, prefs, clock, clipboard }) {
  const $ = (id) => doc.getElementById(id);
  const items = samples.items;
  const toneOf = new Map(config.ratings.map((r) => [r.value, r.tone]));
  const gate = createImageGate(["composite", "lines"]);

  const els = {
    notice: $("notice"), work: $("work"),
    countDone: $("count-done"), countTotal: $("count-total"),
    sync: $("sync"), syncText: $("sync-text"), syncRetry: $("sync-retry"),
    subject: $("subject"), pos: $("pos"),
    images: { composite: $("img-composite"), lines: $("img-lines") }, imgNote: $("img-note"),
    verdict: $("verdict"), strip: $("strip"),
    prev: $("btn-prev"), next: $("btn-next"), unrated: $("btn-unrated"),
    local: $("local"), localHeading: $("local-heading"), localBody: $("local-body"),
    choice: $("choice"), choiceKeep: $("choice-keep"), choiceFresh: $("choice-fresh"),
    rater: $("rater"), copy: $("copy"), copyNote: $("copy-note"), dump: $("dump"),
    verdictButtons: [], cells: [],
  };

  // screen state
  let pos = 0;
  let positioned = false;   // starting position chosen (saved position, or first unrated once ratings are known)
  let moved = false;        // the rater moved before that, so leave them where they are
  let raterLoaded = false;

  // ------------------------------------------------------------- actions
  function rate(value) {
    const item = items[pos];
    if (!item || !gate.ready(item.sample_id)) return;   // never rate a sample whose images are not both on screen
    session.rate(item.sample_id, value);
    if (pos < items.length - 1) pos += 1;
    moved = true;
    render();
  }

  function goTo(next) {
    pos = Math.max(0, Math.min(items.length - 1, next));
    moved = true;
    render();
  }

  // Next image without a rating after `from`, wrapping around; stays put when everything is rated.
  function goUnrated(from) {
    const values = session.values();
    const total = items.length;
    for (let step = 1; step <= total; step += 1) {
      const p = (from + step + total) % total;
      if (values[items[p].sample_id] === undefined) { pos = p; return; }
    }
  }

  function exportPayload() {
    const values = session.values();
    return {
      run: samples.run,
      rater: els.rater.value.trim(),
      timestamp: new Date(clock.now()).toISOString(),
      labels: items
        .filter((it) => values[it.sample_id] !== undefined)
        .map((it) => ({ sample_id: it.sample_id, rating: values[it.sample_id] })),
    };
  }

  // ------------------------------------------------------------- rendering
  function choosePosition(status) {
    const posKey = session.prefsKey("pos");
    if (!raterLoaded && session.prefsKey("rater")) {
      raterLoaded = true;
      const saved = prefs.get(session.prefsKey("rater"));
      if (typeof saved === "string" && !els.rater.value) els.rater.value = saved;
    }
    if (positioned || status.mode === "connecting" || !posKey) return;
    positioned = true;
    if (moved) return;
    const saved = prefs.get(posKey);
    if (Number.isInteger(saved) && saved >= 0 && saved < items.length) pos = saved;
    else goUnrated(-1);
  }

  function showImages(item) {
    if (els.images.composite.dataset.sample === item.sample_id) return;
    gate.show(item.sample_id);
    els.imgNote.hidden = true;
    const sources = { composite: item.composite, lines: item.lines };
    const alts = { composite: text.altComposite, lines: text.altLines };
    for (const [view, img] of Object.entries(els.images)) {
      img.style.visibility = "hidden";   // the previous sample's picture must not stay on screen
      img.dataset.sample = item.sample_id;
      img.onload = () => {
        if (img.dataset.sample !== item.sample_id) return;
        gate.loaded(item.sample_id, view);
        img.style.visibility = "";
      };
      img.onerror = () => {   // a broken image stays hidden, the sample cannot be rated, and the rater is told why
        if (img.dataset.sample !== item.sample_id) return;
        els.imgNote.textContent = text.imageFailed;
        els.imgNote.hidden = false;
      };
      img.alt = fill(alts[view], { subject: item.subject });
      img.src = sources[view];
    }
    for (let k = 1; k <= config.preloadAhead; k += 1) {
      const ahead = items[pos + k];
      if (!ahead) break;
      new win.Image().src = ahead.composite;
      new win.Image().src = ahead.lines;
    }
  }

  function renderStatus(status) {
    els.sync.dataset.state = status.sync;
    els.syncText.textContent = text.sync[status.sync];
    els.syncRetry.hidden = !status.canRetry;
    els.local.hidden = !status.panel;
    if (status.panel) {
      els.localHeading.textContent = text.panel[status.panel].heading;
      els.localBody.textContent = fill(text.panel[status.panel].body, { count: status.choice ? status.choice.count : 0 });
    }
    els.choice.hidden = !status.choice;
  }

  function render() {
    const total = items.length;
    const status = session.status();
    choosePosition(status);
    renderStatus(status);

    const item = items[pos];
    const values = session.values();
    const current = values[item.sample_id];
    showImages(item);
    els.subject.textContent = item.subject;
    els.pos.textContent = fill(text.position, { pos: pos + 1, total });
    for (const btn of els.verdictButtons) {
      btn.setAttribute("aria-pressed", String(Number(btn.dataset.rating) === current));
    }

    let done = 0;
    items.forEach((it, i) => {
      const rating = values[it.sample_id];
      const cell = els.cells[i];
      const tone = rating === undefined ? "none" : toneOf.get(rating);
      if (rating !== undefined) done += 1;
      if (cell.dataset.tone !== tone) {
        cell.dataset.tone = tone;
        cell.setAttribute("aria-label", rating === undefined
          ? fill(text.cellUnrated, { pos: i + 1 })
          : fill(text.cellRated, { pos: i + 1, rating }));
      }
      if (i === pos) cell.setAttribute("aria-current", "true");
      else cell.removeAttribute("aria-current");
    });
    els.countDone.textContent = String(done);
    els.unrated.disabled = done === total;
    els.prev.disabled = pos === 0;
    els.next.disabled = pos === total - 1;
    els.notice.hidden = done !== total;
    if (done === total) els.notice.textContent = fill(text.allDone, { total });
    const posKey = session.prefsKey("pos");
    if (posKey && positioned) prefs.set(posKey, pos);
  }

  // ------------------------------------------------------------- building
  function buildStatic() {
    $("title").textContent = doc.title;   // the <title> tag is the one place the page's name lives
    $("count-label").textContent = text.countLabel;
    $("question").textContent = text.question;
    $("subject-label").textContent = text.subjectLabel;
    $("cap-composite").textContent = text.captionComposite;
    $("cap-lines").textContent = text.captionLines;
    $("keys-help").textContent = text.keysHelp;
    $("rater-label").textContent = text.panel.nameLabel;
    els.prev.textContent = text.prev;
    els.next.textContent = text.next;
    els.unrated.textContent = text.unrated;
    els.copy.textContent = text.panel.copy;
    els.choiceKeep.textContent = text.panel.anonymous.keep;
    els.choiceFresh.textContent = text.panel.anonymous.fresh;
    els.syncRetry.textContent = text.retry;
    els.verdict.setAttribute("aria-label", text.question);
    els.countTotal.textContent = String(items.length);

    els.verdictButtons = config.ratings.map(({ value, tone }) => {
      const btn = doc.createElement("button");
      btn.type = "button";
      btn.className = "v";
      btn.id = "rate-" + value;
      btn.dataset.rating = String(value);
      btn.dataset.tone = tone;
      btn.setAttribute("aria-pressed", "false");
      const key = doc.createElement("kbd");
      key.textContent = String(value);
      const label = doc.createElement("span");
      label.className = "v-label";
      label.textContent = text.rating[value].label;
      const desc = doc.createElement("span");
      desc.className = "v-desc";
      desc.textContent = text.rating[value].desc;
      const body = doc.createElement("span");
      body.className = "v-text";
      body.append(label, desc);
      btn.append(key, body);
      // drop focus so Enter or Space cannot rate the next image through this button
      btn.addEventListener("click", () => { btn.blur(); rate(value); });
      els.verdict.append(btn);
      return btn;
    });

    els.cells = items.map((it, i) => {
      const cell = doc.createElement("button");
      cell.type = "button";
      cell.className = "cell";
      cell.addEventListener("click", () => goTo(i));
      els.strip.append(cell);
      return cell;
    });
  }

  function bindControls() {
    els.prev.addEventListener("click", () => goTo(pos - 1));
    els.next.addEventListener("click", () => goTo(pos + 1));
    els.unrated.addEventListener("click", () => { goUnrated(pos); moved = true; render(); });
    els.syncRetry.addEventListener("click", () => session.retry());
    els.choiceKeep.addEventListener("click", () => session.chooseAnonymous(true));
    els.choiceFresh.addEventListener("click", () => session.chooseAnonymous(false));
    els.rater.addEventListener("input", () => {
      const key = session.prefsKey("rater");
      if (key) prefs.set(key, els.rater.value);
    });
    els.copy.addEventListener("click", () => {
      const payload = JSON.stringify(exportPayload(), null, 1);
      const showForManualCopy = () => {
        els.copyNote.textContent = text.panel.copyFailed;
        els.dump.hidden = false;
        els.dump.value = payload;
        els.dump.focus();
        els.dump.select();
      };
      if (!clipboard || !clipboard.writeText) { showForManualCopy(); return; }
      clipboard.writeText(payload).then(() => { els.copyNote.textContent = text.panel.copied; }, showForManualCopy);
    });
    doc.addEventListener("keydown", (e) => {
      const action = keyAction({
        key: e.key, code: e.code, repeat: e.repeat,
        metaKey: e.metaKey, ctrlKey: e.ctrlKey, altKey: e.altKey,
        targetTag: e.target && e.target.tagName,
      }, config);
      if (!action) return;
      e.preventDefault();
      if ("rate" in action) rate(action.rate);
      else if (action.move === "prev") goTo(pos - 1);
      else if (action.move === "next") goTo(pos + 1);
      else { goUnrated(pos); moved = true; render(); }
    });
    win.addEventListener("storage", () => session.syncFromStorage());   // another tab changed the outbox
    win.addEventListener("beforeunload", (e) => {
      if (!session.unsaved()) return;
      e.preventDefault();
      e.returnValue = "";
    });
  }

  buildStatic();
  bindControls();
  els.notice.hidden = true;
  els.work.hidden = false;
  render();
  return { render };
}
