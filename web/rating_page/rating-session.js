// Saving ratings: the rater's store documents, the unsent-ratings outbox in browser storage, merge rules,
// time limits. No DOM; every dependency is passed in.
//
// Interface
//   createRatingSession(deps) -> Session
//     deps.config         CONFIG.save (collection names, storage prefix, timeouts, page sizes, error codes)
//     deps.run            run name from samples.json (already validated as a path segment)
//     deps.sampleIds      string[]   deps.allowedValues  number[]
//     deps.storage        Storage-like (getItem/setItem/removeItem) or null; may throw on any call
//     deps.clock          { now() -> ms }
//     deps.timers         { setTimeout, clearTimeout }
//     deps.random         () -> [0, 1)
//     deps.newId          () -> string usable as a store path segment (writer and anonymous slot ids)
//     deps.onChange       () -> void, called whenever values() or status() may have changed
//
//   Session.connect(capabilities: Promise<[db|null, user|null]>) -> Promise<void>   never rejects
//   Session.rate(sampleId, value) -> boolean          false when unknown/disallowed or already that value
//   Session.values()   -> { [sample_id]: value }       what the page shows and exports
//   Session.status()   -> { mode, sync, canRetry, panel, choice }
//        mode    "connecting" | "cloud" | "local"
//        sync    key of TEXT.sync: connecting | waiting | saving | saved | error | local | memory
//        panel   null | "local" | "offline" | "memory" | "anonymous"   which copy-panel text to show
//        choice  null | { count }   anonymous visit: earlier anonymous ratings exist in this browser;
//                nothing of them is shown or exported until chooseAnonymous() is called
//   Session.chooseAnonymous(keep: boolean)   keep: continue those ratings; false: start an empty set
//                (the earlier set stays in storage untouched, it is not deleted)
//   Session.retry()             retry the failed first read or the failed write
//   Session.syncFromStorage()   another tab changed browser storage (window "storage" event)
//   Session.unsaved() -> boolean  some rating would be lost if the page closed now
//   Session.prefsKey(kind) -> string | null   storage key for per-rater conveniences, null until known
//
// Store layout (paths under CONFIG.save; the rater may read and write only their own subtree):
//   <collection>/<viewer>                                       the rater's document
//        first page: { run, labels: { id: value } } - read when its run matches; labels never written.
//        A rater without it gets { <markerField>: true } before their first rating is written, so the
//        owner finds every rater by listing <collection> (no query reaches nested collections).
//   <collection>/<viewer>/<runs>/<run>/<writers>/<writer>       one document per writer
//        { run, writer, labels: { id: { v, at } } }
// A writer is one page load that saved something; it is the only one writing its document, and after
// any failed or timed out write it switches to a fresh writer id, so a late write can only land in a
// document nobody writes again. No document is shared between tabs or devices, so no write can erase
// another's, and the rater's ratings are the newest entry per sample across all documents.
//
// Browser storage (keys carry the run and the rater):
//   outbox [viewer]            ratings of this viewer not yet confirmed by the store, from cloud and
//                              local visits alike; sent whenever this viewer is connected
//   confirmed [viewer]         read-only copy of what the store confirmed, so a local visit can export it
//   anonymous-outbox [slot]    ratings made with no identity; one set per slot, never sent
//   anonymous-slots            the slot ids, oldest first

import { mergeEntries, newerThan, valuesOf, isEmpty } from "./entries.js";
import { createEntryStore, createValueStore } from "./entry-store.js";
import { readRaterEntries } from "./store-read.js";
import { withTimeout, pause } from "./timing.js";

export function createRatingSession(deps) {
  const { config, run, storage, clock, timers, random, newId } = deps;
  const knownIds = new Set(deps.sampleIds);
  const allowedValues = new Set(deps.allowedValues);
  const onChange = () => { try { deps.onChange(); } catch (e) { /* the page's render must not break saving */ } };

  const isRefused = (err) => config.refusedCodes.includes(err && err.code);
  const isCapped = (err) => config.cappedCodes.includes(err && err.code);
  const storageKey = (kind, scope) => config.storagePrefix + JSON.stringify([kind, scope, run]);
  const store = (kind, scope) =>
    createEntryStore({ storage, key: storageKey(kind, scope), knownIds, allowedValues });
  const values = createValueStore(storage);

  let mode = "connecting";
  let viewer = null;          // viewer id once known
  let anonSlot = null;        // anonymous slot in use (no identity)
  let anonChoice = null;      // { slot, count } waiting for chooseAnonymous()
  let ownerKnown = false;     // false until it is decided whose outbox new ratings go to
  let raterDoc = null;        // DocumentReference <collection>/<viewer>
  let writers = null;         // CollectionReference of this viewer's writer documents for `run`
  let raterDocExists = false; // as of the first read; a missing one gets the marker before the first write
  let markerDone = false;
  let writer = null;          // { id, content: Entries } this page load's current document
  let unowned = {};           // ratings made before the owner is known (memory only)
  let confirmed = {};         // what the store confirmed during this visit; only ever grows
  let outbox = null, mirror = null, target = null;
  let stalled = false, stallTimer = null;
  let loaded = false, loading = false, loadFailed = false;
  let busy = false, retried = false, writeFailed = null;

  // ------------------------------------------------------------- derived views (never stored)
  const settled = () => mergeEntries(confirmed, mirror && mirror.read());
  const held = () => mergeEntries(unowned, outbox && outbox.read());
  const entries = () => mergeEntries(settled(), held());
  const atRisk = () => !isEmpty(unowned) || Boolean(outbox && outbox.atRisk());

  // ------------------------------------------------------------- ownership
  function own(store) {
    target = store;
    ownerKnown = true;
    if (!isEmpty(unowned)) { store.add(unowned); unowned = {}; }
  }

  function viewerStores() {
    outbox = outbox || store("outbox", viewer);
    mirror = mirror || store("confirmed", viewer);
  }

  const slotsKey = config.storagePrefix + JSON.stringify(["anonymous-slots", run]);
  function startAnonymous(slot) {
    const slots = values.get(slotsKey);
    const list = Array.isArray(slots) ? slots.filter((s) => typeof s === "string") : [];
    if (!list.includes(slot)) values.set(slotsKey, [...list, slot]);   // read-merge-write
    anonSlot = slot;
    outbox = store("anonymous-outbox", slot);
    own(outbox);
  }

  function enterLocal() {
    mode = "local";
    clearStall();
    if (viewer) {
      viewerStores();
      own(outbox);
    } else {
      // Anyone may have used this browser without an identity: earlier anonymous ratings are offered,
      // never adopted silently.
      const slots = values.get(slotsKey);
      const list = Array.isArray(slots) ? slots.filter((s) => typeof s === "string") : [];
      let latest = null;
      for (let i = list.length - 1; i >= 0 && !latest; i -= 1) {
        const count = Object.keys(store("anonymous-outbox", list[i]).read()).length;
        if (count) latest = { slot: list[i], count };
      }
      if (latest) anonChoice = latest;
      else startAnonymous(newId());
    }
    onChange();
  }

  function clearStall() {
    if (stallTimer !== null) timers.clearTimeout(stallTimer);
    stallTimer = null;
    stalled = false;
  }

  // ------------------------------------------------------------- reading
  function readCloud() {
    return withTimeout(
      Promise.resolve().then(() => readRaterEntries(raterDoc, { config, run, knownIds, allowedValues })),
      config.readTimeoutMs, timers);
  }

  // Merge-only: a read that comes back short (access withdrawn, partial snapshot) cannot erase anything.
  function settle(found) {
    confirmed = mergeEntries(confirmed, found);
    mirror.add(found);
    outbox.removeSettled(settled());
  }

  async function load() {
    if (loading) return;
    loading = true;
    loadFailed = false;
    onChange();
    let found = null;
    try {
      found = await readCloud();
    } catch (first) {
      if (!isRefused(first) && !isCapped(first)) {
        await pause(config.retryDelayMs, timers, random);
        try { found = await readCloud(); } catch (second) { if (isRefused(second)) first = second; }
      }
      if (!found && isRefused(first)) { loading = false; enterLocal(); return; }
    }
    loading = false;
    if (!found) { loadFailed = true; onChange(); return; }
    clearStall();
    loaded = true;
    mode = "cloud";
    raterDocExists = found.exists;
    settle(found.entries);
    onChange();
    flush();
  }

  // ------------------------------------------------------------- writing: one write at a time
  // The rater document must exist for the owner's listing. Only a missing one is written, and only the
  // marker field: update() first (it merges, so a document created meanwhile keeps its labels), set()
  // only when update() says the document is still missing.
  async function ensureListed() {
    if (markerDone || raterDocExists) return;
    const marker = { [config.markerField]: true };
    try {
      await raterDoc.update(marker);
    } catch (err) {
      if (!err || err.code !== "invalid_argument") throw err;
      await raterDoc.set(marker);   // rejects invalid_argument too when the viewer may not write
    }
    markerDone = true;
  }

  async function flush() {
    if (mode !== "cloud" || !loaded || busy) return;
    const base = settled();
    const batch = newerThan(outbox.read(), base);
    outbox.removeSettled(base);   // outbox entries older than the store's value are dropped, never sent
    if (isEmpty(batch)) { onChange(); return; }

    busy = true;
    onChange();
    if (!writer) writer = { id: newId(), content: {} };
    const current = writer;
    const content = mergeEntries(current.content, batch);
    try {
      await withTimeout(Promise.resolve().then(ensureListed), config.writeTimeoutMs, timers);
      await withTimeout(
        Promise.resolve().then(() => writers.doc(current.id).set({ run, writer: current.id, labels: content })),
        config.writeTimeoutMs, timers);
    } catch (err) {
      busy = false;
      writer = null;   // that write may still land later: never write its document again
      onWriteError(err);
      return;
    }
    busy = false;
    retried = false;
    writeFailed = null;
    current.content = content;
    settle(batch);
    onChange();
    flush();
  }

  function onWriteError(err) {
    if (isRefused(err)) { enterLocal(); return; }
    if (!isCapped(err) && !retried) {
      retried = true;
      onChange();
      pause(config.retryDelayMs, timers, random).then(flush);
      return;
    }
    writeFailed = (err && err.code) || "unavailable";
    onChange();
  }

  // ------------------------------------------------------------- public
  return {
    async connect(capabilities) {
      stallTimer = timers.setTimeout(() => {
        stallTimer = null;
        if (mode === "connecting") { stalled = true; onChange(); }
      }, config.connectNoticeMs);
      try {
        let db = null, user = null;
        try { [db, user] = await withTimeout(capabilities, config.identityTimeoutMs, timers); } catch (e) { /* local */ }
        let id = null;
        try { id = user ? await withTimeout(Promise.resolve().then(() => user.id()), config.identityTimeoutMs, timers) : null; } catch (e) { /* local */ }
        viewer = typeof id === "string" && id ? id : null;
        if (!db || !viewer) { enterLocal(); return; }
        try {
          raterDoc = db.collection(config.collection).doc(viewer);
          writers = raterDoc.collection(config.runsCollection).doc(run).collection(config.writersCollection);
        } catch (e) {
          raterDoc = null;
          enterLocal();   // doc()/collection() throw synchronously for a path they cannot build
          return;
        }
        viewerStores();
        own(outbox);
        onChange();
        await load();
      } catch (e) {
        if (mode === "connecting" && !raterDoc) enterLocal();
        else { loading = false; loadFailed = true; onChange(); }
      }
    },

    rate(sampleId, value) {
      if (!knownIds.has(sampleId) || !allowedValues.has(value)) return false;
      const shown = entries()[sampleId];
      if (shown && shown.v === value) return false;
      // a new rating beats what the page shows for this sample, even an entry stamped by a clock that
      // runs ahead; other samples keep their own clock time
      const entry = { [sampleId]: { v: value, at: Math.max(clock.now(), shown ? shown.at + 1 : 0) } };
      if (target) target.add(entry);
      else unowned = mergeEntries(unowned, entry);
      onChange();
      flush();
      return true;
    },

    values() {
      return valuesOf(entries());
    },

    status() {
      const risk = atRisk();
      let sync;
      if (mode === "local") sync = risk ? "memory" : "local";
      else if (!loaded) sync = risk && (stalled || loadFailed) ? "memory" : loadFailed ? "error" : stalled ? "waiting" : "connecting";
      else if (writeFailed) sync = risk ? "memory" : "error";
      else sync = busy || !isEmpty(newerThan(held(), settled())) ? "saving" : "saved";
      const offline = stalled || loadFailed || Boolean(writeFailed);
      return {
        mode,
        sync,
        canRetry: mode !== "local" && ((!loaded && loadFailed && raterDoc !== null) || (loaded && Boolean(writeFailed))),
        panel: anonChoice ? "anonymous" : risk ? "memory" : mode === "local" ? "local" : offline ? "offline" : null,
        choice: anonChoice ? { count: anonChoice.count } : null,
      };
    },

    chooseAnonymous(keep) {
      if (!anonChoice) return;
      const slot = keep ? anonChoice.slot : newId();
      anonChoice = null;
      startAnonymous(slot);
      onChange();
    },

    retry() {
      if (mode === "connecting" && raterDoc && loadFailed) { load(); return; }
      if (mode === "cloud") { retried = false; writeFailed = null; flush(); }
    },

    syncFromStorage() {
      onChange();
      flush();
    },

    unsaved() {
      return atRisk();
    },

    prefsKey(kind) {
      if (!ownerKnown) return null;
      return storageKey(kind, viewer || ["anonymous", anonSlot]);
    },
  };
}
