// Pure modules: merge rule, browser-storage store, samples.json validation, input rules.

import { test } from "node:test";
import assert from "node:assert/strict";
import { CONFIG } from "../config.js";
import { mergeEntries, newerThan, cleanEntries } from "../entries.js";
import { createEntryStore } from "../entry-store.js";
import { parseSamples, SamplesError } from "../samples.js";
import { keyAction, createImageGate } from "../input-rules.js";
import { createMemoryStorage } from "./mock-runtime.js";

const known = new Set(["a", "b", "c"]);
const allowed = new Set([0, 1, 2]);

test("merge picks the newest entry per sample, independent of order", () => {
  const x = { a: { v: 2, at: 10 }, b: { v: 0, at: 5 } };
  const y = { a: { v: 1, at: 11 }, b: { v: 2, at: 5 } };
  assert.deepEqual(mergeEntries(x, y), { a: { v: 1, at: 11 }, b: { v: 2, at: 5 } });
  assert.deepEqual(mergeEntries(y, x), mergeEntries(x, y));
  assert.deepEqual(newerThan(x, y), {});
});

test("untrusted entries keep only known ids, allowed values and valid times", () => {
  const raw = { a: { v: 2, at: 1 }, b: { v: 7, at: 1 }, c: { v: 1, at: -1 }, zz: { v: 1, at: 1 }, __proto__: { v: 1, at: 1 } };
  assert.deepEqual(cleanEntries(raw, known, allowed), { a: { v: 2, at: 1 } });
});

test("F3: entry store merges with what another tab wrote instead of replacing it", () => {
  const storage = createMemoryStorage();
  const tab1 = createEntryStore({ storage, key: "k", knownIds: known, allowedValues: allowed });
  const tab2 = createEntryStore({ storage, key: "k", knownIds: known, allowedValues: allowed });
  tab1.add({ a: { v: 2, at: 1 } });
  tab2.add({ b: { v: 1, at: 2 } });
  assert.deepEqual(tab1.read(), { a: { v: 2, at: 1 }, b: { v: 1, at: 2 } });
  tab1.removeSettled({ a: { v: 2, at: 1 } });
  assert.deepEqual(tab2.read(), { b: { v: 1, at: 2 } });
});

test("F1: removeSettled keeps an entry newer than the settled one", () => {
  const store = createEntryStore({ storage: createMemoryStorage(), key: "k", knownIds: known, allowedValues: allowed });
  store.add({ a: { v: 0, at: 20 }, b: { v: 0, at: 5 } });
  store.removeSettled({ a: { v: 2, at: 10 }, b: { v: 2, at: 10 } });
  assert.deepEqual(store.read(), { a: { v: 0, at: 20 } });
});

test("F7: entry store reports when storage refuses a write and holds the entry in memory", () => {
  const storage = createMemoryStorage();
  const store = createEntryStore({ storage, key: "k", knownIds: known, allowedValues: allowed });
  storage.failing = true;
  assert.equal(store.add({ a: { v: 1, at: 1 } }), false);
  assert.equal(store.atRisk(), true);
  assert.deepEqual(store.read(), { a: { v: 1, at: 1 } });
  storage.failing = false;
  assert.equal(store.add({ b: { v: 2, at: 2 } }), true);
  assert.equal(store.atRisk(), false);
  assert.deepEqual(JSON.parse(storage.getItem("k")), { a: { v: 1, at: 1 }, b: { v: 2, at: 2 } });
});

const rules = { segmentPattern: CONFIG.segmentPattern };
const item = (id) => ({ sample_id: id, subject: "x", composite: `img/${id}_c.jpg`, lines: `img/${id}_l.jpg` });

test("F12: samples.json with duplicate sample ids is rejected", () => {
  assert.throws(() => parseSamples({ run: "r", items: [item("a"), item("b"), item("a")] }, rules), SamplesError);
});

test("F12: samples.json without a usable run is rejected", () => {
  for (const run of [undefined, "", "a/b", "..", 5]) {
    assert.throws(() => parseSamples({ run, items: [item("a")] }, rules), SamplesError, String(run));
  }
});

test("F12: malformed or empty item lists are rejected, a good file parses", () => {
  assert.throws(() => parseSamples({ run: "r", items: [] }, rules), SamplesError);
  assert.throws(() => parseSamples({ run: "r", items: [{ sample_id: "a" }] }, rules), SamplesError);
  const ok = parseSamples({ run: "full+strength", items: [item("a"), item("b")] }, rules);
  assert.equal(ok.run, "full+strength");
  assert.deepEqual(ok.items.map((i) => i.sample_id), ["a", "b"]);
});

const ev = (over) => ({ key: "", code: "", repeat: false, metaKey: false, ctrlKey: false, altKey: false, targetTag: "BODY", ...over });

test("F6: a held digit key (auto-repeat) does not rate", () => {
  assert.deepEqual(keyAction(ev({ key: "2", code: "Digit2" }), CONFIG), { rate: 2 });
  assert.equal(keyAction(ev({ key: "2", code: "Digit2", repeat: true }), CONFIG), null);
  assert.equal(keyAction(ev({ key: "1", targetTag: "INPUT" }), CONFIG), null);
  assert.equal(keyAction(ev({ key: "0", ctrlKey: true }), CONFIG), null);
  assert.deepEqual(keyAction(ev({ key: "ArrowRight", repeat: true }), CONFIG), { move: "next" });
});

test("F5: the image gate allows rating only when both images of the current sample loaded", () => {
  const gate = createImageGate(["composite", "lines"]);
  gate.show("a");
  gate.loaded("a", "composite");
  assert.equal(gate.ready("a"), false);
  gate.show("b");                 // jump before a finished
  gate.loaded("a", "lines");      // a's late load event
  assert.equal(gate.ready("b"), false);
  assert.equal(gate.ready("a"), false);
  gate.loaded("b", "composite");
  assert.equal(gate.ready("b"), false, "b's lines image has not loaded; a's late event must not count");
  gate.loaded("b", "lines");
  assert.equal(gate.ready("b"), true);
});
