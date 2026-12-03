// Second review findings (R2-n). R2-2 lives in rating-session.test.js next to the other F2 tests.

import { test } from "node:test";
import assert from "node:assert/strict";
import { CONFIG } from "../config.js";
import { readAllRaters } from "../store-read.js";
import { createMockServer, createMemoryStorage, createFakeTime } from "./mock-runtime.js";
import { openTab, cloudValues, RUN, SAMPLES } from "./helpers.js";

const S = CONFIG.save;
const ALLOWED = CONFIG.ratings.map((r) => r.value);
const owner = (server) => server.viewer({ id: "u_owner", level: "owner" }).db;
const readAsOwner = (server) =>
  readAllRaters(owner(server), { config: S, run: RUN, knownIds: new Set(SAMPLES), allowedValues: new Set(ALLOWED) });

test("R2-1: the owner finds every rater from a listing of `ratings` alone, legacy labels untouched", async () => {
  const server = createMockServer();
  const time = createFakeTime();
  const legacy = { run: RUN, labels: { s1: 2, s2: 0 } };
  server.docs.set("ratings/u_old", structuredClone(legacy));

  const tabs = [
    openTab({ server, storage: createMemoryStorage(), time, viewer: { id: "u_old", level: "interact", tag: "o" } }),
    openTab({ server, storage: createMemoryStorage(), time, viewer: { id: "u_new1", level: "interact", tag: "n1" } }),
    openTab({ server, storage: createMemoryStorage(), time, viewer: { id: "u_new2", level: "interact", tag: "n2" } }),
  ];
  await Promise.all(tabs.map((t) => t.connected));
  tabs[0].session.rate("s2", 1);
  tabs[1].session.rate("s3", 2);
  tabs[2].session.rate("s4", 0);
  tabs[2].session.rate("s5", 1);
  await time.advance(5000);

  const everyone = await readAsOwner(server);
  assert.deepEqual(everyone, {
    u_old: { s1: 2, s2: 1 },
    u_new1: { s3: 2 },
    u_new2: { s4: 0, s5: 1 },
  });
  assert.deepEqual(server.docs.get("ratings/u_old"), legacy, "an existing rater document is not written at all");
  assert.deepEqual(server.docs.get("ratings/u_new1"), { [S.markerField]: true });
});

test("R2-1: a rater document created between the read and the marker keeps its labels (update, not set)", async () => {
  const server = createMockServer();
  const time = createFakeTime();
  const tab = openTab({ server, storage: createMemoryStorage(), time, viewer: { id: "u_r", level: "interact", tag: "t" } });
  await tab.connected;
  // another (old-version) tab creates the legacy document after this page's read
  server.docs.set("ratings/u_r", { run: RUN, labels: { s1: 2 } });
  tab.session.rate("s2", 0);
  await time.advance(0);
  assert.deepEqual(server.docs.get("ratings/u_r"), { run: RUN, labels: { s1: 2 }, [S.markerField]: true });
  assert.deepEqual(await readAsOwner(server), { u_r: { s1: 2, s2: 0 } });
});

test("R2-1: the owner's read refuses to return a truncated rater list", async () => {
  const server = createMockServer();
  for (let i = 0; i < S.ownerListLimit; i += 1) server.docs.set(`ratings/u_${i}`, { [S.markerField]: true });
  await assert.rejects(readAsOwner(server), (e) => e.code === "too_many");
});

test("R2-3: with no identity, earlier anonymous ratings in this browser are offered, never adopted or exported silently", async () => {
  const server = createMockServer();
  const time = createFakeTime();
  const shared = createMemoryStorage();
  const first = openTab({ server, storage: shared, time });
  await first.connected;
  assert.equal(first.session.status().mode, "local");
  assert.equal(first.session.status().choice, null, "nothing earlier: no question");
  first.session.rate("s1", 2);
  first.session.rate("s2", 1);

  // someone else opens the page in the same browser
  const second = openTab({ server, storage: shared, time });
  await second.connected;
  assert.deepEqual(second.session.status().choice, { count: 2 });
  assert.equal(second.session.status().panel, "anonymous");
  assert.deepEqual(second.session.values(), {}, "not shown, so not exported");
  second.session.chooseAnonymous(false);
  assert.deepEqual(second.session.values(), {});
  second.session.rate("s3", 0);
  assert.deepEqual(second.session.values(), { s3: 0 });
  assert.notEqual(second.session.prefsKey("rater"), first.session.prefsKey("rater"), "rater name kept per set too");

  // the first person comes back and continues their own set; the latest non-empty set is offered
  const third = openTab({ server, storage: shared, time });
  await third.connected;
  assert.deepEqual(third.session.status().choice, { count: 1 });
  third.session.chooseAnonymous(true);
  assert.deepEqual(third.session.values(), { s3: 0 });
  assert.deepEqual(first.session.values(), { s1: 2, s2: 1 }, "starting fresh deleted nothing");
  assert.equal(server.writes.length, 0, "anonymous ratings are never sent");
});

test("R2-4: one future-stamped entry does not push the times of other samples into the future", async () => {
  const server = createMockServer();
  const time = createFakeTime();
  const ahead = time.clock.now() + 3_600_000;
  server.docs.set("ratings/u_a", { [S.markerField]: true });
  server.docs.set(`ratings/u_a/runs/${RUN}/writers/skewed`, { run: RUN, writer: "skewed", labels: { s1: { v: 0, at: ahead } } });
  // the rater has the page open on a phone too, loaded before the laptop's ratings below
  const phone = openTab({ server, storage: createMemoryStorage(), time, viewer: { id: "u_a", level: "interact", tag: "p" } });
  await phone.connected;
  const laptop = openTab({ server, storage: createMemoryStorage(), time, viewer: { id: "u_a", level: "interact", tag: "l" } });
  await laptop.connected;
  laptop.session.rate("s1", 2);   // must beat the skewed entry: stamped ahead + 1
  laptop.session.rate("s2", 2);   // must carry the real clock time
  await time.advance(0);
  // ten minutes later the rater changes s2 on the phone (correct clock, has not reloaded)
  time.tick(600_000);
  phone.session.rate("s2", 0);
  await time.advance(0);
  assert.deepEqual(await cloudValues(server, "u_a"), { s1: 2, s2: 0 });
});

test("R2-6: a rater with more writer documents than one page is read completely, by the page and by the owner", async () => {
  const server = createMockServer();
  const time = createFakeTime();
  const count = S.writersPageSize * 2 + 7;   // > the mock's unlimited-query cap and > one page
  server.docs.set("ratings/u_many", { [S.markerField]: true });
  for (let i = 0; i < count; i += 1) {
    const id = `w${String(i).padStart(4, "0")}`;
    const sample = SAMPLES[i % SAMPLES.length];
    const last = i >= count - SAMPLES.length;   // only the newest documents (on the last page) say 2
    server.docs.set(`ratings/u_many/runs/${RUN}/writers/${id}`, { run: RUN, writer: id, labels: { [sample]: { v: last ? 2 : 0, at: 1000 + i } } });
  }
  const expected = Object.fromEntries(SAMPLES.map((id) => [id, 2]));

  const tab = openTab({ server, storage: createMemoryStorage(), time, viewer: { id: "u_many", level: "interact", tag: "t" } });
  await tab.connected;
  assert.deepEqual(tab.session.values(), expected);
  assert.deepEqual((await readAsOwner(server)).u_many, expected);
});

test("R2-6: a page load that only reads creates no writer document", async () => {
  const server = createMockServer();
  const time = createFakeTime();
  for (let i = 0; i < 5; i += 1) {
    const tab = openTab({ server, storage: createMemoryStorage(), time, viewer: { id: "u_r", level: "interact", tag: `t${i}` } });
    await tab.connected;
    await time.advance(1000);
  }
  assert.equal(server.writes.length, 0);
});
