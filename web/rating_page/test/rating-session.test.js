// Scenarios from the review (finding numbers in the test names). Each ends by checking that no rating
// was lost, overwritten or attached to the wrong rater, and that the status never claims more than is true.

import { test } from "node:test";
import assert from "node:assert/strict";
import { CONFIG } from "../config.js";
import { createMockServer, createMemoryStorage, createFakeTime, deferred } from "./mock-runtime.js";
import { openTab, cloudValues, holdWritesOf, RUN } from "./helpers.js";

const S = CONFIG.save;
const A = { id: "u_alice", level: "interact" };
const B = { id: "u_bob", level: "interact" };

function world() {
  return { server: createMockServer(), time: createFakeTime() };
}

test("connects, saves a rating to the rater's own writer document, reports saved", async () => {
  const { server, time } = world();
  const storage = createMemoryStorage();
  const { session, connected } = openTab({ server, storage, time, viewer: { ...A, tag: "t1" } });
  await connected;
  assert.equal(session.status().mode, "cloud");
  assert.equal(session.rate("s1", 2), true);
  await time.advance(0);
  assert.deepEqual(await cloudValues(server, A.id), { s1: 2 });
  assert.equal(session.status().sync, "saved");
  assert.equal(session.unsaved(), false);
  const writerPath = new RegExp(`^ratings/${A.id}/runs/${RUN.replace("+", "\\+")}/writers/`);
  for (const w of server.writes) assert.ok(writerPath.test(w.path) || w.path === `ratings/${A.id}`, w.path);
  assert.deepEqual(server.docs.get(`ratings/${A.id}`), { [S.markerField]: true }, "a new rater gets only the marker");
});

test("F1: an old unsent rating left in browser storage does not overwrite a newer cloud rating", async () => {
  const { server, time } = world();
  const laptop = createMemoryStorage();
  // tab on the laptop rates s1 = 0, but its writes never reach the store; then the tab is abandoned
  const hold = holdWritesOf(server, "laptop-1");
  const t1 = openTab({ server, storage: laptop, time, viewer: { ...A, tag: "laptop-1" } });
  await t1.connected;
  t1.session.rate("s1", 0);
  await time.advance(1000);
  assert.deepEqual(await cloudValues(server, A.id), {});

  // an hour later the same rater changes their mind on a phone: s1 = 2, saved
  await time.advance(3_600_000);
  const phone = openTab({ server, storage: createMemoryStorage(), time, viewer: { ...A, tag: "phone" } });
  await phone.connected;
  phone.session.rate("s1", 2);
  await time.advance(0);
  assert.deepEqual(await cloudValues(server, A.id), { s1: 2 });

  // back on the laptop a new tab opens with the stale outbox
  const t2 = openTab({ server, storage: laptop, time, viewer: { ...A, tag: "laptop-2" } });
  await t2.connected;
  await time.advance(5000);
  assert.equal(t2.session.values().s1, 2, "page shows the newer cloud rating");
  assert.deepEqual(await cloudValues(server, A.id), { s1: 2 }, "cloud keeps the newer rating");
  assert.equal(t2.session.status().sync, "saved");

  // even if the stuck laptop write finally lands, the newer rating still wins
  hold.releaseAll();
  await time.advance(60_000);
  assert.deepEqual(await cloudValues(server, A.id), { s1: 2 });
});

test("F2: on a shared browser, one person's unsent ratings are never shown to or sent as another person", async () => {
  const { server, time } = world();
  const shared = createMemoryStorage();
  const hold = holdWritesOf(server, "alice-tab");
  const alice = openTab({ server, storage: shared, time, viewer: { ...A, tag: "alice-tab" } });
  await alice.connected;
  alice.session.rate("s1", 2);
  alice.session.rate("s2", 1);
  await time.advance(100);

  const bob = openTab({ server, storage: shared, time, viewer: { ...B, tag: "bob-tab" } });
  await bob.connected;
  await time.advance(5000);
  assert.deepEqual(bob.session.values(), {}, "Bob sees none of Alice's ratings");
  assert.deepEqual(await cloudValues(server, B.id), {}, "nothing was written as Bob");
  assert.ok(server.writes.every((w) => w.viewerId !== B.id));

  // Alice's ratings are still waiting for her, and go to her document when she comes back
  hold.releaseAll();
  server.intercept = () => undefined;
  const alice2 = openTab({ server, storage: shared, time, viewer: { ...A, tag: "alice-tab-2" } });
  await alice2.connected;
  await time.advance(5000);
  assert.deepEqual(await cloudValues(server, A.id), { s1: 2, s2: 1 });
});

test("R2-F2: ratings saved in local mode by a known viewer are sent on their next cloud visit", async () => {
  const { server, time } = world();
  const storage = createMemoryStorage();
  const offline = openTab({ server, storage, time, viewer: A, dbMissing: true });
  await offline.connected;
  assert.equal(offline.session.status().mode, "local");
  offline.session.rate("s3", 0);

  const online = openTab({ server, storage, time, viewer: { ...A, tag: "online" } });
  await online.connected;
  await time.advance(5000);
  assert.equal(online.session.values().s3, 0, "still shown");
  assert.deepEqual(await cloudValues(server, A.id), { s3: 0 }, "and saved to the viewer's documents");
  assert.equal(online.session.status().sync, "saved");
  // but never under another viewer on the same browser
  const bob = openTab({ server, storage, time, viewer: { ...B, tag: "bob" } });
  await bob.connected;
  await time.advance(5000);
  assert.deepEqual(bob.session.values(), {});
  assert.deepEqual(await cloudValues(server, B.id), {});
});

test("F2: a rating given before the viewer id is known belongs to the viewer that resolves", async () => {
  const { server, time } = world();
  const storage = createMemoryStorage();
  const caps = deferred();
  const tab = openTab({ server, storage, time, capabilities: caps.promise });
  assert.equal(tab.session.rate("s4", 1), true);
  assert.equal(tab.session.unsaved(), true, "held only in memory until the owner is known");
  const { db, user } = server.viewer({ ...B, tag: "late" });
  caps.resolve([db, user]);
  await tab.connected;
  await time.advance(0);
  assert.deepEqual(await cloudValues(server, B.id), { s4: 1 });
  assert.equal(tab.session.unsaved(), false);
});

test("F3: two tabs of one browser do not overwrite each other's unsent ratings", async () => {
  const { server, time } = world();
  const storage = createMemoryStorage();
  holdWritesOf(server, "tab-1");
  holdWritesOf(server, "tab-2");
  const t1 = openTab({ server, storage, time, viewer: { ...A, tag: "tab-1" } });
  const t2 = openTab({ server, storage, time, viewer: { ...A, tag: "tab-2" } });
  await Promise.all([t1.connected, t2.connected]);
  t1.session.rate("s1", 2);
  t2.session.rate("s2", 0);
  t1.session.rate("s3", 1);
  await time.advance(100);
  // each tab shows the other's rating once the storage event arrives
  t1.session.syncFromStorage();
  assert.deepEqual(t1.session.values(), { s1: 2, s2: 0, s3: 1 });
  assert.deepEqual(t2.session.values(), { s1: 2, s2: 0, s3: 1 });

  // both tabs are closed with nothing sent; a later tab sends all three
  const t3 = openTab({ server, storage, time, viewer: { ...A, tag: "tab-3" } });
  await t3.connected;
  await time.advance(5000);
  assert.deepEqual(await cloudValues(server, A.id), { s1: 2, s2: 0, s3: 1 });
});

test("F4: two devices writing first at the same moment both keep their ratings", async () => {
  const { server, time } = world();
  const gate = deferred();
  const reached = [];
  server.intercept = (op, path) => {
    if (op !== "set" && op !== "update") return undefined;
    reached.push(path);
    return gate.promise;
  };
  const d1 = openTab({ server, storage: createMemoryStorage(), time, viewer: { ...A, tag: "d1" } });
  const d2 = openTab({ server, storage: createMemoryStorage(), time, viewer: { ...A, tag: "d2" } });
  await Promise.all([d1.connected, d2.connected]);
  d1.session.rate("s1", 2);
  d2.session.rate("s2", 1);
  await time.advance(0);
  assert.equal(reached.length, 2, "both first writes (the listing marker) are in flight together");
  gate.resolve();
  await time.advance(0);
  assert.deepEqual(await cloudValues(server, A.id), { s1: 2, s2: 1 });
  assert.deepEqual(server.docs.get(`ratings/${A.id}`), { [S.markerField]: true }, "rater document holds only the marker");
  assert.equal(d1.session.status().sync, "saved");
  assert.equal(d2.session.status().sync, "saved");
});

test("F8: a first read that never answers shows the copy panel, then an error with retry, and keeps ratings", async () => {
  const { server, time } = world();
  const storage = createMemoryStorage();
  let hang = true;
  server.intercept = (op) => (hang && (op === "get" || op === "query") ? new Promise(() => {}) : undefined);
  const tab = openTab({ server, storage, time, viewer: { ...A, tag: "t" } });
  await time.advance(S.connectNoticeMs);
  assert.equal(tab.session.status().sync, "waiting");
  assert.equal(tab.session.status().panel, "offline");
  tab.session.rate("s1", 2);
  await time.advance(S.readTimeoutMs * 2 + S.retryDelayMs[1]);
  await tab.connected;
  const st = tab.session.status();
  assert.equal(st.sync, "error");
  assert.equal(st.canRetry, true);
  assert.equal(st.panel, "offline");
  assert.equal(tab.session.values().s1, 2);

  hang = false;
  tab.session.retry();
  await time.advance(0);
  assert.equal(tab.session.status().sync, "saved");
  assert.deepEqual(await cloudValues(server, A.id), { s1: 2 });
});

test("F8: a write that never answers times out, frees the page, keeps the rating, and a late landing cannot win", async () => {
  const { server, time } = world();
  const storage = createMemoryStorage();
  const hold = holdWritesOf(server, "t");
  const tab = openTab({ server, storage, time, viewer: { ...A, tag: "t" } });
  await tab.connected;
  tab.session.rate("s1", 0);
  await time.advance(S.writeTimeoutMs * 2 + S.retryDelayMs[1] + 10);
  let st = tab.session.status();
  assert.equal(st.sync, "error", "not stuck in saving");
  assert.equal(st.canRetry, true);
  assert.equal(st.panel, "offline");
  assert.equal(tab.session.unsaved(), false, "the rating is in browser storage");

  // the store recovers; the rater corrects s1 and rates s2
  server.intercept = () => undefined;
  tab.session.rate("s1", 2);
  tab.session.rate("s2", 1);
  tab.session.retry();
  await time.advance(0);
  assert.deepEqual(await cloudValues(server, A.id), { s1: 2, s2: 1 });
  // the two stuck writes (s1 = 0) land now, after the newer ones
  assert.equal(hold.held.length, 2);
  hold.releaseAll();
  await time.advance(0);
  assert.deepEqual(await cloudValues(server, A.id), { s1: 2, s2: 1 });
  st = tab.session.status();
  assert.equal(st.sync, "saved");
});

test("F9: a viewer id the store cannot build a path from leads to local mode, not a stuck page", async () => {
  const { server, time } = world();
  const storage = createMemoryStorage();
  const tab = openTab({ server, storage, time, viewer: { id: "u with spaces", level: "interact" } });
  await tab.connected;
  assert.equal(tab.session.status().mode, "local");
  assert.equal(tab.session.rate("s1", 1), true);
  assert.equal(tab.session.status().sync, "local");
});

test("F9: claude.use or user.id() that never settles ends in local mode after the identity timeout", async () => {
  const { server, time } = world();
  const tab = openTab({ server, storage: createMemoryStorage(), time, capabilities: new Promise(() => {}) });
  await time.advance(S.identityTimeoutMs);
  await tab.connected;
  assert.equal(tab.session.status().mode, "local");
});

test("F10: losing access mid-session keeps the confirmed ratings on screen and in the export", async () => {
  const { server, time } = world();
  const storage = createMemoryStorage();
  const viewer = { ...A, tag: "t" };
  const tab = openTab({ server, storage, time, viewer });
  await tab.connected;
  tab.session.rate("s1", 2);
  tab.session.rate("s2", 1);
  await time.advance(0);
  assert.deepEqual(await cloudValues(server, A.id), { s1: 2, s2: 1 });

  viewer.level = "view";   // access withdrawn: reads look empty, writes reject invalid_argument
  tab.session.rate("s3", 0);
  await time.advance(5000);
  assert.equal(tab.session.status().mode, "local");
  assert.deepEqual(tab.session.values(), { s1: 2, s2: 1, s3: 0 });
});

test("F11: confirmed ratings are mirrored, so a later local-mode visit still shows and exports them", async () => {
  const { server, time } = world();
  const storage = createMemoryStorage();
  const online = openTab({ server, storage, time, viewer: { ...A, tag: "t" } });
  await online.connected;
  online.session.rate("s1", 2);
  await time.advance(0);
  assert.deepEqual(await cloudValues(server, A.id), { s1: 2 });

  const offline = openTab({ server, storage, time, viewer: A, dbMissing: true });
  await offline.connected;
  assert.equal(offline.session.status().mode, "local");
  offline.session.rate("s2", 0);
  assert.deepEqual(offline.session.values(), { s1: 2, s2: 0 });
});

test("F12: the legacy document is read only for its own run and never written", async () => {
  const { server, time } = world();
  const legacy = { run: RUN, labels: { s1: 2, s2: 0, nope: 1 } };
  server.docs.set(`ratings/${A.id}`, structuredClone(legacy));
  const tab = openTab({ server, storage: createMemoryStorage(), time, viewer: { ...A, tag: "t" } });
  await tab.connected;
  assert.deepEqual(tab.session.values(), { s1: 2, s2: 0 });
  tab.session.rate("s2", 1);   // a change of mind on a legacy label
  await time.advance(0);
  assert.deepEqual(server.docs.get(`ratings/${A.id}`), legacy, "legacy document untouched");
  assert.deepEqual(await cloudValues(server, A.id), { s1: 2, s2: 1, nope: 1 });   // `nope` is not a sample of this page

  // a page for another run with overlapping sample ids does not pick up these ratings
  const other = createMockServer();
  other.docs.set(`ratings/${A.id}`, { run: "older-run", labels: { s1: 0 } });
  const tab2 = openTab({ server: other, storage: createMemoryStorage(), time, viewer: { ...A, tag: "t2" } });
  await tab2.connected;
  assert.deepEqual(tab2.session.values(), {});
});

test("F7: when browser storage throws, the page says ratings live only in this window and warns on close", async () => {
  const { server, time } = world();
  const storage = createMemoryStorage();
  storage.failing = true;
  const local = openTab({ server, storage, time, viewer: A, dbMissing: true });
  await local.connected;
  local.session.rate("s1", 2);
  assert.equal(local.session.status().sync, "memory");
  assert.equal(local.session.status().panel, "memory");
  assert.equal(local.session.unsaved(), true);

  // in cloud mode the same storage failure is harmless once the store confirms
  const cloud = openTab({ server, storage, time, viewer: { ...A, tag: "c" } });
  await cloud.connected;
  cloud.session.rate("s2", 1);
  assert.equal(cloud.session.unsaved(), true);
  await time.advance(0);
  assert.equal(cloud.session.unsaved(), false);
  assert.equal(cloud.session.status().sync, "saved");
});

test("a capped store (quota) stops retrying and reports an error, keeping the rating", async () => {
  const { server, time } = world();
  const storage = createMemoryStorage();
  server.intercept = (op) => (op === "set" ? Promise.reject({ code: "quota_exceeded", message: "full" }) : undefined);
  const tab = openTab({ server, storage, time, viewer: { ...A, tag: "t" } });
  await tab.connected;
  tab.session.rate("s1", 2);
  await time.advance(5000);
  assert.equal(tab.session.status().sync, "error");
  assert.equal(tab.session.values().s1, 2);
  assert.equal(tab.session.unsaved(), false);
});

test("a Viewer-level rater (cannot write) falls back to local mode on the first write", async () => {
  const { server, time } = world();
  const tab = openTab({ server, storage: createMemoryStorage(), time, viewer: { ...A, level: "view", tag: "t" } });
  await tab.connected;
  assert.equal(tab.session.status().mode, "cloud");
  tab.session.rate("s1", 2);
  await time.advance(5000);
  assert.equal(tab.session.status().mode, "local");
  assert.equal(tab.session.status().panel, "local");
  assert.deepEqual(tab.session.values(), { s1: 2 });
});

test("a new rating beats a stored one even when another device's clock ran ahead", async () => {
  const { server, time } = world();
  const ahead = time.clock.now() + 3_600_000;
  server.docs.set(`ratings/${A.id}/runs/${RUN}/writers/other`, { run: RUN, writer: "other", labels: { s1: { v: 0, at: ahead } } });
  const tab = openTab({ server, storage: createMemoryStorage(), time, viewer: { ...A, tag: "t" } });
  await tab.connected;
  assert.equal(tab.session.values().s1, 0);
  tab.session.rate("s1", 2);
  await time.advance(0);
  assert.equal(tab.session.values().s1, 2);
  assert.deepEqual(await cloudValues(server, A.id), { s1: 2 });
});
