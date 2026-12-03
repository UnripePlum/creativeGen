// Shared fixtures: open a "tab" (one session) against the mock server, and read a rater's ratings
// back the way the owner's analysis would, independently of the session code.

import { CONFIG } from "../config.js";
import { createRatingSession } from "../rating-session.js";

export const RUN = "full+strength";
export const SAMPLES = ["s1", "s2", "s3", "s4", "s5", "s6"];
const ALLOWED = CONFIG.ratings.map((r) => r.value);

let writerSeq = 0;

/**
 * Open one page load. `viewer` is { id, level, tag } or null (no db/user: local mode);
 * `capabilities` overrides what claude.use resolves to.
 */
export function openTab({ server, storage, time, viewer = null, capabilities, dbMissing = false }) {
  const session = createRatingSession({
    config: CONFIG.save,
    run: RUN,
    sampleIds: SAMPLES,
    allowedValues: ALLOWED,
    storage,
    clock: time.clock,
    timers: time.timers,
    random: () => 0.5,
    newId: () => `w${(writerSeq += 1)}`,
    onChange: () => {},
  });
  let caps = capabilities;
  if (!caps) {
    if (!viewer) caps = Promise.resolve([null, null]);
    else {
      const { db, user } = server.viewer(viewer);
      caps = Promise.resolve([dbMissing ? null : db, user]);
    }
  }
  const connected = session.connect(caps);
  return { session, connected };
}

/**
 * The rater's value per sample as the OWNER finds it: list `ratings` (the only listing the owner has),
 * and only a rater listed there is read at all; then the newest {v, at} across that rater's writer
 * documents, legacy labels at time 0. Independent of the page's own read code.
 */
export async function cloudValues(server, viewerId, run = RUN) {
  const db = server.viewer({ id: "u_owner", level: "owner" }).db;
  const listing = await db.collection("ratings").limit(1000).get();
  if (!listing.docs.some((d) => d.id === viewerId)) return {};
  const best = {};
  const offer = (id, v, at) => {
    const cur = best[id];
    if (!cur || at > cur.at || (at === cur.at && v > cur.v)) best[id] = { v, at };
  };
  const legacy = (await db.doc(`ratings/${viewerId}`).get()).data();
  if (legacy && legacy.run === run) for (const [id, v] of Object.entries(legacy.labels || {})) offer(id, v, 0);
  const writers = await db.collection(`ratings/${viewerId}/runs/${run}/writers`).limit(1000).get();
  for (const doc of writers.docs) {
    for (const [id, e] of Object.entries(doc.data().labels || {})) offer(id, e.v, e.at);
  }
  return Object.fromEntries(Object.entries(best).map(([id, e]) => [id, e.v]));
}

/** intercept helper: hold every write (set/update) of one tab until released. */
export function holdWritesOf(server, tag) {
  const held = [];
  const previous = server.intercept;
  server.intercept = (op, path, viewer) => {
    if (viewer.tag === tag && (op === "set" || op === "update")) {
      let release;
      const p = new Promise((r) => { release = r; });
      held.push(release);
      return p;
    }
    return previous(op, path, viewer);
  };
  return { held, releaseAll: () => held.splice(0).forEach((r) => r()) };
}
