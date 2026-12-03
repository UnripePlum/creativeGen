// In-memory stand-ins for the artifact runtime (db, user), browser storage and timers.
// Follows db.d.ts where the page depends on it:
//   - doc()/collection() throw TypeError synchronously for a path that breaks the grammar or parity
//   - get() of a document the viewer may not read resolves { exists: false }; queries omit it
//   - set() replaces the whole document; update() merges and rejects invalid_argument when it is missing
//   - a write the viewer may not make rejects invalid_argument
// The access rule mirrors the declared capabilities:
//   ratings           read/write: owner
//   ratings/{self}    read/write: interact (each viewer their own subtree)

const SEGMENT = /^(?!\.{1,2}$)[A-Za-z0-9_.~:@+-]{1,200}$/;

function checkPath(path, parity) {
  const segs = path.split("/");
  if (segs.length > 16 || segs.some((s) => !SEGMENT.test(s))) throw new TypeError("bad path: " + path);
  if (segs.length % 2 !== parity) throw new TypeError(`wrong segment count ${segs.length}: ${path}`);
  return segs;
}

const clone = (v) => (v === undefined ? undefined : JSON.parse(JSON.stringify(v)));

function deepMerge(target, patch) {
  const out = { ...target };
  for (const [k, v] of Object.entries(patch)) {
    out[k] = v && typeof v === "object" && !Array.isArray(v) && out[k] && typeof out[k] === "object"
      ? deepMerge(out[k], v) : clone(v);
  }
  return out;
}

/** Default access: owner reads/writes everything under `ratings`; an `interact` viewer only their own subtree. */
export function ratingsRules({ viewerId, level }, path) {
  const segs = path.split("/");
  if (level === "owner") return true;
  if (segs[0] !== "ratings") return level === "interact" || level === "admin";
  return segs.length >= 2 && segs[1] === viewerId && (level === "interact" || level === "admin");
}

/**
 * createMockServer() -> server
 *   server.docs                    Map<path, body>
 *   server.viewer({ id, level })   -> { db, user } as claude.use("db") / claude.use("user") would give
 *   server.intercept               (op, path, viewer) -> undefined | Promise   awaited before the op runs;
 *                                  reject it to fail the op, never settle it to hang the op
 *   server.writes                  log of applied writes: { op, path, viewerId }
 */
export function createMockServer({ rules = ratingsRules } = {}) {
  const server = {
    docs: new Map(),
    writes: [],
    intercept: () => undefined,
    rules,
    unlimitedQueryCap: 25,
    viewer(viewer) {
      return { db: makeDb(server, viewer), user: makeUser(viewer) };
    },
    body(path) { return clone(server.docs.get(path)); },
  };
  return server;
}

function makeUser(viewer) {
  return {
    id: async () => viewer.id,
    isOwner: async () => viewer.level === "owner",
    canEdit: async () => viewer.level === "owner" || viewer.level === "admin",
    can: async () => null,
  };
}

function makeDb(server, viewer) {
  // read the level on every call, so a test can withdraw access mid-session
  const who = () => ({ viewerId: viewer.id, level: viewer.level });
  const canRead = (path) => server.rules(who(), path);
  const canWrite = (path) => viewer.level !== "view" && server.rules(who(), path);
  const gate = async (op, path) => {
    const hold = server.intercept(op, path, viewer);
    if (hold) await hold;
  };
  const invalid = (message) => ({ code: "invalid_argument", message });

  function snapshot(path) {
    const visible = server.docs.has(path) && canRead(path);
    const body = visible ? Object.freeze(clone(server.docs.get(path))) : undefined;
    return {
      id: path.split("/").pop(), exists: visible,
      data: () => body, metadata: { fromCache: false, hasPendingWrites: false },
    };
  }

  function docRef(path) {
    checkPath(path, 0);
    return {
      id: path.split("/").pop(),
      path,
      async get() { await gate("get", path); return snapshot(path); },
      async set(data) {
        await gate("set", path);
        if (!data || typeof data !== "object" || Array.isArray(data)) throw invalid("body must be an object");
        if (!canWrite(path)) throw invalid("write not allowed");
        server.docs.set(path, clone(data));
        server.writes.push({ op: "set", path, viewerId: viewer.id });
      },
      async update(data) {
        await gate("update", path);
        if (!canWrite(path)) throw invalid("write not allowed");
        if (!server.docs.has(path)) throw invalid("document does not exist");
        server.docs.set(path, deepMerge(server.docs.get(path), data));
        server.writes.push({ op: "update", path, viewerId: viewer.id });
      },
      async delete() {
        await gate("delete", path);
        if (!canWrite(path)) throw invalid("write not allowed");
        server.docs.delete(path);
        server.writes.push({ op: "delete", path, viewerId: viewer.id });
      },
      collection(sub) { return collRef(path + "/" + sub); },
    };
  }

  // Query over the direct children of one collection: where (up to 10), one orderBy, limit 1-1000.
  // db.d.ts states no default page size, so a query without limit() returns at most
  // server.unlimitedQueryCap documents here: code that needs every document must page.
  const OPS = {
    "==": (a, b) => a === b, "!=": (a, b) => a !== b, "<": (a, b) => a < b, "<=": (a, b) => a <= b,
    ">": (a, b) => a > b, ">=": (a, b) => a >= b,
  };
  function query(path, spec) {
    const depth = path.split("/").length + 1;
    return {
      where(field, op, value) {
        if (!OPS[op] || spec.filters.length >= 10) throw invalid("bad filter");
        return query(path, { ...spec, filters: [...spec.filters, { field, op, value }] });
      },
      orderBy(field, dir = "asc") {
        if (spec.order) throw invalid("one orderBy");
        return query(path, { ...spec, order: { field, dir } });
      },
      limit(n) {
        if (!Number.isInteger(n) || n < 1 || n > 1000) throw invalid("limit 1-1000");
        return query(path, { ...spec, limit: n });
      },
      async get() {
        await gate("query", path);
        let docs = [...server.docs.keys()]
          .filter((p) => p.startsWith(path + "/") && p.split("/").length === depth && canRead(p))
          .sort()
          .map(snapshot)
          .filter((s) => spec.filters.every(({ field, op, value }) => {
            const body = s.data();
            return body && field in body && OPS[op](body[field], value);
          }));
        if (spec.order) {
          const { field, dir } = spec.order;
          const key = (s) => (s.data() || {})[field];
          docs.sort((a, b) => {
            const x = key(a), y = key(b);
            if (x === undefined || y === undefined) return (x === undefined) - (y === undefined);
            return (x < y ? -1 : x > y ? 1 : 0) * (dir === "desc" ? -1 : 1);
          });
        }
        docs = docs.slice(0, spec.limit || server.unlimitedQueryCap);
        return { docs, size: docs.length, empty: docs.length === 0, docChanges: () => [], metadata: { fromCache: false, hasPendingWrites: false } };
      },
    };
  }

  function collRef(path) {
    checkPath(path, 1);
    return {
      ...query(path, { filters: [], order: null, limit: 0 }),
      path,
      doc(id) { return docRef(path + "/" + (id === undefined ? Math.random().toString(16).slice(2) : id)); },
    };
  }

  return {
    doc: docRef,
    collection: collRef,
  };
}

/** Storage-like map shared by "tabs"; `failing = true` makes every call throw like a blocked site-data store. */
export function createMemoryStorage() {
  const map = new Map();
  return {
    map,
    failing: false,
    getItem(k) { if (this.failing) throw new Error("SecurityError"); return map.has(k) ? map.get(k) : null; },
    setItem(k, v) { if (this.failing) throw new Error("QuotaExceededError"); map.set(k, String(v)); },
    removeItem(k) { if (this.failing) throw new Error("SecurityError"); map.delete(k); },
  };
}

/** Manual clock and timers. advance(ms) runs due callbacks in time order, letting promises settle in between. */
export function createFakeTime(start = 1_700_000_000_000) {
  let now = start;
  let seq = 0;
  const pending = new Map();
  const settle = () => new Promise((r) => setImmediate(r));
  const time = {
    clock: { now: () => now },
    timers: {
      setTimeout(fn, ms) { seq += 1; pending.set(seq, { at: now + Math.max(0, ms), fn }); return seq; },
      clearTimeout(h) { pending.delete(h); },
    },
    async settle() { for (let i = 0; i < 20; i += 1) await settle(); },
    async advance(ms) {
      const end = now + ms;
      await time.settle();
      for (;;) {
        const due = [...pending.entries()].filter(([, t]) => t.at <= end).sort((a, b) => a[1].at - b[1].at || a[0] - b[0]);
        if (!due.length) break;
        const [h, t] = due[0];
        pending.delete(h);
        now = Math.max(now, t.at);
        t.fn();
        await time.settle();
      }
      now = end;
      await time.settle();
    },
    tick(ms) { now += ms; },
  };
  return time;
}

/** A promise you resolve or reject from outside. */
export function deferred() {
  let resolve, reject;
  const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
}
