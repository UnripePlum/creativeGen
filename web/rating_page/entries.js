// Rating entries and the one merge rule every copy of a rating follows.
//
// Entry   = { v: number, at: number }   a rating value and when it was given (ms since epoch)
// Entries = { [sample_id]: Entry }       plain object, never mutated after it is returned
//
// Merge rule: per sample, the entry with the larger `at` wins; on a tie the larger `v` wins, so every
// reader that sees the same entries, in any order, picks the same value.

/** True when entry `a` beats entry `b` (`b` may be missing). */
export function beats(a, b) {
  if (!b) return true;
  return a.at > b.at || (a.at === b.at && a.v > b.v);
}

/** New Entries holding the winning entry per sample across all inputs (null/undefined inputs skipped). */
export function mergeEntries(...maps) {
  const out = {};
  for (const map of maps) {
    if (!map) continue;
    for (const id of Object.keys(map)) {
      if (beats(map[id], out[id])) out[id] = map[id];
    }
  }
  return out;
}

/** The entries of `entries` that beat what `base` holds for the same sample. */
export function newerThan(entries, base) {
  const out = {};
  for (const id of Object.keys(entries)) {
    if (beats(entries[id], base[id])) out[id] = entries[id];
  }
  return out;
}

/** { [sample_id]: value } for display and export. */
export function valuesOf(entries) {
  const out = {};
  for (const id of Object.keys(entries)) out[id] = entries[id].v;
  return out;
}

export function isEmpty(entries) {
  return Object.keys(entries).length === 0;
}

/**
 * Untrusted { [id]: {v, at} } (browser storage, store documents) -> Entries holding only known
 * sample ids, allowed values and finite non-negative times.
 */
export function cleanEntries(raw, knownIds, allowedValues) {
  const out = {};
  if (!raw || typeof raw !== "object") return out;
  for (const id of Object.keys(raw)) {
    const e = raw[id];
    if (!knownIds.has(id) || !e || typeof e !== "object") continue;
    if (!allowedValues.has(e.v) || !Number.isFinite(e.at) || e.at < 0) continue;
    out[id] = { v: e.v, at: e.at };
  }
  return out;
}

/**
 * The first page's labels ({ [id]: value }, no times) -> Entries at time 0, so any rating given
 * with a time since then wins over them.
 */
export function entriesFromPlainLabels(raw, knownIds, allowedValues) {
  const out = {};
  if (!raw || typeof raw !== "object") return out;
  for (const id of Object.keys(raw)) {
    if (knownIds.has(id) && allowedValues.has(raw[id])) out[id] = { v: raw[id], at: 0 };
  }
  return out;
}
