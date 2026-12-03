// Entries kept in browser storage under one key, shared by every tab of the same browser.
//
// Interface
//   createEntryStore({ storage, key, knownIds, allowedValues }) -> EntryStore
//   EntryStore.read()                  -> Entries   what storage holds, plus entries storage refused
//   EntryStore.add(entries)            -> boolean   read-merge-write; true when every entry is in storage
//   EntryStore.removeSettled(settled)  -> void      drop held entries that `settled` holds or beats
//   EntryStore.atRisk()                -> boolean   some entry lives only in this page's memory
//
// Storage is the source of truth, read on every call, so another tab's writes are never overwritten
// (each write is a read-merge-write inside one synchronous task). `storage` may be null or throw on
// any call (private window, blocked site data); entries it refuses are held in memory until a later
// write succeeds, and atRisk() reports them so the page never claims they are kept in the browser.

import { cleanEntries, mergeEntries, beats, isEmpty } from "./entries.js";

export function createEntryStore({ storage, key, knownIds, allowedValues }) {
  let memoryOnly = {};   // entries storage refused; empty whenever storage works

  function readStored() {
    try {
      const raw = storage ? storage.getItem(key) : null;
      return raw === null ? {} : cleanEntries(JSON.parse(raw), knownIds, allowedValues);
    } catch (e) {
      return {};
    }
  }

  function writeStored(entries) {
    try {
      if (!storage) return false;
      if (isEmpty(entries)) storage.removeItem(key);
      else storage.setItem(key, JSON.stringify(entries));
      return true;
    } catch (e) {
      return false;
    }
  }

  return {
    read() {
      return mergeEntries(readStored(), memoryOnly);
    },

    add(entries) {
      const next = mergeEntries(readStored(), memoryOnly, entries);
      if (writeStored(next)) { memoryOnly = {}; return true; }
      memoryOnly = mergeEntries(memoryOnly, entries);
      return false;
    },

    removeSettled(settled) {
      const keep = (map) => {
        const out = {};
        for (const id of Object.keys(map)) if (beats(map[id], settled[id])) out[id] = map[id];
        return out;
      };
      memoryOnly = keep(memoryOnly);
      const stored = readStored();
      const kept = keep(stored);
      if (Object.keys(kept).length !== Object.keys(stored).length) writeStored(kept);
    },

    atRisk() {
      return !isEmpty(memoryOnly);
    },
  };
}

// Small per-viewer conveniences (position, rater name): plain JSON values, best effort.
//   createValueStore(storage) -> { get(key) -> value|null, set(key, value) -> boolean }
export function createValueStore(storage) {
  return {
    get(key) {
      try {
        const raw = storage ? storage.getItem(key) : null;
        return raw === null ? null : JSON.parse(raw);
      } catch (e) {
        return null;
      }
    },
    set(key, value) {
      try {
        if (!storage) return false;
        storage.setItem(key, JSON.stringify(value));
        return true;
      } catch (e) {
        return false;
      }
    },
  };
}
