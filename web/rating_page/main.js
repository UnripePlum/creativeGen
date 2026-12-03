// Entry point: binds the browser (window.claude, localStorage, fetch, timers, clock) to the modules.

import { CONFIG, TEXT } from "./config.js";
import { parseSamples, SamplesError } from "./samples.js";
import { createRatingSession } from "./rating-session.js";
import { createValueStore } from "./entry-store.js";
import { mountRatingPage } from "./ui.js";

function useCapability(name) {
  const claude = window.claude;
  if (!claude || typeof claude.use !== "function") return Promise.resolve(null);
  return Promise.resolve().then(() => claude.use(name)).catch(() => null);
}

function browserStorage() {
  try { return window.localStorage; } catch (e) { return null; }   // the getter itself can throw
}

function newId() {
  const bytes = new Uint8Array(12);
  crypto.getRandomValues(bytes);
  return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}

async function loadSamples() {
  const res = await fetch(CONFIG.samplesUrl, { cache: "no-cache" });
  if (!res.ok) throw new Error("samples " + res.status);
  return parseSamples(await res.json(), { segmentPattern: CONFIG.segmentPattern });
}

async function start() {
  const notice = document.getElementById("notice");
  notice.textContent = TEXT.loading;
  const capabilities = Promise.all([useCapability("db"), useCapability("user")]);

  let samples;
  try {
    samples = await loadSamples();
  } catch (e) {
    notice.textContent = e instanceof SamplesError ? TEXT.samplesInvalid : TEXT.loadFailed;
    if (e instanceof SamplesError) console.error(e.message);
    return;
  }

  const storage = browserStorage();
  const clock = { now: () => Date.now() };
  let ui = null;
  const session = createRatingSession({
    config: CONFIG.save,
    run: samples.run,
    sampleIds: samples.items.map((it) => it.sample_id),
    allowedValues: CONFIG.ratings.map((r) => r.value),
    storage,
    clock,
    timers: { setTimeout: (fn, ms) => window.setTimeout(fn, ms), clearTimeout: (h) => window.clearTimeout(h) },
    random: Math.random,
    newId,
    onChange: () => { if (ui) ui.render(); },
  });
  ui = mountRatingPage({
    doc: document, win: window, config: CONFIG, text: TEXT, samples, session,
    prefs: createValueStore(storage), clock,
    clipboard: navigator.clipboard || null,
  });
  session.connect(capabilities);
}

start();
