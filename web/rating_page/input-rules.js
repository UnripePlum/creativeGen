// Pure rules the UI applies before acting on input. No DOM access; tested under node.
//
// Interface
//   keyAction(event, config) -> null | { rate: value } | { move: "prev" | "next" | "unrated" }
//     event: { key, code, repeat, metaKey, ctrlKey, altKey, targetTag }
//   createImageGate(views) -> ImageGate        views: names of the images shown per sample
//     ImageGate.show(sampleId)        a new sample is on screen; nothing of it has loaded yet
//     ImageGate.loaded(sampleId, view) one image finished loading (stale samples are ignored)
//     ImageGate.ready(sampleId) -> boolean   every view of that sample, and only that sample, has loaded

const TYPING_TAGS = new Set(["INPUT", "TEXTAREA", "SELECT"]);

export function keyAction(event, config) {
  if (event.metaKey || event.ctrlKey || event.altKey) return null;
  if (TYPING_TAGS.has(event.targetTag)) return null;
  const hit = config.ratings.find((r) => String(r.value) === event.key);
  if (hit) return event.repeat ? null : { rate: hit.value };   // a held key must not rate the next images
  if (event.key === config.keys.prev) return { move: "prev" };
  if (event.key === config.keys.next) return { move: "next" };
  if (event.code === config.keys.unratedCode) return event.repeat ? null : { move: "unrated" };
  return null;
}

export function createImageGate(views) {
  let current = null;
  let done = new Set();
  return {
    show(sampleId) {
      current = sampleId;
      done = new Set();
    },
    loaded(sampleId, view) {
      if (sampleId === current) done.add(view);
    },
    ready(sampleId) {
      return sampleId === current && views.every((v) => done.has(v));
    },
  };
}
