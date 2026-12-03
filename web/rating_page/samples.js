// samples.json -> the run and the ordered sample list, or a SamplesError naming what is wrong.
//
// Interface
//   parseSamples(data, { segmentPattern }) -> { run: string, items: Item[] }   throws SamplesError
//   Item = { sample_id, subject, composite, lines }   (strings; image paths relative to the page)
//
// Everything is rejected rather than repaired: a missing or path-unsafe run (it becomes part of the
// store path, so ratings of different runs never share a document), a malformed item, a duplicate
// sample id (two images would share one rating), or an empty list.

export class SamplesError extends Error {}

export function parseSamples(data, { segmentPattern }) {
  const segment = new RegExp(segmentPattern);
  if (!data || typeof data !== "object") throw new SamplesError("samples.json is not an object");
  if (typeof data.run !== "string" || !segment.test(data.run)) {
    throw new SamplesError("run is missing or not a valid path segment: " + JSON.stringify(data.run));
  }
  if (!Array.isArray(data.items) || data.items.length === 0) throw new SamplesError("items is empty or not a list");

  const seen = new Set();
  const items = data.items.map((it, i) => {
    if (!it || typeof it !== "object") throw new SamplesError(`item ${i} is not an object`);
    for (const field of ["sample_id", "composite", "lines"]) {
      if (typeof it[field] !== "string" || !it[field]) throw new SamplesError(`item ${i} has no ${field}`);
    }
    if (!segment.test(it.sample_id)) throw new SamplesError(`item ${i} sample_id is not a valid key: ${it.sample_id}`);
    if (seen.has(it.sample_id)) throw new SamplesError(`duplicate sample_id ${it.sample_id}`);
    seen.add(it.sample_id);
    return { sample_id: it.sample_id, subject: String(it.subject || ""), composite: it.composite, lines: it.lines };
  });
  return { run: data.run, items };
}
