// Reading a rater's ratings out of the store. Used by the page (its own viewer) and by the owner (everyone).
//
// Interface
//   readAllPages(collection, { orderField, pageSize, maxPages }) -> Promise<DocumentSnapshot[]>
//       every document of `collection`, page by page ordered by `orderField`, a field every document
//       there carries; rejects { code: "too_many" } past maxPages pages instead of returning a short list
//   readRaterEntries(raterDoc, { config, run, knownIds, allowedValues }) -> Promise<{ exists, entries }>
//       raterDoc = the DocumentReference <collection>/<viewer>; entries = legacy labels (time 0, when
//       its run matches) merged with every writer document of `run`
//   readAllRaters(db, { config, run, knownIds, allowedValues }) -> Promise<{ [viewerId]: { [sample_id]: value } }>
//       the owner's procedure: list <collection> (one document per rater, see the marker in
//       rating-session.js), then read each rater as above. Rejects { code: "too_many" } rather than
//       silently missing raters when the listing reaches config.ownerListLimit.

import { mergeEntries, cleanEntries, entriesFromPlainLabels, valuesOf } from "./entries.js";

export const WRITER_FIELD = "writer";   // writer documents carry their own id here; pages are ordered by it

export async function readAllPages(collection, { orderField, pageSize, maxPages }) {
  const docs = [];
  let last = null;
  for (let page = 0; page < maxPages; page += 1) {
    let query = collection.orderBy(orderField);
    if (last !== null) query = query.where(orderField, ">", last);
    const snap = await query.limit(pageSize).get();
    docs.push(...snap.docs);
    if (snap.docs.length < pageSize) return docs;
    const body = snap.docs[snap.docs.length - 1].data();
    last = body ? body[orderField] : null;
    if (typeof last !== "string") throw { code: "too_many", message: `page ends on a document without ${orderField}` };
  }
  throw { code: "too_many", message: `more than ${maxPages} pages of ${pageSize}` };
}

export async function readRaterEntries(raterDoc, { config, run, knownIds, allowedValues }) {
  const writers = raterDoc.collection(config.runsCollection).doc(run).collection(config.writersCollection);
  const [legacySnap, writerDocs] = await Promise.all([
    raterDoc.get(),
    readAllPages(writers, { orderField: WRITER_FIELD, pageSize: config.writersPageSize, maxPages: config.writersMaxPages }),
  ]);
  let entries = {};
  const legacy = legacySnap.exists ? legacySnap.data() : null;
  if (legacy && legacy.run === run) entries = entriesFromPlainLabels(legacy.labels, knownIds, allowedValues);
  for (const doc of writerDocs) {
    const body = doc.data();
    if (body && body.run === run) entries = mergeEntries(entries, cleanEntries(body.labels, knownIds, allowedValues));
  }
  return { exists: legacySnap.exists, entries };
}

export async function readAllRaters(db, opts) {
  const { config } = opts;
  const listing = await db.collection(config.collection).limit(config.ownerListLimit).get();
  if (listing.docs.length >= config.ownerListLimit) {
    throw { code: "too_many", message: `${config.collection} reached ${config.ownerListLimit} documents` };
  }
  const out = {};
  for (const doc of listing.docs) {
    const { entries } = await readRaterEntries(db.collection(config.collection).doc(doc.id), opts);
    out[doc.id] = valuesOf(entries);
  }
  return out;
}
