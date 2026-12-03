// Time limits on promises that may never settle, with injected timers.
//
// Interface
//   withTimeout(promise, ms, timers) -> Promise   settles like `promise`, or rejects { code: TIMEOUT_CODE }
//   pause([lo, hi], timers, random)  -> Promise   resolves after a random delay in [lo, hi)
//   timers = { setTimeout(fn, ms) -> handle, clearTimeout(handle) }

export const TIMEOUT_CODE = "timeout";

export function withTimeout(promise, ms, timers) {
  return new Promise((resolve, reject) => {
    const handle = timers.setTimeout(() => reject({ code: TIMEOUT_CODE, message: `no answer in ${ms} ms` }), ms);
    Promise.resolve(promise).then(
      (value) => { timers.clearTimeout(handle); resolve(value); },
      (err) => { timers.clearTimeout(handle); reject(err); },
    );
  });
}

export function pause([lo, hi], timers, random) {
  return new Promise((resolve) => timers.setTimeout(resolve, lo + random() * (hi - lo)));
}
