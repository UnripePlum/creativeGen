// Every value the page needs that is not code: rating scale, keys, store layout, timeouts, visible text.
// The page's name lives in the <title> tag; the sample list and run name live in samples.json.

export const CONFIG = {
  samplesUrl: "samples.json",     // { run, items: [{ sample_id, subject, composite, lines }] }
  ratings: [
    { value: 2, tone: "yes" },
    { value: 1, tone: "mid" },
    { value: 0, tone: "no" },
  ],
  keys: { prev: "ArrowLeft", next: "ArrowRight", unratedCode: "KeyN" },   // physical key, so it works with a Korean keyboard layout
  preloadAhead: 2,
  // run names and sample ids become store path segments / map keys: the db path grammar's segment rule
  segmentPattern: "^(?!\\.{1,2}$)[A-Za-z0-9_.~:@+-]{1,200}$",

  save: {
    // ratings/<viewer id>                                  the rater's document: first-run labels (read only) or the marker
    // ratings/<viewer id>/runs/<run>/writers/<writer id>   one document per page load that saved, written by it only
    collection: "ratings",
    runsCollection: "runs",
    writersCollection: "writers",
    markerField: "v2",        // set on a rater document that does not exist yet, so the owner's listing finds the rater
    writersPageSize: 100,     // writer documents are read page by page (the store gives no default page size)
    writersMaxPages: 50,      // more than 5000 writer documents for one rater and run is treated as an error, not truncated
    ownerListLimit: 1000,     // the owner lists <collection> in one page (store maximum); reaching it is an error
    storagePrefix: "shadow-review.v2",   // the first page's keys ("shadow-review:...") had no viewer id and are never read
    connectNoticeMs: 10000,   // show the waiting note and the copy panel when the store has not answered by then
    identityTimeoutMs: 15000, // claude.use / user.id() that never settles: continue in local mode
    readTimeoutMs: 20000,     // first read that never settles: error state with a retry button
    writeTimeoutMs: 15000,    // write that never settles: treated as failed, ratings stay unsent
    retryDelayMs: [400, 1200],// randomized wait before the single automatic retry of a transient failure
    refusedCodes: ["invalid_argument", "transform_error", "not_granted", "capability_disabled", "capability_removed", "revoked"],
    cappedCodes: ["quota_exceeded", "resource_exhausted"],
  },
};

export const TEXT = {
  question: "그림자가 그림을 완성하나요?",
  subjectLabel: "그리려던 것:",
  position: "{pos}번째 · 전체 {total}장",
  captionComposite: "합성 이미지 · 연한 회색은 그림자, 진한 회색은 물체가 놓인 자리",
  captionLines: "선 그림만 · 그림자 없이 본 모습",
  countLabel: "평가함",
  rating: {
    2: { label: "완성한다", desc: "그림자가 몸통처럼 그림의 일부로 읽힌다" },
    1: { label: "애매하다", desc: "일부처럼 보이지만 어색하다" },
    0: { label: "완성하지 않는다", desc: "선만으로 이미 완성됐거나, 그림자를 넣어도 주제가 안 보인다" },
  },
  prev: "← 이전",
  next: "다음 →",
  unrated: "평가 안 한 이미지로",
  keysHelp: "단축키: 2 · 1 · 0 을 누르면 평가하고 다음으로 넘어갑니다. ← → 는 이동, N 은 평가 안 한 이미지로. 키가 듣지 않으면 페이지를 한 번 클릭하세요.",
  sync: {
    connecting: "저장소 연결 중",
    waiting: "저장소 응답을 기다리는 중 · 평가는 이 브라우저에 보관됩니다",
    saved: "내 계정에 저장됨",
    saving: "저장 중",
    error: "저장하지 못했습니다 · 평가는 이 브라우저에 보관됩니다",
    local: "이 브라우저에만 저장",
    memory: "이 창에만 보관 중 · 닫기 전에 결과를 복사해 주세요",
  },
  retry: "다시 시도",
  loading: "이미지 목록을 불러오는 중입니다.",
  loadFailed: "이미지 목록을 불러오지 못했습니다. 페이지를 새로 고쳐 주세요.",
  samplesInvalid: "이미지 목록 형식이 잘못되어 평가를 시작할 수 없습니다. 관리자에게 알려 주세요.",
  imageFailed: "이미지를 불러오지 못해 이 이미지는 평가할 수 없습니다. 다른 이미지로 넘어가 주세요.",
  allDone: "{total}장을 모두 평가했습니다. 평가는 언제든 다시 바꿀 수 있습니다.",
  cellRated: "{pos}번째 이미지, 평가 {rating}",
  cellUnrated: "{pos}번째 이미지, 평가 안 함",
  altComposite: "{subject} 합성 이미지",
  altLines: "{subject} 선 그림",
  panel: {
    local: {
      heading: "이 화면에서는 계정에 저장할 수 없습니다",
      body: "평가는 이 브라우저에만 남습니다. 끝나면 결과를 복사해서 전달해 주세요.",
    },
    offline: {
      heading: "아직 계정에 저장되지 않았습니다",
      body: "저장소에 연결되지 않아 평가가 이 브라우저에만 있습니다. 연결되면 자동으로 저장됩니다. 그 전에 창을 닫을 거라면 결과를 복사해서 전달해 주세요.",
    },
    anonymous: {
      heading: "이 브라우저에 이름 없이 남은 평가가 있습니다",
      body: "계정 없이 이 브라우저에서 매긴 평가 {count}개가 남아 있습니다. 내가 매긴 평가라면 이어서 하고, 아니면 새로 시작해 주세요. 새로 시작해도 남은 평가는 지워지지 않습니다.",
      keep: "이어서 하기",
      fresh: "새로 시작",
    },
    memory: {
      heading: "평가가 이 창에만 있습니다",
      body: "브라우저 저장소를 쓸 수 없어 이 창을 닫으면 저장되지 않은 평가가 사라집니다. 닫기 전에 결과를 복사해서 전달해 주세요.",
    },
    nameLabel: "평가자 이름",
    copy: "결과 복사",
    copied: "복사했습니다.",
    copyFailed: "자동 복사가 막혀 있습니다. 아래 내용을 직접 선택해 복사해 주세요.",
  },
};
