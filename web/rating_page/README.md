# 그림자 드로잉 평가 페이지 (artifact)

사람 평가(2 완성한다 · 1 애매하다 · 0 완성하지 않는다)를 모으는 블라인드 평가 페이지. claude.ai artifact로
게시하고, 평가는 artifact의 `db`에 평가자별로 저장한다. 빌드 단계와 npm 의존성은 없다(ES 모듈 그대로).

## 파일

| 파일 | 역할 |
|---|---|
| `shadow-drawing-review.html` | 마크업과 CSS. `main.js`를 `<script type="module">`로 불러온다 |
| `main.js` | 브라우저(`window.claude`, `localStorage`, `fetch`, 타이머)를 아래 모듈에 연결 |
| `config.js` | 설정 한 곳: 평가 척도, 단축키, 저장 경로 이름, 시간 제한, 오류 코드, 화면 문구(한국어) |
| `rating-session.js` | 저장 로직: 내 문서 읽기·쓰기, 보내지 못한 평가 보관함, 병합 규칙, 시간 제한. DOM 없음 |
| `entry-store.js` | 브라우저 저장소의 평가 보관함(탭 사이 읽기-병합-쓰기, 저장소가 막히면 메모리 보관과 경고) |
| `entries.js` | 평가 항목 `{v, at}`과 병합 규칙(나중에 준 평가가 이김) |
| `samples.js` | `samples.json` 검사(run 없음, 중복 id, 형식 오류는 거부) |
| `store-read.js` | 저장소 읽기: 페이지 단위 읽기, 평가자 한 명 읽기, 소유자가 모든 평가자 읽기(`readAllRaters`) |
| `timing.js` | 끝나지 않는 약속(promise)에 시간 제한 걸기, 재시도 전 대기 |
| `input-rules.js` | 키 입력 규칙(자동 반복 무시)과 이미지 로드 게이트(두 이미지가 다 떠야 평가) |
| `ui.js` | 화면 그리기와 입력 처리 |
| `test/` | `node --test` 테스트와 db·user·저장소·타이머 모의 객체 |

`samples.json`과 `img/`는 저장소에 없다. `scripts/build_review_page.py`가 `outputs/.../review/`에
`samples.json`(`{run, items: [{sample_id, subject, composite, lines}]}`)과 `img/`를 만든다.

## 테스트

Node 22 이상, 이 폴더에서:

```
node --test test/*.test.js
```

## 게시

게시할 파일: 페이지 `shadow-drawing-review.html`, 그 옆에 `main.js`, `config.js`, `rating-session.js`,
`entry-store.js`, `entries.js`, `samples.js`, `store-read.js`, `timing.js`, `input-rules.js`, `ui.js`, `samples.json`, `img/*.jpg`.
`test/`, `package.json`, `README.md`는 올리지 않는다.

capabilities(첫 게시 때와 같다):

```json
{"db":{"rules":[{"path":"ratings","read":"owner","write":"owner"},{"path":"ratings/{self}","read":"interact","write":"interact"}]},"user":{}}
```

평가자는 공유 메뉴에서 **Contributor 이상**으로 초대한다. Viewer나 Commenter는 db에 쓸 수 없어서 첫 평가를
저장하려는 순간 "이 브라우저에만 저장" 모드로 바뀌고, 끝나면 결과를 복사해 전달해야 한다.

## 저장 구조

- `ratings/<viewer id>`: 평가자 문서. 첫 버전 페이지가 쓴 평가자는 `{run, labels: {id: 0|1|2}}`가 있고, 이 페이지는
  run이 같을 때 읽기만 한다(시간 정보가 없어 새로 준 평가보다 항상 오래된 것으로 친다). 이 문서가 없는 새 평가자는
  첫 평가를 저장하기 직전에 표시 필드 `{v2: true}`만 받는다(`update`로 먼저 시도해 그사이 생긴 문서의 labels를
  지우지 않고, 문서가 아직 없을 때만 `set`). 이미 있는 문서는 건드리지 않는다. 소유자가 `ratings` 목록 하나로
  모든 평가자를 찾을 수 있게 하려는 것이다(db에는 하위 컬렉션을 가로지르는 조회가 없다).
- `ratings/<viewer id>/runs/<run>/writers/<writer id>`: 평가를 저장한 페이지 로드마다(그리고 쓰기가 실패하거나
  시간 초과될 때마다) 새 writer id로 만드는 문서 `{run, writer, labels: {id: {v, at}}}`. 문서마다 쓰는 쪽이 하나라
  탭·기기끼리 서로 지우지 못한다. 읽기만 한 페이지 로드는 문서를 만들지 않는다.
- 평가자의 최종 평가: 위 문서들을 모두 모아 표본마다 `at`이 가장 큰 항목(같으면 `v`가 큰 항목).
- 브라우저 저장소 키에는 run과 평가자가 들어간다(`shadow-review.v2[...]`). viewer id가 있으면 클라우드 방문이든
  로컬 방문이든 같은 보관함을 쓰고, 연결되면 보낸다. 같은 브라우저의 다른 viewer id 보관함은 보이지도 보내지지도
  않는다. 첫 버전 페이지의 키(`shadow-review:outbox:<run>`)는 viewer id가 없어서 읽지 않는다.
- viewer id가 없는 방문(익명): 평가는 익명 묶음(slot)에 보관되고 보내지 않는다. 이 브라우저에 이전 익명 평가가
  있으면 바로 쓰지 않고 "이어서 하기 / 새로 시작"을 묻는다. 새로 시작해도 이전 묶음은 지우지 않는다.

## 소유자가 평가를 읽는 방법

소유자 계정으로 페이지를 연 상태에서 `store-read.js`의 `readAllRaters(db, {config: CONFIG.save, run, knownIds,
allowedValues})`를 부르면 `{viewerId: {sample_id: 0|1|2}}`가 나온다. 하는 일:

1. `ratings` 컬렉션을 한 번에 나열한다(`limit(ownerListLimit)`, 1000). 1000개에 닿으면 잘린 목록을 내지 않고
   오류(`too_many`)를 낸다.
2. 목록의 각 문서 id(= viewer id)마다 `ratings/<id>`를 읽고, `ratings/<id>/runs/<run>/writers`를 `writer` 필드
   순서로 100개씩 페이지를 넘겨 읽는다(`where("writer", ">", 마지막)`; db에는 기본 페이지 크기가 정해져 있지 않다).
   5000개를 넘으면 오류.
3. 위 병합 규칙으로 합친다.

테스트 `test/review2.test.js`의 R2-1이 이 절차로 첫 버전 평가자와 새 평가자를 모두 찾는지 확인한다.

## writer 문서가 쌓이는 정도

writer 문서는 "평가를 하나 이상 저장한 페이지 로드" 수 + 쓰기 실패 횟수만큼 생긴다. 평가자 한 명이 192장을 매기면
최악(한 장 매길 때마다 새로 고침)이 대략 수백 개이고, artifact 전체 한도는 25,000 문서다. 문서 id를 브라우저마다
다시 쓰면 같은 브라우저의 두 탭이 한 문서를 통째로 덮어써서(마지막 쓰기가 이김) 평가를 지울 수 있으므로 재사용하지
않는다. 읽기는 페이지 단위라 개수가 늘어도 잘리지 않는다.

## 알려진 한계

- `at`은 평가한 기기의 시계다. 기기 시계가 크게 틀리면 기기 사이의 "나중"이 어긋날 수 있다. 한 페이지
  안에서는 새 평가가 화면에 보이던 값보다 항상 나중으로 기록된다.
- 다른 기기에서 준 평가는 새로 고쳐야 보인다(같은 브라우저의 다른 탭은 `storage` 이벤트로 바로 반영).
