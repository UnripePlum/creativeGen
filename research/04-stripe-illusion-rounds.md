# 줄무늬 두 얼굴 착시 실험 기록

목표: 고개를 좌우로 흔들면 얼굴 A(트럼프), 위아래로 끄덕이면 얼굴 B(아인슈타인)가 보이는 흑백 줄무늬 그림.
얼굴과 프롬프트는 AI 제안, PENDING TEAM APPROVAL. 판정은 시뮬레이션(방향 흐림 + 눈 흐림)과 사람의 실제 관찰.

| 라운드 | 방식 | 설정 | 결과 |
|---|---|---|---|
| encode r1–r4 | 코드: SDXL 얼굴 → 세로/가로 줄 굵기 (`configs/stripes/encode.yaml`) | XOR, 간격 24px | 가만히 보면 숨음. 시뮬레이션 분리 약함(sep 0.03) |
| solve r1 | 코드: 주파수 영역 최소제곱 (`configs/stripes/solve.yaml`) | 흐림 48px, 눈 흐림 5px | 시뮬레이션 분리 뚜렷(sep 0.03–0.06). 가만히 봐도 얼굴이 보임. 생성 모델이 그림을 만들지 않음 |
| diffuse r1 | SDXL 방향별 Factorized Diffusion (`configs/stripes/diffuse.yaml`) | 공통 대역 = A·B 평균 | 흑백 판화 느낌 좋음. 두 얼굴이 한 얼굴로 합쳐짐 |
| diffuse r2 | 〃 | 공통 대역 = 줄무늬 프롬프트 | 얼굴이 사라지고 줄무늬만 남음. 공통 저주파 대역이 구도를 정함 |
| diffuse r3 | 〃 | 공통 대역 축소(96/160px), 30% 이후 줄무늬로 전환 | 여전히 한 얼굴로 합쳐짐. 방향 분리 없음 |

교훈: latent 공간에서 잡음 추정을 방향별로 나누는 것만으로는 SDXL이 두 얼굴을 방향별로 나눠 그리지 않는다.
구도는 두 시점이 모두 보는 저주파 대역에서 정해지고, 방향 대역은 그 구도의 세부만 바꾼다.

## SDXL + 수식 구도 (guided, `configs/stripes/guided.yaml`)

SDXL이 모든 픽셀을 그리고, 매 단계 "흔들거나 끄덕일 때 보이는 부분"만 solve r1 구도로 끌어당긴다.

| 라운드 | 설정 | 결과 |
|---|---|---|
| guided r1 | 줄무늬 프롬프트, 당김 50/70/90% 단계까지 | 90%에서만 흔들기=트럼프 유지. 끄덕이기 약함. 짧으면 구도가 사라짐 |
| guided r2 | 당김 90/95/100%, guidance 7.5/5 | 100%·7.5가 최고(sep 0.018–0.024, 수식 그림 0.031에 근접). 흔들기=트럼프, 끄덕이기=아인슈타인 머리 윤곽. 사람 확인 대기: `outputs/stripes/guided_r2/lines_s10/s1.png` |

## 레퍼런스 스타일: 검은 바탕 굵은 세로 막대, 얼굴 1개 (`configs/stripes/bars.yaml`)

사용자 지적(2026-12-03): 앞 결과들이 레퍼런스(검은 바탕, 세로 흰 막대 약 11개, 가만히 보면 얼굴 안 보임)와 너무 다름.
결정: 레퍼런스 스타일로 트럼프 1명부터. 막대 배치는 코드(SDXL 얼굴 밝기 → 막대 굵기), 그림은 SDXL이
처음 일부 단계는 배치 전체, 이후 끝까지 "좌우 흔들 때 보이는 부분"만 끌려가며 그린다.

| 라운드 | 설정 | 결과 |
|---|---|---|
| bars r1 | 막대 11개, 배치 전체 당김 20/40/60% | 레퍼런스와 같은 막대 그림. 흔들기 시뮬레이션에서 얼굴(눈·입·턱) 윤곽, 가만히는 막대만. 사용자: 너무 단순하고 RGB 색이 없음 |
| bars r2 | 한쪽 가장자리 직선(right)/가운데(centre), RGB 분리 6/12px(R 오른쪽, B 왼쪽), 채널별 당김, glitch·색수차 프롬프트 | 거친 가장자리와 빨강·파랑 테두리가 생김. right_s6 s0이 레퍼런스에 가장 가까움(흔들기 0.81, 가만히 0.21). 12px는 무지개 줄처럼 과함. 색 테두리가 모든 막대에 일정하게 들어가는 점은 레퍼런스(일부 가장자리에만 가늘게)와 다름. 사용자: 레퍼런스는 트럼프가 또렷한데 우리 것은 전혀 안 보임 |
| bars r3 | 원인: 칸·줄마다 굵기 하나(행 평균)라 얼굴 윤곽이 지워짐 → 픽셀 단위 선 하프톤(`sampling: pixel`), 얼굴 크게·검은 배경, 배치 전체 당김 60/80%, 막대 11/16개, RGB 분리 4/8px | 8장 모두 트럼프 얼굴이 또렷함. 막대 11개·분리 8px(`px11_f08_s8`)가 색 테두리가 가장 잘 보임. 사람 확인 대기 |
| bars r4 | 사용자: r3은 가만히 봐도 너무 트럼프. 중간값: 막대가 항상 남도록 굵기 범위 축소(0.2–0.7, 0.25–0.6, 0.3–0.5), 얼굴을 먼저 살짝 흐림(0/3/5/10px), RGB 분리 6px | 레퍼런스처럼 막대는 끊기지 않고 가장자리만 얼굴 윤곽을 따라 울퉁불퉁함. `w27_sm5`가 레퍼런스에 가장 가까움. `w35_sm0`은 거의 막대만 보임. 사람 확인 대기 |
| bars r5 | 사용자: r4는 레퍼런스와 전혀 다름. 레퍼런스를 5배 확대해 재분석: 얼굴이 화면 전체를 채움, 막대가 실선~굵은 막대까지 변함, 가장자리는 완만한 굴곡 + 잔물결, 한쪽 가장자리는 직선, 빨간 테두리는 굴곡진 가장자리에만. 배치: 얼굴 1.3배, 굵기 3~55%, 왼쪽 직선, 완만한 밑그림(24px) + 세부 0.5/1.0배, 세부가 있는 곳만 빨간 테두리 | 막대 구조(실선~굵은 막대, 한쪽 직선, 빨간 테두리)가 레퍼런스와 같은 종류가 됨. 가장자리 굴곡은 레퍼런스보다 아직 거침. 사람 확인 대기: `outputs/stripes/bars_r5/d05/s0.png` |
| bars r6 | 사용자: 알아서 판단해 진행. 레퍼런스를 흐리게 하면 컬러 인물 사진(피부색, 파란 넥타이, 빨강·파랑 배경)이 드러남 → 레퍼런스는 R·G·B 채널마다 막대 굵기를 따로 정한 컬러 선 하프톤. 컬러 SDXL 초상(`faces_r1/trump/s1.png`)으로 채널별 배치(`colour: true`), 얼굴 흐림 8/12/16px, 막대 10/14개 | 레퍼런스와 같은 종류의 그림: 가만히는 흰 막대와 빨강·노랑·파랑 테두리, 흐리게 보면 컬러 트럼프. `g16`이 레퍼런스에 가장 가깝고 `g8`은 옆얼굴 윤곽이 가만히도 보임, 14개는 막대가 촘촘해 다른 느낌. 선택(AI, 시뮬레이션 기준): `outputs/stripes/bars_r6/g16/s0.png`. 사람 확인 대기 |
| bars r7 | 사용자: 진짜 사람처럼 나와야 함, 얼굴이 흰색이면 안 됨. r6은 R·G·B 굵기가 거의 같아 막대가 흰색. 원본 초상의 채도 2/3배, 굵기 범위 2~85%(비교 2~60%), 얼굴 흐림 16/10px | 피부 부분 막대가 빨강·노랑 띠가 되고 흐리게 보면 피부색 얼굴. `sat2`가 균형이 좋고 `sat3`은 노랑이 과함. 가만히 볼 때 색 띠가 레퍼런스보다 넓음. 선택(AI, 시뮬레이션 기준): `outputs/stripes/bars_r7/sat2/s0.png`. 사람 확인 대기 |
| soldier r1 | 사용자 요청: 군인으로 하나 생성. SDXL 초상 4장(`configs/stripes/faces_soldier.yaml`, 한국군 헬멧·전투복 프롬프트) 중 seed 2를 AI가 선택(어깨까지, 고른 조명). bars r7과 같은 방법(`configs/stripes/bars_soldier.yaml`), 채도 2/3, 흐림 16/10px | 흐리게 보면 헬멧 쓴 군인의 얼굴·어깨 윤곽과 피부색이 보임. 전투복 무늬는 사라지고 가슴 쪽이 노랑·빨강으로 뜸. 눈·코·입은 트럼프 때보다 약함(얼굴이 화면에서 작음). 사람 확인 대기: `outputs/stripes/bars_soldier_r1/sat2/s0.png` |
| musk r1 | 사용자 요청: 일론 머스크. SDXL 초상 4장(`configs/stripes/faces_musk.yaml`) 중 seed 0을 AI가 선택(얼굴이 화면을 채움). bars r7과 같은 방법(`configs/stripes/bars_musk.yaml`), 채도 2/3, 흐림 16/10px | 흐리게 보면 피부색 얼굴, 짙은 머리, 검은 양복·흰 셔츠. 눈·입 위치가 어둡게 보임. 누구인지 알아볼 정도인지는 사람 확인 필요: `outputs/stripes/bars_musk_r1/sat2/s0.png` |
| musk r2 | 사용자: r1은 머스크처럼 안 보임. 원인: 막대 10개 + 흐림 16px는 피부 덩어리만 남김. 막대 14/18개, 흐림 8/6px, 채도 2/1.5, 당김 길이 = 막대 한 칸 | 흐리게 보면 눈·코·입·머리선이 드러나 원본 초상과 같은 얼굴로 보임. 18개·흐림 6px(`n18_g6`)이 가장 또렷하고 색이 자연스러움. 막대가 가늘어져 레퍼런스(10개)와는 다른 느낌, 가만히 볼 때도 옆얼굴 윤곽이 보임. 선택(AI): `outputs/stripes/bars_musk_r2/n18_g6/s0.png`. 사람 확인 대기 |

## 프롬프트만으로 (코드 배치 없음, `configs/stripes/diffuse_one.yaml`)

사용자 지적(2026-12-03): bars 방식은 코드가 만든 배치를 SDXL이 따라 그릴 뿐이라 사실상 규칙 기반, 임팩트 없음.
시도: 얼굴 그림도 배치도 없이 프롬프트 두 개(인물 초상 / 흰 세로 줄무늬)로 Factorized Diffusion, 좌우 흔들 때 보이는 대역은 인물, 나머지는 줄무늬.

| 라운드 | 방식 | 결과 |
|---|---|---|
| one r1 | latent 잡음 추정을 방향 대역으로 나눔(`stripes.factor`), 기준 60/93/140/200px | 얼룩말 무늬 같은 줄만 나옴. 얼굴 없음 |
| one r2 | 디코딩한 그림에서 대역을 나눔(`stripes.factor_pixel`), 기준 60/93/140px | 여전히 줄무늬가 이김. seed 1에서 가운데 밝은 덩어리(동물 얼굴처럼 보임)만 생기고 트럼프는 없음 |

교훈: SDXL에서 "저주파는 인물, 고주파는 줄무늬"를 프롬프트만으로 나누면 줄무늬 프롬프트가 구도를 가져간다. 인물 쪽 깨끗한 추정이 줄무늬 궤적 위에서는 얼굴을 만들지 못한다.

## 줄무늬가 있는 실제 장면에 얼굴 숨기기 (`configs/stripes/scene.yaml`, `scripts/stripe_scene.py`)

사용자 요구(2026-12-03): 규칙 기반으로는 할 수 없는 것을 해야 함. 코드가 만든 막대 배치를 없애고, SDXL이 세로 줄무늬가
원래 있는 장면(대나무 숲, 자작나무 숲, 얼룩말, 네온관 등)을 프롬프트로 그리며, 밝기의 일부 대역만 SDXL 얼굴 쪽으로 당긴다.
줄기의 위치·굵기·재질은 SDXL이 정한다.

| 라운드 | 설정 | 결과 |
|---|---|---|
| scene r1 | 좌우 흔들 때 보이는 대역(저 x주파수) 전체를 끝까지 당김, 장면 6개 | 흔들기 시뮬레이션에서 트럼프가 또렷함. 그러나 얼굴이 장면 위에 회색 음영으로 그려져 가만히 봐도 보이고 장면이 뿌옇다 |
| scene r2 | 거친 밝기(가로·세로 모두 저주파, 80px)만 앞 70% 단계까지 당김, 장면 4개 | 가만히 보면 달밤 대나무 숲·자작나무 숲 등 장면으로 보이고, 흐리게 보면 사람 얼굴 형태(머리, 눈 자리, 턱)가 드러남. 줄기의 밝기·밀도로 얼굴을 표현. 누구인지 알아볼 만큼은 아님(80px는 거침). 얼룩말·네온은 줄이 휘어 장면이 어색. 사람 확인 대기: `outputs/stripes/scene_r2/bamboo/s0.png`, `birch/s0.png` |
| scene r3 | 사용자: r2는 숨은 그림이 안 보이고 배경이 너무 셈. 대나무·자작나무만, 거친 밝기 40/56px를 85~90% 단계까지, 또는 흔들기 대역 64px를 80%까지, 목표 밝기 범위 0.02~0.85 | 흐리게 보면 트럼프(머리 모양, 눈썹, 눈, 입, 턱)가 알아볼 만큼 드러나고, 가만히 보면 숲 장면이 유지됨. 가운데 줄기들이 밝아 얼굴 윤곽이 가만히도 어렴풋이 보임. 선택(AI): `outputs/stripes/scene_r3/bamboo_c56/s0.png`, `birch_c56/s0.png`. 사람 확인 대기 |
| scene r3 이후 | 사용자: 그냥 트럼프가 보임, 배경을 쓰는 방식 자체가 별로 → 장면 방식 폐기 |

## 두 인물 겹치기 (`configs/stripes/twoface.yaml`, 같은 스크립트 `scripts/stripe_scene.py`)

사용자 선택(2026-12-03): 가만히 가까이서 보면 선으로 그린 인물 A(아인슈타인, 프롬프트만), 흔들거나 멀리서 보면 인물 B(트럼프, 거친 밝기만 SDXL 초상 쪽으로 당김). 배경 없음.

| 라운드 | 설정 | 결과 |
|---|---|---|
| twoface r1 | 프롬프트 2종(흰 세로 선 / 세로 선 판화) × 거친 밝기 56/80/110px, 당김 90/80/70% | 가만히 보면 12장 모두 아인슈타인(주름, 콧수염, 흰 머리), 흐리게 보면 트럼프의 머리 모양·눈·입 자리. 한 그림에 두 사람이 들어감. 56px가 트럼프가 가장 또렷함. `lines` seed 1은 줄무늬 op art로 나와 주제에 가장 맞음. 선이 세로로만 가지는 않음. 사람 확인 대기: `outputs/stripes/twoface_r1/lines_c56/s1.png`, `engrave_c56/s0.png` |
| twoface r1 이후 | 사용자: 기존 트럼프 막대 그림(bars r7)이 훨씬 나음, 방향이 잘못됨 → 두 인물 방식 폐기 |

## 막대를 SDXL이 정하기 (`configs/stripes/bars_free.yaml`)

사용자 선택(2026-12-03): bars r7의 모양은 유지하되 코드가 막대 배치를 주지 않음. 프롬프트는 막대만, 밝기 일부만 컬러 초상 쪽으로 당김.

| 라운드 | 설정 | 결과 |
|---|---|---|
| free r1 | 흔들기 대역(저 x주파수, 채널별)을 끝까지 당김, 93/64px | 실패. 검은 바탕 막대가 아니라 트럼프 사진 위에 얼룩말 줄이 덮인 그림. 가만히 봐도 트럼프 |
| free r2 | 거친 밝기(가로·세로 저주파)만 당김, 93/64px, guidance 7.5/12 | 실패. r1과 같은 그림 |

교훈: 막대 배치를 주지 않으면 SDXL은 밝기를 막대 굵기로 바꾸지 않고 얼굴을 그대로 칠한 뒤 줄을 얹는다. 컬러 밝기 덩어리만으로도 얼굴을 알아보고 그려 버린다. 레퍼런스 같은 깨끗한 막대 그림은 코드 배치(bars r7)로만 나왔다.
| free r3 | 사용자: 일단 계속 시도. 매 단계 당김 뒤 채널별로 0/1 쪽으로 밀기(`binarize` 10, 시그모이드), 바코드 프롬프트 | 음영으로 칠한 사진이 사라지고 흰 막대와 색 띠로 얼굴을 표현하기 시작. 막대가 부채꼴(seed 1)이거나 격자(seed 0) |
| free r4 | 평면·평행·끊기지 않는 막대 프롬프트, 부정 프롬프트에 원근·격자, seed 4개 | seed 2에서 곧은 세로 막대. 그러나 채도 높은 컬러 목표가 빨간 덩어리로 칠해져 빨간 얼굴 실루엣이 가만히도 보임 |
| free r5 | 흑백 목표(`colour: false`), 검은 배경, 거친 밝기 93/64/48px | 검은 바탕에 흰 선 조각들만 있는 그림. 선의 위치·길이·방향은 SDXL이 정하고, 선이 촘촘하고 밝은 곳이 얼굴의 밝은 곳이 됨. 흐리게 보면 얼굴(48px에서 눈·코·입·턱까지). 가만히 보면 추상적인 선 무늬이고 가운데가 촘촘한 정도만 보임. seed마다 그림체가 다름(세로 바코드 / 방사형 / 사선). 사람 확인 대기: `outputs/stripes/bars_free_r5/b10_l48/s2.png`(세로), `s1.png`(방사형) |
| free r5 이후 | 사용자: 처음에 만든 컬러 막대 트럼프(bars r7)가 훨씬 낫고 free 방식은 별로 → bars r7 방식으로 복귀 |
| bars r8 | 사용자: r7 방향에서 발전. 레퍼런스 구도(머리·어깨, 남색 양복, 빨간 넥타이, 뒤에 성조기)의 초상을 SDXL로 새로 그림(`configs/stripes/faces_trump2.yaml`, seed 2를 AI가 선택). 채도 1.5, 굵기 2~70%, 막대 10/12/14개, 얼굴 흐림 12/10/8px | 레퍼런스와 구도가 같아짐: 아래쪽 양복은 실선, 위쪽은 굵은 막대, 넥타이·성조기는 빨강·파랑 띠. 흐리게 보면 양복 입은 트럼프와 성조기. 색 띠가 r7보다 가늘어짐. 12개(`n12`)가 닮은 정도와 막대 느낌의 균형이 좋음. 선택(AI): `outputs/stripes/bars_r8/n12/s0.png`. 사람 확인 대기 |

## 변환을 SDXL이 하기: 축소하면 보이고 확대하면 안 보이게 (`configs/stripes/bars.yaml` r9, `configs/stripes/bars_ai.yaml`)

사용자(2026-12-03): SDXL 초상을 규칙으로 바꾸는 것은 의미 없음. 변환을 AI가 하고, 규칙 기반보다 축소 시 잘 보이고 확대 시 안 보여야 함.
비교: `scripts/stripe_compare.py`. small = 96px로 줄인 그림과 얼굴의 상관, large = 원본 크기(눈 흐림 5px)에서의 상관. 규칙 = 같은 줄 개수의 선 하프톤(`stripes.bars`).

| 라운드 | 설정 | 결과 |
|---|---|---|
| bars r9 | 코드 배치는 초반 10~20%만, 이후 거친 색 밝기만 끝까지 당김 (막대 12개) | 실패. small/large가 규칙과 같음(0.65/0.47 대 0.64/0.47). 그림만 흐릿하고 지저분해짐. 막대 12개는 64px로 줄여도 막대가 그대로 보임 |
| ai r1 | 얼굴 없는 균일 줄(24/32/48개)을 초반 15%만 당김, 이후 거친 밝기(흑백)만 당김, 두 값으로 밀기 10, 범위 0.03~0.7 | 확대: 곧은 줄만 보이고 얼굴 윤곽이 없음(규칙은 줄 가장자리가 얼굴 윤곽을 따라감). 축소: 규칙보다 흐림. 48줄 small 0.75 대 규칙 0.88 |
| ai r2 | 당김 2배, 범위 0~0.9, 더 가는 대역(28~32px), 48/64줄 | 축소: 규칙보다 또렷(0.97~0.99 대 0.88~0.96). 확대: 줄 사이에 얼굴이 그대로 칠해져 규칙보다 더 잘 보임. 과함 |

교훈: 당김이 약하면 확대 시 숨지만 축소 시 흐리고, 강하면 둘 다 보인다. 두 조건을 동시에 규칙보다 낫게 만든 설정은 아직 없음. 줄이 가늘수록(48줄 이상) 규칙도 AI도 확대 시 얼굴이 보인다.

이후 비교 기준 변경: small = 48px 축소본의 색 포함 상관, contour = 원본 크기에서 행 방향 밝기 변화가 얼굴의 것과 겹치는 정도(줄만 있으면 낮음, 얼굴 윤곽이 그려지면 높음). 규칙 48줄: small 0.98, contour 0.96.

| 라운드 | 설정 | 결과 |
|---|---|---|
| ai r3 | 48줄, 흑백 밝기만, 당김 1~2, 대역 40~56px | small 0.95~0.97(밝기만 볼 때 규칙과 같음), contour 0.69~0.86. 확대 시 얼굴 윤곽 없음. 축소본은 흑백에 무작위 색 얼룩이라 눈으로는 규칙보다 못함 |
| ai r4 | 채널별 색 밝기를 당김, 프롬프트에서 색 띠 제거 | small 0.98(규칙과 같음). 그러나 줄 사이에 빨간 얼굴이 칠해져 확대해도 그대로 보임. 실패 |
| ai r5 | 밝기만 당기고 색은 밝은 줄에만 입힘(`tint`: 밝기 × 얼굴의 거친 색상), 범위 0~0.9 | 줄이 서로 붙어 주황색 얼굴이 통째로 칠해짐. 실패 |
| ai r6 | r5 + 밝기 상한 0.4~0.5 | 확대: 검은 바탕의 곧은 줄, 얼굴 자리 줄만 주황·흰색, 윤곽 없음(contour 0.82~0.87, 규칙 0.96). 축소 48px: 색 있는 트럼프·성조기·빨간 넥타이가 보이나 규칙보다 어둡고 흐림(small 0.93~0.94, 규칙 0.98). 후보(AI 선택): `outputs/stripes/bars_ai_r6/r45/s0.png`, `r50_b16/s0.png`. 사람 확인 대기 |

## 얼굴과 줄무늬를 한 번에 생성 (`configs/stripes/bars_cogen.yaml`, `stripes.cogen`)

사용자(2026-12-03): 이미 있는 그림을 쓰지 말고 생성해야 함. → 저장된 초상 파일 없이 한 번의 실행에서 프롬프트 둘과 seed만으로 생성. SDXL 표본 둘을 같은 일정으로 나란히 돌림: 하나는 초상 프롬프트를 자유롭게 따르고, 줄무늬 표본은 매 단계 그 시점까지 생성된 초상의 거친 밝기와 색만 따라감(ai r6 설정).

| 라운드 | 설정 | 결과 |
|---|---|---|
| cogen r1 | 48줄, 당김 1.5, 대역 48px, 밝기 범위 0.02~0.45 / 0.55, seed 0~2 | 동작. 확대: 검은 바탕의 곧은 줄, 얼굴 자리만 주황빛, 윤곽 없음. 48px 축소: 색 있는 트럼프·성조기·넥타이. 같은 실행의 초상으로 만든 규칙 하프톤 대비 small 0.94~0.96(규칙 0.95~0.98), contour 0.81~0.86(규칙 0.93~0.95, seed 1·2). seed 0은 얼굴이 화면을 가득 채워 contour 0.94~0.96으로 차이 작음. 후보(AI 선택): `outputs/stripes/bars_cogen_r1/r55/s2.png`, `r55/s1.png`. 사람 확인 대기 |
| cogen r1 이후 | 사용자: 평소 크기로도 그냥 보임, 이미지가 이미 나와 있는 느낌 → 줄을 굵게 |
| cogen r2 | 16~24줄, 대역을 막대 주기보다 거칠게(76~110px), 얼굴 클로즈업·검은 배경 | 주황 그라데이션이 번지고 막대가 점선처럼 끊김. 지저분함 |
| cogen r2 이후 | 사용자: 기존처럼 단순하게, 간단한 색 조합으로 |
| cogen r3 | 막대 색을 원색만(`hue_cut` 0.6: 흰·노랑·빨강·파랑), 당김 1.0 | 얼굴 자리가 빨간 덩어리로 통째로 칠해짐(빨간 막대가 어두워 막대 사이까지 메움) |
| cogen r4 | 요구 밝기를 막대 색의 밝기만큼 낮춤 | 검은 바탕에 흰·빨강·노랑 막대로 단순해짐. 그러나 막대 굵기가 거의 안 변해 얼굴이 빨간 머리 모양 덩어리일 뿐 누구인지 모름 |
| cogen r5 | 흔들기 대역(막대 가로로는 거칠게, 세로로는 세밀하게), 범위 0.02~0.6 | 막대가 거의 지워지고 검은 얼굴 형체만 남음(어두운 초상이 밝기를 거의 요구하지 않음) |
| cogen r6 | 초상 밝기를 실행 안에서 펴고 범위 0.12~0.6, 회색 배경 | 배경은 흰 막대로 채워지나 얼굴 자리는 검은 머리 실루엣에 흰·노란 점. 평소 크기로도 얼굴 형체가 보이고 7차(bars r7)보다 못함. 실패 |

교훈(cogen r2~r6): 굵은 막대 12~20개에서는 SDXL이 밝기를 막대 굵기로 옮기지 않고 막대를 지우거나 메워서 실루엣을 만든다. 7차 같은 "굵기가 연속으로 변하는 막대"는 한 번에 생성하는 방식으로 아직 나오지 않았다.

## 규칙이 하는 변환을 모델로 (`configs/stripes/barpix.yaml`, 2026-12-03~04)

사용자: 규칙 기반으로 만들 수 있는 그림을 그리는 모델을 하나 만들 것. 이후: 규칙보다 좋게, 기준은 "크게 보면 못 알아보고 작게 보면 알아본다".

| 시도 | 설정 | 결과 |
|---|---|---|
| 화풍 LoRA v1 | SDXL UNet LoRA(rank 16), FFHQ 800장의 규칙 막대 그림, 캡션 하나, 2,000단계 | 추론 결과가 전부 잡음. LoRA를 끄면 정상. 원인: 반정밀도 학습에 손실 스케일링이 없었음(`soldier.lora_train` 수정) |
| 화풍 LoRA v2 | 손실 스케일링 추가, 1,500단계 | 막대·원색 화풍은 배웠으나 얼굴이 막대 사이에 그대로 그려지고 밝기가 굵기로 옮겨지지 않음. 폐기 |
| 변환 모듈 v1 (`barpix_v1`) | SD2 base + 조건 채널 4개 + LoRA(rank 32). 쌍 = FFHQ 사진 약 2,000장과 그 선 하프톤. 3,000단계 | 학습에 안 쓴 얼굴과 SDXL 초상 4장(트럼프 2, 머스크, 군인)에서 규칙 그림과 거의 같은 막대 그림. seed 간 차이 거의 없음. 추론 때 규칙 코드는 돌지 않음. **현재 최종(사용자 확정 2026-12-04)** |
| 목표 학습 1 | v1에서 이어, 모듈이 그릴 그림을 직접 평가(`stripes.barloss`): 줄인 모습의 초상 일치↑, SSIM 구조 일치↓, 윤곽 일치↓, 두 값으로 밀기, 규칙 쪽 당김 0.3 | 수치는 규칙보다 좋음(톤 0.84 대 0.77, 구조 0.02 대 0.22). 그림은 어두운 바탕에 가는 사선이 깔린 얼굴로, 크게 봐도 얼굴이 보임. 지표가 속음. 실패 |
| 목표 학습 2 | SSIM 항 제거, 규칙 쪽 당김 5.0 | 톤 0.88 대 0.77, 구조 0.36 대 0.22. 막대가 서로 붙어 흰·빨강 덩어리가 되고 얼굴 실루엣이 크게 봐도 보임. 실패 |

지표(`stripes.barscore`, `scripts/barpix_score.py`): tone@px(그 크기로 줄인 그림과 초상의 상관), structure(원본 크기 SSIM, 낮을수록 숨음), id@px(CLIP으로 후보 초상 중 제 것을 맞히는 확률). id는 후보 4장으로는 얼굴이 아니라 전체 색감으로 갈려 쓸 수 없었음(트럼프 전 크기 0.9 이상, 군인 전 크기 0).

교훈: 크게 볼 때 얼굴을 가리는 것은 굵고 대비가 센 막대 자체다. 줄인 모습을 초상에 더 가깝게 만들면 모델은 막대를 녹이거나 메우고, 그러면 크게 봐도 보인다. SSIM은 가는 무늬에 속는다. 굵은 막대 10개 형식에서는 규칙이 이 맞바꿈의 경계에 있고, 수치 두 개로 학습해서 규칙을 넘긴 설정은 없다. 사람이 줄여 보거나 고개를 흔들어 확인한 그림은 아직 없다.

## 팀원의 색 줄 규칙을 모델로 (`configs/stripes/wavepix.yaml`, 2026-12-04)

팀원 브랜치(`handoff/shape-color-baselines`)를 main에 머지. 팀원의 작업: 청록 조명의 토마토(SDXL)를 12~16줄의 흰·청록·초록·파랑 획으로 바꾼 색 착시(빨강이 초록·파랑보다 큰 픽셀 0개). 줄은 코드 규칙이고 학습된 체크포인트는 없었음. 사용자: 이걸 주제로 새 모델을 학습. 핵심은 물체가 보이고, 파랑 계열만 썼는데 붉게 보이는 것. 목표 그림은 팀원 규칙 16줄(비교판의 G, 사용자 선택).

| 시도 | 설정 | 결과 |
|---|---|---|
| wavepix v1 | `barpix_v1`과 같은 모듈. 쌍 = FFHQ 사진을 빨강 없는 색으로 바꾼 것(`red_free`)과 그 16줄(`stripes.wavebands`, 팀원 `encode`를 배열용으로 옮김). 3,000단계 | 초상은 규칙과 거의 같음. 청록 토마토는 실패: 청록 획 없이 회색 줄, 줄 사이에 토마토가 칠해짐. 학습 사진에 청록빛 그림이 없었음 |
| wavepix v2 | v1에서 이어 2,000단계. 학습 사진의 80%에 무작위 청록·파랑·초록 조명(섞는 양 0.2~0.75)을 입힌 뒤 변환 | 토마토가 흰·청록 줄로 나오고 토마토 자리가 어두운 형체로 보임. 규칙보다 청록 획이 가늘고 흰색이 많음. seed 1(토마토 한 개)에는 줄 사이에 검은 덩어리가 칠해짐. 초상은 규칙과 거의 같음 |

목표 그림 후보 비교(같은 토마토, Mac에서 규칙으로 제작): 줄 없이 청록만 덧씌운 그림은 토마토가 또렷하고 붉은 기가 느껴짐(AI 판단). 16·32줄(검은 틈, 청록 틈)은 토마토가 거의 안 보임. 팀원 기록도 12줄에서 줄이 먼저 읽힌다고 적음. "물체가 보이고 붉게 보인다"는 사람 확인이 아직 없음.

| wavepix v2 + 초상 청록 조명 | 사용자(2026-12-04): 트럼프 얼굴이 녹색으로 나옴, 배경색으로 백인 피부색이 떠올라야 함. → 초상에 청록 조명(섞는 양 0.25 / 0.40 / 0.55)을 코드로 먼저 입힌 뒤 같은 모델(v2)로 변환. 재학습 없음 | 녹색이 사라지고 배경은 청록 줄, 얼굴은 흰 줄로 나옴(`outputs/stripes/wavepix_apply_r3`). 피부색으로 보이는지는 사람 확인 대기 |
| wavepix v2 + 자동 조명 | 사용자: 청색으로만 하면 안 됨, 알아서 좋은 조명. `stripes.autocast`: 화면 가운데 대표색의 반대색, 대상이 무채색이 될 만큼의 세기 | 토마토·초상 모두 붉은 계열이라 전부 청록 근처(세기 0.28~0.34)로 선택됨. 색 다양성 없음 |
| wavepix v3 | 줄 규칙을 세 계열로 확장(`wave_bands(..., absent)`: 빨강 없음 / 초록 없음 / 파랑 없음). 학습 조명은 무작위로 한 채널이 빠진 색. v2에서 이어 4,000단계. 유명 인물·대상 9종을 SDXL로 생성(`faces_famous.yaml`) | 자유의 여신상은 자홍 조명(자홍·흰 줄), 바나나는 파랑 조명(파랑·흰·초록 줄), 나머지(토마토, 인물, 회화)는 청록 조명. 미리보기 톤 0.868(규칙 0.868), 구조 0.215(규칙 0.128). 토마토의 모델 그림 일부에 빨강·노랑 줄이 섞여 "빨강 없음" 조건이 깨짐(`outputs/stripes/wavepix_apply_r5`). 사람 확인 대기 |
| wavepix v4 | 사용자: 토마토에 빨강, 바나나에 노랑을 쓰면 안 됨. 줄 규칙을 대상 색 여섯 계열로 확장(`stripes.wavebands.FAMILIES`), 프롬프트에 줄 색 이름을 넣어 계열을 알려 줌. v3에서 이어 4,000단계. 적용 때 `pure: true`(흰색 + 정반대 색 하나)와 코드 투영(`project: true`) | 미리보기 톤 0.871(규칙 0.868), 구조 0.222(규칙 0.128). 투영 전 계열 밖 픽셀(여유 0.1) 1~7%: 토마토 2.2~4.1%, 트럼프 4.9~5.9%, 바나나 2.9~3.3%, 자유의 여신상 1.0~1.9%. 프롬프트만으로는 금지색이 사라지지 않았고, 최종 그림의 금지색 0은 코드 투영이 만든 것(`outputs/stripes/wavepix_apply_r6`). 모델은 pure 규칙으로 학습하지 않음. 사람 확인 대기 |
| wavepix v4 적용 수정 | 최종 PNG에서 금지색 픽셀이 2~3% 남음(초과량 최대 23/255). 원인: 투영 뒤의 512→1024 확대(LANCZOS)가 가장자리에서 색을 되살림. 투영을 확대 뒤로 옮김(`scripts/barpix_sample.py`) | 다시 뽑은 10종 × seed 2개 모두 금지색 픽셀 0.000%(여유 0). 토마토·인물 8종은 빨강, 바나나는 노랑, 자유의 여신상은 초록 기준 |
| 단색 과일 (wavepix v4, r7) | 사용자: 단색 과일 우선. SDXL로 8종 생성(`configs/stripes/fruits.yaml`, 프롬프트 팀 승인 대기), seed와 자르는 범위는 AI가 "과일 하나가 화면에 크게"로 고름 | 자동 판정: 빨간 사과·체리·오렌지 = 빨강(청록 줄), 레몬·라임·풋사과 = 노랑(파랑 줄), 블루베리 = 파랑(노랑 줄), 자두 = 자홍(초록 줄). 최종 그림 16장 금지색 픽셀 0%. 오렌지·레몬·라임 seed 0은 과일이 여러 개라 seed 1을 씀. 사람 확인 대기 |
| wavepix v5 (r8) | 흰색 + 정반대 색 하나(`pure: true`) 규칙으로 v4에서 이어 4,000단계 | 미리보기 톤 0.857(규칙 0.863), 구조 0.223(규칙 0.131). 투영 전 계열 밖 픽셀(여유 0.1): 토마토 0.6%(v4 2.2~4.1%), 빨간 사과·체리·오렌지 0.5~0.9%, 블루베리 0.3~0.5%, 자두 0.0%, 레몬·라임·풋사과 2.1~4.0%. 최종 그림은 투영으로 0%. 사람 확인 대기 |
| r9 (v5, 미리보기 수정) | 사용자: 레몬에 노란색을 쓴 것 같다. 측정: 최종 `lemon/s0.png`, `s1.png`는 노랑 쪽 픽셀 0(주요 색 흰 45%, 검정 33%, 파랑 10%). 다만 `sheet.png`의 축소 미리보기는 7.3%, `rule.png`는 0.3%가 노랑 쪽으로 최대 14/255 치우침(축소·확대의 가장자리 번짐). 미리보기와 규칙 그림도 크기 조정 뒤에 계열로 맞추도록 수정(`kept`) | 시트의 레몬 줄, `rule.png`, `s0.png`, `s1.png` 모두 노랑 쪽 픽셀 0. 흰 줄이 파랑 옆에서 노랗게 보이는 것은 의도한 착시일 수 있음. 사람 확인 대기 |
| r10 (v5, 자르기 없음) | 과제 규정 대조: AI가 고른 crop 좌표는 "LLM이 공간 콘텐츠를 만들지 않는다"에 걸릴 수 있음. 사용자: 잘라 쓰라고 하면 안 됨. 설정에서 `box`를 전부 제거. 과일을 다시 생성(`configs/stripes/fruits_r2.yaml`, 과일 하나가 가운데 크게, seed 4개)하고 모든 seed를 통째로 그림. AI는 seed를 고르지 않음 | 8종 × seed 4개 × 모델 seed 2개. 과일이 작게 나온 seed(체리 s2, 오렌지 s2 등)는 줄 그림에서도 작음. 받침대·자른 단면이 나온 seed도 있음. 어느 것을 쓸지는 사람이 고름. r6~r9의 체리·오렌지·레몬·라임·토마토는 crop 좌표를 쓴 것이라 제출물에 넣지 않음 |

### r11 (2026-12-04): one-run model for reproduction

`configs/stripes/wavepix_final.yaml`: same settings as v5 but no init checkpoint, 12000 steps from SD2 base
(v5 was reached through v1-v4, whose configs were overwritten). Same 41 inputs, no crop, seeds [0, 1].
Final pictures: 123 files, 0 pixels outside the family (after the code correction). Share outside the family
before the correction (margin 0.1, mean over seeds), v5 r10 -> one-run r11: red apple 0.4 -> 0.7 %, cherry
0.2 -> 0.5, orange 0.2 -> 0.5, blueberry 0.4 -> 0.5, plum 0.5 -> 0.9, lemon 3.7 -> 4.9, lime 2.5 -> 3.7,
green apple 2.8 -> 3.8, tomato 2.3 -> 4.2, trump 1.5 -> 4.5, obama 1.3 -> 3.6, mona lisa 3.8 -> 4.6.
The one-run model strays a little more than v5. Not judged by a person yet.

### r12 (2026-12-04): where the stray colour comes from (VAE floor)

User: colour outside the family before the correction is still a problem. `scripts/barpix_sample.py` now also
records the rule picture and the rule picture encoded and decoded by the SD2 VAE alone (no UNet), same margin 0.1.
The rule picture itself: 0. One-run model, seed 0, mean per subject, VAE alone -> model:
red apple 0.09 -> 0.63 %, cherry 0.05 -> 0.28, orange 0.02 -> 0.44, blueberry 0.24 -> 0.44, plum 0.10 -> 0.64,
lemon 3.32 -> 5.02, lime 1.83 -> 3.38, green apple 2.74 -> 3.82, banana 2.17 -> 3.33, tomato 0.62 -> 2.14,
trump 0.50 -> 5.50, einstein 1.09 -> 2.85, obama 0.22 -> 3.90, monroe 1.13 -> 2.90, liberty 0.64 -> 1.03,
pearl earring 1.21 -> 2.02, mona lisa 0.77 -> 5.05.
Reading: for the yellow family (white + blue strokes) most of the stray colour is made by the VAE decoder, which
no UNet training removes; for faces the UNet adds most of it. Exactly 0 without a code step is not reachable
with this VAE.

### r13 (2026-12-04): the subject's colour inside the subject

User: what matters is that the subject's own colour does not appear where the subject is. Subject region =
photo pixels that show the subject's colour by more than `apply.subject_margin` (`wavebands.violation_map` on the
photo, code only). One-run model, mean over inputs and two seeds, share of the region showing the subject's colour
before the correction, VAE alone -> model: red apple 0.13 -> 1.38 %, cherry 0.23 -> 0.85, orange 0.06 -> 1.97,
lemon 0.78 -> 6.45, lime 0.63 -> 3.43, green apple 1.05 -> 2.47, blueberry 0.51 -> 1.16, plum 0.22 -> 1.13,
tomato 0.93 -> 4.36, trump 0.76 -> 4.02, einstein 1.40 -> 4.08, obama 0.35 -> 2.44, monroe 1.35 -> 2.08,
liberty 0.27 -> 1.05, banana 0.98 -> 1.82, pearl earring 1.22 -> 2.42, mona lisa 0.74 -> 3.76.
Inside the subject the VAE adds little and the module adds most, so training can lower it.
Next: `configs/stripes/wavepix_final_colour.yaml` continues the one-run model for 3000 steps with
`stripes.colourloss` (decoded picture penalised where it leaves its family; a 256 px window is decoded because the
whole picture with gradients ran out of the 20 GB).

### r14 (2026-12-04): colour term, faces only

`wavepix_final_colour` (3000 steps from the one-run model, colour term t < 500, weight 5). Subject colour inside
the subject before the correction, r13 -> r14: trump 4.02 -> 0.01 %, einstein 4.08 -> 0.05, obama 2.44 -> 0.06,
mona lisa 3.76 -> 0.41, tomato 4.36 -> 1.36, blueberry 1.16 -> 0.07, plum 1.13 -> 0.12, lemon 6.45 -> 5.06,
lime 3.43 -> 2.84, green apple 2.47 -> 2.47, red apple 1.38 -> 4.79 (max 13.2), orange 1.97 -> 3.78 (max 21.2).
The uncorrected pictures (`s<seed>_model_only.png`, `model_only_where_subject_colour.png`) show the module painting
the fruit's own colour inside the fruit: dark red in the apple, red beside the orange strokes, yellow on the lemon.
Reading (mine): the module had only seen faces. User: fruits come first.

### r15 (2026-12-04): fruit photos in the training data

Fruits-360 original size (CC BY-SA 4.0, real photographs; `configs/stripes/fruits360.yaml`): 49 classes x 60
photos = 2940. `configs/stripes/wavepix_fruit.yaml`: continues the one-run model for 5000 steps, three fruit
photos per face photo, each fruit put on white at a random size (`faces.placed_colour`), lit by `stripes.autocast`
70 % of the time (as at inference), colour term at every timestep with weight 20. A faces-only run with that
heavier term was stopped at step ~1500 to free the GPU for this one (no result).

Result (`outputs/stripes/wavepix_apply_r15`, 41 subjects x seeds [0, 1] = 82 pictures, none left out). Subject
colour inside the subject before the correction, mean over the pictures of a subject, r13 -> r14 -> r15:
red apple 1.38 -> 4.79 -> 0.00 %, orange 1.97 -> 3.78 -> 0.00, cherry 0.85 -> 0.93 -> 0.00, lime 3.43 -> 2.84 ->
0.00, green apple 2.47 -> 2.47 -> 0.00, blueberry 1.16 -> 0.07 -> 0.00, plum 1.13 -> 0.12 -> 0.00, banana 1.82 ->
0.85 -> 0.00, tomato 4.36 -> 1.36 -> 0.06, lemon 6.45 -> 5.06 -> 2.04. The lemon mean comes from one of the four
lemon pictures (`lemon_s1`: 13.5 % at seed 0, 2.8 % at seed 1, yellow edges on the strokes inside the lemon); the
other six lemon pictures are at 0.02 % or less. Fruits-360 has no lemon class. Faces stay at 0.01 % or less.
These numbers are below what the VAE alone does to the rule picture (0.06 to 1.4 % inside the subject).
After the code correction all 82 pictures have no pixel of the subject's colour. Held-out faces at step 5000:
tone 0.862 (rule 0.863), structure 0.241 (rule 0.131). Whether the fruit reads as a fruit is for people to judge.

Five candidates (user 2026-12-04: choose five results; fruits first). `scripts/barpix_pick.py` with `apply.pick`:
of the fruit pictures (10 kinds, people left out), the best picture of each kind by the tone score against its
lit photo, then the five kinds with the highest score. First run: blueberry_s0 seed 1 (0.826), cherry_s1 seed 0
(0.816), plum_s1 seed 0 (0.812), red_apple_s0 seed 0 (0.801), tomato seed 0 (0.786). User: the third is not a plum
(SDXL drew a heart-shaped fruit with a tomato-like stem for the plum prompt, `fruits_r2/plum/s1.png`), so
`pick.exclude: [plum_s1]`. Second run, 66 pictures: blueberry_s0 seed 1, cherry_s1 seed 0, red_apple_s0 seed 0,
tomato seed 0, lime_s2 seed 0 (0.765). Not chosen: orange 0.763, banana 0.713, lemon 0.703, green apple 0.699,
plum 0.653. Files and every score: `outputs/stripes/wavepix_apply_r15/picked/`. The score measures light and dark
only. Seen in the pictures (mine): red_apple_s0 seed 0 has an oval beside the apple that is not in the photo.
Candidates only: the team accepts or replaces them.

### r16 (2026-12-04): no colour correction by code

User, after re-reading the course page ("Only basic operations (e.g., cropping, resizing, ...)"): the pictures
must not be corrected. Until r15 every saved `s<seed>.png`, the sheets and the five candidates had been pushed
into their stroke family by code (`apply.project`); only `s<seed>_model_only.png` was the module's own output.
`scripts/barpix_sample.py` now saves the module's output (resize only) unless `apply.correct` is set;
`apply.project` only records the share outside the family. `outputs/stripes/wavepix_apply_r16`: same 41 subjects,
seeds [0, 1], 82 pictures; pixel-identical to r15's `_model_only` files (checked on two). Subject colour over the
82 pictures: whole picture at most 1.26 %, inside the subject at most 13.45 % (`lemon_s1` seed 0; see r15).
Candidates by `scripts/barpix_pick.py` (same rule, `plum_s1` excluded): blueberry_s0 seed 1 (0.824), cherry_s1
seed 0 (0.815), red_apple_s0 seed 0 (0.800), tomato seed 0 (0.785), orange_s1 seed 0 (0.761). Subject colour in
these five: whole picture 0.03 % or less, inside the subject 0.01 % or less. The earlier corrected candidates
(r15 `picked/`) are not to be shown. The tomato photo is SDXL base 1.0, prompt and seed 113, made by
`contributions/shape-color-baselines/experiments/17-memory-color/generate.py` (its `-baseline.png`).

### r17 (2026-12-04): fruit cut large by code

User: the fruit must not come out small. `stripes.autocrop` (`apply.auto_crop`, entries with `crop: auto`: the 32
fruit photos and the tomato): a square around the pixels showing the subject's colour, the subject's longer side
0.6 of it; crop and resize only, no box written by hand. Settings tried on the photos before drawing: margin
0.1 / trim 0.01 kept the whole picture for cherry, plum, blueberry and the tomato; margin 0.3 / trim 0.05 is used.
Seen in the cut photos (mine): red apple, orange, lemon, lime, green apple, tomato, blueberry fill the frame;
cherries stay moderate (the stem counts as subject); three of the four plums are cut through the fruit (colour
found only on the highlights). `outputs/stripes/wavepix_apply_r17`, 41 subjects x seeds [0, 1] = 82 pictures, no
colour correction. Subject colour inside the subject: at most 0.21 % (`plum_s1`), all others 0.02 % or less
(the r16 lemon picture at 13.45 % is now 0.02 % or less).
Candidates (`pick.exclude` now also plum_s0 and plum_s3, cut through the fruit; 64 pictures considered):
blueberry_s3 seed 1 (0.833), cherry_s1 seed 0 (0.817), red_apple_s2 seed 1 (0.809), tomato seed 1 (0.792),
orange_s2 seed 0 (0.782). Not chosen: lemon 0.772, lime 0.746, plum 0.737, banana 0.712, green apple 0.702.
Subject colour in the five: whole picture 0.03 % or less, inside the subject 0.00 %.
User: add the banana. `pick.include: [banana]` adds its best picture after the five: banana seed 0 (tone 0.712;
subject colour whole picture 0.04 %, inside the subject 0.00 %). The banana photo is one SDXL picture
(`faces_famous_r1/banana/s0.png`), drawn whole (no `crop: auto`; it already fills the frame).

### r19 (2026-12-05): whole pictures again, a bunch of bananas

User after r17: the earlier way is much better (in the cut pictures the strokes in the black areas lost their
order), and the banana should be one bunch. No entry uses `crop: auto` now (`stripes.autocrop` stays in the code).
`configs/stripes/fruits_r3.yaml`: SDXL base, prompt "photo of one bunch of ripe yellow bananas joined at the
stem, ...", seeds 0-3 (prompt AI-proposed, PENDING TEAM APPROVAL). Seen in the four photos (mine): seed 3 is a
bunch joined at the stem, seed 1 two bananas joined, seed 0 a heap that leaves the frame, seed 2 scattered
bananas. `outputs/stripes/wavepix_apply_r19`: 44 subjects x seeds [0, 1] = 88 pictures, no colour correction, no
cut. Candidates: blueberry_s0 seed 1, cherry_s1 seed 0, red_apple_s0 seed 0, tomato seed 0, orange_s1 seed 0 (as
r16) and, by `pick.include`, banana_s1 seed 0 (tone 0.692). `picked/sizes_*.png`: each picture at 1024 px with
the same picture shrunk to 160 px beside it (`pick.small_px`; arranging only), as the user asked.
Line quality, measured on r14-r17 (`barscore.rough`, row-to-row difference, model / rule): fruits about 2.5 to
2.8, faces 1.4 to 2.0, the same before and after the fruit stage; `barscore.broken` (strokes missing against the
rule) 0.01 %. Three training-free variants (condition scale 2.5, 1.0; 50 steps) were started and stopped before
any finished (no result).

### r19 banana: one bunch (user 2026-12-05)

The user asked for the banana picture to show one bunch. `pick.exclude` now lists `banana_s0` (a heap of bananas) and
`banana_s1` (two bananas); the picker then takes `banana_s3` seed 0 (tone 0.685), a single bunch joined at the stem.
The other five candidates are unchanged. File: `outputs/stripes/wavepix_apply_r19/picked/sizes_6_banana_s3_seed0.png`.
Not judged here: whether the small copy reads as a banana bunch. The strokes at the banana tips (lower left) are rough.

### r20: a teammate's SDXL banana (user 2026-12-05)

Input: one banana under blue light, made by a teammate with SDXL (user's statement), received as a 230x228 chat copy
(`outputs/stripes/teammate/banana_single_kakao.png`); the original file, prompt and seed are still to be added.
Run: `scripts/barpix_sample.py` with `apply.only=[banana_one]` (new option: draw only the named subjects), seeds 0, 1,
whole picture, no correction. The code read the subject colour as blue (the photo is blue all over), so the strokes
are white and yellow: the banana is drawn in yellow, its own remembered colour. Seed 0 has stray strokes at the left
edge and below the banana; seed 1 does not. Files: `outputs/stripes/wavepix_apply_r20/banana_one/sizes_s<seed>.png`
(arranged by a one-off snippet with the picker's sizes, 160 px and 48 px gap).

### r21: the same banana with blue strokes (user 2026-12-05: "it must be blue")

`banana_one` now has `cast: {colour: [0, 0, 1], amount: 0.0, family: 5}`: no light added (the image is already lit
blue) and the stroke family that forbids yellow. Seeds 0, 1; yellow share in the pictures 0.0008 % and 0.005 %.
The banana and its shadow come out as one dark shape; seed 0 has stray marks left of and below the banana.
Files: `outputs/stripes/wavepix_apply_r21/banana_one/sizes_s<seed>.png`.

### r22: grapes (user 2026-12-05)

Photos: `configs/stripes/fruits_r4.yaml` (SDXL base, one bunch of purple grapes, seeds 0-3; prompt AI-proposed,
PENDING TEAM APPROVAL; three of four photos show leaves although the negative prompt lists them). Pictures: seeds
0, 1, whole picture, no correction; subject colour 0.0 % in all eight.
Light chosen by the code: `grape_s0`, `s2`, `s3` subject magenta -> an almost white light with a little green
([0.89-0.95, 1.0, 0.90-0.93], amount 0.42-0.51), so the pictures are nearly black and white with thin green edges;
`grape_s1` subject red -> cyan light ([0, 0.9, 1], amount 0.28). Not yellow.
Looked at `grape_s0` s0 and `grape_s1` s0: the strokes are jagged (each grape makes its own notch) and the small copy
does not read as grapes to me; `grape_s1` keeps the outline of a hanging bunch. For people to judge.
Files: `outputs/stripes/wavepix_apply_r22/grape_s<k>/sizes_s<seed>.png`.

### r23, r24: grapes under a yellow light (user 2026-12-05: "yellow, and easy to see")

r23: the four `grape_s*` entries now have a fixed light, `cast: {colour: [1.0, 0.82, 0.0], amount: 0.4, family: 2}`
(yellow; the family that forbids blue) instead of `cast: auto`. Strokes are white, yellow and black; blue share at
most 0.016 % of a picture. The strokes are still jagged, one notch per grape. `grape_s1` (a narrow hanging bunch)
keeps the outline of the bunch in the small copy; the other three do not read as grapes to me.
r24 (dropped): new photos of few large grapes filling the frame (SDXL, seeds 0-3, prompt "close-up photo of one
small compact bunch of a few very large round dark purple grapes, triangular bunch with a short stem on top,
filling the frame, plain white background, soft even lighting, matte skin, highly detailed"). SDXL drew frames full
of grapes with no background, so the pictures have no outline at all: worse than r23. Config and entries removed;
pictures kept locally in `outputs/stripes/wavepix_apply_r24/`.
Reading: the strokes carry large light and dark shapes. A fruit that is recognised by its outline (banana, apple,
cherry) survives; grapes are recognised by many small spheres, which the strokes cannot carry at 16 bands.

### r25: plums under the yellow light (user 2026-12-05: a fruit other than grapes that can take yellow)

The code chooses yellow only for a blue subject; of our fruits that is the blueberry (r19, already yellow). Plums
read as magenta and got a pale green light. Here the plum photos `fruits_r2/plum/s0, s2, s3` are drawn with the
grapes' fixed light (`plum_yellow_s*`, `cast: {colour: [1.0, 0.82, 0.0], amount: 0.4, family: 2}`), seeds 0, 1.
Blue share at most 0.0008 % of a picture. `plum_yellow_s0` (one large plum) is a large round dark shape with smooth
strokes, the clearest of the yellow pictures so far; seed 0 has a stray mark at the bottom, seed 1 does not.
`plum_yellow_s2` is a small plum on a twig; `s3` shows the metal stand of the photo. For people to judge.
Files: `outputs/stripes/wavepix_apply_r25/plum_yellow_s<k>/sizes_s<seed>.png`.

### r26-r28: pear and watermelon, a light that is neither cyan nor blue (user 2026-12-05)

Photos: green pear `configs/stripes/fruits_r5.yaml`, whole watermelon `configs/stripes/fruits_r6.yaml` (SDXL base,
seeds 0-3, prompts AI-proposed, PENDING TEAM APPROVAL). Two of the four watermelon photos show a split fruit with
pale green flesh although the negative prompt lists cut fruit.
r26 pear, `cast: auto`: all four read as yellow -> blue-violet light ([0.63-0.82, 0.55-0.73, 1.0]); not wanted.
r27 watermelon, `cast: auto`: s0 and s3 read as green -> magenta light ([0.85-0.87, 0, 1], amount 0.28); s1 and s2
read as yellow -> blue-violet. The rind's own stripes notch the strokes; the small copies are round blotches.
r28, fixed magenta light for both (`*_magenta_s*`, `cast: {colour: [0.85, 0.0, 1.0], amount: 0.28, family: 1}`),
seeds 0, 1. Green share: 0 in 12 of 16 pictures, up to 1.07 % in `pear_magenta_s1` s1 (also s0 of `pear_magenta_s0`
0.52 %, s1 0.26 %): the model leaks green at this light on some photos. `pear_magenta_s2` (0 % both seeds) keeps
the pear outline large and small, with smooth strokes; in the large picture it can also be taken for a bottle.
Watermelons: outline of an oval only, strokes notched. For people to judge.
Files: `outputs/stripes/wavepix_apply_r28/<name>/sizes_s<seed>.png`.

### r29: the light from the SDXL prompt, no light added by code (user 2026-12-05)

User: mixing a colour into the SDXL photo by code is processing of a model output; the light should come from the
prompt. Course page re-read: the post-processing clause names final outputs and manual retouching; the FAQ allows
"your own method built on the allowed models (e.g., tiled SDEdit with SDXL)", which is generate -> code -> generate
like ours. No sentence names our case, so the prompt-lit route is the one without interpretation.
`configs/stripes/fruits_lit_r1.yaml`: six fruits x seeds 0-3, prompt "monochrome <colour> photograph of <fruit>, lit
only by strong <colour> light, plain <colour> background, the fruit looks grey, ..." (AI-proposed, PENDING TEAM
APPROVAL). Entries `lit_<fruit>_s<k>`: `cast` amount 0 and the family for the fruit's colour, module seeds 0, 1.
Forbidden colour in the 48 pictures: 0 in 27, at most 0.06 %.
Photos: SDXL tints the fruit with the light (cyan tomato, cyan apple, magenta pear) or makes it black, not grey;
some keep their own colour (dark red cherries in s0 and s1, yellow flesh in blueberry s1 and s2); banana s2 is a
frame full of bananas. Pictures that keep the outline (mine): banana s0 and s3, tomato s2 and s3, apple s2,
cherry s3, pear s1 and s2. Blueberries do not read. For people to judge.
Files: `outputs/stripes/wavepix_apply_r29/lit_<fruit>_s<k>/sizes_s<seed>.png`.

### r30: pear, stage 1 against stage 2 (user 2026-12-05: measure the pear for the write-up table)

`pear_magenta_s0..3` (photos `fruits_r5/pear`, fixed magenta light, family 1 = no green), module seeds 0, 1, drawn
with the stage 1 checkpoint (`experiment.output_subdir=stripes/wavepix_final`) and the stage 2 checkpoint.
A fixed light gives no subject region in `barpix_sample`, so the region was computed afterwards with the same
functions: `violation_map(prepared_colour(photo), 1, subject_margin)` (10 to 21 % of the picture), then
`violations(saved 1024 px picture, 1, violation_margin, where=region)`. Whole-picture shares from the saved
pictures equal the run's log. Green inside the region, mean of 8 pictures: stage 1 6.84 % (max 9.73), stage 2
1.69 % (max 5.54; three pictures at 5.30, 2.61, 5.54, the other five at 0.06 or less).
Differs from r13/r15 rows: fixed light instead of automatic, measured on the saved 1024 px picture.
Files: `outputs/stripes/wavepix_apply_r30/stage{1,2}/`.
