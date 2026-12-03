# 숨은 글자 배경 장면 검증 기록

숨은 글자 파이프라인(`scripts/hide_text.py`)의 장면 후보를 늘리기 위한 검증 기록이다. 통과한 장면만
`configs/hidden/hide_text.yaml`의 후보 목록에 넣는다. 장면 문구는 AI가 제안했고 **팀 승인 대기** 상태다.

## 판단 기준

- **숨겨졌는가**: 원본을 480px 이상으로 보고 판단한다. 200px 정도로 줄이면 그것만으로도 이미 축소본이라 글자가 보인다.
- **읽히는가**: 48px 축소본을 답을 모른다고 치고 읽는다.
- 한 장면이 seed 4개 중 2개 이상에서 두 기준을 모두 만족하면 통과로 본다.
- 판단은 AI가 사람에게 보여 주기 전에 1차로 거르는 단계다. 최종 선택은 사람이 한다.
- 자동 점수(`scores.jsonl`)도 참고한다. "원본에서 글자로 보임"(`p_full`)이 높으면 글자가 그대로 찍힌 그림이다.

## 지금까지 알게 된 원칙

- 잘 되는 장면: 밝은 바탕 위에 **결 있는 큰 어두운 덩어리가 이어진** 장면이다(물, 바위 무리, 금 간 땅, 산맥).
- 안 되는 장면: **작은 사물이 흩어진** 장면이다(새, 커피콩, 낙엽, 파라솔). 작은 사물로 굵은 획을 다 채우지 못하고, 빈 곳을 흐릿한 검은 그림자로 메운다.

## 라운드별 결과

### 라운드 0 (2026-12-01, `configs/hidden/scene_screen.yaml`, KAIST, seed 0–3)

| 장면 | 결과 | 메모 |
|---|---|---|
| pebble_beach (자갈 해변) | 통과 | s1–s3. 모래 위 자갈 띠 |
| lava_snow (용암+눈) | 통과 | s1, s2. 금 간 땅 |
| salt_flats (소금 사막) | 통과 | s0, s1. 두 줄 글자에서는 웅덩이 속 줄무늬가 칠한 듯함 |
| cloud_sea (구름 위 산) | 통과 | s0, s1. HELLO WORLD에서 가장 좋음 |
| bird_flock (새 떼) | 탈락 | 흐릿한 검은 글자 |
| reindeer (순록 떼) | 탈락 | 순록이 글자 대형. 숨겨지지 않음 |
| coral_lagoon (산호 석호) | 탈락 | 검은 글자 덩어리 |
| leaves_snow (눈 위 낙엽) | 탈락 | 흐릿한 그림자 글자 |
| coffee_beans (커피콩) | 탈락 | 흐릿한 그림자 글자 |
| beach_crowd (해변 인파) | 탈락 | 파라솔 사이로 검은 글자 |

기존 4개(ice_floes, coast, river_rocks, snow_forest)는 라운드 4–8 실험에서 고른 것이다.

### 라운드 1 (2026-12-01, `configs/hidden/screen/round01.yaml`, KAIST·HELLO WORLD, seed 0–3)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| snowy_ridges (설산 능선) | 2/4 (경계) | 4/4 | **통과** | 두 줄 글자에서 매우 좋음 |
| glacier_crevasses (빙하) | 1/4 | 2/4 (경계) | 탈락 | s2는 글자가 그대로 찍힘(`p_full` 1.0) |
| mangrove (맹그로브) | 1/4 | 1/4 | 탈락 | s2(KAIST)는 글자가 그대로 찍힘 |
| frozen_lake (언 호수) | 1/4 | 1/4 | 탈락 | 유빙과 겹침 |
| black_sand_beach (검은 모래 해변) | 0/4 | 0/4 | 탈락 | 물결 모양 글자가 그대로 보임 |
| braided_river (갈래 강) | 0/4 | 0/4 | 탈락 | 물길이 글자 모양 |

새 원칙: **매끈하게 흐르는 지형**(모래, 강줄기, 파도)은 글자가 매끈한 물길로 그대로 드러난다.
**들쭉날쭉한 구조**(산능선, 균열, 바위 무리)가 글자 획을 끊어 줘서 잘 숨는다.

### 라운드 2 (2026-12-01, `configs/hidden/screen/round02.yaml`, KAIST·HELLO WORLD, seed 0–3)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| sea_stacks (안개 속 해식 기둥) | 3/4 | 4/4 | **통과** | 이번 라운드 최고 |
| dolomites (돌로미티) | 2–3/4 | 3/4 | **통과** | 뾰족한 봉우리 |
| crater_snow (눈 덮인 분화구) | 2/4 | 3/4 | **통과** | |
| badlands (침식 황무지) | 0/4 | 0/4 | 탈락 | 매끈하게 깎인 골짜기가 글자 모양 |
| canyon_shadows (사막 협곡) | 0/4 | 0/4 | 탈락 | 글자가 그대로 찍힘(`p_full` ≈ 1.0) |
| storm_clouds (폭풍 구름) | 0/4 | 0/4 | 탈락 | 하늘에 글자가 그대로 찍힘(`p_full` 1.0) |

새 원칙: 평평한 바탕 위에 **세로로 솟은 것**(바위 기둥, 뾰족한 봉우리)이 매우 잘 된다. 세로 기둥들이 글자 획을
나눠 맡는다. 하늘이나 구름은 모델이 글자를 그대로 그린다.
장면이 12개가 되어 `hide_text.yaml`의 seed를 장면당 6개에서 4개로 줄였다(전체 약 11분 유지).

### 라운드 3 (2026-12-01, `configs/hidden/screen/round03.yaml`, KAIST·HELLO WORLD, seed 0–3)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| stone_pillars (안개 속 사암 기둥) | 3/4 | 4/4 | **통과** | 이번 라운드 최고. s1은 글자가 그대로 찍힘 |
| skyline_fog (안개 위 빌딩) | 3/4 | 2/4 | **통과** | 첫 인공물 장면. s1은 글자가 그대로 찍힘 |
| icebergs (빙산) | 3/4 | 3/4 | **통과** | 유빙과 비슷하나 뾰족한 빙산 |
| basalt_columns (주상절리) | 1/4 | 2/4 | 탈락 | 경계선 수준 |
| cypress_mist (안개 속 사이프러스) | 0/4 | 0/4 | 탈락 | 나무가 가늘어 흐릿한 안개 글자로 메움 |
| tsingy (석회암 첨탑) | 0/4 | 0/4 | 탈락 | 첨탑 사이 검은 구멍이 글자 모양 |

새 원칙: **안개 + 굵은 세로 덩어리** 조합이 가장 강하다. 가는 세로 물체(나무줄기)는 안 된다.
장면이 15개가 되어 seed를 장면당 3개로 줄였다(약 10분).

### 라운드 4 (2026-12-01, `configs/hidden/screen/round04.yaml`, KAIST·HELLO WORLD, seed 0–3)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| halong_bay (할롱베이) | 3/4 | 2/4 | **통과** | 섬 배치가 글자를 이룸 |
| meteora (메테오라) | 3/4 | 3/4 | **통과** | s0(HELLO WORLD)은 글자가 그대로 찍힘 |
| chalk_cliffs (흰 절벽, 반대 방향) | 1/4 | 2/4 | 탈락 | 절벽 위 그림자가 칠한 듯함 |
| monument_valley (모뉴먼트 밸리) | 0/4 | 0/4 | 탈락 | 글자 모양 바위가 그대로 보임 |
| pagoda_mist (안개 위 사찰) | 0/4 | 0/4 | 탈락 | 글자가 그대로 찍힘 |
| redwood_fog (안개 속 레드우드) | 0/4 | 0/4 | 탈락 | 글자가 그대로 찍힘 |

새 원칙: **정해진 모양이 있는 주제**(건물 한 채, 나무)는 모델이 글자에 맞춰 다시 그리지 못하고 글자를 덧칠한다.
섬, 바위 기둥처럼 **배치가 자유로운 덩어리**여야 한다. 장면 17개, 장면당 seed 3개(약 11분).

### 라운드 5 (2026-12-01, `configs/hidden/screen/round05.yaml`, KAIST·HELLO WORLD, seed 0–3)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| cappadocia (카파도키아) | 2–3/4 | 3–4/4 | **통과** | 바위 굴뚝 사이 그림자가 글자 |
| hoodoos_snow (눈 덮인 후두) | 2/4 | 4/4 | **통과** | |
| rock_islets (얕은 바다 바위섬) | 1/4 | 3/4 | 탈락 | KAIST 약함, 기존 coast와 겹침 |
| lake_islands (언 호수 숲섬) | 1/4 | 2/4 | 탈락 | |
| guilin_karst (구이린) | 2/4 | 0/4 | 탈락 | HELLO WORLD에서 글자가 그대로 찍힘 |
| fog_hills (안개 위 숲 언덕) | 1/4 | 1/4 | 탈락 | 너무 숨겨져 축소본에서도 안 읽힘 |

통과 기준: 단어마다 seed 4개 중 2개 이상. 장면 19개, 장면당 seed 3개(약 13분).

### 라운드 6 (2026-12-01, `configs/hidden/screen/round06.yaml`, KAIST·HELLO WORLD, seed 0–3)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| old_town_roofs (구시가지 지붕) | 3/4 | 3/4 | **통과** | 첫 도시 장면. 그늘진 골목과 벽이 글자 |
| lava_flows (용암 흐름) | 1/4 | 0/4 | 탈락 | 검은 글자 덩어리 |
| rainforest_mist (열대우림) | 1/4 | 1/4 | 탈락 | 축소본에서 잘 안 읽힘 |
| kelp_shallows (해초) | 0/4 | 0/4 | 탈락 | 글자 덩어리, 일부는 그대로 찍힘 |
| tundra_lakes (툰드라 호수) | 0/4 | 0/4 | 탈락 | 검은 글자 덩어리 |
| marble_veins (대리석) | 0/4 | 0/4 | 탈락 | 글자가 그대로 찍힘 |

새 원칙: 질감만 있는 평면(대리석)이나 넓은 수면은 안 된다. **입체감 있는 덩어리와 그 그림자**(건물, 바위)가 필요하다.
장면 20개(약 13분).

### 라운드 7 (2026-12-01, `configs/hidden/screen/round07.yaml`, KAIST·HELLO WORLD, seed 0–3)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| snowy_village (눈 덮인 알프스 마을) | 3/4 | 3/4 | **통과** | 목조 집과 전나무가 글자 |
| medina_roofs (메디나 지붕) | 2–3/4 | 3/4 | **통과** | 그늘진 안뜰과 골목이 글자 |
| favela_roofs (파벨라) | 1/4 | 2/4 | 탈락 | 일부는 글자가 그대로 찍힘 |
| stone_quarry (채석장) | 2/4 | 1/4 | 탈락 | 돌 블록이 글자 모양으로 쌓임 |
| container_port (컨테이너 항구) | 0/4 | 0/4 | 탈락 | 글자가 그대로 찍힘 |
| solar_farm (태양광 발전소) | 0/4 | 0/4 | 탈락 | 글자가 그대로 찍힘 |

새 원칙: **규칙적인 격자**(컨테이너 열, 패널 열) 위에서는 글자가 튄다. 불규칙하게 뭉친 건물은 된다.
장면 22개가 되어 장면당 seed를 2개로 줄였다(약 10분).

### 라운드 8 (2026-12-01, `configs/hidden/screen/round08.yaml`, KAIST·HELLO WORLD, seed 0–3)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| santorini (산토리니) | 3/4 | 3/4 | **통과** | 검은 절벽과 흰 집 |
| river_stones (강돌 근접) | 2/4 | 1/4 | 탈락 | 매우 자연스러우나 두 줄 글자가 안 읽힘 |
| wadi_rum (와디 럼) | 1/4 | 3/4 | 탈락 | KAIST 약함 |
| hill_monastery (티베트 사원) | 0/4 | 1/4 | 탈락 | 글자가 그대로 찍힘 |
| lunar_craters (달 크레이터) | 0/4 | 0/4 | 탈락 | 글자가 그대로 찍힘 |
| machu_ruins (산 위 유적) | 0/4 | 1/4 | 탈락 | 글자가 그대로 찍힘 |

장면 23개.

### 라운드 9 (2026-12-01, `configs/hidden/screen/round09.yaml`, KAIST·HELLO WORLD, seed 0–3)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| hilltop_town (언덕 위 중세 마을) | 3/4 | 4/4 | **통과** | 돌집 사이 그늘이 글자 |
| huangshan_snow (눈 속 황산) | 3/4 | 3–4/4 | **통과** | 구름 위 화강암 봉우리 |
| night_city (밤 도시) | 2–3/4 | 2/4 | **통과(경계)** | 첫 반대 방향 장면. s3(HELLO WORLD)은 글자가 그대로 찍힘 |
| nunataks (빙상 바위봉) | 2/4 | 1/4 | 탈락 | 글자가 그대로 찍힌 seed 많음 |
| lofoten (로포텐 어촌) | 1/4 | 1/4 | 탈락 | |
| fjord_cliffs (피오르) | 1/4 | 1/4 | 탈락 | 글자가 그대로 찍힘 |

장면 26개(약 12분).

### 라운드 10 (2026-12-01, `configs/hidden/screen/round10.yaml`, KAIST·HELLO WORLD, seed 0–3)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| fog_old_town (안개 속 구시가지) | 3/4 | 4/4 | **통과** | 교회 첨탑과 지붕. 가장 자연스러운 편 |
| night_snow_village (눈 내린 밤 마을) | 4/4 | 3–4/4 | **통과** | 창문 불빛 |
| moonlit_pillars (달빛 안개 바위 기둥) | 3/4 | 3/4 | **통과** | |
| cinque_terre (친퀘테레) | 2/4 | 2/4 | **통과(경계)** | 집 아래 검은 절벽 |
| misty_village (안개 속 중국 산골 마을) | 1–2/4 | 2/4 | 탈락 | 글자가 그대로 찍힌 seed 있음 |
| oasis_town (오아시스 마을) | 0/4 | 1/4 | 탈락 | |

새 원칙: 안개, 밤, 눈처럼 **밝은 바탕을 자연스럽게 만드는 날씨·시간대**를 더하면 마을 장면이 잘 된다. 장면 30개(약 13분).

### 라운드 11 (2026-12-01, `configs/hidden/screen/round11.yaml`, KAIST·HELLO WORLD, seed 0–3)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| prague_night (눈 내린 밤 구도시) | 4/4 | 4/4 | **통과** | 최상위권 |
| hallstatt_fog (안개 낀 호숫가 마을) | 3/4 | 3/4 | **통과** | |
| kyoto_snow (눈 덮인 교토 지붕) | 3/4 | 3/4 | **통과** | s3(HELLO WORLD)은 글자가 그대로 찍힘 |
| castle_fog (안개 위 성곽 마을) | 2/4 | 3/4 | **통과** | s1(KAIST)은 글자가 그대로 찍힘 |
| venice_aerial (베네치아) | 2/4 | 2/4 | **통과(경계)** | |
| mountain_village_dusk (해 질 녘 산골 마을) | 1/4 | 2/4 | 탈락 | 글자가 그대로 찍힌 seed 있음 |

장면 35개(약 15분). 눈 내린 마을류가 많아져서 다음 라운드는 다른 종류로 넓힌다.

### 라운드 12 (2026-12-01, `configs/hidden/screen/round12.yaml`, KAIST·HELLO WORLD, seed 0–3)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| ice_cave (빙하 동굴) | 4/4 | 3–4/4 | **통과** | 첫 실내 장면 |
| harbor_fog (안개 낀 항구) | 3/4 | 4/4 | **통과** | s0(KAIST)은 글자가 그대로 찍힘 |
| firewood_snow (눈 덮인 장작) | 2–3/4 | 3/4 | **통과** | 첫 근접 정물. s2는 글자가 찍힘 |
| canyon_fog (겨울 그랜드캐니언) | 2–3/4 | 2/4 | 탈락 | HELLO WORLD 절반이 글자가 그대로 찍힘 |
| bagan_mist (바간 사원) | 2/4 | 1/4 | 탈락 | 두 줄 글자가 안 읽힘 |
| abbey_fog (폐허 수도원) | 0/4 | 0/4 | 탈락 | 글자가 그대로 찍힘 |

장면 38개가 되어 `hide_text.yaml`의 seed를 장면당 1개로 줄였다(약 8분). 장면당 통과율이 약 70%라
1회 실행에 쓸 만한 후보가 20개 넘게 나오고, 글자가 그대로 찍힌 그림은 `p_full` 점수로 순위 맨 아래로 간다.

### 라운드 13 (2026-12-01, `configs/hidden/screen/round13.yaml`, KAIST·HELLO WORLD, seed 0–3)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| stone_wall (돌담 근접) | 4/4 | 4/4 | **통과** | 돌 사이 어두운 틈이 글자 |
| frozen_shore (얼음 덮인 해안 바위) | 2–3/4 | 3/4 | **통과** | s2(KAIST)는 글자가 그대로 찍힘 |
| library (오래된 도서관) | 2–3/4 | 3/4 | **통과** | 첫 건물 내부. s2(KAIST)는 글자가 그대로 찍힘 |
| sea_cave (바다 동굴) | 3/4 | 1/4 | 탈락 | 두 줄 글자가 안 읽힘 |
| underwater_rocks (물속 바위) | 1/4 | 0/4 | 탈락 | 글자 모양 바위가 그대로 보임 |
| bread_loaves (빵) | 0/4 | 0/4 | 탈락 | 탄 자국 글자가 그대로 보임 |

장면 41개(seed 1개, 약 9분).

### 라운드 14 (2026-12-01, `configs/hidden/screen/round14.yaml`, KAIST·HELLO WORLD, seed 0–3)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| forest_floor_snow (눈 덮인 숲 바닥) | 4/4 | 3–4/4 | **통과** | 위에서 본 이끼 돌과 눈 |
| train_station (옛 기차역) | 3/4 | 1/4 | 탈락 | 들보가 글자 모양, s3는 글자가 찍힘 |
| frosty_bark (서리 낀 나무껍질) | 2/4 | 1–2/4 | 탈락 | 가로로 긴 어두운 띠가 부자연스러움 |
| peeling_paint (벗겨진 페인트) | 2/4 | 0/4 | 탈락 | 벗겨진 모양이 글자 그대로 |
| barn_interior (헛간 내부) | 1/4 | 0/4 | 탈락 | 글자가 그대로 찍힘 |
| cathedral_interior (성당 내부) | 0/4 | 0/4 | 탈락 | 글자가 그대로 찍힘 |

새 원칙: 실내는 대부분 실패한다(구조물이 글자 모양으로 그려짐). **위에서 내려다본 자연 근접 사진**(돌담, 장작,
숲 바닥)은 꾸준히 된다. 장면 42개.

### 라운드 15 (2026-12-01, `configs/hidden/screen/round15.yaml`, KAIST·HELLO WORLD, seed 0–3)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| snowy_creek (눈 덮인 개울) | 4/4 | 4/4 | **통과** | |
| mossy_boulders (눈 속 이끼 바위) | 4/4 | 4/4 | **통과** | |
| lichen_rocks (이끼 바위와 눈) | 3–4/4 | 3/4 | **통과** | |
| ash_snow (화산재와 눈) | 3/4 | 3/4 | **통과** | crater_snow와 비슷 |
| tidepool_foam (조수 웅덩이) | 2/4 | 1–2/4 | 탈락 | 검은 웅덩이가 글자 모양 |
| glacier_moraine (빙하 퇴석) | 2/4 | 0/4 | 탈락 | 줄무늬가 글자 모양 |

장면 46개(약 10분). 겨울 장면이 많아져서 다음 라운드는 눈 없는 장면을 시험한다.

### 라운드 16 (2026-12-01, `configs/hidden/screen/round16.yaml`, KAIST·HELLO WORLD, seed 0–3, 눈 없는 장면)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| autumn_creek (낙엽 쌓인 개울) | 4/4 | 2–3/4 | **통과** | 가을. 크게 보면 매우 자연스러움 |
| blossom_branches (흰 꽃 핀 가지) | 2/4 | 3/4 | **통과(경계)** | 첫 봄 장면. s2(KAIST)는 글자가 찍힘 |
| misty_boulders (안개 숲 이끼 바위) | 3/4 | 0/4 | 탈락 | HELLO WORLD는 글자가 그대로 찍힘 |
| salt_crust_rocks (소금 덮인 화산암) | 1–2/4 | 1–2/4 | 탈락 | 어두운 틈이 글자 모양 |
| desert_boulders (사막 바위) | 0/4 | 0/4 | 탈락 | 돌이 글자 모양으로 놓임 |
| surf_rocks (파도 속 바위) | 0/4 | 0/4 | 탈락 | 검은 글자 덩어리 |

새 원칙: 눈 없이 밝은 바탕을 만드는 것은 더 어렵다. 낙엽, 꽃처럼 **잔 무늬가 어두운 면을 덮어 주는** 장면이 된다.
장면 48개(약 11분).

### 라운드 17 (2026-12-01, `configs/hidden/screen/round17.yaml`, KAIST·HELLO WORLD, seed 0–3, 눈 없는 장면)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| lava_lichen (이끼 낀 용암석) | 4/4 | 2–3/4 | **통과** | |
| wildflower_rocks (들꽃 속 바위) | 3/4 | 3/4 | **통과** | 들꽃이 어두운 면을 덮음 |
| zen_garden (선 정원) | 2/4 | 2–3/4 | 탈락(경계) | 어두운 사각 띠 |
| wheat_trees (밀밭 속 나무) | 2/4 | 2/4 | 탈락(경계) | 나무 그림자 덩어리가 글자 모양 |
| cobblestone_leaves (낙엽 돌길) | 1–2/4 | 0/4 | 탈락 | 어두운 띠가 글자 모양 |
| lily_pond (수련 연못) | 2/4 | 0/4 | 탈락 | 어두운 물이 글자 모양 |

장면 50개(약 11분).

### 라운드 18 (2026-12-01, `configs/hidden/screen/round18.yaml`, KAIST·HELLO WORLD, seed 0–3, 눈 없는 근접 장면)

디스크가 차서 한 번 실패한 뒤 다시 돌렸다(로컬 사본을 대조한 뒤 원격 검증 그림을 지움).

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| shells_pebbles (자갈과 조개) | 3–4/4 | 3/4 | **통과** | 검은 자갈이 글자를 이룸. 크게 보면 그냥 자갈밭 |
| barnacle_rocks (따개비 바위) | 2/4 | 3/4 | **통과(경계)** | s1·s2(KAIST)는 글자가 비침 |
| foam_lace (검은 모래 위 거품) | 2/4 | 1–2/4 | 탈락 | 무늬가 인공적이고 글자가 비침 |
| daisy_moss (이끼 위 데이지) | 0–1/4 | 2/4 | 탈락 | 꽃 뒤로 검은 글자 덩어리 |
| petals_water (물 위 꽃잎) | 0/4 | 2/4 | 탈락 | 어두운 물이 글자 모양 |
| birch_forest (자작나무 숲) | 0/4 | 1/4 | 탈락 | 줄기 사이에 글자가 그대로 찍힘 |

배운 점: 밝고 어두운 조각이 섞인 물체 더미(자갈, 따개비)는 조각의 색만 바꿔 글자를 만든다. 반면 어두운 물이나 땅이 평평하게 드러나면 글자가 그대로 보인다.

장면 52개.

### 라운드 19 (2026-12-01, `configs/hidden/screen/round19.yaml`, KAIST·HELLO WORLD, seed 0–3, 밝고 어두운 조각 더미)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| mussel_oyster (홍합과 굴 껍데기) | 3/4 | 2/4 | **통과** | 검은 홍합이 글자를 이룸. HELLO s1은 번진 획이 보임 |
| sheep_flock (흑백 양 떼) | 2–3/4 | 2/4 | **통과(경계)** | 검은 양과 그림자가 글자. 크게 보면 그냥 양 떼 |
| river_stones (강바닥 자갈) | 2/4 | 2–3/4 | **통과(경계)** | shells_pebbles와 비슷. KAIST s1은 틈이 글자 모양 |
| penguin_colony (펭귄 무리) | 4/4 | 1/4 | 탈락(경계) | KAIST는 최고 수준. HELLO WORLD는 눈 위에 번진 글자가 찍힘 |
| coffee_beans (커피콩) | 0–1/4 | 0/4 | 탈락 | KAIST는 그대로 보이고 HELLO WORLD는 안 읽힘 |
| leaf_litter (낙엽 숲 바닥) | 0/4 | 1/4 | 탈락 | 낙엽 사이 검은 바닥이 글자 모양 |

배운 점: 더미 원리가 동물 무리(양)에도 통한다. 조각 사이로 검은 바닥이 보이는 장면(낙엽, 커피콩)은 글자가 바닥 모양으로 드러난다.

장면 55개.

### 라운드 20 (2026-12-01, `configs/hidden/screen/round20.yaml`, KAIST·HELLO WORLD, seed 0–3, 빽빽한 흑백 무리·더미)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| penguin_huddle (붙어 선 황제펭귄) | 3/4 | 2/4 | **통과** | 큰 펭귄의 검은 깃이 글자를 이룸. 크게 보면 매우 자연스러움 |
| mixed_beans (흑백 콩) | 2/4 | 2–3/4 | **통과(경계)** | 자갈과 비슷 |
| go_stones (바둑돌 더미) | 0–1/4 | 0/4 | 탈락 | 검은 돌이 또렷한 글자로 늘어섬 |
| holstein_herd (젖소 떼) | 1/4 | 1–2/4 | 탈락 | 회색조로 뭉개지고 글자가 비침 |
| umbrella_crowd (우산 군중) | 0–1/4 | 1/4 | 탈락 | 검은 우산 덩어리가 글자 모양 |
| zebra_herd (얼룩말 떼) | 0–1/4 | 1/4 | 탈락 | 그림자 바닥이 글자 모양 |

배운 점: 조각이 작고 고르면(바둑돌, 우산) 글자 테두리가 또렷해져 오히려 드러난다. 크고 모양이 제각각인 대상(펭귄)일수록 잘 숨는다.

장면 57개.

### 라운드 21 (2026-12-01, `configs/hidden/screen/round21.yaml`, KAIST·HELLO WORLD, seed 0–3, 흑백 동물 무리 근접)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| collie_puppies (잠든 보더콜리 강아지) | 3–4/4 | 3/4 | **통과** | 털 무늬에 완전히 숨음. 지금까지 가장 자연스러운 축 |
| king_penguins (킹펭귄과 새끼) | 2–3/4 | 2/4 | **통과(경계)** | s1은 글자가 찍힘 |
| murre_colony (바다오리 군락) | 2/4 | 3/4 | **통과(경계)** | KAIST s1은 글자가 비침 |
| barnacle_geese (흰뺨기러기 떼) | 1–2/4 | 3/4 | 탈락(경계) | KAIST가 검은 기러기 무리로 드러남 |
| panda_group (판다) | 0–1/4 | 0–1/4 | 탈락 | 글자가 판다 몸에 찍히고 HELLO WORLD는 안 읽힘 |
| puffin_cliff (퍼핀) | 1/4 | 0/4 | 탈락 | 퍼핀이 듬성해 그림자 덩어리가 글자가 됨 |

배운 점: 화면을 꽉 채우는 흑백 털·깃 무늬(강아지, 펭귄)가 가장 잘 숨긴다. 개체가 듬성하면 바탕에 글자가 남는다.

장면 60개.

### 라운드 22 (2026-12-01, `configs/hidden/screen/round22.yaml`, KAIST·HELLO WORLD, seed 0–3, 흑백 동물 더미 근접)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| dalmatian_puppies (달마시안 강아지) | 4/4 | 4/4 | **통과** | 반점 무늬에 완전히 숨음. 지금까지 최고 |
| husky_puppies (허스키 강아지) | 4/4 | 2/4 | **통과** | |
| eider_ducks (솜털오리 떼) | 2/4 | 3/4 | **통과(경계)** | s2는 글자가 그대로 보임 |
| kittens_pile (잠든 새끼 고양이) | 2/4 | 2/4 | **통과(경계)** | 일부 seed는 털에 글자가 찍힘 |
| rabbits_straw (짚 속 토끼) | 3/4 | 2/4 | **통과(경계)** | |
| goats_resting (누운 염소) | 3/4 | 1/4 | 탈락(경계) | HELLO WORLD가 축소본에서 잘 안 읽힘 |

배운 점: 흑백 무늬 동물 더미는 거의 다 된다. 반점처럼 원래 무늬가 불규칙할수록 글자가 묻힌다.

장면 65개.

### 라운드 23 (2026-12-01, `configs/hidden/screen/round23.yaml`, KAIST·HELLO WORLD, seed 0–3, 무늬 있는 동물 더미)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| spotted_piglets (점박이 새끼 돼지) | 4/4 | 3/4 | **통과** | 얼룩 무늬에 완전히 숨음 |
| holstein_calves (홀스타인 송아지) | 4/4 | 2/4 | **통과(경계)** | HELLO WORLD는 축소본이 흐림 |
| lambs_pile (얼굴 검은 어린 양) | 2–3/4 | 2–3/4 | **통과(경계)** | |
| guinea_pigs (기니피그) | 1/4 | 1–2/4 | 탈락 | 털에 글자가 그대로 찍힘 |
| shih_tzu_puppies (시추 강아지) | 1/4 | 1–2/4 | 탈락 | 회색 털 위 검은 글자가 또렷함 |
| snow_leopard_cubs (눈표범 새끼) | 1/4 | 3/4 | 탈락 | KAIST가 찍힘(s2는 글자 그대로) |

배운 점: 원래 큰 흑백 얼룩이 있는 동물(돼지, 송아지, 달마시안)은 되고, 털 바탕이 고른 회색인 동물(기니피그, 시추)은 글자가 찍힌다. 동물 장면이 많아져 다음 라운드부터 다른 분야를 섞는다.

장면 68개.

### 라운드 24 (2026-12-01, `configs/hidden/screen/round24.yaml`, KAIST·HELLO WORLD, seed 0–3, 동물 아닌 흑백 얼룩)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| yarn_basket (흑백 털실 바구니) | 3/4 | 3–4/4 | **통과** | 털실 줄무늬가 글자를 덮음 |
| cookies_heap (쿠키 더미) | 3/4 | 2/4 | **통과(경계)** | 초콜릿 쿠키가 글자를 이룸 |
| feathers_pile (깃털 더미) | 0/4 | 0–1/4 | 탈락 | 검은 띠에 글자가 그대로 |
| koi_crowd (비단잉어 떼) | 0–1/4 | 1/4 | 탈락 | 검은 물이 글자 모양 |
| marble_rubble (깨진 대리석) | 0/4 | 2/4 | 탈락 | KAIST가 또렷함 |
| snowmelt_soil (녹는 눈과 흙) | 0/4 | 0–1/4 | 탈락 | 검은 구멍이 글자 모양 |

배운 점: 동물이 아니어도 조각 자체에 흑백 무늬가 있으면(털실 줄무늬) 숨는다. 무늬 없는 조각 사이로 어두운 바탕이 드러나면 실패한다(라운드 18–19와 같은 결론).

장면 70개.

### 라운드 25 (2026-12-01, `configs/hidden/screen/round25.yaml`, KAIST·HELLO WORLD, seed 0–3, 무늬 있는 물체 더미)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| nerite_shells (줄무늬 고둥) | 1/4 | 1/4 | 탈락 | 줄무늬 위에 검은 글자 얼룩 |
| humbug_candies (줄무늬 사탕) | 0/4 | 0–1/4 | 탈락 | 같음 |
| dragonfruit_slices (썬 용과) | 0–1/4 | 1/4 | 탈락 | 같음 |
| birch_logs (자작나무 장작) | 0/4 | 0/4 | 탈락 | 나무 단면에 번진 글자 |
| fabric_heap (구겨진 무늬 천) | 0/4 | 0/4 | 탈락 | 글자가 그대로 |
| cushions_pile (젖소 무늬 쿠션) | 0/4 | 0/4 | 탈락 | 무늬가 글자 모양으로 바뀜 |

배운 점: 규칙적이고 대비가 강한 무늬(줄무늬, 촘촘한 반점) 위에서는 글자가 무늬와 다른 "얼룩"으로 튀어 보인다. 털실이 통과한 것은 공 모양 사이 그림자가 핑계가 되었기 때문으로 보인다. 동물이 잘 되는 것도 몸 모양이 검은 덩어리의 핑계가 되기 때문이다.

장면 70개(변화 없음).

### 라운드 26 (2026-12-01, `configs/hidden/screen/round26.yaml`, KAIST·HELLO WORLD, seed 0–3, 흑백 동물과 눈 풍경)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| cows_meadow (초원의 젖소) | 4/4 | 2/4 | **통과** | 젖소 얼룩에 완전히 숨음 |
| dalmatians_sofa (소파 위 달마시안) | 4/4 | 2/4 | **통과(경계)** | HELLO WORLD s2·s3은 소파에 번진 글자 |
| tuxedo_cats (턱시도 고양이) | 3/4 | 2/4 | **통과(경계)** | |
| fog_islands (안개 속 섬) | 0–1/4 | 1/4 | 탈락 | 숲이 글자 모양, s3·s2는 글자가 찍힘 |
| tundra_outcrops (설원 바위) | 0/4 | 0–1/4 | 탈락 | 바위가 글자 모양으로 늘어섬 |
| snowy_pine_hills (눈 덮인 소나무 언덕) | 1/4 | 1/4 | 탈락 | 축소본이 잘 안 읽힘 |

배운 점: 흑백 동물은 계속 잘 된다. 새로 시도한 풍경은 이미 목록에 있는 장면들보다 못하다.

장면 73개.

### 라운드 27 (2026-12-01, `configs/hidden/screen/round27.yaml`, KAIST·HELLO WORLD, seed 0–3, 흑백 동물 새 종류)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| boston_puppies (보스턴테리어 강아지) | 4/4 | 3/4 | **통과** | |
| pinto_horses (얼룩무늬 말) | 4/4 | 3/4 | **통과** | 말 얼룩에 완전히 숨음 |
| magpie_ducks (짚 위 흑백 오리) | 4/4 | 1/4 | 탈락(경계) | HELLO WORLD 축소본이 흐림 |
| pigeons_crowd (비둘기 떼) | 1/4 | 4/4 | 탈락(경계) | 검은 비둘기가 KAIST 모양으로 모임 |
| cat_kittens (어미 고양이와 새끼) | 1/4 | 2/4 | 탈락 | 몸에 KAIST가 찍힘 |
| collies_grass (풀밭의 보더콜리) | 1–2/4 | 1/4 | 탈락 | 축소본이 잘 안 읽힘 |

장면 75개.

### 라운드 28 (2026-12-01, `configs/hidden/screen/round28.yaml`, KAIST·HELLO WORLD, seed 0–3, 흑백 동물 추가)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| bulldog_puppies (프렌치불독 강아지) | 4/4 | 2/4 | **통과(경계)** | |
| sled_dogs (눈 위 썰매견) | 2/4 | 2/4 | **통과(경계)** | s1·s2(KAIST)는 글자가 비침 |
| cows_fence (사료대 앞 젖소) | 2/4 | 2/4 | 탈락(경계) | 울타리 사이 젖소가 KAIST 모양으로 늘어섬 |
| oes_puppies (쉽독 강아지) | 1/4 | 3/4 | 탈락(경계) | 털에 KAIST가 찍힘 |
| kittens_box (상자 속 새끼 고양이) | 0–1/4 | 3/4 | 탈락 | 같음 |
| shetland_ponies (셰틀랜드 포니) | 0/4 | 1–2/4 | 탈락 | s1은 글자가 그대로 |

배운 점: 동물 계열도 새 통과가 줄고 있다(경계 2개). KAIST처럼 짧고 굵은 글자는 털 위에 찍히기 쉽다. 다음 라운드는 초기에 잘 되던 눈 덮인 마을·건물 군으로 돌아간다.

장면 77개.

### 라운드 29 (2026-12-01, `configs/hidden/screen/round29.yaml`, KAIST·HELLO WORLD, seed 0–3, 눈 덮인 마을·건물 새 장소)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| fortress_snow (눈 덮인 요새 도시) | 0/4 | 1/4 | 탈락 | 건물 덩어리가 글자 모양 그대로 |
| harbor_boats_snow (눈 덮인 항구) | 0/4 | 1/4 | 탈락 | 검은 물이 글자 모양 |
| lofoten_snow (로포텐 어촌) | 0/4 | 0/4 | 탈락 | 물 위 글자, s2·s3은 글자가 찍힘 |
| river_delta_snow (얼어붙은 강 삼각주) | 0/4 | 0/4 | 탈락 | 물길이 글자 모양 |
| temple_snow (눈 덮인 절) | 0/4 | 0/4 | 탈락 | 지붕이 글자 모양으로 늘어섬 |
| tibet_monastery (티베트 사원 마을) | 0/4 | 0/4 | 탈락 | 나무·건물이 글자 모양, s2는 글자가 찍힘 |

배운 점: 하나의 큰 건물(요새, 절)이나 물(항구, 강)이 중심인 장면은 글자 자리를 통째로 차지해 드러난다. 초기에 통과한 마을은 작은 지붕이 화면 전체에 고르게 흩어진 장면이었다. 최근 5라운드 통과 수 0·3·2·2·0.

장면 77개(변화 없음).

### 라운드 30 (2026-12-01, `configs/hidden/screen/round30.yaml`, KAIST·HELLO WORLD, seed 0–3, 새 흑백 동물 종)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| colobus_monkeys (콜로부스원숭이) | 3/4 | 1–2/4 | 탈락(경계) | 크게 보면 자연스럽지만 HELLO WORLD 축소본이 흐림 |
| adelie_penguins (아델리펭귄) | 0–1/4 | 4/4 | 탈락(경계) | 검은 펭귄이 KAIST 모양으로 늘어섬 |
| appaloosa_horses (애팔루사 말) | 0–1/4 | 3/4 | 탈락 | 말 몸에 KAIST가 찍힘 |
| lop_bunnies (롭이어 토끼) | 1/4 | 2/4 | 탈락 | 같음 |
| ruffed_lemurs (목도리여우원숭이) | 0/4 | 1/4 | 탈락 | 같음 |
| skunk_family (새끼 스컹크) | 0–1/4 | 0/4 | 탈락 | 축소본이 안 읽히거나 글자가 찍힘 |

배운 점: 동물 계열도 고갈되었다. 짧고 굵은 KAIST는 무늬 동물 몸에 찍히는 경우가 많다. 최근 6라운드 통과 수 0·3·2·2·0·0. 루프를 여기서 멈춘다.

장면 77개(변화 없음).

### 라운드 31 (2026-12-01, `configs/hidden/screen/round31.yaml`, KAIST·HELLO WORLD, seed 0–3, 화면 전체에 고르게 퍼진 작은 요소; 사용자 요청으로 재개)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| mussel_bed (홍합 밭) | 3/4 | 2–3/4 | **통과** | 홍합이 화면을 고르게 채움 |
| hutong_snow (눈 덮인 후퉁 지붕) | 2/4 | 2–3/4 | **통과(경계)** | 어두운 골목 띠가 다소 네모남 |
| hillside_village_fog (안개 속 언덕 마을) | 0/4 | 1/4 | 탈락 | 나무가 글자 모양 |
| moss_petals (꽃잎 덮인 이끼 돌) | 0–1/4 | 1/4 | 탈락 | s2는 글자가 찍힘 |
| pinecones_snow (눈 위 솔방울) | 0–1/4 | 1–2/4 | 탈락 | 검은 바탕이 글자 모양 |
| sheep_snow_road (눈길의 양 떼) | 1/4 | 1/4 | 탈락 | 눈 위에 번진 글자 |

장면 79개.

### 라운드 32 (2026-12-01, `configs/hidden/screen/round32.yaml`, KAIST·HELLO WORLD, seed 0–3, "화면 전체" 더미·지붕)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| slate_town_snow (눈 덮인 슬레이트 지붕) | 1–2/4 | 2–3/4 | 탈락(경계) | 검은 골목 블록이 글자 모양 |
| tin_roofs (양철 지붕 마을) | 1–2/4 | 3/4 | 탈락(경계) | KAIST는 검은 띠 |
| frosted_stones (서리 낀 강돌) | 0/4 | 0–1/4 | 탈락 | 가운데 검은 띠에 글자 |
| oyster_bed (굴 밭) | 0/4 | 0–1/4 | 탈락 | 같음 |
| seaweed_shells (해초와 조개) | 0/4 | 0–1/4 | 탈락 | 같음 |
| walnut_almond (호두와 아몬드) | 0/4 | 0/4 | 탈락 | 색 대비가 약해 축소본이 안 읽힘 |

배운 점: "filling the whole frame"을 넣으면 오히려 가운데에 네모난 검은 띠가 생겨 글자가 드러난다. 통과한 홍합 밭은 조각 자체가 어두웠다.

장면 79개(변화 없음).

### 라운드 33 (2026-12-01, `configs/hidden/screen/round33.yaml`, KAIST·HELLO WORLD, seed 0–3, 눈·이끼 자연 근접)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| dalmatian_leaves (낙엽 위 달마시안 강아지) | 3–4/4 | 2/4 | **통과(경계)** | 강아지 얼룩에 숨음 |
| tundra_lichen_snow (툰드라 바위) | 0/4 | 1/4 | 탈락 | 바위 사이 검은 구멍이 글자 모양 |
| frozen_creek_stones (얼어붙은 개울) | 0/4 | 0–1/4 | 탈락 | 같음 |
| boulder_field_snow (눈 덮인 바위밭) | 0/4 | 0/4 | 탈락 | 같음, s0·s2는 글자가 찍힘 |
| heather_snow (눈 덮인 히스) | 0–1/4 | 0–1/4 | 탈락 | 검은 띠 |
| mossy_roots_snow (이끼 뿌리와 눈) | 0/4 | 0–1/4 | 탈락 | 검은 웅덩이가 글자 모양 |

배운 점: 라운드 15–17에서 통과한 근접 자연은 "어두운 땅을 밝은 작은 것이 덮는" 장면이었다. "밝은 땅에 어두운 틈"인 장면은 글자 자리가 검은 구멍으로 뚫린다.

장면 80개.

### 라운드 34 (2026-12-01, `configs/hidden/screen/round34.yaml`, KAIST·HELLO WORLD, seed 0–3, 통과한 동물 × 새 배경)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| dalmatians_beach (해변의 달마시안) | 4/4 | 4/4 | **통과** | 최상급 |
| dalmatians_snow (눈 속 달마시안 강아지) | 4/4 | 4/4 | **통과** | 최상급 |
| pinto_foals (눈밭의 얼룩무늬 망아지) | 4/4 | 4/4 | **통과** | 최상급 |
| terriers_blanket (담요 위 보스턴테리어) | 4/4 | 2/4 | **통과(경계)** | |
| piglets_daisies (데이지 밭 새끼 돼지) | 4/4 | 1/4 | 탈락(경계) | HELLO WORLD 축소본이 흐림 |
| calves_snow (눈밭 송아지) | 1–2/4 | 3/4 | 탈락(경계) | 송아지 몸에 KAIST가 찍힘 |

배운 점: 이미 통과한 동물을 밝고 단순한 배경(눈, 모래)에 놓으면 통과율이 크게 오른다. 밝은 배경이 동물 밖의 글자 부분을 받쳐 주고, 동물 무늬가 글자 안쪽을 숨긴다.

장면 84개.

### 라운드 35 (2026-12-01, `configs/hidden/screen/round35.yaml`, KAIST·HELLO WORLD, seed 0–3, 통과한 동물 × 밝은 배경)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| dalmatians_linen (흰 시트 위 달마시안) | 4/4 | 3/4 | **통과** | |
| cows_beach (해변의 젖소) | 4/4 | 2–3/4 | **통과** | HELLO s2는 모래에 WORLD가 찍힘 |
| piglets_snow (눈 속 새끼 돼지) | 2/4 | 4/4 | **통과** | KAIST s1·s3은 몸에 찍힘 |
| huskies_snow_close (눈 속 허스키 강아지) | 2/4 | 2/4 | **통과(경계)** | |
| collies_snow (눈 속 보더콜리 강아지) | 3/4 | 1/4 | 탈락(경계) | HELLO WORLD 축소본이 흐림 |
| pintos_beach (해변의 얼룩무늬 말) | 1–2/4 | 2/4 | 탈락(경계) | 말 몸에 KAIST가 찍힘 |

장면 88개.

### 라운드 36 (2026-12-01, `configs/hidden/screen/round36.yaml`, KAIST·HELLO WORLD, seed 0–3, 통과한 동물 × 밝은 배경)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| dalmatians_rug (양털 러그 위 달마시안) | 4/4 | 2/4 | **통과(경계)** | |
| piglets_linen (흰 시트 위 새끼 돼지) | 4/4 | 2/4 | **통과(경계)** | |
| terriers_snow (눈 속 보스턴테리어) | 3/4 | 1/4 | 탈락(경계) | HELLO WORLD 축소본이 흐림 |
| calves_beach (해변 송아지) | 0–1/4 | 3/4 | 탈락(경계) | 송아지 몸에 KAIST가 찍힘 |
| foals_beach (해변 망아지) | 0/4 | 2/4 | 탈락 | 같음 |
| cats_snow (눈 속 턱시도 고양이) | 0–1/4 | 2/4 | 탈락 | 같음 |

배운 점: 몸집이 크고 무늬가 큰 덩어리인 동물(송아지, 망아지, 턱시도 고양이)은 큰 몸 위에 KAIST가 그대로 찍힌다. 작은 반점이 많은 동물(달마시안, 점박이 돼지)이 안정적이다. 같은 동물의 변형이 많아져 다음 라운드는 반점 동물의 새 종류를 찾는다.

장면 90개.

### 라운드 37 (2026-12-01, `configs/hidden/screen/round37.yaml`, KAIST·HELLO WORLD, seed 0–3, 새 반점 동물 × 밝은 배경)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| harlequin_puppies_linen (흰 시트 위 할리퀸 강아지) | 3/4 | 3/4 | **통과** | |
| harlequin_danes_snow (눈 속 할리퀸 강아지) | 2/4 | 3/4 | **통과(경계)** | s3은 목에 KAIST가 찍힘 |
| bunnies_snow (눈 속 점박이 토끼) | 0–1/4 | 3/4 | 탈락(경계) | 몸에 KAIST가 찍힘 |
| chickens_snow (눈 속 얼룩 닭) | 0–1/4 | 4/4 | 탈락(경계) | 같음 |
| ducks_snow (눈 위 흑백 오리) | 0–1/4 | 3–4/4 | 탈락 | 눈 위에 번진 KAIST |
| jacob_sheep_snow (눈 속 제이콥 양) | 1/4 | 2/4 | 탈락 | 뿔·몸에 KAIST가 찍힘 |

배운 점: HELLO WORLD(두 줄, 가는 획)는 대부분의 흑백 동물에서 숨지만, KAIST(한 줄, 굵은 획)는 작은 반점 개(달마시안·할리퀸)에서만 안정적으로 숨는다.

장면 92개.

### 라운드 38 (2026-12-02, `configs/hidden/screen/round38.yaml`, KAIST·HELLO WORLD, seed 0–3, 작은 반점 개·돼지 × 밝은 배경)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| harlequin_beach (해변의 할리퀸 강아지) | 4/4 | 4/4 | **통과** | 최상급 |
| dalmatians_daisies (데이지 밭의 달마시안) | 3/4 | 4/4 | **통과** | |
| harlequin_rug (양털 러그 위 할리퀸) | 4/4 | 3/4 | **통과** | |
| piglets_beach (해변의 점박이 새끼 돼지) | 3/4 | 3/4 | **통과** | |
| merle_aussie_linen (흰 시트 위 멀 강아지) | 2/4 | 3/4 | **통과(경계)** | s0·s1은 KAIST가 비침 |
| merle_aussie_snow (눈 속 멀 강아지) | 2/4 | 1–2/4 | 탈락(경계) | HELLO WORLD 축소본이 흐림 |

장면 97개.

### 라운드 39 (2026-12-02, `configs/hidden/screen/round39.yaml`, KAIST·HELLO WORLD, seed 0–3, 작은 반점 개·돼지 × 새 밝은 배경)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| dalmatians_frost (서리 위 달마시안) | 4/4 | 4/4 | **통과** | |
| dalmatians_petals (꽃잎 위 달마시안) | 4/4 | 4/4 | **통과** | |
| harlequin_pebbles (조약돌 위 할리퀸) | 4/4 | 4/4 | **통과** | |
| piglets_rug (양털 러그 위 점박이 돼지) | 4/4 | 4/4 | **통과** | |
| harlequin_daisies (데이지 밭 할리퀸) | 3/4 | 4/4 | **통과** | s2는 검은 덩어리가 큼 |
| piglets_frost (서리 위 점박이 돼지) | 3/4 | 3/4 | **통과** | |

배운 점: "작은 반점 동물 × 밝은 배경" 조합은 사실상 확정된 공식이다. 다만 새 통과가 거의 같은 장면의 변형이어서 목록의 다양성은 늘지 않는다. 다음 라운드는 같은 원리를 동물 아닌 물체에 적용한다.

장면 103개.

### 라운드 40 (2026-12-02, `configs/hidden/screen/round40.yaml`, KAIST·HELLO WORLD, seed 0–3, 반점 물체 × 밝은 배경)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| cowrie_shells_sand (모래 위 반점 조개) | 2–3/4 | 4/4 | **통과** | |
| jasper_stones_sand (모래 위 반점 돌) | 2/4 | 3–4/4 | **통과(경계)** | KAIST s3은 검은 띠 |
| quail_eggs_linen (흰 천 위 메추리알) | 2/4 | 3/4 | **통과(경계)** | |
| spotted_mushrooms_snow (눈 속 얼룩 버섯) | 1–2/4 | 2/4 | 탈락(경계) | 버섯대 사이 번진 글자 |
| spotted_beans_linen (흰 천 위 얼룩 콩) | 0–1/4 | 2/4 | 탈락 | 콩 위에 번진 글자 얼룩 |
| ink_feathers_snow (눈 위 반점 깃털) | 0/4 | 1/4 | 탈락 | 깃털 줄무늬가 글자 모양 |

배운 점: 반점 공식은 동물 아닌 물체(조개, 돌, 알)에도 어느 정도 통하지만, 동물보다 KAIST가 잘 드러난다. 매끈한 물체 표면에서는 번진 얼룩이 눈에 띈다.

장면 106개.

### 라운드 41 (2026-12-02, `configs/hidden/screen/round41.yaml`, KAIST·HELLO WORLD, seed 0–3, 반점 물체 × 밝은 배경)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| cowrie_shells_snow (눈 속 반점 조개) | 4/4 | 4/4 | **통과** | |
| quail_eggs_straw (짚 둥지 메추리알) | 3–4/4 | 4/4 | **통과** | |
| jasper_stones_linen (흰 천 위 반점 돌) | 3/4 | 4/4 | **통과** | |
| spotted_orchids (반점 난초) | 2/4 | 2/4 | **통과(경계)** | s0은 글자가 찍힘 |
| spotted_seashells_mix (섞인 무늬 조개) | 2/4 | 3–4/4 | **통과(경계)** | |
| guinea_fowl_feathers (뿔닭 깃털) | 0/4 | 1–2/4 | 탈락 | 깃털이 글자 모양으로 늘어섬 |

배운 점: 반점 물체 더미는 둥지·천처럼 결이 있는 바탕에서 더 잘 숨는다.

장면 111개.

### 라운드 42 (2026-12-02, `configs/hidden/screen/round42.yaml`, KAIST·HELLO WORLD, seed 0–3, 반점 물체·꽃 × 밝은 배경)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| cowrie_linen (흰 천 위 반점 조개) | 3/4 | 3/4 | **통과** | |
| speckled_pebbles_snow (눈 속 반점 조약돌) | 3/4 | 3/4 | **통과** | |
| white_alstroemeria (흰 알스트로메리아) | 2/4 | 2/4 | **통과(경계)** | |
| quail_eggs_snow (눈 속 메추리알) | 3/4 | 1–2/4 | 탈락(경계) | HELLO WORLD 번진 얼룩 |
| tiger_lilies_white (반점 백합) | 1–2/4 | 1/4 | 탈락 | 꽃잎 위 번진 글자 |
| speckled_ceramics (반점 도자기) | 0/4 | 0/4 | 탈락 | 매끈한 그릇 위에 글자가 그대로 |

배운 점: 매끈하고 큰 표면(도자기, 백합 꽃잎)은 번진 글자가 눈에 띈다. 작은 조각 더미가 계속 유리하다.

장면 114개.

### 라운드 43 (2026-12-02, `configs/hidden/screen/round43.yaml`, KAIST·HELLO WORLD, seed 0–3, 작은 반점 조각 더미)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| jasper_beads_snow (눈 속 반점 구슬) | 1–2/4 | 3/4 | 탈락(경계) | 구슬 뒤에 KAIST 그림자 |
| speckled_pebbles_linen (흰 천 위 반점 조약돌) | 1/4 | 2–3/4 | 탈락 | 번진 글자 |
| cowrie_straw (짚 위 반점 조개) | 0/4 | 2/4 | 탈락 | 조개 위에 KAIST가 그대로 |
| snail_shells_sand (모래 위 달팽이 껍데기) | 0/4 | 3/4 | 탈락 | 같음 |
| speckled_eggs_basket (바구니 속 반점 달걀) | 0/4 | 1–2/4 | 탈락 | s2·s3은 글자가 찍힘 |
| spotted_seeds_linen (흰 천 위 얼룩 씨앗) | 0/4 | 1–2/4 | 탈락 | 검은 씨앗이 글자 모양으로 모임 |

배운 점: 조각이 글자 획보다 작으면(씨앗, 구슬) 글자가 조각 위에 번진 얼룩으로 남는다. 라운드 40–42의 통과도 큰 조각(조개, 메추리알)이었다. 반점 물체 계열도 바닥이 보인다.

장면 114개(변화 없음).

### 라운드 44 (2026-12-02, `configs/hidden/screen/round44.yaml`, KAIST·HELLO WORLD, seed 0–3, 반점 동물 × 아직 안 쓴 밝은 바탕)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| harlequin_frost (서리 위 할리퀸) | 4/4 | 4/4 | **통과** | |
| dalmatians_pebbles (조약돌 위 달마시안) | 4/4 | 3/4 | **통과** | |
| dalmatians_straw (짚 위 달마시안) | 4/4 | 3/4 | **통과** | |
| piglets_pebbles (조약돌 위 새끼 돼지) | 4/4 | 3/4 | **통과** | |
| harlequin_petals (꽃잎 위 할리퀸) | 4/4 | 2/4 | **통과(경계)** | |
| piglets_petals (꽃잎 위 새끼 돼지) | 2–3/4 | 2/4 | **통과(경계)** | 축소본 점수가 낮은 편 |

장면 120개. 이 계열의 새 장면은 대부분 같은 동물의 배경 변형이다.

### 라운드 45 (2026-12-02, `configs/hidden/screen/round45.yaml`, KAIST·HELLO WORLD, seed 0–3, 반점 동물 × 결 있는 밝은 바탕)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| dalmatians_foam (파도 거품 속 달마시안) | 4/4 | 4/4 | **통과** | |
| dalmatians_tulips (흰 튤립 사이 달마시안) | 4/4 | 4/4 | **통과** | |
| harlequin_cotton (목화밭의 할리퀸) | 4/4 | 3–4/4 | **통과** | |
| dalmatians_duvet (흰 이불 위 달마시안) | 4/4 | 3/4 | **통과** | HELLO s0은 배경에 번진 글자 |
| harlequin_dunes (모래 언덕 위 할리퀸) | 3–4/4 | 3/4 | **통과** | HELLO s2는 모래에 구멍 글자 |
| piglets_cotton (목화밭의 새끼 돼지) | 4/4 | 3/4 | **통과** | |

장면 126개.

### 라운드 46 (2026-12-02, `configs/hidden/screen/round46.yaml`, KAIST·HELLO WORLD, seed 0–3)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| dalmatians_cotton (목화밭의 달마시안) | 4/4 | 4/4 | **통과** | |
| harlequin_duvet (흰 이불 위 할리퀸) | 4/4 | 4/4 | **통과** | |
| harlequin_foam (파도 거품 속 할리퀸) | 4/4 | 2–3/4 | **통과** | |
| harbor_seals_ice (얼음 위 점박이물범 새끼) | 4/4 | 2/4 | **통과(경계)** | 새 동물. HELLO s0·s1은 배경에 번진 글자 |
| piglets_tulips (튤립 사이 새끼 돼지) | 4/4 | 2/4 | **통과(경계)** | |
| piglets_dunes (모래 언덕 위 새끼 돼지) | 2–3/4 | 1/4 | 탈락(경계) | 빈 모래 위에 번진 글자, s2는 글자가 찍힘 |

배운 점: 동물이 글자 자리를 다 덮지 못하고 빈 바탕이 넓게 남으면 HELLO WORLD가 바탕에 번진다.

장면 131개.

### 라운드 47 (2026-12-02, `configs/hidden/screen/round47.yaml`, KAIST·HELLO WORLD, seed 0–3, 새 반점 동물)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| harlequin_tulips (튤립 사이 할리퀸) | 4/4 | 4/4 | **통과** | |
| seals_sand (모래 위 점박이물범 새끼) | 3/4 | 3/4 | **통과** | |
| seals_huddle_snow (눈 위에 모인 물범) | 1–2/4 | 4/4 | 탈락(경계) | 몸에 KAIST가 찍힘 |
| bengal_kittens_linen (흰 천 위 벵갈 새끼 고양이) | 0/4 | 4/4 | 탈락 | 몸에 KAIST가 또렷이 찍힘 |
| bengal_kittens_snow (눈 속 벵갈 새끼 고양이) | 0–1/4 | 3/4 | 탈락 | 같음 |
| cheetah_cubs_snow (서리 위 치타 새끼) | 0/4 | 3/4 | 탈락 | s0은 글자가 그대로 |

배운 점: 줄무늬·로제트 무늬(벵갈, 치타)는 KAIST가 찍힌다. 큼직한 불규칙 얼룩(달마시안, 할리퀸, 점박이 돼지, 물범)만 안정적이다.

장면 133개.

### 라운드 48 (2026-12-02, `configs/hidden/screen/round48.yaml`, KAIST·HELLO WORLD, seed 0–3, 물범·얼룩 동물 × 새 바탕)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| seals_frost (서리 위 물범) | 3/4 | 3/4 | **통과** | |
| seals_foam (파도 거품 속 물범) | 3/4 | 2–3/4 | **통과** | |
| seals_pebbles (조약돌 위 물범) | 2–3/4 | 3/4 | **통과** | |
| harlequin_straw (짚 위 할리퀸) | 2/4 | 3/4 | **통과(경계)** | s1·s2는 KAIST가 몸에 찍힘 |
| piglets_duvet (흰 이불 위 새끼 돼지) | 3–4/4 | 1–2/4 | 탈락(경계) | HELLO WORLD 축소본이 흐림 |
| piglets_foam (파도 거품 속 새끼 돼지) | 1/4 | 3/4 | 탈락 | KAIST가 비침 |

장면 137개.

### 라운드 49 (2026-12-02, `configs/hidden/screen/round49.yaml`, KAIST·HELLO WORLD, seed 0–3, 물범 × 밝은 바탕)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| leopard_seal_ice (눈 위 회색물범) | 3/4 | 4/4 | **통과** | |
| seals_petals (꽃잎 위 물범) | 2–3/4 | 4/4 | **통과** | |
| seals_cotton (목화밭 물범) | 2–3/4 | 3/4 | **통과** | |
| seals_daisies (데이지 밭 물범) | 2/4 | 3/4 | **통과(경계)** | |
| seals_linen (흰 천 위 물범) | 2/4 | 3/4 | **통과(경계)** | |
| seals_tulips (튤립 사이 물범) | 1/4 | 4/4 | 탈락(경계) | 몸에 KAIST가 찍힘 |

장면 142개. 물범 변형도 많아져 다음 라운드는 새 반점 동물을 찾는다.

### 라운드 50 (2026-12-02, `configs/hidden/screen/round50.yaml`, KAIST·HELLO WORLD, seed 0–3, 새 반점 동물)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| gull_chicks_pebbles (조약돌 위 갈매기 새끼) | 3/4 | 1–2/4 | 탈락(경계) | 배경에 HELLO 얼룩 |
| snowy_owls_snow (흰올빼미) | 0–1/4 | 1/4 | 탈락 | 배경 하늘에 번진 글자 |
| snowy_owl_chicks (흰올빼미 새끼) | 0/4 | 1–2/4 | 탈락 | 몸에 글자가 찍힘 |
| piebald_fawns_snow (얼룩 사슴 새끼) | 1/4 | 1/4 | 탈락 | 같음 |
| spotted_puffers_sand (점박이 복어) | 0/4 | 1/4 | 탈락 | 같음 |
| leopard_geckos_linen (반점 도마뱀붙이) | 0/4 | 1/4 | 탈락 | 같음 |

배운 점: 안정적인 동물은 여전히 달마시안·할리퀸·점박이 돼지·물범 넷뿐이다. 몸이 작거나 화면에 듬성하게 놓이면 바탕에 글자가 번진다.

장면 142개(변화 없음).

### 라운드 51 (2026-12-02, `configs/hidden/screen/round51.yaml`, KAIST·HELLO WORLD, seed 0–3, 안정적인 네 동물 × 새 바탕)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| harlequin_linen_close (화면을 채운 할리퀸 무더기) | 4/4 | 4/4 | **통과** | |
| dalmatians_dunes (모래 언덕 위 달마시안) | 4/4 | 3/4 | **통과** | |
| grey_seals_pebbles (조약돌 위 회색물범) | 2–3/4 | 3/4 | **통과** | |
| seals_duvet (흰 이불 위 물범) | 2/4 | 2/4 | **통과(경계)** | |
| seals_rug (양털 러그 위 물범) | 2/4 | 2/4 | **통과(경계)** | |
| seals_straw (짚 위 물범) | 2/4 | 3/4 | **통과(경계)** | s2는 몸에 KAIST |

장면 148개.

### 라운드 52 (2026-12-02, `configs/hidden/screen/round52.yaml`, KAIST·HELLO WORLD, seed 0–3, "화면을 채운 무더기")

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| dalmatians_pile (달마시안 무더기) | 4/4 | 4/4 | **통과** | |
| harlequin_pile_snow (눈 속 할리퀸 무더기) | 4/4 | 4/4 | **통과** | |
| piglets_pile (새끼 돼지 무더기) | 4/4 | 3/4 | **통과** | |
| seals_pile (물범 무더기) | 3/4 | 4/4 | **통과** | |
| grey_seals_sand (모래 위 회색물범) | 1–2/4 | 3/4 | 탈락(경계) | s3은 KAIST가 찍힘 |
| grey_seals_foam (파도 거품 속 회색물범) | 1/4 | 3/4 | 탈락 | 몸에 KAIST |

배운 점: "a pile of ... filling the frame" 구도는 네 동물 모두에서 가장 안정적이다.

장면 152개.

### 라운드 53 (2026-12-02, `configs/hidden/screen/round53.yaml`, KAIST·HELLO WORLD, seed 0–3, 무더기 × 다른 바탕)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| harlequin_pile_straw (짚 위 할리퀸 무더기) | 4/4 | 4/4 | **통과** | |
| dalmatians_pile_snow (눈 속 달마시안 무더기) | 3/4 | 4/4 | **통과** | |
| dalmatians_pile_daisies (데이지 밭 달마시안 무더기) | 2–3/4 | 3/4 | **통과** | |
| piglets_pile_straw (짚 위 새끼 돼지 무더기) | 2/4 | 4/4 | **통과(경계)** | |
| seals_pile_pebbles (조약돌 위 물범 무더기) | 2/4 | 4/4 | **통과(경계)** | |
| seals_pile_sand (모래 위 물범 무더기) | 2/4 | 3/4 | **통과(경계)** | |

장면 158개.

### 라운드 54 (2026-12-02, `configs/hidden/screen/round54.yaml`, KAIST·HELLO WORLD, seed 0–3, 무더기 × 남은 바탕)

| 장면 | KAIST | HELLO WORLD | 결과 | 메모 |
|---|---|---|---|---|
| harlequin_pile_sand (모래 위 할리퀸 무더기) | 4/4 | 4/4 | **통과** | |
| dalmatians_pile_sand (모래 위 달마시안 무더기) | 4/4 | 3/4 | **통과** | |
| dalmatians_pile_straw (짚 위 달마시안 무더기) | 3/4 | 4/4 | **통과** | |
| harlequin_pile_daisies (데이지 밭 할리퀸 무더기) | 3/4 | 3–4/4 | **통과** | |
| piglets_pile_snow (눈 속 새끼 돼지 무더기) | 3/4 | 4/4 | **통과** | |
| seals_pile_linen (흰 천 위 물범 무더기) | 1–2/4 | 3/4 | 탈락(경계) | 몸에 KAIST |

장면 163개.

### 라운드 55 (2026-12-02, `configs/hidden/screen/round55.yaml`, KAIST·HELLO WORLD, seed 0–3, 무더기 × 꽃잎·서리·데이지·모래)

| 장면 | KAIST | HELLO WORLD | 결과 |
|---|---|---|---|
| dalmatians_pile_petals (꽃잎 위 달마시안 무더기) | 4/4 | 3/4 | **통과** |
| harlequin_pile_frost (서리 위 할리퀸 무더기) | 4/4 | 3/4 | **통과** |
| piglets_pile_sand (모래 위 새끼 돼지 무더기) | 4/4 | 3/4 | **통과** |
| dalmatians_pile_frost (서리 위 달마시안 무더기) | 3/4 | 4/4 | **통과** |
| harlequin_pile_petals (꽃잎 위 할리퀸 무더기) | 3/4 | 3/4 | **통과** |
| piglets_pile_daisies (데이지 밭 새끼 돼지 무더기) | 4/4 | 2/4 | **통과(경계)** |

장면 169개. 무더기 구도는 라운드 52–55에서 22개 중 21개 통과.

### 라운드 56 (2026-12-02, `configs/hidden/screen/round56.yaml`, KAIST·HELLO WORLD, seed 0–3, 무더기 × 튤립·목화·거품·조약돌)

| 장면 | KAIST | HELLO WORLD | 결과 |
|---|---|---|---|
| dalmatians_pile_foam (거품 속 달마시안 무더기) | 4/4 | 4/4 | **통과** |
| dalmatians_pile_tulips (튤립 사이 달마시안 무더기) | 4/4 | 4/4 | **통과** |
| harlequin_pile_pebbles (조약돌 위 할리퀸 무더기) | 4/4 | 4/4 | **통과** |
| piglets_pile_pebbles (조약돌 위 새끼 돼지 무더기) | 4/4 | 4/4 | **통과** |
| harlequin_pile_cotton (목화 위 할리퀸 무더기) | 3/4 | 3/4 | **통과** |
| piglets_pile_cotton (목화 위 새끼 돼지 무더기) | 4/4 | 2/4 | **통과(경계)** |

장면 175개. 무더기 구도는 28개 중 27개 통과. 달마시안·할리퀸·새끼 돼지 × 밝은 바탕 조합은 거의 다 시험했다.

### 라운드 57 (2026-12-02, `configs/hidden/screen/round57.yaml`, KAIST·HELLO WORLD, seed 0–3, 물범 무더기 × 바탕)

| 장면 | KAIST | HELLO WORLD | 결과 |
|---|---|---|---|
| seals_pile_frost (서리 위 물범 무더기) | 4/4 | 4/4 | **통과** |
| seals_pile_petals (꽃잎 위 물범 무더기) | 4/4 | 4/4 | **통과** |
| seals_pile_straw (짚 위 물범 무더기) | 4/4 | 4/4 | **통과** |
| seals_pile_foam (거품 속 물범 무더기) | 4/4 | 3/4 | **통과** |
| seals_pile_cotton (목화 위 물범 무더기) | 3/4 | 3/4 | **통과** |
| seals_pile_daisies (데이지 밭 물범 무더기) | 1/4 | 2–3/4 | 탈락 | 

장면 180개.

### 요약 (라운드 31–57) 및 루프 종료

라운드 31–57에서 장면 79 → 180개. 핵심 공식은 "작은 불규칙 반점 동물(달마시안, 할리퀸 그레이트데인, 점박이 새끼 돼지, 점박이물범)을 밝은 단순 바탕(눈, 모래, 흰 천, 꽃, 짚, 조약돌, 서리, 거품)에 놓고, 가능하면 무더기로 화면을 채운다"이다. 무더기 구도는 34개 중 32개 통과. 새 동물·물체·풍경은 대부분 실패(줄무늬·로제트 무늬, 매끈한 큰 표면, 듬성한 배치, 큰 건물·물 덩어리). 네 동물 × 바탕 조합을 거의 다 시험해 새 장면이 서로 비슷한 변형뿐이므로 루프를 멈춘다. 팀 선택 시 동물×바탕별 한두 개만 남기기를 권한다.

### 요약 (라운드 0–30)

시험 약 220개, 통과 73개 + 처음 4개 = 장면 77개(`configs/hidden/hide_text.yaml`, 전부 팀 승인 대기). 잘 되는 계열: 눈·안개 속 흩어진 지붕과 기둥(라운드 1–11), 위에서 본 자연 근접(15–17), 밝고 어두운 조각 더미(18–20), 크고 불규칙한 얼룩 무늬 동물 더미(21–28). 안 되는 계열: 큰 단일 건물·물, 규칙적 무늬, 검은 바탕이 드러나는 듬성한 배치, 실내.

### 라운드 58 (2026-12-02): 다른 단어 "Claude" 한 장 시험

| 장면 | 단어 | seed | 결과 | 메모 |
|---|---|---|---|---|
| seals_pile_frost | Claude | 0 | 통과(1장) | 원본은 물범 두 마리로만 보임. 48px에서 Claude가 읽히나 소문자 l·a가 붙어 KAIST보다 덜 또렷함. CLIP read 1.00 |

배운 점: 대소문자 섞인 단어도 같은 설정으로 숨길 수 있다. 소문자 획이 가늘어 축소본 가독성이 먼저 떨어진다.
