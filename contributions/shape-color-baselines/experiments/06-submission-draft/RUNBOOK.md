# E06 · 《열쇠를 돌리면》 포스터와 write-up 제작 인계

2026-11-19 KST · Team 07 · Astra xhigh 판단 / 다음 Sol high 실행

**E04의 조각과 영상을 제출 초안의 기준본으로 고정한다.** E05는 빈 폴더에서 소스와 고정 체크포인트로 작품·비교 경로를 모두 재실행했다. 로컬 RTX 4080에서 원본 16장과 편집 12장의 RGB, 선택된 OBJ, 세 스틸, MP4와 디코딩한 192프레임이 기존 결과와 일치했다. 포스터 원고·그림 선정과 write-up PDF까지 지금 진행한다. 실제 KCLOUD 확인, 저자란, 공식 포스터 양식은 각각 해당 항목을 최종화할 때 반영한다. 3명 응답은 팀 내부의 작품 검토 자료이고 사용자가 수집한다. [E05 결과](../../runs/e05-release-check/RESULT.md) · [작품 대조](../../runs/e05-release-check/local-replay-20261119-175625/comparison-artwork.json) · [편집 대조](../../runs/e05-release-check/local-replay-20261119-175625/comparison-feedback.json)

## 1. 포스터에서 관객이 볼 것

영문 제목은 **A Quarter Turn**, 한국어 병기는 **열쇠를 돌리면**이다. 아래는 공식 양식에 옮길 영문 원고다. 창의성은 열쇠를 돌리는 동작과 새가 풀려나는 결말이 맞물리는 데서, 기술은 그 두 형상이 같은 물체의 그림자라는 사실과 그것을 확인한 실험에서 드러나게 한다. 첫눈에 본체와 벽을 함께 볼 수 있는 끝점 두 장을 우선한다.

| 공식 양식에 넣을 내용 | 사용할 결과와 영문 문구 |
| --- | --- |
| 작품 소개 | “A quarter turn is enough to unlock a door. Here, turning the key releases a bird in shadow.” |
| 대표 그림 | 0°와 90° 무자막 스틸을 같은 크기로 크게 배치한다. 각 그림에 왼쪽 청록색 조각과 오른쪽 벽 그림자가 모두 남도록 원본 16:9를 사용한다. 캡션은 “0° · Key”와 “90° · Bird”. 공간이 있으면 45°는 작은 전환 컷으로 넣고 “45° · Mid-turn”으로 표기한다. |
| 방법 | “SDXL generated the key and bird silhouettes. We intersected their back-projections, kept the largest connected component, and rotated the resulting mesh under a fixed light.” |
| 두 그림자의 증거 | “At 0° and 90°, the rendered shadows overlap their target masks with IoU scores of 0.9664 and 0.9788. Hiding the sculpture removes both shadows.” 공간이 좁으면 이 문장과 두 끝점이 우선이다. |
| 선정 기록 | “Sixteen generated images yielded 64 possible pairings. We evaluated 20 geometrically. Two matched both target silhouettes and preserved the opening in the key’s bow. We used key seed 7012 and bird seed 7023.” |

대표 그림에는 [0° 원본](../../runs/e04-final-render/still-000.png) · [90° 원본](../../runs/e04-final-render/still-090.png) · [45° 원본](../../runs/e04-final-render/still-045.png)을 사용한다. 세 컷 축소 비교판은 편집자가 순서를 확인하는 용도다. 그림 위의 물체·그림자·구멍은 원본 픽셀을 유지하고 캡션은 양식의 텍스트 칸에 둔다. [세 컷 미리보기](../../runs/e04-final-render/comparison.png) · [8초 영상](../../runs/e04-final-render/quarter-turn.mp4)

## 2. 영문 write-up 본문 4쪽

| 쪽 | 답할 질문 | 넣을 그림·표와 논지 |
| --- | --- | --- |
| **1 · The artwork** | 왜 열쇠이고 왜 90°인가? | 제목과 실제 팀원 이름·학번, 0°·90°와 작은 45° 컷. 첫 2초는 열쇠, 가운데 4초는 한 번의 연속 회전, 마지막 2초는 새다. 잠금을 여는 몸짓이 마지막에 비행의 형상을 드러낸다. 따뜻한 벽, 청록색 본체, 고정 카메라 덕분에 화면 양쪽에서 원인과 결과를 함께 볼 수 있다. |
| **2 · From two generated silhouettes to one sculpture** | 생성 모델과 기하가 각각 무엇을 결정했나? | 최초 프롬프트의 원본 열쇠 7012와 새 7023을 함께 싣고 시드를 적는다. SDXL base 1.0, fp16, 1024², DDIM 24, CFG 6.5, η=0. 두 프롬프트 설정마다 열쇠 7011–7014와 새 7021–7024를 사용해 8+8장. 이진 마스크 정규화 → 직교 역투영 교집합 → 최대 6-연결 성분 → 노출 면을 OBJ로 내보낸다. 기준각 두 IoU ≥0.95와 열쇠 손잡이 구멍 보존으로 선별했다. 아래의 동일 예산 비교와 전체 선별 결과를 짧은 표로 쓴다. |
| **3 · What survives the turn?** | 원래 목표를 보존하는가? 각도가 달라져도 유지되는가? | 표 A에 최종 렌더의 0°, +9°, 81°, 90°를 넣는다. 표 B에는 일반 img2img와 재투영 img2img 6쌍의 형상 보존 통과 수와 열쇠 주변 최저 IoU 범위를 넣는다. 그림자를 두껍게 만든 재투영 입력이 손잡이의 빈 공간을 좁힌 관찰을 한 문장으로 쓴다. 끝점 통과 두 후보는 같은 새를 공유했고 carving의 주변각 개선 기준까지 통과한 후보는 0개였다. |
| **4 · Verification and reproduction** | 이 그림자를 무엇으로 검증했고, 독자는 어떻게 다시 만들 수 있나? | 0°의 조각 있음/없음 대조 두 컷, 10각 검증, 로컬 환경과 실행 순서, 주요 출력 경로를 싣는다. 팀의 프롬프트·시드, 외부 데이터/메시 사용 여부, AI의 텍스트 프롬프트 브레인스토밍·코딩 보조 사용을 밝힌다. 응답이 도착하면 여기서 대상별 실제 인원수를 한 문장으로 보고한다. 미수집이면 관객 인식 결과는 생략한다. |

**2쪽의 같은 예산 비교.** 최초 SDXL 원본 8장만 두고 같은 인덱스로 묶은 4쌍은 끝점 통과 0개였다. 바로 그 8장의 열쇠와 새를 교차해 얻은 16개 조합에서 6개를 기하 평가했고 1개가 통과했다. 이때 추가 생성은 0회다. 재시도 원본까지 합친 16장의 전체 결과는 8×8=64개 조합, 입력 통과 열쇠 5장·새 4장, 기하 평가 20개, 끝점 통과 2개다. 두 통과 쌍 중 최초 프롬프트끼리의 쌍을 우선해 7012/7023을 골랐다. 64는 조합 수, 28은 작품과 편집 실험을 합친 SDXL 출력 수다. E05의 검증 재실행은 새 후보 탐색 예산에서 분리한다. [원본별 기록](../../runs/e02-shadow-matching/sources.csv) · [쌍별 기록](../../runs/e02-shadow-matching/pairs.csv) · [선택 코드](../02-shadow-matching/diagnose.py)

**3쪽의 확정 수치.** IoU는 렌더 그림자와 해당 대상의 원래 이진 목표 마스크 교집합을 합집합으로 나눈 값이다. 관객이 정답을 맞힐 확률은 별도 관찰이다.

| 표 A · 장면 각도 | 목표 | 벽 그림자 IoU | 관찰 |
| --- | --- | ---: | --- |
| 0° | 열쇠 | 0.9664 | 손잡이 구멍 유지 |
| +9° | 열쇠 | 0.4886 | 목표 윤곽 밖에 그림자 602픽셀(FP), 구멍 검사 미통과 |
| 81° | 새 | 0.7721 | 새 주변 네 검사각 중 최저 |
| 90° | 새 | 0.9788 | 목표 윤곽 밖 픽셀 0 |

| 표 B · 편집 입력 | 형상 보존 통과 | 열쇠 주변 최저 IoU, 6개 시드의 범위 |
| --- | ---: | ---: |
| 원래 열쇠 마스크 | 6/6 | 0.4865–0.4897 |
| −6°·+6° 그림자의 평균 | 0/6 | 0.4002–0.4368 |

각 편집은 같은 새, 같은 열쇠 프롬프트, 같은 시드 7301–7306, strength 0.40, 이미지당 실제 9스텝을 썼다. 두 조건 모두 **편집 전 목표**에 채점했다. 형상 보존 조건은 열쇠 구멍 유지, 열쇠 정면 IoU의 E02 대비 손실 ≤0.05, 새 정면 ≥0.95, 새 주변 최저의 E02 대비 손실 ≤0.02다. 주변 최저는 끝점으로부터 ±3°·±9°에서 계산했다. 사전 기준상 재투영 승리는 0/6이었다. 결론 문구는 “For this key–bird pair, conditioning on the averaged shadows thickened the key and reduced off-axis overlap in all six paired trials. We retained the unedited sculpture.” [렌더 각도표](../../runs/e04-final-render/angles.csv) · [편집별 수치](../../runs/e03-key-feedback/evaluation/samples.csv) · [짝지은 판정](../../runs/e03-key-feedback/evaluation/pairs.csv) · [비교 이미지](../../runs/e03-key-feedback/evaluation/comparison.png)

**4쪽의 검증 문구.** “At ten sampled angles, wall occlusion from the rendered mesh agreed pixel for pixel with an independent mesh projection on a 193 × 129 grid. Removing the mesh removed its shadow.” 10각 일치는 두 투영 구현 사이의 차이 0픽셀을 뜻한다. 그림자와 원래 SDXL 목표 사이의 차이는 표 A에 있다. 재현 문구는 “A clean replay on one local RTX 4080 reproduced all 28 generated images and all 192 decoded video frames. Execution on the course KCLOUD vGPU remains unverified.” [각도표](../../runs/e04-final-render/angles.csv) · [빈 장면 대조 수치](../../runs/e04-final-render/verification.json) · [대조 환경](../../runs/e05-release-check/local-replay-20261119-175625/environment-artwork.json)

**참고문헌.** 본문 다음 쪽부터 배치한다. 관련연구 단락은 두 방향의 그림자를 만드는 선행 작업을 인용하고, 이 팀의 작업은 SDXL 원본의 고정 예산 선별, 연결된 단일 조각, 실제 렌더의 차폐 검증, 짝지은 편집 비교라고 설명한다. SDXL 논문·정확한 체크포인트 리비전, DDIM, img2img 관련 SDEdit, 실제 사용 라이브러리와 FFmpeg/libx264의 버전·공식 출처를 확인한다. 설치 목록과 실사용 코드를 대조해 모델 로더·스케줄러, PyTorch, NumPy, SciPy, Pillow 등 사용한 자원을 기록한다. 데이터 문구는 “The team used its own prompts, seeds, and pipeline-generated masks. No external dataset or mesh was used.” [Shadow Art](https://doi.org/10.1145/1618452.1618502) · [Neural Shadow Art](https://arxiv.org/abs/2411.19161) · [Tex-Shadow](https://bumsookim00.com/Tex-Shadow/) · [SDXL](https://arxiv.org/abs/2307.01952) · [체크포인트](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b) · [DDIM](https://arxiv.org/abs/2010.02502) · [SDEdit](https://arxiv.org/abs/2108.01073) · [프로젝트 출처](../../SOURCES.md)

## 3. 그림·표 원본과 재현 순서

경로는 `CreativeGen-Challenge` 또는 소스 ZIP을 푼 폴더 기준이다. 아래 표를 두 문서의 그림·표 제작 목록으로 사용한다. 숫자나 그림을 바꾸면 실제 쓴 파일과 재현 명령을 제작 결과에 함께 적는다.

| 용도 | 입력 파일 | 새 폴더에서 만드는 단계 |
| --- | --- | --- |
| 포스터, 본문 1쪽 | [0°](../../runs/e04-final-render/still-000.png), [45°](../../runs/e04-final-render/still-045.png), [90°](../../runs/e04-final-render/still-090.png) | `artwork` → E04 |
| 본문 2쪽 원본과 선별 | [열쇠 7012](../../runs/e01/raw/key-7012.png), [새 7023](../../runs/e01/raw/bird-7023.png), [선별표](../../runs/e02-shadow-matching/pairs.csv), [요약](../../runs/e02-shadow-matching/summary.json) | `artwork` → E01, E02 |
| 본문 3쪽 표 A와 B | [벽 그림자 IoU](../../runs/e04-final-render/angles.csv), [6쌍의 두 조건](../../runs/e03-key-feedback/evaluation/samples.csv), [판정](../../runs/e03-key-feedback/evaluation/decision.json) | `artwork` → E04, `feedback` → E03 |
| 본문 4쪽 그림과 수치 | [동일 카메라 0°](../../runs/e04-final-render/control-mesh-000.png), [물체를 숨긴 장면](../../runs/e04-final-render/control-empty.png), [차폐 대조](../../runs/e04-final-render/verification.json), [로컬 재현 기록](../../runs/e05-release-check/RESULT.md) | `artwork` → E04, 두 대조 JSON과 환경 기록 |

11월 19일에 이 인계서가 가리키는 E01–E04의 PNG·CSV·JSON·MP4 18개를 E05의 깨끗한 로컬 재실행본과 바이트 단위로 대조해 모두 일치함을 확인했다. 2쪽의 동일 예산 비교와 3쪽의 두 표도 각 CSV에서 다시 집계했다.

4쪽에는 빈 디렉터리에 [검증한 소스 ZIP](../../runs/e05-release-check/kcloud-source.zip)을 푸는 단계부터 적는다. Python 3.12, 잠긴 패키지 버전, FFmpeg/ffprobe와 libx264, 실행 간 같은 SDXL 캐시 및 리비전을 사용한다. 아래 명령은 압축을 푼 루트에서 순서대로 실행한다. 첫 명령이 0으로 끝나면 이어서 둘째 명령을 실행한다. 설치·캐시·Linux 명령 전문은 [E05 실행서](../05-release-check/RUNBOOK.md)에 있다.

```bash
python experiments/05-release-check/replay.py artwork
python experiments/05-release-check/replay.py feedback
```

각 단계의 `comparison-artwork.json`, `comparison-feedback.json`에서 `different_fields`가 빈 목록이면 보관한 수치와 일치한다. 2는 비교 차이, 그 밖의 오류는 중단으로 기록한다. 제출용 코드·데이터 묶음에는 설치·실행 설명, 원본 프롬프트와 재시도 설정, 편집 조건, 사용한 팀 제작 입력과 출처, 이 표의 출력 경로를 포함한다. E05 ZIP은 소스 전용 재현 코어다. 생성 중간물을 예시로 동봉할 경우 깨끗한 재현 경로와 별도 폴더에 둔다. [공식 입력 규정](https://generative-models.kaist.ac.kr/creativegen/#4-data-and-inputs) · [공식 재현 요건](https://generative-models.kaist.ac.kr/creativegen/#5-outputs-and-reproducibility)

## 4. 다음 Sol의 완료 지점

- [ ] **바로 제작한다.** `runs/e06-submission-draft/`에 영문 포스터 원고 `poster-content.md`, 편집 가능한 write-up 원본과 `Team_07_writeup_DRAFT.pdf`를 만든다. 공식 템플릿이 확보되면 그 양식으로 편집 가능한 포스터와 `Team_07_poster_DRAFT.pdf`까지 만든다. 11월 19일 공식 링크는 404, 공개 수업 Slack의 템플릿 문의에는 답글이 없었다. 미확보 시 원고·원본 스틸 경로·캡션까지 확정해 두고 KLMS 수업 자료나 팀이 받은 원본을 확인한다. 공식 자료에서 확인한 팀원 영문 이름과 학번을 write-up에 넣고, 미확인 동안에는 초안 저자란에만 표시한다. [공식 제출 형식](https://generative-models.kaist.ac.kr/creativegen/#what-to-submit) · [템플릿 문의](https://kaist-aic313-f26.slack.com/archives/C0BP8MSPCRF/p1794205230515609)
- [ ] **인식 응답은 사용자가 수집한다.** [응답표](../../runs/e05-release-check/responses.csv) 6행이 채워지면 [사전 채점 기준](../05-release-check/RUNBOOK.md)으로 열쇠·새 각각의 분자/3을 계산한다. 두 대상 모두 ≥2/3이면 “After a two-second exposure, K of 3 viewers named the key and B of 3 named the bird.”의 K·B에 실제 수를 넣는다. 한 대상이라도 미달이면 실제 수와 혼동된 첫 답을 기록해 Astra에서 작품·제시 크기를 검토한다. 부분 응답은 진행 기록으로 보관한다. 이 팀 검토의 상태는 수업 필수 제출물과 별개다.
- [ ] **KCLOUD 결과만 별도로 갱신한다.** 공식 요건은 제출 코드로 단일 20 GB KCLOUD vGPU에서 포스터·write-up의 모든 출력을 재현할 수 있어야 한다는 것이다. 수업 페이지의 제출물 목록에는 VM 실행 로그 첨부가 별도로 명시되어 있지 않다. 현재 근거는 로컬 일치까지다. VM 접근이 확보되면 E05의 빈 폴더 절차로 `artwork`와 `feedback`을 모두 돌린 뒤 장치·로그·출력별 대조 결과를 보고 재현 문구를 교체한다. 차이가 나면 최초로 달라진 원본 RGB, 마스크, OBJ, 그림, 프레임 순으로 좁힌다. 저장 OBJ만 재렌더한 경우도 그 범위를 적는다. 마감까지 VM을 확인하지 못하면 확인 범위와 과제의 재현성 위험을 팀에 전달해 제출을 판단하게 한다. [공식 규정](https://generative-models.kaist.ac.kr/creativegen/#5-outputs-and-reproducibility) · [E05 차이 진단](../05-release-check/RUNBOOK.md)
- [ ] **실제 PDF를 검수하고 Astra에 인계한다.** 두 끝점의 본체·그림자·손잡이 구멍이 발표 화면 축소본에서도 보이는지, 수치·시드·각도와 표 A/B 분모가 맞는지 확인한다. PDF를 페이지별로 렌더해 여백·잘림·폰트와 캡션을 확인하고 각 파일 크기를 10 MB 이하로 맞춘다. write-up은 본문 A4 최대 4쪽, 그 뒤는 참고문헌만 허용한다. `runs/e06-submission-draft/RESULT.md`에 원본/초안 링크, 실제 검수 결과, 남은 항목을 적고 다음 Astra에서 멈춘다. 최종 파일명은 `Team_07_poster.pdf`, `Team_07_writeup.pdf`이며 KLMS 제출에는 코드·데이터도 필요하다. 마감은 **12월 5일 23:59 KST**다. [공식 제출 안내](https://generative-models.kaist.ac.kr/creativegen/#what-to-submit)
