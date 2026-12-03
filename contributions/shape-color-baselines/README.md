# CreativeGen Challenge 자료 인계

**팀원용 시작점** · 현재 형태 착시와 색 착시 기준 시안, 재실행 명령, SDXL 학습 코드 위치는 [팀원 인계서](TEAM_HANDOFF.md)에 있다.

2026년 11월 18일 KST 확인. AIC313/CS378 Fall 2026 **Team 07**의 CreativeGen 준비 자료다. Astra xhigh의 후보 비교와 추천안은 [프로젝트 계획](PROJECT_PLAN.md)에, Sol high의 실행 순서와 판정 기준은 [첫 실험 인계서](experiments/01-shadow-pilot/RUNBOOK.md)에 있다. [출처와 기술 자료](SOURCES.md)에 공식 링크, Slack 원문, 권장 논문 20편, FastGen 인계 위치를 모았다.

## 일정과 제출

| 일정 | Team 07에 해당하는 사항 |
| --- | --- |
| **12월 5일 토요일 23:59 KST** | KLMS 제출 마감. 지각 허용일 없음 |
| **12월 7일 월요일 10:30–11:45 KST** | 홀수 팀 온라인 발표. Team 07은 1분 발표, 세션 동안 대기, 토론은 영어 |
| **12월 9일 수요일 10:30–11:45 KST** | 짝수 팀 온라인 발표. Team 07도 참석 |

FastGen과 동일한 팀으로 진행하며 두 세션 전체에 카메라와 마이크를 켜고 참석한다. 발표 자료는 포스터, 영상, 슬라이드, 데모 등에서 선택할 수 있다. [공식 일정과 발표 안내](https://generative-models.kaist.ac.kr/creativegen/#presentation-sessions)

| 제출물 | 형식과 내용 |
| --- | --- |
| 포스터 | `Team_07_poster.pdf`, 10 MB 이하, 공식 템플릿 필수 |
| 소스 코드와 데이터 | 포스터와 write-up에 들어간 모든 결과를 단일 20 GB KCLOUD GPU에서 추론으로 재현. 직접 만든 프롬프트, 스케치, 마스크, 메시 등 사용 입력을 포함 |
| Write-up | `Team_07_writeup.pdf`, A4 최대 4쪽(참고문헌 제외), 10 MB 이하. 제목, 팀원 이름과 학번, 결과물 소개, 기술·예술적 설명, 재현 절차, 입력 및 결과 선정 기록, 사용한 코드·체크포인트·데이터·논문 출처를 포함. 템플릿은 선택 |

채점은 기술적 참신함과 난이도를 보는 **Technology**, 독창성과 예술적 가치를 보는 **Creativity** 두 항목이다. 교수·조교·동료가 각 항목에 1–5점 정수를 부여하고, 평가자별 점수를 정규화한 뒤 항목별 평균을 계산한다. 과목 성적에서 CreativeGen 비중은 20%다. [평가 방식](https://generative-models.kaist.ac.kr/creativegen/#evaluation), [성적 비중 공지](https://kaist-aic313-f26.slack.com/archives/C0BP6N34JRG/p1793881649275479)

지각, 세 제출물 중 하나라도 누락, 결과 재현 실패, 출처 누락, 규정 위반은 0점 사유다. 포스터를 제시간에 제출하지 않으면 발표 자격과 동료 평가 점수를 잃는다. 형식 위반과 출처 외 write-up 필수 항목 누락은 항목별 10% 감점이다. 불참 및 카메라·마이크 미사용은 각각 세션별 20%, 발표 세션 대기 불이행은 20% 감점이다. [제출 형식](https://generative-models.kaist.ac.kr/creativegen/#what-to-submit), [감점 규정](https://generative-models.kaist.ac.kr/creativegen/#grading)

## 모델과 입력 규정

- 사전학습 생성 가중치는 `stabilityai/stable-diffusion-xl-base-1.0`과 `Manojb/stable-diffusion-2-base` 두 체크포인트가 허용된다. 팀이 직접 학습한 LoRA·ControlNet과 허용 베이스의 파인튜닝은 가능하다. SDXL refiner, SDXL-Turbo, FLUX, 외부 LoRA·ControlNet·IP-Adapter, Marigold·TripoSR·Real-ESRGAN 등 사전학습 생성 모델과 상용 생성 서비스는 금지된다. 고전적 보간이나 허용 모델을 기반으로 직접 구현한 업스케일링은 가능하다. [모델 규정](https://generative-models.kaist.ac.kr/creativegen/#1-generative-models), [공식 FAQ](https://generative-models.kaist.ac.kr/creativegen/#faq)
- CLIP, ImageReward, PickScore, SAM, Depth Anything 같은 비생성 모델은 guidance, reward, verification에 사용할 수 있다. Open-weight VLM의 검증 출력은 점수로 한정한다. AI 코딩 보조와 텍스트 프롬프트 브레인스토밍은 허용되며 프롬프트 용도는 write-up에 공개한다. LLM/VLM으로 이미지·레이아웃·메시 등의 시각적·공간적 콘텐츠를 만들거나 파이프라인 내부에서 상용 LLM/VLM API를 호출하는 것은 금지된다. 수업의 AI 코딩 정책은 인터넷이나 타인의 코드 직접 복사를 금지한다. [비생성 모델과 LLM/VLM 규정](https://generative-models.kaist.ac.kr/creativegen/#2-non-generative-models), [AI 코딩 정책](https://generative-models.kaist.ac.kr/#ai-coding-assistant-tool-policy)
- 기존 데이터는 무료이고 라이선스가 적합할 때 파인튜닝에만 사용 가능하다. 유료 데이터와 다른 모델이 생성한 데이터는 훈련 데이터에서 제외하며 사용 데이터의 링크를 모두 남긴다. 추론 입력은 팀이 작성한 프롬프트, 시드, 거친 스케치·마스크 등의 단순 입력으로 구성한다. 개인 사진을 포함한 기존 이미지는 추론 입력이나 레퍼런스로 금지된다. 메시는 파이프라인이나 코드에서 만들거나 Blender 같은 오픈소스 도구에서 기본 도형으로 제작한다. 다운로드한 3D 에셋은 금지된다. [데이터와 입력 규정](https://generative-models.kaist.ac.kr/creativegen/#4-data-and-inputs)
- 크롭, 리사이즈, 포스터 위 결과물 배치 등 기본 작업은 허용된다. 수작업 채색·보정·합성은 금지된다. 결과 선별 시 전체 생성 수, 선정 기준, 선정 결과의 시드를 기록한다. [출력과 재현성 규정](https://generative-models.kaist.ac.kr/creativegen/#5-outputs-and-reproducibility)

### 슬라이드와 공식 페이지에서 확인할 차이

- 안내 슬라이드 11–12쪽은 SDXL/SD2를 베이스로 쓰라고 하면서 자체 생성 모델 학습도 허용한다. 웹은 허용 체크포인트 두 개를 명시하고 NeRF·3D Gaussian Splatting 등 자체 학습을 예로 든다. **SDXL/SD2를 전혀 쓰지 않는 안**은 수업 운영진 확인이 필요하다. [첨부 슬라이드](sources/kaist_generative_models_fall_2026_creativegen.pdf), [공식 모델 규정](https://generative-models.kaist.ac.kr/creativegen/#1-generative-models)
- 슬라이드 13쪽은 Photoshop·Luma AI를 예로 들어 상용·폐쇄형 소프트웨어 사용을 금지한다. 웹은 상용 생성 서비스와 수작업 후처리를 명시적으로 금지하고 AI 코딩 도구를 별도로 허용한다. 제출 파이프라인에 상용·폐쇄형 작업 도구가 필요한 안은 사용 전에 수업 운영진에게 범위를 확인해야 한다. [첨부 슬라이드](sources/kaist_generative_models_fall_2026_creativegen.pdf), [공식 규정](https://generative-models.kaist.ac.kr/creativegen/#important-notes)
- 슬라이드 2·8쪽의 일부 예시 영역은 제공된 PDF에서 비어 있다. 해당 시각 예시는 [SyncDiffusion](https://arxiv.org/abs/2306.05178)과 [SyncTweedies](https://arxiv.org/abs/2403.14370) 원문, 또는 [11월 9일 수업 녹화](https://youtu.be/ETeI5Hj3wjE)에서 찾을 수 있다.

## Slack 조교 답변

11월 8일 이후 `#questions` 이력과 스레드를 확인했다. CreativeGen 관련 글은 아래 세 답변과 템플릿 문의였다. [AIC313 #questions](https://kaist-aic313-f26.slack.com/archives/C0BP8MSPCRF)

| 날짜 | 확인된 내용 | 원문 |
| --- | --- | --- |
| 11월 9일 | 독립적으로 생성한 타일을 코드로 이어 붙이거나, MultiDiffusion·동기화 diffusion으로 denoising 중 겹치는 영역을 결합할 수 있다. 허용 모델을 쓰는 자체 파이프라인의 결과물만 결합하고 제출 코드로 전 과정을 재현해야 한다. Write-up에 결합 방법을 설명한다. 이음새와 불일치는 평가에 영향을 준다. | [타일과 합성 답변](https://kaist-aic313-f26.slack.com/archives/C0BP8MSPCRF/p1794210930066749?thread_ts=1794210672.539469&cid=C0BP8MSPCRF) |
| 11월 16일 | VLM으로 생성 모델에 줄 텍스트 프롬프트를 만들 수 있다. 프롬프트 텍스트만 출력하며 파이프라인에 넣는 경우 open-weight 모델을 쓰고 write-up에 공개한다. | [VLM 프롬프트 답변](https://kaist-aic313-f26.slack.com/archives/C0BP8MSPCRF/p1794790901551339?thread_ts=1794565811.266479&cid=C0BP8MSPCRF) |
| 11월 16일 | 팀 파이프라인이 생성한 이미지는 전체 과정이 제출 코드로 재현되면 다시 모델의 입력으로 사용할 수 있다. | [생성 이미지 재입력 답변](https://kaist-aic313-f26.slack.com/archives/C0BP8MSPCRF/p1794790909138319?thread_ts=1794567102.556659&cid=C0BP8MSPCRF) |
| 11월 9일 | 포스터와 write-up 템플릿 링크 오류 문의. 11월 18일 확인 시 스레드에 답변이 없었다. | [템플릿 문의](https://kaist-aic313-f26.slack.com/archives/C0BP8MSPCRF/p1794205230515609) |

## 자료 수집 당시 상태 (11월 18일)

- **계획 자료**는 안내 PDF 원본, 공식 규정, 공개 Slack 답변, 두 모델의 저장소·리비전, 권장 논문 20편, 강의 자료, FastGen 참고 기록까지 확보했다. 논문과 모델 카드는 [출처 목록](SOURCES.md)에 원문 링크로 모았다.
- **필수 포스터 템플릿**은 미확보다. 공식 제출 섹션의 링크가 404이고 공개 Slack에도 새 배포 링크가 없다. KLMS는 SSO 화면까지 확인했으며 로그인 후 과제 페이지의 템플릿·코드/데이터 업로드 형식과 제한은 미확인이다. 발표 접속 링크도 미확인이다. [공식 제출 안내](https://generative-models.kaist.ac.kr/creativegen/#what-to-submit), [KLMS](https://klms.kaist.ac.kr/)
- **컴퓨팅**은 로컬에서 RTX 4080(16,376 MiB)을 확인했다. KCLOUD 20 GB는 과제의 재현 기준이며 Team 07 VM의 현재 가용성, 패키지, GPU 여유, 모델 캐시는 미확인이다. 체크포인트는 원본 위치와 리비전을 확인했다. 새 모델 설치, 가중치 다운로드, 생성 실행은 아직 없다. [모델과 컴퓨팅 자료](SOURCES.md#모델과-컴퓨팅)

## 다음 세션에 전달할 기록

**12월 3일 · 모나리자 두꺼운 12줄.** 첫눈 인식 기준작은 E32의 두꺼운 12줄이다. [기준작 고해상도 영상](runs/e36-near-image/baseline-delivery/zoom-hires.mp4)과 [지문이 드러나는 추가 시안](runs/e36-near-image/delivery/zoom-hires.mp4)을 독립 파일로 확인할 수 있다. [E35 대조](runs/e35-controlled-illusion/RESULT.md)는 기존 배치를 받은 규칙 렌더링과 SDXL 재렌더링을 비교한다. [E36 결과](runs/e36-near-image/RESULT.md)는 추가 시안의 구조, 확대 영상, 판독 대조와 첫인상 실험을 정리했다. [E37 결과](runs/e37-signal-adapter/RESULT.md)는 텍스트 전용 LoRA와 두 크기의 유도 추론을, [E38 결과](runs/e38-score-design/RESULT.md)는 작은 화면의 오차를 가까운 모티프의 디노이징에 되돌리는 방법을 설명한다. 새 관객 응답과 최신 버전의 KCLOUD 실행은 미확인이다.

**11월 29일 · 그림자 큐브 독립 실험.** [E10 영상과 비교](runs/e10-shadow-studies/RESULT.md)에는 두 벽에 물고기·새·초승달을 비추는 큐브, 제자리로 돌아오는 개기식 시안, 그리고 스포츠 큐브의 촬영 대조가 있다. [실행 중인 탐색 기록](runs/e10-shadow-studies/overnight/PROGRESS.md)은 광원·경로·격자 후보의 실험 로그와 우선 렌더를 갱신한다.

**11월 26일 · 층 회전 신작.** [E09 실험 결과와 신작 영상](runs/e09-layer-shadows/RESULT.md)에 《A Grammar of Tides》와 64가지 회전 조합, 해양·변태 서사 실험을 모았다. [시드 재현 경로](experiments/09-layer-shadows/REPRO.md)는 신작 로컬 환경용이다.

**11월 19일 · 다음 Sol은 E04 기준본으로 영문 포스터 원고와 A4 write-up 초안을 제작한다.** E05 로컬 RTX 4080 재현에서 원본·편집 28장, 조각, 세 스틸, 8초 영상의 192프레임이 모두 일치했다. 단일 20 GB KCLOUD에서의 실행은 미확인이며, 3명 인식 응답은 사용자가 수집한다. 필수 포스터 템플릿 공개 링크는 11월 19일 재확인 시에도 404였다. 포스터·write-up의 영문 문구, 쪽별 구성, 그림·표 원본, 대기 항목별 처리 기준은 E06 실행서에 있다. [E06 제출 초안 제작 인계](experiments/06-submission-draft/RUNBOOK.md) · [E05 결과](runs/e05-release-check/RESULT.md) · [실제 응답표](runs/e05-release-check/responses.csv) · [소스 ZIP](runs/e05-release-check/kcloud-source.zip) · [8초 영상](runs/e04-final-render/quarter-turn.mp4)
