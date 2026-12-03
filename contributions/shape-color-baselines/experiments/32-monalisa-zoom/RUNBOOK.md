# 모나리자 확대 착시 실험 계획

**목표.** 관객이 작은 컷에서 모나리자를 알아보고, 확인하러 확대했을 때 얼굴보다 촘촘한 색유리 섬유와 어두운 틈을 먼저 보게 한다. 두 화면에는 같은 PNG를 사용한다. 최종 관객 경험은 한 명화와 한 장으로 검증한다.

## 1. 먼저 착시가 될지 검증

E30의 [94번 크롭](../../runs/e30-monalisa-text/refine/name-94-crop.png)과 [391번 크롭](../../runs/e30-monalisa-text/refine/soft-sfumato-391-crop.png)을 사용한다. 두 이미지 모두 팀 파이프라인에서 SDXL Base로 생성했다. GPU 시간은 첫 탐색에 최대 90분을 배정한다.

| 방식 | 설정 |
| --- | --- |
| A · RGB 띠 대조 | 같은 초상에 기존 19줄 변환을 적용한다. 현재 E30 작품 경험을 비교하는 내부 대조다. |
| B · 일반 img2img | 초상에 노이즈를 주고 색유리 섬유 프롬프트로 편집한다. |
| C · 축소 화면을 유지하는 img2img | B와 같은 입력·노이즈·텍스트를 사용한다. 중간의 깨끗한 이미지 예측을 축소해, 초상 썸네일에서 벗어난 큰 명암과 색 배치를 latent에 되돌려 반영한다. 확대했을 때 보이는 세부는 SDXL이 생성한다. |

`render.py`가 사용할 첫 설정은 640×960, DDIM 28단계, img2img strength 0.65, guidance 6.0, 노이즈 시드 2048이다. 프롬프트는 `A macro photograph of parallel vertical strands of translucent colored glass, intense narrow color reflections on individual filaments, fine dark gaps, edge-to-edge abstract material study`로 시작한다. Negative prompt는 `letters, text, watermark, picture frame, museum wall`이다. 한 쌍에서는 B와 C의 텍스트 및 negative prompt를 공유한다. 두 초상 각각에 B 한 장과 C 두 장을 생성해 총 6장으로 시작한다.

C의 측정 연산은 안티앨리어싱을 적용해 64×96으로 축소하는 것이다. B와 C에는 같은 640×960 중앙 크롭을 넣는다. 실제 실행하는 18단계 중 7·10·13·16단계에서 C의 깨끗한 RGB 예측을 축소한다. 생성 초상과의 축소 RGB 차이를 부드럽게 확대하고 0.45 또는 0.70의 강도로 보정한다. [E31 보정 코드](../31-shared-stripes/pilot.py)의 VAE 인코딩 전후 차이를 다음 DDIM latent에 반영하는 방식을 재사용한다. 마지막 두 단계에는 보정을 풀고 최종 VAE 출력을 저장한다. 색띠 변환은 A에만 사용한다.

**진행 기준.** 72px 너비 첫 화면에서 모나리자의 흰 얼굴, 어두운 머리, 겹친 손 중 두 가지 이상이 바로 읽히고, 480px 화면에선 섬유 결 자체가 또렷해야 한다. B와 같은 초상에서 C가 썸네일을 더 잘 유지하는지 64×96 오차로도 비교한다. 사람에게 보이는 효과와 수치는 별도로 기록한다. 두 시드 모두 확대에서 그대로 초상으로 읽히거나 축소에서 인식이 무너지면 축소 기준을 48×72로 낮춰 한 번만 반복한다. 확대의 변화가 계속 약하면 LoRA 착수 전에 이 안을 보류한다.

## 2. 원본은 학습에만 사용

첫 실험이 통과하면 `train_lora.py`로 SDXL Base 1.0 U-Net attention에 rank 8 LoRA를 학습한다. 대상 이미지는 C2RMF 컬러 사진의 공개 복제본 한 장이다. 전체 구도를 유지한 640×960 리사이즈를 쓰고 원본 경로, 라이선스, 캡션과 해시를 학습 manifest에 저장한다. 현재 로컬 960px 복제본의 SHA-256은 `5f223c31ba0a477eb7cbe5e5f959d822cbfc46081b19b96498cbd5601d9ac81d`다. [이미지 출처와 라이선스](https://commons.wikimedia.org/wiki/File:Mona_Lisa,_by_Leonardo_da_Vinci,_from_C2RMF_retouched.jpg) · [CreativeGen 데이터 규정](https://generative-models.kaist.ac.kr/creativegen/#4-data-and-inputs)

VAE와 두 텍스트 인코더를 동결하고 학습용 latent와 텍스트 임베딩을 캐시한다. 배치 1, gradient checkpointing, mixed precision, AdamW 학습률 1e-4부터 시작한다. 20스텝에서 속도·VRAM을 확인하고 100·200·400스텝에서 저장한다. 처음 비교하는 추론 시드는 94와 391이다. 로컬 가상환경에는 torch 2.6.0과 diffusers 0.33.1이 있고 PEFT는 미설치다. 버전을 맞춘 PEFT를 학습 의존성에 추가하고, 첫 메모리 점검에서 부족하면 576×864로 낮춘다. [Diffusers LoRA 문서](https://huggingface.co/docs/diffusers/training/lora)

각 체크포인트는 같은 텍스트·시드의 Base 결과와 비교한다. 얼굴, 손, 전체 구도가 알아보기 쉬워지고 두 시드에서 손·눈 깨짐이 적은 가장 이른 체크포인트를 고른다. LoRA 생성에는 텍스트·시드만 주며, 선택한 생성 이미지로 1단계의 B와 C를 다시 비교한다. 추론 코드의 입력 경로는 학습 데이터 디렉터리에 의존하지 않는다. LoRA가 구도나 인식에 도움이 없으면 그 결과를 기록하고 성능이 확인된 Base 후보를 사용한다.

## 3. 사람 테스트와 제출

- 제목을 숨긴 최종 PNG의 72px 컷과 480px 컷을 각각 다른 관객에게 먼저 보여준다. 첫 자유 응답은 크기를 바꾸기 전에 기록한다. 가능하면 가장 강한 대조군에도 같은 절차를 적용한다. 네 조건에 각 3명을 목표로 하되 소규모 관찰로 보고한다.
- 예비 판정은 최종 PNG의 작은 컷에서 3명 중 2명 이상이 ‘모나리자’를 말하고, 큰 컷에서는 3명 중 1명 이하가 첫 응답에서 모나리자를 말하면서 섬유나 줄의 구조를 언급하는 경우다. 대조도 대등하면 사례 수와 관찰 내용을 보고한 뒤 시각적 차이가 더 분명한 안을 판정한다.
- 크기 효과와 별도로 같은 크기에서 약 0.1초와 2초 첫 노출을 비교할 수 있다. 화면 크기와 이미지, 응답 문구를 고정하고 서로 다른 관객을 배정한다. 시간 효과를 검증하지 못한 경우 발표 문구는 확대에서 달라지는 경험으로 한정한다.
- 포스터 본문은 같은 이미지의 두 크기, Base/LoRA 초상 비교, B/C 비교에서 나온 한 가지 증거, 짧은 검증 결과를 중심으로 구성한다. 시연은 작은 컷을 그대로 확대한다. 출처, 체크포인트, 해상도, 프롬프트, 평가 조건, 생성·선택 시드와 사본 해시를 남긴다. 학습 원본 파일에 접근하지 않는 환경에서 텍스트·시드·팀 학습 체크포인트로 추론하고, 단일 20GB KCLOUD GPU 재현을 검증한다. [공식 제출과 재현 기준](https://generative-models.kaist.ac.kr/creativegen/#what-to-submit)

**시한.** 12월 3일까지 변환 가능성과 LoRA 착수 여부를 결정한다. 12월 4일까지 제출 후보를 하나로 정하고 재현을 시작한다. 12월 5일 23:59 KST까지 포스터, 소스·데이터, write-up을 제출한다. Factorized Diffusion의 기존 사진 기반 하이브리드를 인용하고, 우리 기여는 SDXL의 잠재 상태를 단계별로 수정해 익숙한 초상과 확대에서 보이는 섬유 사이의 전환을 설계하고 검사한 범위로 설명한다. [Factorized Diffusion 이전 사례](https://dangeng.github.io/factorized_diffusion/inverse.html)
