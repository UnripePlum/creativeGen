# CreativeGen 출처와 기술 자료

## 수업 자료

| 자료 | 위치 |
| --- | --- |
| CreativeGen 안내 슬라이드 20쪽 | [첨부 PDF 보관본](sources/kaist_generative_models_fall_2026_creativegen.pdf), [공식 배포 페이지](https://generative-models.kaist.ac.kr/creativegen/)의 Introduction Slides |
| CreativeGen 공식 규정 | [과제 페이지](https://generative-models.kaist.ac.kr/creativegen/), [제출 안내](https://generative-models.kaist.ac.kr/creativegen/#what-to-submit), [공식 FAQ](https://generative-models.kaist.ac.kr/creativegen/#faq) |
| 수업 일정과 AI 코딩 정책 | [강의 일정](https://generative-models.kaist.ac.kr/#schedule), [AI Coding Assistant Tool Policy](https://generative-models.kaist.ac.kr/#ai-coding-assistant-tool-policy) |
| Lecture 16, Conditional Generation / Latent Diffusion | [로컬 슬라이드](../lecture/kaist_generative_models_fall_2026_lecture_16.pdf), [11월 9일 녹화](https://youtu.be/ETeI5Hj3wjE), [수업 Slack의 슬라이드 링크](https://kaist-aic313-f26.slack.com/archives/C0BP6N34JRG/p1794182413808239) |
| Lecture 17, Variational Diffusion Models / Diffusion in Continuous Time | [11월 11일 슬라이드 공지](https://kaist-aic313-f26.slack.com/archives/C0BP6N34JRG/p1794355216854929), [11월 15일 슬라이드 정정](https://kaist-aic313-f26.slack.com/archives/C0BP6N34JRG/p1794744174179369) |
| Lecture 18, Flow Matching | [11월 16일 슬라이드 공지](https://kaist-aic313-f26.slack.com/archives/C0BP6N34JRG/p1794787203552969) |
| Inference-Time Scaling | [11월 23일 강의 일정](https://generative-models.kaist.ac.kr/#schedule), 아래 권장 논문 4·15번 |
| CreativeGen Q&A | [#questions](https://kaist-aic313-f26.slack.com/archives/C0BP8MSPCRF), [타일/합성](https://kaist-aic313-f26.slack.com/archives/C0BP8MSPCRF/p1794210930066749?thread_ts=1794210672.539469&cid=C0BP8MSPCRF), [VLM 프롬프트](https://kaist-aic313-f26.slack.com/archives/C0BP8MSPCRF/p1794790901551339?thread_ts=1794565811.266479&cid=C0BP8MSPCRF), [자체 생성 이미지 재입력](https://kaist-aic313-f26.slack.com/archives/C0BP8MSPCRF/p1794790909138319?thread_ts=1794567102.556659&cid=C0BP8MSPCRF), [템플릿 오류](https://kaist-aic313-f26.slack.com/archives/C0BP8MSPCRF/p1794205230515609) |
| 제출 포털 | [KLMS](https://klms.kaist.ac.kr/) |

## 모델과 컴퓨팅

두 저장소의 model card와 `main`에서 11월 18일 확인한 리비전이다. 실제 실험에서 사용한 리비전과 구성품을 결과에 기록한다. SD2는 수업에서 지정한 512-base mirror다. SDXL 저장소에는 base 외 예제 LoRA 파일도 있으므로 저장소에 함께 있는 가중치가 모두 허용된다고 해석하면 안 된다. [공식 체크포인트 표](https://generative-models.kaist.ac.kr/creativegen/#1-generative-models)

| 사전학습 생성 모델 | 원본과 리비전 |
| --- | --- |
| `stabilityai/stable-diffusion-xl-base-1.0` | [모델 카드](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0), [파일 목록](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/main), [`462165984030d82259a11f4367a4eed129e94a7b`](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/commit/462165984030d82259a11f4367a4eed129e94a7b) |
| `Manojb/stable-diffusion-2-base` | [모델 카드](https://huggingface.co/Manojb/stable-diffusion-2-base), [파일 목록](https://huggingface.co/Manojb/stable-diffusion-2-base/tree/main), [`64bf7b4f10eee35494b38d55c06c0c78cf8b44d0`](https://huggingface.co/Manojb/stable-diffusion-2-base/commit/64bf7b4f10eee35494b38d55c06c0c78cf8b44d0) |

- Diffusers 1차 문서. [SDXL 파이프라인](https://huggingface.co/docs/diffusers/en/api/pipelines/stable_diffusion/stable_diffusion_xl), [Stable Diffusion text-to-image](https://huggingface.co/docs/diffusers/en/api/pipelines/stable_diffusion/text2img), [VRAM 절약 옵션](https://huggingface.co/docs/diffusers/en/optimization/memory)
- 수업이 예로 든 비생성 모델의 논문. [CLIP](https://arxiv.org/abs/2103.00020), [ImageReward](https://arxiv.org/abs/2304.05977), [PickScore](https://arxiv.org/abs/2305.01569), [SAM](https://arxiv.org/abs/2304.02643), [Depth Anything](https://arxiv.org/abs/2401.10891)
- 자체 학습이 가능한 3D 표현의 예. [NeRF](https://arxiv.org/abs/2003.08934), [3D Gaussian Splatting](https://arxiv.org/abs/2308.04079)
- KCLOUD. 과제에서 요구하는 재현 환경은 단일 20 GB vGPU다. 기존 FastGen 당시 수업 자료에서는 해당 vGPU를 NVIDIA A100으로 표기했다. 현재 VM 접근과 가용량은 실험 환경에서 확인해야 한다. [CreativeGen 재현성 규정](https://generative-models.kaist.ac.kr/creativegen/#5-outputs-and-reproducibility), [FastGen 당시 장비 안내](https://generative-models.kaist.ac.kr/fastgen/#what-to-do), [기존 KCLOUD 연결 가이드](sources/KCLOUD-VPN-VM-Connection-Guide-210830.pdf), [10월 1일 수업 Slack 접속 도움 안내](https://kaist-aic313-f26.slack.com/archives/C0BP6N34JRG/p1790835345910089)

## 공식 권장 논문

번호는 [공식 목록](https://generative-models.kaist.ac.kr/creativegen/#recommended-readings)과 같다. 각 링크는 원문과 PDF에 연결된다. 논문에 등장하는 모델·데이터·참고 이미지의 실제 사용 가능 여부는 CreativeGen 규정을 따른다.

| 번호 | 원문 | 읽을 주제 |
| --- | --- | --- |
| 1 | [SyncDiffusion](https://arxiv.org/abs/2306.05178) | 동기화된 denoising과 일관된 몽타주 |
| 2 | [SyncTweedies](https://arxiv.org/abs/2403.14370) | 서로 다른 뷰를 묶는 동기화 diffusion 프레임워크 |
| 3 | [StochSync](https://arxiv.org/abs/2501.15445) | 서로 다른 공간에서의 확률적 diffusion 동기화 |
| 4 | [Ψ-Sampler](https://arxiv.org/abs/2506.01320) | 보상 정렬을 위한 SMC 초기 입자 샘플링 |
| 5 | [Latent Diffusion Models](https://arxiv.org/abs/2112.10752) | 잠재공간 diffusion과 조건부 이미지 생성 |
| 6 | [SDXL](https://arxiv.org/abs/2307.01952) | SDXL 아키텍처와 고해상도 생성 |
| 7 | [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598) | 조건부·비조건부 예측의 결합 |
| 8 | [SDEdit](https://arxiv.org/abs/2108.01073) | 노이즈 주입 뒤 재생성하는 이미지 편집 |
| 9 | [Prompt-to-Prompt](https://arxiv.org/abs/2208.01626) | Cross-attention 제어로 텍스트 기반 편집 |
| 10 | [ControlNet](https://arxiv.org/abs/2302.05543) | Diffusion 모델에 공간 조건 부여 |
| 11 | [LoRA](https://arxiv.org/abs/2106.09685) | 저랭크 파인튜닝 |
| 12 | [DreamBooth](https://arxiv.org/abs/2208.12242) | 주제 개인화 파인튜닝 |
| 13 | [Textual Inversion](https://arxiv.org/abs/2208.01618) | 개념별 텍스트 임베딩 최적화 |
| 14 | [Universal Guidance](https://arxiv.org/abs/2302.07121) | 외부 신호로 diffusion 샘플링 유도 |
| 15 | [Inference-Time Scaling for Diffusion Models](https://arxiv.org/abs/2501.09732) | Denoising 스텝 수 외의 추론 예산 배분 |
| 16 | [MultiDiffusion](https://arxiv.org/abs/2302.08113) | 겹치는 영역의 생성 경로 결합 |
| 17 | [Visual Anagrams](https://arxiv.org/abs/2311.17919) | 시점이나 변환에 따라 의미가 달라지는 착시 |
| 18 | [DreamFusion](https://arxiv.org/abs/2209.14988) | 2D diffusion의 score distillation을 이용한 text-to-3D |
| 19 | [ProlificDreamer](https://arxiv.org/abs/2305.16213) | Variational Score Distillation을 이용한 text-to-3D |
| 20 | [3D Gaussian Splatting](https://arxiv.org/abs/2308.04079) | 가우시안으로 표현한 3D 장면과 렌더링 |

## FastGen 자료

| 자료 | 인계할 내용 |
| --- | --- |
| [Team 07 최종 번들 README](../output/final_submission_2026-11-07/team_07/README.md) | 팀 번호, 학습·추론 코드 위치, 체크포인트 구성과 재현 명령 |
| [Few-NFE 인계 README](../output/few_nfe_handoff_2026-11-07/README.md) | 기존 팀 작업의 적분·샘플링과 고정 시드 검증 사례 |
| [정상 FastGen ZIP 검증 기록](../output/team_07_final_2026-11-07.verification.json) | 압축 CRC, 풀어낸 파일의 SHA-256, 새 폴더에서의 로드 검사 기록 |
| [실제 제출 첨부본 조사](../output/Team07_Meeting_2026-11-11/README.txt) | 로컬 정상본과 업로드본의 차이를 확인한 기록. CreativeGen 패키징 시 실제 업로드본도 검증하는 데 참고 |

CreativeGen FAQ는 허용 SDXL/SD2 위에 FastGen에서 연구한 가속 기법을 직접 구현하는 방식을 예로 든다. FastGen의 기존 가중치와 Pokémon 데이터는 CreativeGen 사용 허용이 확인된 자산 목록에서 제외한다. [공식 FAQ](https://generative-models.kaist.ac.kr/creativegen/#faq)
