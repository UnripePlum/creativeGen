# 01. 인용 원장 (Citation Ledger)

write-up 참고문헌의 원천. 새 모델·라이브러리·논문·코드를 쓰면 그 자리에서 한 줄 추가한다.
버전은 `uv.lock` 기준(2026-11-19).

## 생성 모델 (과제 허용 목록, 이 둘뿐)

| 이름 | id / revision | URL | 라이선스 | 사용처 |
|---|---|---|---|---|
| Stable Diffusion XL base 1.0 | `stabilityai/stable-diffusion-xl-base-1.0` @ `462165984030d82259a11f4367a4eed129e94a7b` | https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0 | CreativeML Open RAIL++-M | `shadowgen.models.registry.load_sdxl` (UNet fp16, VAE fp32, 텍스트 인코더 2개 fp16) |
| Stable Diffusion 2 base (재배포본) | `Manojb/stable-diffusion-2-base` @ `64bf7b4f10eee35494b38d55c06c0c78cf8b44d0` | https://huggingface.co/Manojb/stable-diffusion-2-base | CreativeML Open RAIL++-M | `shadowgen.models.registry.load_sd2` (UNet·텍스트 인코더 fp16, VAE fp16 가중치를 fp32로 로드) |

## 논문

| 논문 | 저자, 연도 | URL | 사용처 |
|---|---|---|---|
| SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis | Podell et al., 2023 | https://arxiv.org/abs/2307.01952 | SDXL 모델 |
| High-Resolution Image Synthesis with Latent Diffusion Models | Rombach et al., CVPR 2022 | https://arxiv.org/abs/2112.10752 | SD2 / 잠재 확산 구조 |
| 3D Gaussian Splatting for Real-Time Radiance Field Rendering | Kerbl et al., SIGGRAPH 2023 | https://arxiv.org/abs/2308.04079 | gsplat 래스터라이저의 기반 표현 |
| gsplat: An Open-Source Library for Gaussian Splatting | Ye et al., 2024 | https://arxiv.org/abs/2409.06765 | 3D 가우시안 래스터화 (핀홀·정사영 카메라) |
| Learning Transferable Visual Models From Natural Language Supervision (CLIP) | Radford et al., ICML 2021 | https://arxiv.org/abs/2103.00020 | SD 텍스트 인코더, CLIP 점수 |
| Reproducible scaling laws for contrastive language-image learning (OpenCLIP) | Cherti et al., CVPR 2023 | https://arxiv.org/abs/2212.07143 | open_clip 점수 모델(아직 가중치 미사용) |
| A Fast Parallel Algorithm for Thinning Digital Patterns | Zhang and Suen, CACM 1984 | https://doi.org/10.1145/357994.358023 | `shadowgen.drawing.strokes.thin` 골격화 |

## 라이브러리 (pip 의존성으로만 사용)

| 이름 | 버전 | URL | 라이선스 | 사용처 |
|---|---|---|---|---|
| PyTorch | 2.4.1+cu124 | https://pytorch.org | BSD-3-Clause | 전체 |
| torchvision | 0.19.1+cu124 | https://github.com/pytorch/vision | BSD-3-Clause | 이미지 유틸 |
| gsplat | 1.5.3+pt24cu124 (GitHub release wheel) | https://github.com/nerfstudio-project/gsplat | Apache-2.0 | 가우시안 래스터화 |
| diffusers | 0.36.0 | https://github.com/huggingface/diffusers | Apache-2.0 | UNet·VAE·스케줄러 클래스 |
| transformers | 4.57.6 | https://github.com/huggingface/transformers | Apache-2.0 | CLIP 텍스트 인코더·토크나이저 |
| accelerate | 1.15.0 | https://github.com/huggingface/accelerate | Apache-2.0 | diffusers 로딩 보조 |
| huggingface_hub | 0.36.2 | https://github.com/huggingface/huggingface_hub | Apache-2.0 | 허용 파일만 다운로드 |
| safetensors | 0.8.0 | https://github.com/huggingface/safetensors | Apache-2.0 | 가중치 포맷 |
| open_clip (open-clip-torch) | 3.3.0 | https://github.com/mlfoundations/open_clip | MIT | 점수용(비생성) |
| NumPy | 2.2.6 | https://numpy.org | BSD-3-Clause | 수치 |
| Pillow | 12.3.0 | https://python-pillow.org | MIT-CMU (HPND) | 이미지 입출력 |
| imageio / imageio-ffmpeg | 2.38.0 / 0.8.1 | https://github.com/imageio/imageio | BSD-2-Clause | 영상 출력 |
| OmegaConf | 2.4.0 | https://github.com/omry/omegaconf | BSD-3-Clause | 설정 병합 |
| tqdm | 4.70.1 | https://github.com/tqdm/tqdm | MPL-2.0 / MIT | 진행 표시 |
| pytest | 9.2.0 | https://pytest.org | MIT | 단위 테스트 |

## 도구

| 이름 | 버전 | URL | 사용처 |
|---|---|---|---|
| uv | 0.11.17 | https://github.com/astral-sh/uv | 환경·잠금 파일 관리 |

## 스파이크 1: 학습 없는 그림자 조건 드로잉 (`src/shadowgen/drawing/`, `metrics/`)

| 이름 | 저자, 연도 | URL | 사용처 |
|---|---|---|---|
| Denoising Diffusion Implicit Models (DDIM) | Song, Meng, Ermon, ICLR 2021 | https://arxiv.org/abs/2010.02502 | `drawing.blended_loop` 샘플러 (diffusers `DDIMScheduler`, eta=0) |
| Blended Latent Diffusion | Avrahami, Fried, Lischinski, SIGGRAPH 2023 | https://arxiv.org/abs/2206.02779 | 매 스텝 알려진 영역 잠재값을 재노이즈해 교체 (`blob`, `contour`) |
| RePaint: Inpainting using Denoising Diffusion Probabilistic Models | Lugmayr et al., CVPR 2022 | https://arxiv.org/abs/2201.09865 | 알려진 영역 교체 + time-travel 재샘플링 (`resample`) |
| SDEdit: Guided Image Synthesis and Editing with Stochastic Differential Equations | Meng et al., ICLR 2022 | https://arxiv.org/abs/2108.01073 | 알려진 캔버스를 노이즈 낸 지점에서 시작 (`*_init`, `init_strength`) |
| Classifier-Free Diffusion Guidance | Ho, Salimans, 2022 | https://arxiv.org/abs/2207.12598 | `drawing.sdxl.SDXLAdapter.eps_fn` |
| ShadowDraw (concealment 지표) | arXiv 2512.05110 | https://arxiv.org/abs/2512.05110 | 비교 대상 선행연구; concealment 정의(CLIP 전체 − 윤곽 지운 그림)를 `metrics.concealment`에서 재구현 |
| CLIP ViT-L/14 (openai 가중치, open_clip 로더) | Radford et al., 2021 | https://github.com/mlfoundations/open_clip | `metrics.clip_score.ClipScorer` 점수 전용(비생성) |

## 스파이크 2: SD2 점수 증류로 3D 가우시안 물체 만들기 (`src/shadowgen/object3d/`)

연구 저장소(DreamGaussian, LucidDreamer, threestudio 등) 코드는 보지도 복사하지도 않았다. 아래 논문의 식과 설치된 라이브러리 docstring만으로 직접 구현했다.

| 이름 | 저자, 연도 | URL | 사용처 |
|---|---|---|---|
| DreamFusion: Text-to-3D using 2D Diffusion (SDS) | Poole et al., ICLR 2023 | https://arxiv.org/abs/2209.14988 | `object3d.guidance.SDSGuidance` (CFG 100, w(t)=1-ᾱ_t), 시점별 프롬프트 접미사 (`object3d.prompts`) |
| Rethinking Score Distillation as a Bridge Between Image Distributions | McAllister et al., NeurIPS 2024 | https://arxiv.org/abs/2406.09417 | `object3d.guidance.BridgeGuidance`: w·(ε(x_t;y_tgt)−ε(x_t;y_src)), 고정된 artifact 서술 source 프롬프트, SDS→bridge 2단계 |
| 3D Gaussian Splatting as Markov Chain Monte Carlo | Kheradmand et al., NeurIPS 2024 | https://arxiv.org/abs/2404.09591 | gsplat `MCMCStrategy`(개수 상한·재배치), scale L1 정규화 (`object3d.densify`, `object3d.regularizers`) |
| ShadowDraw (fractal dimension 지표) | arXiv 2512.05110 | https://arxiv.org/abs/2512.05110 | 이진화한 그림자 윤곽의 box-counting 프랙탈 차원 (`object3d.fractal`) |
| Fractal Geometry: Mathematical Foundations and Applications | Falconer, 2013 (Wiley) | https://doi.org/10.1002/0470013850 | box-counting 차원 정의 |
| 3D Gaussian Splatting (기본 표현·학습률 관례) | Kerbl et al., 2023 | https://arxiv.org/abs/2308.04079 | 위치 학습률 로그 감쇠 (`object3d.densify.means_lr`) |
| gsplat `rasterization(camera_model="ortho", covars=...)` | Ye et al., 2024 | https://arxiv.org/abs/2409.06765 | 그림자: 광원 방향 전단(shear) 행렬로 변환한 공분산을 정사영 카메라로 래스터화 (`object3d.shadow`) |

## 3단계 v2: 합성 제약 샘플링 (`src/shadowgen/drawing/constraint.py`, `constrained_loop.py`, `scene/framing.py`)

식별자는 arXiv API로 확인(2026-11-19). 코드는 전부 직접 작성했고, 아래 논문은 아이디어의 출처다.

| 논문 | 저자, 연도 | URL | 사용처 |
|---|---|---|---|
| ILVR: Conditioning Method for Denoising Diffusion Probabilistic Models | Choi et al., ICCV 2021 | https://arxiv.org/abs/2108.02938 | 매 스텝 샘플을 조건 집합 쪽으로 보정하는 발상 (우리는 저역 통과 대신 합성 제약 투영) |
| Zero-Shot Image Restoration Using Denoising Diffusion Null-Space Model (DDNM) | Wang, Yu, Zhang, ICLR 2023 | https://arxiv.org/abs/2212.00490 | 예측 x0를 제약을 만족하도록 고친 뒤 DDIM 갱신에 다시 넣는 구조 (`projected_step`) |
| Solving Inverse Problems with Latent Diffusion Models via Hard Data Consistency (ReSample) | Song et al., ICLR 2024 | https://arxiv.org/abs/2307.08123 | 잠재 확산에서 x0를 디코드→픽셀 공간 제약→인코드로 되돌리는 방식 (`ConstrainedSDXLGenerator.projector`) |
| SDEdit, Blended Latent Diffusion, RePaint, DDIM | 위 스파이크 1 표 참고 | | 기반 이미지에서 시작(SDEdit), V3의 전반부 잠재 블렌딩, 재샘플링 옵션, DDIM 갱신식 |

## 목표 형태의 참고 자료 (보기만 함, 파이프라인 입력 아님)

| 이름 | 저자, 연도 | URL | 사용처 |
|---|---|---|---|
| Shadowology (작품) | Vincent Bal | https://mymodernmet.com/shadow-art-vincent-bal/ | 예술적 선례이자 목표 형태의 참고. 보기만 했고 파이프라인 입력으로 쓰지 않는다 |
| ShadowDraw 프로젝트 페이지 갤러리 | arXiv 2512.05110 저자들 | https://red-fairy.github.io/ShadowDraw/ | 결과물의 합의된 목표 수준(2026-11-19). 보기만 했다 |

## 3단계 3라운드: 초안-정합-조립(Arm D)과 Arm T (`src/shadowgen/match/`, `drawing/components.py`, `drawing/crisp_ink.py`, `drawing/allowance.py`)

DOI는 Crossref API로 확인(2026-11-19). 코드는 전부 직접 작성했다.

| 문헌 | 저자, 연도 | URL | 사용처 |
|---|---|---|---|
| A Computational Approach to Edge Detection | Canny, IEEE TPAMI 1986 | https://doi.org/10.1109/TPAMI.1986.4767851 | 히스테리시스 이진화 (`drawing.crisp_ink`) |
| Visual Pattern Recognition by Moment Invariants | Hu, IRE Trans. Inf. Theory 1962 | https://doi.org/10.1109/TIT.1962.1057692 | 중심·주축·면적 모멘트로 정합 초기값 (`match.fit.moment_inits`) |
| An O(log n) Parallel Connectivity Algorithm | Shiloach, Vishkin, J. Algorithms 1982 | https://doi.org/10.1016/0196-6774(82)90008-6 | hooking + shortcutting 연결 성분 레이블링 (`drawing.components.label_components`) |

## 2라운드: 그림자 목표 형상 최적화(4단계 타당성)와 그림자 패밀리 (`src/shadowgen/object3d/`)

| 이름 | 저자, 연도 | URL / 식별자 | 사용처 |
|---|---|---|---|
| Shadow Art | Mitra, Pauly, ACM TOG 28(5) (SIGGRAPH Asia 2009) | https://doi.org/10.1145/1618452.1618502 (Crossref로 확인) | 목표 그림자에 맞춰 3D 형상을 최적화한다는 문제 설정의 고전 선행연구. 코드·알고리즘은 쓰지 않음 (`object3d.reshape`) |
| Soft IoU (Jaccard) loss | Rahman, Wang, ISVC 2016 "Optimizing Intersection-Over-Union in Deep Neural Networks for Image Segmentation" | https://doi.org/10.1007/978-3-319-50835-1_22 | 그림자-목표 일치 손실 1 − Σst/Σ(s+t−st) (`object3d.shadow_match.soft_iou_loss`) |
| CLIP ViT-L/14 (openai, open_clip) | Radford et al., 2021 | https://github.com/mlfoundations/open_clip | 형상 최적화 전후 물체 렌더의 물체 프롬프트 점수(점수 전용, `shadowgen.metrics.clip_score` 재사용) |

## 3라운드: 매끈한 변형(격자) 기반 4단계, 원근 탑다운 장면 레이어 (`src/shadowgen/object3d/`, `scene/layers.py`)

| 이름 | 저자, 연도 | URL / 식별자 | 사용처 |
|---|---|---|---|
| Free-Form Deformation of Solid Geometric Models | Sederberg, Parry, SIGGRAPH 1986 (Computer Graphics 20(4)) | https://doi.org/10.1145/15886.15903 (Crossref로 확인) | 제어 격자로 공간을 변형한다는 FFD 아이디어. 우리는 가장 단순한 형태(삼선형 보간 변위 격자, 공분산은 국소 야코비안 J Σ Jᵀ)를 직접 구현 (`object3d.lattice`) |

## shadowink: 직접 학습한 그림자 조건 선 그림 모듈 (`src/shadowgen/shadowink/`, 2026-11-27)

SD2 base UNet 위에 팀이 직접 학습한 모듈이다(입력 채널 4개 추가 + LoRA). 내려받은 LoRA·ControlNet은 없다.
연구 저장소 코드는 보지 않았고 아래 논문의 식만으로 직접 구현했다. peft 같은 어댑터 라이브러리도 쓰지 않았다.

| 이름 | 저자, 연도 | URL | 라이선스 | 사용처 |
|---|---|---|---|---|
| Quick, Draw! Dataset (simplified ndjson) | Google Creative Lab, 2017 | https://github.com/googlecreativelab/quickdraw-dataset | CC BY 4.0 | 미세조정 학습 데이터. 사람이 그린 낙서 36개 범주 × 처음 4,000개(인식된 것만). 닫힌 몸통 획을 회색으로 채워 지우고 나머지 획을 남겨 (조건, 목표) 쌍을 만든다 (`shadowink.quickdraw`, `shadowink.pairs`). 범주 목록은 `configs/shadowink/base.yaml` |
| LoRA: Low-Rank Adaptation of Large Language Models | Hu et al., ICLR 2022 | https://arxiv.org/abs/2106.09685 | | `shadowink.lora` (attention의 선형층에 저랭크 보정) |
| InstructPix2Pix: Learning to Follow Image Editing Instructions | Brooks, Holynski, Efros, CVPR 2023 | https://arxiv.org/abs/2211.09800 | | 조건 잠재값을 UNet 입력에 이어 붙이는 방식, 텍스트·이미지 두 guidance scale (`shadowink.cond_unet`, `shadowink.diffusion.sample`) |
| Classifier-Free Diffusion Guidance | Ho, Salimans, 2022 | https://arxiv.org/abs/2207.12598 | | 학습 중 텍스트·조건 드롭 (`shadowink.diffusion.training_loss`) |
| DDIM | Song, Meng, Ermon, ICLR 2021 | https://arxiv.org/abs/2010.02502 | | `shadowink.diffusion.sample` (diffusers `DDIMScheduler`, eta=0) |
| Common Diffusion Noise Schedules and Sample Steps are Flawed | Lin et al., WACV 2024 | https://arxiv.org/abs/2305.08891 | | 마지막 timestep에 신호가 남아 순수 잡음에서 시작하면 전체 밝기가 중간 회색으로 묶인다는 진단. 대응으로 첫 잠재값을 조건(그림자만 있는 종이)에 잡음을 더한 것으로 둔다 (`shadowink.diffusion.sample`, `start_from_condition`). 논문의 스케줄 수정은 쓰지 않음 |

## 숨은 글자 착시 (`src/shadowgen/hidden/`, `scripts/hide_text.py`, 2026-12-01~)

학습 없이 SDXL base 하나로 만든다. 연구 저장소 코드는 보지 않았고 논문의 저주파·고주파 분해 아이디어만 잠재 모델에 맞게 직접 구현했다.
글자 패턴은 코드가 그린 단순 마스크(팀 입력)이고, 기존 이미지·사진은 쓰지 않는다. 장면 프롬프트는 LLM 브레인스토밍으로 제안하고 팀이 승인한다(write-up에 공개).

| 이름 | 저자, 연도 | URL | 라이선스 | 사용처 |
|---|---|---|---|---|
| Factorized Diffusion: Perceptual Illusions by Noise Decomposition | Geng, Park, Owens, ECCV 2024 | https://arxiv.org/abs/2404.11615 | | 그림의 저주파는 패턴, 고주파는 프롬프트를 따르게 하는 분해 아이디어. 픽셀 모델의 잡음 분해 대신 매 단계 예측 깨끗한 이미지의 흐린 밝기를 패턴 쪽으로 당긴다 (`hidden.guide.pull_low`, `hidden.sampler`) |
| SDXL | Podell et al., ICLR 2024 | https://arxiv.org/abs/2307.01952 | | 유일한 생성 모델 (`models.registry.load_sdxl`) |
| DDIM | Song, Meng, Ermon, ICLR 2021 | https://arxiv.org/abs/2010.02502 | | `hidden.sampler` 샘플러 (eta=0, `drawing.ddim_math` 재사용) |
| Classifier-Free Diffusion Guidance | Ho, Salimans, 2022 | https://arxiv.org/abs/2207.12598 | | 샘플링 guidance (scale 7.5) |
| CLIP ViT-L/14 (openai 가중치, open_clip 로더) | Radford et al., ICML 2021 | https://github.com/mlfoundations/open_clip | MIT | 점수 전용(비생성). 48px 축소본이 그 단어로 읽히는지, 원본에서 글자가 보이는지 (`hidden.score.ReadProbe`, `TextProbe`). 순위표만 만들고 고르는 것은 사람 |
| Aileron Regular (Pillow 내장 기본 글꼴) | Sora Sagano (dotcolon), Pillow 10.1+에 포함 | https://dotcolon.net/font/aileron/ | CC0 | 글자 패턴 그리기 (`hidden.guide.make_pattern`, `ImageFont.load_default`) |
| Pillow | 12.3.0 | https://python-pillow.org | MIT-CMU (HPND) | 글자 패턴 그리기, 축소본 만들기 |

샘플 수와 선택 방법(과제 규칙 5): 장면 검증 58라운드, 장면마다 단어 2개 × seed 4개를 만들어 사람이 판단했다(`research/02-hidden-text-scene-screening.md`). 모든 실행은 manifest에 seed·설정·점수·경로가 남는다.

## 동그라미 → 군인 (`src/shadowgen/soldier/`, `scripts/circle_soldier.py`, 2026-12-02~)

학습 없이 SDXL base 하나로 만든다. 동그라미 스케치는 팀이 그린 단순 입력이다(`configs/soldier/sketches/`).
프롬프트는 LLM 브레인스토밍으로 제안하고 팀이 승인한다. 연구 저장소 코드는 보지 않았다.

| 이름 | 저자, 연도 | URL | 라이선스 | 사용처 |
|---|---|---|---|---|
| MultiDiffusion: Fusing Diffusion Paths for Controlled Image Generation | Bar-Tal et al., ICML 2023 | https://arxiv.org/abs/2302.08113 | | 영역별 프롬프트의 잡음 예측을 마스크로 결합, 초반 bootstrapping(전경을 잡음 섞인 단색 배경 위에서 예측) (`soldier.sampler`) |
| SDXL, DDIM, Classifier-Free Diffusion Guidance | 위 표 참고 | | | 생성 모델, 샘플러(eta=0), guidance |
| SDEdit: Guided Image Synthesis and Editing with Stochastic Differential Equations | Meng et al., ICLR 2022 | https://arxiv.org/abs/2108.01073 | | 배치 후 다듬기 경로: 생성한 배경 위에 원마다 생성한 군인 그림을 코드가 얹은 중간 그림을 잡음 섞어 다시 그림 (`soldier.collage`, `soldier.sampler` `init`/`strength`) |

## 줄무늬 착시 막대 초상 LoRA (2026-12-03)

SDXL base UNet 위에 팀이 직접 학습한 LoRA다(`configs/stripes/barface_lora.yaml`, 학습기는 `shadowgen.soldier.lora_train`). 내려받은 LoRA는 없다.

| 이름 | 저자/출처 | 링크 | 라이선스 | 쓰임 |
|---|---|---|---|---|
| Flickr-Faces-HQ (FFHQ) | Karras, Laine, Aila (NVIDIA), CVPR 2019 "A Style-Based Generator Architecture for Generative Adversarial Networks" | https://github.com/NVlabs/ffhq-dataset | 데이터셋 CC BY-NC-SA 4.0, 개별 사진 CC BY 2.0 / CC BY-NC 2.0 / Public Domain / U.S. Government Works | 미세조정 학습 데이터. 256px 사본 5,000장 묶음(Hugging Face 미러 `pravsels/FFHQ_256`의 `shard_1_of_14.zip`)에서 가져옴. **최종 모듈(제출본)**: 이름순 2,000장, 그중 앞 6장은 학습하지 않고 미리보기에만 씀. 사진에 색을 섞고 줄 그림(`stripes.wavebands`)으로 바꿔 학습 쌍을 만듦(변경 사항). 예전 실험(선 하프톤 막대 그림, `stripes.bars`)은 이름순 800장을 썼고, 제출한 결과에는 쓰이지 않음. 쓴 파일 목록은 `data/barface/manifest.jsonl`. 추론 입력으로는 쓰지 않음 |
| Fruits-360 (original size) | Mihai Oltean, "Fruits-360 dataset", 2017- | https://github.com/fruits-360/fruits-360-original-size (revision d08d3d5b1abfdace697870b0f6aeee0a4edb74b4) | CC BY-SA 4.0 | 미세조정 학습 데이터. 흰 바탕에서 찍은 실제 과일 사진. Training 폴더의 49개 종류에서 종류마다 고르게 60장씩 2,940장(`configs/stripes/fruits360.yaml`, `scripts/fruits360_fetch.py`). 사진을 흰 바탕 위에 크기를 바꿔 놓고 색 조명을 섞은 뒤 색 띠 그림(`stripes.wavebands`)으로 바꿔 학습 쌍으로 씀(변경 사항). 쓴 파일 목록은 `data/fruits360/manifest.jsonl`. 추론 입력으로는 쓰지 않음 |

## 막대 그림 변환 모듈과 평가 지표 (2026-12-04)

SD2 base 위에 팀이 직접 학습한 조건부 모듈이다(`configs/stripes/barpix.yaml`, `scripts/barpix_train.py`, 모델 코드는 `shadowgen.shadowink.cond_unet`). 학습 쌍은 FFHQ 256px 사본 중 이름순 2,000장(앞 6장은 미리보기 전용)과 그 사진의 선 하프톤(`stripes.bars`)이다. 내려받은 모듈은 없다.

| 이름 | 저자·출처 | 링크 | 용도 |
|---|---|---|---|
| Structure-Aware Halftoning | Pang, Qu, Wong, Cohen-Or, Heng, SIGGRAPH 2008 | https://ttwong12.github.io/papers/structurehalftone/texhalftone.pdf | 하프톤 평가 관례(흐린 그림끼리의 톤 일치, SSIM 구조 일치)를 `stripes.barscore`의 tone·structure 정의에 참고. 코드는 직접 작성 |
| Image Quality Assessment: From Error Visibility to Structural Similarity (SSIM) | Wang, Bovik, Sheikh, Simoncelli, IEEE TIP 2004 | https://doi.org/10.1109/TIP.2003.819861 | `stripes.barscore.structure`의 식과 상수. 코드는 직접 작성 |
| Visual Anagrams | Geng, Park, Owens, CVPR 2024 | https://arxiv.org/abs/2311.17919 | CLIP 유사도 행렬의 softmax로 "어느 그림인지 맞히는 확률"을 재는 방식(concealment score)을 `stripes.barscore.identify`에 참고 |
| Factorized Diffusion (보충 자료) | Geng, Park, Owens, ECCV 2024 | https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/07469-supp.pdf | 하이브리드 이미지를 여러 축소 배율에서 CLIP으로 재는 방식을 `identify`의 보는 크기 축에 참고 |
