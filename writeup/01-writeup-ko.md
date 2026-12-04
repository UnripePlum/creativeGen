# 뇌에서 재구성하는 그림

> 한글 초안 (2026-12-05). 내용이 확정되면 영어로 옮겨 `kaist-aic313-2026-writeup-template.docx`에 넣는다.
> 분량 제한: A4 4쪽(참고문헌 제외), 본문 10pt, 절 제목 14pt 굵게, PDF 10MB 이하.
> `[확인 필요]`는 팀이 정하거나 채워야 하는 곳이다. 제출 전에 모두 지운다.

팀원 1 (학번) / 팀원 2 (학번) / 팀원 3 (학번) `[확인 필요: 이름, 학번, 팀 번호]`

## 1. Brief Description of the Visual Content

이 작품의 이름은 "뇌에서 재구성하는 그림"이다. 이 그림을 통해 사람이 물체를 인식할 때 어떤 특징으로
받아들이는지 알 수 있다. 그림은 특정 과일의 형태가 아니고, 그 과일의 색도 쓰지 않았다. 바나나 그림에는
노란색이 없고 토마토 그림에는 빨간색이 없다. 그런데 사람은 그 그림을 보고 과일을 알아보고, 그 과일에 맞는
색을 보는 것 같은 느낌을 받는다. 이 작품을 통해 우리가 보는 것은 그림에 있는 것만이 아니고, 뇌가 채워 넣은 것이라는 것을 느낄 수 있다.
`[확인 필요: 그림 1]`

## 2. Technical Details

### 2.1 만드는 순서

입력은 프롬프트와 seed로 구성된다. 아래의 순서에 따라 그림이 만들어진다.

1. SDXL base로 과일 사진을 생성한다.
2. 사진에 과일 색의 반대색을 섞는다. 사과에는 청록색, 서양 배에는 자홍색, 바나나에는 파란색이 섞인다.
3. 학습시킨 모듈이 이 사진을 줄 그림으로 생성한다. 모듈은 SD2 base 기반이다.

`[확인 필요: 파이프라인 그림]`

### 2.2 줄 그림

줄 그림의 형태는 우리가 직접 설계했다. 그림은 세로 줄로 이루어진다. 밝은 곳은 줄이 굵고 어두운 곳은 가늘다.

줄 색은 과일 색에 따라 정한다. 과일의 색은 쓰지 않고, 흰색과 그 반대색만 쓴다.

| 과일 | 쓰지 않는 색 | 줄 색 |
|---|---|---|
| 사과 | 빨강 | 흰색, 청록 |
| 서양 배 | 초록 | 흰색, 자홍 |
| 바나나 | 노랑 | 흰색, 파랑 |

### 2.3 모듈

학습 데이터는 우리가 직접 만들었다. 실제 사진에 반대색을 섞고, 그 사진을 2.2의 줄 그림으로 바꿨다.
학습 쌍은 색을 섞은 사진과 그 사진의 줄 그림으로 구성된다. 사진에서 짝을 계산해 조건부 모듈을 학습하는
방식은 ControlNet[5]과 같다.

모듈은 SD2 base의 UNet에 입력 채널 4개와 LoRA(rank 32)를 더한 것이다. 조건 사진을 VAE로 압축해 UNet 입력에
이어 붙인다. 이 방식은 InstructPix2Pix[4]를 따랐다. 새 입력 채널과 LoRA만 학습했다. 프롬프트에는 줄 색 이름을 넣는다.

학습은 두 번 했다.

- 1단계: SD2 base에서 시작해 얼굴 사진(FFHQ[6], 2,000장)으로 12,000단계.
- 2단계: 과일 사진(Fruits-360[7], 2,940장) 3 : 얼굴 사진 1로 5,000단계.

얼굴 사진에서는 성능이 제대로 나오지 않아서, 단색 느낌이 강한 과일에 집중했다.

두 데이터 모두 실제 사진이고 무료 라이선스다.

### 2.4 과일 색이 새는 문제

1단계 모듈은 금지한 색을 그림에 칠했다. 사과에 어두운 빨강이, 레몬에 노랑이 나왔다. 1단계 학습에는 과일
사진이 없었다.

2단계에서 두 가지를 바꿨다. 과일 사진을 학습에 넣었고, 손실에 색 항을 더했다. 색 항은 모듈이 예측한 그림을
VAE로 복원하고, 금지한 색이 나온 만큼 벌점을 준다. 빨간 과일이면 아래와 같다.

    L = L_noise + λ · mean( max(0, R − min(G, B)) ),   λ = 20

20GB 메모리 한도 때문에 256px 크기의 창 하나만 복원했다.

| 과일 자리 안에 남은 과일 색 | 1단계 | 2단계 |
|---|---|---|
| 사과 | 1.38% | 0.00% |
| 서양 배 | 6.84% | 1.69% |
| 바나나 | 1.82% | 0.00% |
| 오렌지 | 1.97% | 0.00% |
| 토마토 | 4.36% | 0.06% |
| 레몬 | 6.45% | 2.04% |

서양 배는 여덟 장 중 세 장에 초록이 남았다. 레몬은 네 장 중 한 장에 노랑이 남았다.

### 2.5 한계

- 줄이 톱니처럼 깨지는 곳이 있다.
- 바나나, 사과, 체리, 배는 잘 보인다. 포도와 수박은 알아보기 어렵다.
- 초록 과일은 노란색으로 계산되어 푸른색이 섞이는 일이 많다.
  `[확인 필요: 조명을 설정에 고정한 그림(자두, 배)을 실으면 여기 적는다]`

## 3. Artistic and Visual Design Considerations

뇌에서 만들어지는 그림에 초점을 맞추기 위해 그림의 구성 요소를 분석했다. 사람이 과일을 알아볼 때 쓰는 것은
색과 형태다. 우리는 이 두 가지를 그림에서 빼고, 사람이 그것을 채워 넣는지 보려고 했다.

색은 기억색 효과[9]를 이용했다. 회색 바나나가 노랗게 보이는 효과로, 사람은 과일의 색을 기억에서 가져온다.
그래서 그림에서 그 과일의 색을 뺐다. 색은 흰색과 반대색 하나만 썼다. 사과는 청록, 서양 배는 자홍, 바나나는
파랑이다. `[확인 필요: 참고한 작품과 그림의 출처]`

형태도 같은 방식이다. 그림에는 과일의 윤곽선이 없고 줄만 있다. 그런데 사람은 줄이 굵어지고 가늘어지는
자리를 이어서 과일의 형태로 본다. 가까이에서 보면 줄만 보이고, 멀리서 보거나 작게 보면 과일이 보인다.

과일을 고른 이유는 과일마다 색과 형태가 정해져 있기 때문이다. 바나나는 노랑, 사과는 빨강으로 누구나 알고
있다. 그래서 그림에 그 색이 없어도 사람은 그 색을 떠올린다.

## 4. How to Reproduce Experiments

환경은 Linux, NVIDIA GPU 20GB 한 개다. 모든 명령은 저장소 루트에서 실행한다.

```bash
# 1. 설치와 모델 내려받기 (SDXL base, SD2 base)
bash scripts/bootstrap.sh && source scripts/env.sh

# 2. 학습 데이터
python scripts/ffhq_fetch.py --exp configs/stripes/ffhq.yaml
python scripts/fruits360_fetch.py --exp configs/stripes/fruits360.yaml

# 3. 모듈 학습 (1단계 약 2시간 12분, 2단계 약 59분)
python scripts/barpix_train.py --exp configs/stripes/wavepix_final.yaml
python scripts/barpix_train.py --exp configs/stripes/wavepix_fruit.yaml

# 4. 과일 사진 생성 (사과, 바나나, 서양 배)
python scripts/stripe_faces.py --exp configs/stripes/fruits_r2.yaml
python scripts/stripe_faces.py --exp configs/stripes/fruits_r3.yaml
python scripts/stripe_faces.py --exp configs/stripes/fruits_r5.yaml

# 5. 줄 그림 생성 (사과, 바나나, 서양 배)
python scripts/barpix_sample.py --exp configs/stripes/wavepix_fruit.yaml \
  'experiment.apply.only=[red_apple_s0,red_apple_s1,red_apple_s2,red_apple_s3,banana_s0,banana_s1,banana_s2,banana_s3,pear_magenta_s0,pear_magenta_s1,pear_magenta_s2,pear_magenta_s3]'
```

과일 사진의 프롬프트와 seed는 `configs/stripes/fruits_r2.yaml`, `fruits_r3.yaml`, `fruits_r5.yaml`에 있다. 모듈의
프롬프트와 seed, 과일마다 섞는 색은 `configs/stripes/wavepix_fruit.yaml`에 있다. 사과와 바나나는 섞는 색을
사진에서 계산하고, 서양 배는 설정에서 정했다.

과일마다 사진을 seed 0~3으로 4장 만들고, 사진마다 줄 그림을 seed 0, 1로 2장 만들었다. 과일 하나에 줄 그림이
8장이다. 이 중에서 팀원이 눈으로 보고 골랐다. `[확인 필요: 실은 그림의 seed]`

프롬프트 문장은 LLM(Claude)과 브레인스토밍해서 정했다. 코드 작성에도 AI 코딩 도구를 썼다.

후처리는 크기 조정만 했다.

## 5. References

1. Podell et al., "SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis", 2023. https://arxiv.org/abs/2307.01952 (모델: `stabilityai/stable-diffusion-xl-base-1.0`)
2. Rombach et al., "High-Resolution Image Synthesis with Latent Diffusion Models", CVPR 2022. https://arxiv.org/abs/2112.10752 (모델: `Manojb/stable-diffusion-2-base`)
3. Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models", ICLR 2022. https://arxiv.org/abs/2106.09685
4. Brooks, Holynski, Efros, "InstructPix2Pix: Learning to Follow Image Editing Instructions", CVPR 2023. https://arxiv.org/abs/2211.09800
5. Zhang, Rao, Agrawala, "Adding Conditional Control to Text-to-Image Diffusion Models", ICCV 2023. https://arxiv.org/abs/2302.05543 `[확인 필요: 인용 원장에 추가]`
6. Karras, Laine, Aila, "A Style-Based Generator Architecture for Generative Adversarial Networks" (FFHQ 데이터셋), CVPR 2019. https://github.com/NVlabs/ffhq-dataset (CC BY-NC-SA 4.0, 256px 사본: Hugging Face `pravsels/FFHQ_256`)
7. Oltean, "Fruits-360 dataset" (original size). https://github.com/fruits-360/fruits-360-original-size (CC BY-SA 4.0)
8. Pang et al., "Structure-Aware Halftoning", SIGGRAPH 2008; Wang et al., "Image Quality Assessment: From Error Visibility to Structural Similarity", IEEE TIP 2004. https://doi.org/10.1109/TIP.2003.819861
9. Hansen, Olkkonen, Walter, Gegenfurtner, "Memory modulates color appearance", Nature Neuroscience 2006. `[확인 필요: 실제로 참고했는지 팀 확인 후 원장에 추가]`
10. 라이브러리: PyTorch, diffusers, transformers, accelerate, huggingface_hub, safetensors, NumPy, Pillow, OmegaConf 등. 버전과 라이선스는 `research/01-citation-ledger.md`. `[확인 필요: 최종본에 전체 목록 옮기기]`
11. AI 도구: Claude(코드 작성 보조, 프롬프트 브레인스토밍).
