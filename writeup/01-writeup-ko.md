# 뇌에서 재구성하는 그림

Hanjun Kim (20210181) / Dongmin Kim (20230077) / Seungmin Shin (20210341)

## 1. Brief Description of the Visual Content

이 작품의 이름은 "뇌에서 재구성하는 그림"이다. 이 그림을 통해 사람이 물체를 인식할 때 어떤 특징으로
받아들이는지 알 수 있다. 그림은 특정 과일의 형태가 아니고, 그 과일의 색도 쓰지 않았다. 바나나는 노란 줄 없이,
사과는 빨간 줄 없이 그렸고, 우리 측정(2.4)으로는 과일 자기 색 픽셀이 거의 남지 않았다. 작게 보면 과일을 알아볼 수
있고, 익숙한 과일 색이 느껴질 수 있다. 이 작품을 통해 우리가 보는 것은 그림에 있는 것만이 아니고, 뇌가 채워 넣은 것도 있다는 것을 느낄 수 있다.

![사과](figures/apple_picture.png){width=24%} ![사과 작게](figures/apple_picture.png){width=6%} ![서양 배](figures/pear_picture.png){width=24%} ![서양 배 작게](figures/pear_picture.png){width=6%} ![바나나](figures/banana_picture.png){width=24%} ![바나나 작게](figures/banana_picture.png){width=6%}

그림 1. 사과, 서양 배, 바나나. 각 그림 아래는 같은 그림을 작게 줄인 것이다.

## 2. Technical Details

### 2.1 만드는 순서

입력은 프롬프트와 seed로 구성된다. 아래의 순서에 따라 그림이 만들어진다.

1. SDXL base[1]로 과일 사진을 생성한다.
2. 사진에 과일 색의 반대색을 섞는다. 사과에는 청록색, 서양 배에는 자홍색, 바나나에는 파란색이 섞인다.
3. 학습시킨 모듈이 이 사진을 줄 그림으로 생성한다. 모듈은 SD2 base[2] 기반이다.

![사과 사진](figures/apple_photo.png){width=24%} ![서양 배 사진](figures/pear_photo.png){width=24%} ![바나나 사진](figures/banana_photo.png){width=24%}

그림 2. 2.1의 1번 단계에서 SDXL base가 만든 과일 사진. 그림 1은 이 사진에서 만들어졌다.

### 2.2 줄 그림

줄 그림의 형태는 우리가 직접 설계했다. 그림은 세로 줄로 이루어진다. 밝은 곳은 줄이 굵고 어두운 곳은 가늘다.

줄 색은 과일 색에 따라 정한다. 과일의 색은 쓰지 않고, 검은 바탕에 흰색과 그 반대색만 쓴다.

| 과일 | 쓰지 않는 색 | 줄 색 |
|---|---|---|
| 사과 | 빨강 | 흰색, 청록 |
| 서양 배 | 초록 | 흰색, 자홍 |
| 바나나 | 노랑 | 흰색, 파랑 |

### 2.3 모듈

학습 데이터는 우리가 직접 만들었다. 실제 사진에 색을 섞고, 그 사진을 2.2의 줄 그림으로 바꿨다.
학습 쌍은 색을 섞은 사진과 그 사진의 줄 그림으로 구성된다.

모듈은 SD2 base의 UNet에 입력 채널 4개와 LoRA[3](rank 32)를 더한 것이다. 조건 사진을 VAE로 압축해 UNet 입력에
이어 붙인다. 이 방식은 InstructPix2Pix[4]를 따랐다. 입력 층과 LoRA만 학습했다. 프롬프트에는 줄 색 이름을 넣는다. 그림은 DDIM[10]으로 샘플링한다.

학습은 두 번 했다.

- 1단계: SD2 base에서 시작해 얼굴 사진(FFHQ[5], 2,000장)으로 12,000단계.
- 2단계: 과일 사진(Fruits-360[6], 2,940장) 3 : 얼굴 사진 1로 5,000단계.

두 데이터 모두 실제 사진이고 무료 라이선스다. 처음에는 얼굴 사진으로 학습했지만, 얼굴에서는 성능이 제대로
나오지 않아서 단색 느낌이 강한 과일에 집중했다.

### 2.4 과일 색이 새는 문제

1단계 모듈은 금지한 색을 그림에 칠했다. 사과에 어두운 빨강이, 레몬에 노랑이 나왔다. 1단계 학습에는 과일
사진이 없었다.

2단계에서 두 가지를 바꿨다. 과일 사진을 학습에 넣었고, 손실에 색 항을 더했다. 색 항은 모듈이 예측한 그림을
VAE로 복원하고, 금지한 색이 나온 만큼 벌점을 준다. 빨간 과일이면 아래와 같다.

    L = L_noise + λ · mean( max(0, R − min(G, B)) ),   λ = 20

L_noise는 DDPM[9]의 노이즈 예측 손실이다. 그림 전체를 복원하면 GPU 메모리가 부족해서, 학습 때마다 그림의 일부만 복원해 벌점을 계산했다.

| 과일 안의 과일 색 픽셀 | 1단계 | 2단계 |
|---|---|---|
| 사과 | 1.26% | 0.00% |
| 서양 배 | 6.84% | 1.69% |
| 바나나 | 2.89% | 0.02% |
| 오렌지 | 1.93% | 0.00% |
| 레몬 | 6.01% | 1.97% |

RGB를 0~1로 볼 때 과일 색 쪽으로 0.10 넘게 기운 픽셀을 센다(사과: 빨강이 초록·파랑 중 작은 값보다 0.10 넘게 큼). 세는 곳은 과일 영역(사진에서 과일 색이 보이는 곳)이다. 값은 그림 8장(사진 4장 × seed 2개)의 평균이고, 저장한 그림에서 쟀다(4절 7번). 서양 배는 여덟 장 중 세 장에 초록이 남았다. 레몬은 사진 네 장 중 한 장에서 노랑이 남았다.

![1단계](figures/pear_stage1.png){width=32%} ![2단계](figures/pear_stage2.png){width=32%}

![1단계 확대](figures/pear_stage1_zoom.png){width=32%} ![2단계 확대](figures/pear_stage2_zoom.png){width=32%}

그림 3. 위: 그림 1의 서양 배(같은 사진, 같은 seed)를 1단계 모듈(왼쪽)과 2단계 모듈(오른쪽)로 그린 그림. 아래: 두 그림에서 배 안의 같은 200px 영역을 3배로 키운 것. 1단계에서는 줄 가장자리에 초록이 보이고 2단계에서는 보이지 않는다.

### 2.5 한계

- 줄이 톱니처럼 깨지는 곳이 있다.
- 바나나, 사과, 서양 배는 잘 보인다. 포도와 수박은 알아보기 어렵다.
- 서양 배는 사진에서 계산한 색이 맞지 않아서, 섞는 색을 설정에서 정했다.

## 3. Artistic and Visual Design Considerations

뇌에서 만들어지는 그림에 초점을 맞추기 위해 그림의 구성 요소를 분석했다. 사람이 과일을 알아볼 때 쓰는 것은
색과 형태다. 우리는 이 두 가지를 그림에서 빼고, 사람이 그것을 채워 넣는지 보려고 했다.

색은 기억색 효과[7]를 이용했다. 회색 바나나가 노랗게 보이는 효과로, 사람은 과일의 색을 기억에서 가져온다.
그래서 줄에서 그 과일의 색을 뺐다. 줄은 검정, 흰색, 반대색 하나만 쓴다. 사과는 청록, 서양 배는 자홍, 바나나는
파랑이다. 그래도 과일 색 쪽으로 기운 픽셀이 조금 남는다(2.4).

형태도 같은 방식이다. 그림에는 과일의 윤곽선이 없고 줄만 있다. 그런데 사람은 줄이 굵어지고 가늘어지는
자리를 이어서 과일의 형태로 본다. 가까이에서 보면 줄만 보이고, 멀리서 보거나 작게 보면 과일이 보인다.

과일을 고른 이유는 과일마다 색과 형태가 정해져 있기 때문이다. 바나나는 노랑, 사과는 빨강으로 누구나 알고
있다. 그래서 그림에 그 색이 없어도 사람은 그 색을 떠올릴 수 있다.

## 4. How to Reproduce Experiments

환경은 Linux, NVIDIA GPU 20GB 한 개다. 모든 명령은 제출한 코드 폴더에서 실행한다(같은 코드:
https://github.com/UnripePlum/creativeGen/tree/feature/stripe-colour-bands/submission). 학습된 체크포인트 두 개가
들어 있어서 2번과 3번은 건너뛰어도 된다. 4~8번이 실은 그림과 표를 모두 만든다.

```bash
# 1. 설치와 모델 내려받기 (SDXL base, SD2 base)
bash scripts/bootstrap.sh && source scripts/env.sh

# 2. 학습 데이터
uv run --frozen python scripts/ffhq_fetch.py --exp configs/stripes/ffhq.yaml
uv run --frozen python scripts/fruits360_fetch.py --exp configs/stripes/fruits360.yaml

# 3. 모듈 학습 (1단계 약 2시간 12분, 2단계 약 59분)
uv run --frozen python scripts/barpix_train.py --exp configs/stripes/wavepix_final.yaml
uv run --frozen python scripts/barpix_train.py --exp configs/stripes/wavepix_fruit.yaml

# 4. 과일 사진 생성 (사과, 바나나, 서양 배, 7번에 쓰는 오렌지와 레몬)
uv run --frozen python scripts/stripe_faces.py --exp configs/stripes/fruits_r2.yaml
uv run --frozen python scripts/stripe_faces.py --exp configs/stripes/fruits_r3.yaml
uv run --frozen python scripts/stripe_faces.py --exp configs/stripes/fruits_r5.yaml

# 5. 줄 그림 생성 (사과, 바나나, 서양 배)
A=red_apple_s0,red_apple_s1,red_apple_s2,red_apple_s3
B=banana_s0,banana_s1,banana_s2,banana_s3
C=pear_magenta_s0,pear_magenta_s1,pear_magenta_s2,pear_magenta_s3
uv run --frozen python scripts/barpix_sample.py --exp configs/stripes/wavepix_fruit.yaml \
  "experiment.apply.only=[$A,$B,$C]"

# 6. 그림 3 왼쪽: 같은 서양 배를 1단계 체크포인트로 그림
uv run --frozen python scripts/barpix_sample.py --exp configs/stripes/wavepix_fruit.yaml \
  experiment.output_subdir=stripes/wavepix_final experiment.apply.output_subdir=stripes/fig3_stage1 \
  'experiment.apply.only=[pear_magenta_s2]'

# 7. 2.4의 표: 과일 다섯 가지를 두 체크포인트로 그린 뒤 잰다
bash scripts/colour_table.sh

# 8. 그림 3 아래: 두 배 그림의 같은 영역 (480, 552, 680, 752)을 3배로 키움
uv run --frozen python scripts/fig3_crop.py --exp configs/stripes/wavepix_fruit.yaml
```

과일 사진의 프롬프트와 seed는 `configs/stripes/fruits_r2.yaml`, `fruits_r3.yaml`, `fruits_r5.yaml`에 있다. 모듈의
프롬프트와 seed, 과일마다 섞는 색은 `configs/stripes/wavepix_fruit.yaml`에 있다. 사과와 바나나는 섞는 색을
사진에서 계산하고, 서양 배는 설정에서 정했다.

과일마다 사진을 seed 0~3으로 4장 만들고, 사진마다 줄 그림을 seed 0, 1로 2장 만들었다. 과일 하나에 줄 그림이
8장이다. 이 중에서 팀원이 눈으로 보고 골랐다.
실은 그림은 사과(사진 seed 0, 줄 그림 seed 0), 서양 배(사진 seed 2, 줄 그림 seed 1), 바나나(사진 seed 3,
줄 그림 seed 0)다.

프롬프트 문장은 LLM(Claude)과 브레인스토밍해서 정했다. 코드 작성에도 AI 코딩 도구를 썼다.

후처리는 자르기(그림 3의 확대 영역)와 크기 조정만 했다.

## 5. References

1. Podell et al., "SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis", 2023. https://arxiv.org/abs/2307.01952 (모델: `stabilityai/stable-diffusion-xl-base-1.0`)
2. Rombach et al., "High-Resolution Image Synthesis with Latent Diffusion Models", CVPR 2022. https://arxiv.org/abs/2112.10752 (모델: `Manojb/stable-diffusion-2-base`)
3. Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models", ICLR 2022. https://arxiv.org/abs/2106.09685
4. Brooks, Holynski, Efros, "InstructPix2Pix: Learning to Follow Image Editing Instructions", CVPR 2023. https://arxiv.org/abs/2211.09800
5. Karras, Laine, Aila, "A Style-Based Generator Architecture for Generative Adversarial Networks" (FFHQ 데이터셋), CVPR 2019. https://github.com/NVlabs/ffhq-dataset (CC BY-NC-SA 4.0, 256px 사본: Hugging Face `pravsels/FFHQ_256`) 사진에 색을 섞고 줄 그림으로 바꿔 학습에 썼다.
6. Oltean, "Fruits-360 dataset" (original size); Mureşan, Oltean, "Fruit recognition from images using deep learning", Acta Univ. Sapientiae, Informatica 10(1), 2018. https://github.com/fruits-360/fruits-360-original-size (CC BY-SA 4.0) 사진을 흰 바탕에 놓고 색을 섞어 줄 그림으로 바꿔 학습에 썼다.
7. Hansen, Olkkonen, Walter, Gegenfurtner, "Memory modulates color appearance", Nature Neuroscience 2006.
8. 라이브러리: PyTorch 2.4.1, diffusers 0.36.0, transformers 4.57.6, accelerate 1.15.0, safetensors 0.8.0, huggingface_hub 0.36.2, NumPy 2.2.6, Pillow 12.3.0, OmegaConf 2.4.0.
9. Ho, Jain, Abbeel, "Denoising Diffusion Probabilistic Models", NeurIPS 2020. https://arxiv.org/abs/2006.11239
10. Song, Meng, Ermon, "Denoising Diffusion Implicit Models", ICLR 2021. https://arxiv.org/abs/2010.02502
