# CreativeGen Team 07 · 형태 착시와 색 착시

현재 기준 시안은 **청록색 조명 속 토마토를 12·14·16줄로 재구성**한 작품이다. 가까이서 색 획이 보이고, 작게 보면 획의 평균색으로 원래 물체의 밝기와 형태를 읽는 방식이다. 16줄의 작은 시안에서 둥근 외곽을 더 쉽게 볼 수 있었고, 토마토의 즉시 식별이나 붉은색 인상은 관객 실험으로 확인하지 않았다. [줄 수 비교](runs/e45-waveform-color/tomato-single-counts.png) · [색과 형태 실험 기록](runs/e45-waveform-color/RESULT.md)

## 팀이 가져갈 코드

| 위치 | 내용 |
| --- | --- |
| [45-waveform-color/tomato.py](experiments/45-waveform-color/tomato.py) | 토마토 밴드 생성, 축소 비교, RGB 제약 검사. 14·16줄 비교를 바로 다시 만들 수 있다. |
| [17-memory-color/generate.py](experiments/17-memory-color/generate.py) | SDXL Base로 청록 조명의 토마토를 생성하며 디노이징 중 팔레트를 제어한 코드. 기존 기준 장면의 시드는 113이다. |
| [45-waveform-color/probe.py](experiments/45-waveform-color/probe.py) | 모나리자 12줄 위 같은 회색 획의 주변색만 바꾼 대조. |
| [32-monalisa-zoom/train_lora.py](experiments/32-monalisa-zoom/train_lora.py) | 팀이 학습한 SDXL LoRA의 최소 예제. 퍼블릭 도메인 회화 이미지 한 장으로 학습한 별도 실험이다. [학습 기록](runs/e32-monalisa-zoom/training/training.json) |
| [37-signal-adapter/train.py](experiments/37-signal-adapter/train.py) | LoRA에 기본 디노이징 손실과 구조·색 보조 손실을 더했던 이전 실험. 새 토마토 학습에서는 데이터와 목적 함수를 검토한 뒤 코드 출발점으로 사용할 수 있다. |

## 기준 시안 다시 만들기

프로젝트 루트에서 실행한다. 비교판 재생성에는 CUDA가 필요 없다.

```bash
python -m pip install pillow==11.2.1 numpy==2.1.3 scipy==1.14.1
python experiments/45-waveform-color/tomato.py runs/e17-memory-color/final/tomato-113.png runs/replay-tomato
```

생성부터 재실행하려면 Python 3.12 환경에 GPU에 맞는 PyTorch를 설치한다. 원래 환경은 torch 2.6.0+cu124, diffusers 0.33.1, transformers 4.51.3, accelerate 1.6.0, peft 0.15.2, safetensors 0.5.3, huggingface-hub 0.30.2를 사용했다. SDXL Base의 FP16 체크포인트는 Hugging Face 캐시에 미리 둔다. 기본 캐시 위치는 프로젝트의 .venv/huggingface이고, HF_HOME으로 바꿀 수 있다.

```bash
python -m pip install diffusers==0.33.1 transformers==4.51.3 accelerate==1.6.0 peft==0.15.2 safetensors==0.5.3 huggingface-hub==0.30.2
export HF_HOME="$PWD/.venv/huggingface"
huggingface-cli download stabilityai/stable-diffusion-xl-base-1.0 --revision 462165984030d82259a11f4367a4eed129e94a7b --include "*.json" "*.txt" "*.fp16.safetensors" "*.model"
python experiments/17-memory-color/generate.py runs/replay-color --palette --select 371 113
python experiments/45-waveform-color/tomato.py runs/replay-color/tomato-113.png runs/replay-tomato
```

PowerShell에서는 export 한 줄을 `$env:HF_HOME = "$PWD/.venv/huggingface"`로 바꾼다.

## 새 학습을 비교할 기준

현재 토마토 PNG는 **비교용 산출물**이다. 토마토 장면에는 SDXL 추론 제어를 썼고 줄은 코드로 만들었다. 두 효과를 함께 학습한 체크포인트는 현재 이 저장소에 없다. 새 학습의 결과는 같은 크기에서 시각적으로 비교하고, 줄 변환과 색 투영을 적용하기 전의 SDXL 출력도 저장하면 학습이 맡은 부분을 확인할 수 있다. 제출용 학습 데이터는 출처와 사용 조건을 먼저 확인한다. [공식 입력·학습 데이터 규정](https://generative-models.kaist.ac.kr/creativegen/#4-data-and-inputs)
