# 모나리자 확대 착시

[6.37초 시연](demo/zoom.mp4) · [작은 컷](demo/small.png) · [큰 컷](demo/large.png) · [최종 PNG](demo/artwork.png) · [LoRA 비교](portraits/comparison.png)

## 변환 실험

E30의 생성 초상 두 장에 같은 노이즈 시드를 사용했다. 640×960, DDIM 28단계, SDXL Base 1.0이다. 사전학습 체크포인트는 지정 리비전을 사용했다. 모든 변환은 생성 중에 이루어졌고, PNG는 해당 실행의 최종 VAE 출력이다. [실험 설정](../../experiments/32-monalisa-zoom/RUNBOOK.md)

| 조건 | 94번 축소 RGB 오차 | 391번 축소 RGB 오차 | 육안 확인 |
| --- | ---: | ---: | --- |
| 유리 프롬프트, 일반 img2img | 0.0667 | 0.0589 | 초상으로 보임 |
| 유리 프롬프트, 축소 보정 0.70 | 0.0143 | 0.0123 | 세부가 변하지만 확대에서도 초상으로 보임 |
| 강한 노이즈, 일반 img2img | 0.1568 | 0.1387 | 유리 구조만 보임 |
| 강한 노이즈, 축소 보정 0.95 | 0.0177 | 0.0155 | 축소에서 얼굴이 돌아오지만 확대에서도 얼굴이 강함 |

첫 두 행은 64×96, 다음 두 행은 48×72에서의 평균 절대 RGB 오차다. 크기가 다른 행의 값은 각각 다른 측정 조건으로 해석한다. 픽셀 오차와 인식률은 서로 다른 지표다. [첫 실행](glass/settings.json) · [추가 노이즈 실행](fibers/settings.json)

## 유리 사이의 어두운 틈

작은 화면을 맞추는 조건에 주기적으로 어두운 세로 틈을 유지하는 조건을 더했다. 깨끗한 이미지 예측을 디코딩해, 좁은 통로 사이의 밝기를 낮추고 통로마다 평균색이 생성 초상의 해당 영역에 가까워지도록 보정했다. 보정 전후를 VAE로 다시 인코딩한 차이를 다음 DDIM 상태에 반영했다. 섬유 내부의 굴곡과 색 반사는 SDXL이 그렸다.

19개와 27개의 통로를 비교했다. 19개 버전은 72px 화면에서도 틈이 앞에 보여 인물의 전체 구도가 읽히기 어려웠다. 27개 버전에서는 391번의 얼굴과 손 위치가 함께 남고, 확대하면 다색의 유리 표면과 검은 틈이 먼저 눈에 들어왔다. 27개에서는 통로 수 외에 입력 명암 감마를 0.80으로 바꿨다. 따라서 두 조건의 차이를 통로 수만으로 설명할 수는 없다. [19개 조건](apertures/settings.json) · [27개 조건](apertures-27/settings.json)

## 모나리자 LoRA

C2RMF의 퍼블릭 도메인 복제본 한 장으로 SDXL Base U-Net의 attention에 rank 8 LoRA를 직접 학습했다. RTX 4080에서 400스텝에 277초가 들었고 PyTorch 최대 할당량은 5,535 MiB였다. 추론은 `Mona Lisa by Leonardo da Vinci`와 시드로 시작했다. 같은 두 시드에서 Base 및 100·200·400스텝을 비교했다. 100·200스텝에서 얼굴은 익숙한 인상에 가까워졌으나 94번은 손이 프레임 밖에 남았고, 391번에는 액자가 그려졌다. 400스텝에서는 두 시드 모두 그림 안에 얼굴과 겹친 손이 들어왔다. [학습 조건](training/training.json) · [학습 기록](training/progress.json) · [8장 비교](portraits/comparison.png)

## 선택과 재현

400스텝 초상을 사용한 27개 버전에서는 94번과 391번 모두 일관된 섬유 격자가 나왔다. 일반 img2img는 축소 화면에서도 초상이 흐려졌고, 생성 중 통로와 축소색을 유도한 변형은 초상의 배치를 되살렸다. 같은 목표 측정값에 대한 평균 절대 RGB 오차는 94번에서 0.2151 → 0.0179, 391번에서 0.2333 → 0.0167이었다. [같은 입력의 대조 조건](trained-apertures/settings.json)

최종 후보는 **400스텝 LoRA, 초상 시드 391, 편집 노이즈 시드 2048, 통로 31개**다. 27개보다 작은 화면에서 얼굴과 겹친 손이 밝게 읽혔고, 확대에서도 유리의 굴곡과 틈이 강하게 보였다. 31개 조건에서는 통로 폭과 노출도 함께 높였다. 확대 후에도 모나리자를 이미 아는 사람은 윤곽을 찾을 수 있으며, 이번 검수는 작성자의 육안 확인이다. [후보 설정](trained-apertures-31/settings.json)

두 번째 로컬 실행에서 텍스트·시드·팀 학습 체크포인트부터 다시 생성했다. 초상과 최종 PNG의 바이트 및 픽셀이 첫 실행과 일치했다. 최종 PNG SHA-256은 `be5ef0d6bca54f0e129224fea3d3ffd22c603904646c0b4fa32dd1f73b22138f`다. 시연은 이 PNG의 크기만 바꾸며, 디코딩한 첫 프레임과 마지막 프레임이 일치한다. 확대 전후 프레임을 영상에서 추출해 검수했다. 관객의 독립 첫 응답, 동일 크기 노출 시간 효과, KCLOUD 실행은 아직 미확인이다.

### 첫인상 테스트용 파일

관객별로 한 파일만 먼저 보여주고 “뭐가 보여?”라고 묻는다. 작은 컷 파일과 큰 컷 파일을 같은 사람에게 나란히 제시하면 앞선 이미지가 단서가 될 수 있다. 대조군은 동일 초상에 고전 RGB 띠 변환을 적용했다. [최종 작은 컷](demo/small.png) · [최종 큰 컷](demo/large.png) · [대조 작은 컷](demo/control-small.png) · [대조 큰 컷](demo/control-large.png)

### 재현 명령

`CreativeGen-Challenge`에서 실행한다. 학습에는 `peft==0.15.2`, 시연에는 FFmpeg를 사용했다. 아래 학습 명령은 어댑터를 재현할 때 실행한다. 추론 명령의 입력은 팀이 학습한 어댑터와 생성 설정이다.

```powershell
$exp = 'experiments/32-monalisa-zoom'
$run = 'runs/e32-monalisa-zoom'
$py = './.venv/Scripts/python.exe'
& $py "$exp/train_lora.py" "$exp/training-data/monalisa.jpg" "$run/training"
& $py "$exp/lora.py" "$run/portraits" "$run/training/step-400.safetensors" --seeds 391

$texture = 'Pure material study, edge-to-edge macro photograph of isolated parallel vertical light-guide fibers, hundreds of thin luminous threads with narrow RGB highlights against deep black gaps, dense vertical rhythm, strongly textured optical surface, flat front view'
$negative = 'portrait, human, face, eyes, hands, figure, painting, room, landscape, words, watermark, border'
& $py "$exp/render.py" "$run/trained-apertures-31" --portraits "$run/portraits" --checkpoint-stem step-400 --anchors 391 --low-width 64 --strength 0.95 --weights 0.84 --apertures 31 --aperture-half-width 0.245 --exposure-gamma 0.80 --exposure-gain 1.12 --skip-control --prompt $texture --negative $negative
& $py "$exp/make_demo.py" "$run/trained-apertures-31/391-84.png" "$run/demo"
```

학습 이미지의 공개 출처는 [C2RMF 복제본 라이선스](https://commons.wikimedia.org/wiki/File:Mona_Lisa,_by_Leonardo_da_Vinci,_from_C2RMF_retouched.jpg)다. 축소에서 남는 성분과 확대에서 읽히는 성분을 나누는 발상에는 [Factorized Diffusion](https://dangeng.github.io/factorized_diffusion/inverse.html) 선례가 있다. 이 실험에서는 SDXL의 중간 예측에 색유리 통로 제약을 주고 다음 latent를 보정했다.

## 31줄에서 줄 수를 줄인 비교

31줄의 확대 컷에서도 얼굴과 손을 너무 쉽게 읽을 수 있다는 피드백을 반영해, 같은 400스텝 LoRA의 391번 초상에서 13·16·19·22줄을 다시 생성했다. 시드 2048, 한 주기에서 통로가 차지하는 비율, 노출, 프롬프트, 보정 강도와 시점을 31줄과 맞췄다. 13줄은 확대에서 가장 추상적이지만 작은 컷에서도 초상 단서가 약했다. 16줄은 작은 컷에서 머리와 겹친 손이 읽혔고 확대했을 때 검은 틈과 색유리 결이 더 강했다. 19줄에서는 축소한 초상이 더 쉽게 읽혔으며 확대에서도 윤곽을 더 빨리 찾을 수 있었다. 22줄에서 다시 초상의 비중이 커졌다. 이 판단은 작성자의 육안 비교다.

현재 확대 착시 후보는 **16줄**, 작은 컷의 인식이 더 중요한 경우의 대조 후보는 **19줄**이다. 두 시연에서 시작 컷은 48px, 확대 컷은 480px 너비다. 각각의 첫 프레임과 마지막 프레임이 일치하며, 시연용 PNG가 원래 생성 결과와 바이트 단위로 일치함을 확인했다. [16줄 시연](demo-16/zoom.mp4) · [19줄 시연](demo-19/zoom.mp4) · [13줄 설정](reduced-13/settings.json) · [16줄 설정](reduced-16/settings.json) · [19줄 설정](reduced-19/settings.json) · [22줄 설정](reduced-22/settings.json)

## 색유리에서 RGB 파형으로

RGB 중 가장 큰 값이 31/255를 넘는 픽셀의 비율을 측정했다. 대화의 노무현 예시는 15.2%, 색유리 31줄은 43.9%, 색유리 16줄은 42.5%였다. 색유리 줄 수를 줄여도 고정된 통로 비율 때문에 표시되는 면적은 거의 줄지 않았다. 작품마다 인물과 조도가 다르므로 면적 차이만으로 인식을 설명할 수는 없다. 노무현 이미지는 이 비교에만 열었고 생성 코드에는 넣지 않았다.

우선 최종 생성 초상을 고전적인 얇은 RGB 띠로 변환했다. 같은 파형을 디노이징 도중 VAE에 적용하는 시험에서는 13줄이 25.8%, 16줄이 28.7%까지 밝게 번졌고, RGB 경계에 얼룩이 생겨 파형의 색 분리도 흐려졌다. [VAE 조건 13줄](waveform-13/settings.json) · [VAE 조건 16줄](waveform-16/settings.json)

새 시안은 팀이 학습한 LoRA로 초상을 생성하면서 DDIM 8·15·22단계의 깨끗한 이미지 예측을 기록했다. 최종 초상의 채널 값이 각 흰색·RGB 띠의 폭을 결정한다. 중간 예측의 명암 변화가 줄 위치를, RGB 변화 크기가 색 띠 사이 간격을 결정한다. 개별 줄의 면적을 가로로 합친 값이 위치 변화와 무관하게 목표 RGB와 일치함을 렌더러에서 확인했다. 파형은 기록한 생성 상태를 표시하는 코드의 출력이며 그대로 디코딩한 VAE 출력과 구분된다. [생성 추적 설정](trace-waveform/settings.json) · [파형 설정](trace-waveform/waveform-settings.json)

파형 시안의 16줄은 밝은 면적 20.3%, 19줄은 21.4%다. 작게 볼 때 19줄에서 모나리자가 더 잘 남고, 확대했을 때는 16줄에서 초상보다 개별 신호가 먼저 보였다. 이 순위는 작성자의 육안 판단이다. 두 시연에서 동일한 PNG를 40px에서 480px로 확대한다. [파형 16줄 시연](signal-demo-16/zoom.mp4) · [파형 19줄 시연](signal-demo-19/zoom.mp4)

## 두꺼운 12줄 최종 후보

사용자가 전해 준 예비 관찰에서, 두꺼운 12줄을 휴대폰으로 봤을 때 첫 반응이 모나리자였고 아이패드에서는 인식이 더 어려웠다. 관찰자 수, 실제 표시 각도와 시청 거리, 두 기기에서의 동일인 여부는 기록되지 않았다. 같은 기기에서 크기만 바꾼 검증을 위해 80px와 480px 컷을 같은 캔버스에 두고 2초씩 보여주는 익명 영상을 만들었다. 참여자 첫 응답은 수집 대기 중이다. [진행과 기록](first-impression/README.md)

후보는 팀 학습 LoRA 400스텝, 시드 391, DDIM 28스텝, 관찰 시점 8·15·22단계, 12줄, 폭 계수 0.35다. 같은 초상·12줄·폭 계수를 쓰고 생성 중간 예측의 변화만 없앤 대조도 만들었다. 가로 채널 면적은 두 렌더에서 모두 원래 RGB를 보존하지만, 실제 중간 예측을 사용하면 파형 중심과 색 띠 간격이 달라진다. [12줄 시연](signal-demo-12-thick/zoom-slow.mp4) · [파형 위치 대조](trace-ablation/comparison-12.png) · [후보 설정](trace-waveform-thick/waveform-settings.json)

로컬에서 체크포인트와 텍스트·시드로부터 초상, 중간 예측, 최종 파형을 다시 생성했다. 최종 PNG의 SHA-256은 `c89939b12414d1fa5fbdcf08eafe20a83e1808929fe172ac76199804beb7f2ba`로 기존 후보와 바이트 단위로 일치했다. [로컬 재현 PNG](recheck-12/signal-12.png)

```powershell
$run = 'runs/e32-monalisa-zoom'
$exp = 'experiments/32-monalisa-zoom'
$py = './.venv/Scripts/python.exe'
& $py "$exp/lora.py" "$run/recheck-12" "$run/training/step-400.safetensors" --seeds 391 --trace 8 15 22
& $py "$exp/trace_waveform.py" "$run/recheck-12" --counts 12 --gain 0.35
```
