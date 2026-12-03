# E05 · 최종본 판단과 인식·재현 확인

2026-11-19 KST · Astra xhigh 검토 / Sol high 실행

**E04를 최종 영상과 포스터 스틸의 기준본으로 채택한다.** 영상 192프레임을 디코딩하고 12개 시점의 흐름, 1280×720 원본 세 장과 축소 비교판을 확인했다. 첫 2초에는 오른쪽 벽의 가는 자루·이·장식 손잡이가 열쇠로 읽힌다. 약 3초에는 손잡이 안이 메워지고, 4초 부근에는 왼쪽 본체와 오른쪽 그림자 양쪽에서 날개 같은 돌기가 자란다. 마지막 2초에는 들린 날개와 긴 꼬리가 남는다. 고정 구도에서 회전이 한 번에 이어지는 것이 이 작품의 장점이다. 45° 컷은 전환 설명에 쓰고 포스터에서는 0°와 90°를 크게 보여 주는 것을 권한다. [영상](../../runs/e04-final-render/quarter-turn.mp4) · [세 컷](../../runs/e04-final-render/comparison.png) · [제작 결과](../../runs/e04-final-render/RESULT.md)

**관객에게 확인할 부분은 새의 인식이다.** 축소하면 뾰족한 세 갈래가 잎 달린 가지로도 보일 수 있다. 본체의 복셀 층과 날개 끝의 작은 틈은 확대하면 눈에 띈다. 현재 정면 열쇠/새 IoU는 0.9664/0.9788이고 열쇠의 +9° IoU는 0.4886이다. 가는 날개와 손잡이 구멍을 다시 깎기 전에 실제 관객이 짧은 노출에서 무엇을 읽는지 확인한다. [각도별 검증](../../runs/e04-final-render/angles.csv)

## 1 · 3명 인식 확인

1. 팀 진행자는 작품·제목·이 대화를 본 적 없는 3명에게 개별 진행한다. 번호만 붙은 PNG를 중립 폴더에 준비한다. 두 장을 같은 화면에서 **640×360으로 각 2초** 보여 준 뒤 숨긴다. P1·P3은 **01→02**, P2는 **02→01** 순서다. 각 장마다 “오른쪽 벽의 어두운 모양이 무엇처럼 보였나요? 처음 떠오른 것 하나를 말해 주세요. 모르겠다고 해도 됩니다.”라고 묻는다. 두 응답이 끝날 때까지 제목·정답·영상·다른 사람의 답을 보여 주지 않는다. [01](../../runs/e04-final-render/recognition/01.png) · [02](../../runs/e04-final-render/recognition/02.png)
2. [빈 응답표](responses.csv)를 `runs/e05-release-check/responses.csv`에 복사하고 원문을 그대로 기록한다. 채점 키는 진행자만 본다. **01은 새**(제비 등 조류명, bird), **02는 열쇠**(키, key 등)로 대상을 하나 식별하면 1점이다. “새 같아요”는 인정하고 날개만 언급, 가지, 모름, 불분명한 복수 답변은 원문을 보존하고 0점으로 센다. 미수집 칸은 비워 둔다. Sol이 외부로 연락해야 한다면 팀이 정한 대상과 발송 승인을 먼저 확인한다. 응답을 기다리는 동안 KCLOUD 작업은 진행한다.
3. **열쇠·새 각각 2/3 이상**이면 인식 확인 통과다. 한 대상이라도 미달이면 오답이 몰린 대상과 실제 화면 크기를 Astra에 전달한다. 시선이나 크기 문제라면 구도·대비 수정 한 가지, 실루엣 자체를 다른 물체로 일관되게 읽으면 해당 형상을 검토한다. 수정 시 버전을 분리하고 새 3명으로 재확인한다. 이 소표본은 작품 채택을 위한 팀 기준이다.

## 2 · 단일 20 GB KCLOUD 재현

포스터와 write-up에 쓸 결과는 단일 20 GB KCLOUD GPU 추론으로 재현해야 한다. 작품 경로 **E01 → E02 → E04**를 먼저 실행하고 **E02 → E03**의 기술 비교를 이어서 재현한다. 최초·재시도 원본 각 8장과 E03 편집 12장으로 총 28회다. [공식 규정](https://generative-models.kaist.ac.kr/creativegen/#5-outputs-and-reproducibility) · [팀 접속 가이드](../../sources/KCLOUD-VPN-VM-Connection-Guide-210830.pdf)

**준비물.** [소스 전용 ZIP](../../runs/e05-release-check/kcloud-source.zip)은 실험 코드·설정과 로컬 기준 해시·수치만 담는다. 생성 이미지, 메시, 영상, 가중치와 가상환경은 패키지에서 제외했다. 로컬 재패키징은 `.\.venv\Scripts\python.exe experiments/05-release-check/replay.py pack`이다. 원래 설정 파일 바이트를 유지한다. [실행기](replay.py)

**접속과 환경.** 팀 VPN과 할당 VM의 기존 접속 경로를 이용한다. 서버 주소나 대화형 로그인이 필요하면 해당 항목만 사용자에게 요청한다. VM에서 GPU 모델·메모리·드라이버를 확인한다. ZIP을 VM의 개인 작업 경로에 전송하고 그 경로에서 다음을 실행한다. 새 폴더를 사용해야 기존 PNG 자동 건너뛰기가 실제 생성으로 집계되지 않는다.

```bash
archive="$(realpath kcloud-source.zip)"
sha256sum "$archive"
work="$(mktemp -d "$PWD/creativegen-e05-XXXXXX")"
cd "$work"
python3 -m zipfile -e "$archive" .
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv | tee environment-gpu.txt
df -h .
ffmpeg -hide_banner -encoders | grep libx264
ffprobe -version
```

기존 팀 환경이 로컬 버전과 호환되면 활성화한다. 새 환경이고 드라이버가 cu124와 호환되면 아래 조합을 사용한다. FFmpeg·ffprobe 및 libx264 필요. 여러 GPU가 보이는 VM에서는 할당받은 GPU 하나를 선택한다.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install diffusers==0.33.1 transformers==4.51.3 accelerate==1.6.0 huggingface-hub==0.30.2 tokenizers==0.21.4 safetensors==0.5.3 numpy==2.1.3 scipy==1.14.1 Pillow==11.2.1
python -m pip check
python -m pip freeze > environment-pip.txt
python -c 'import torch; assert torch.cuda.device_count()==1; print(torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory)'
```

두 단계에서 같은 `HF_HOME`을 명시한다. 팀 캐시가 있으면 그 경로를 쓴다. SDXL 리비전 `462165984030d82259a11f4367a4eed129e94a7b`이 온전히 캐시되어 있으면 오프라인 실행이 가능하다. 캐시가 비었으면 첫 E01 실행에 모델 다운로드가 필요하다. E03은 해당 캐시를 오프라인으로 읽는다. [모델 고정 설정](../01-shadow-pilot/pilot.json)

```bash
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
set -e -o pipefail
python experiments/05-release-check/replay.py artwork 2>&1 | tee artwork.log
# 작품 단계의 종료 상태와 비교 보고서를 확인한 뒤 실행
python experiments/05-release-check/replay.py feedback 2>&1 | tee feedback.log
```

| 확인할 결과 | 사전 기준 |
| --- | --- |
| 원본 생성·선별 | VM의 빈 작업 폴더에서 E01 16장 신규 생성. E02 기하 평가 20/64, 정면 통과 2개, 우선 후보 7012/7023, 선택 OBJ SHA-256 일치 |
| 영상·스틸 | 0° TP/FP/FN 777/0/27, 90° 1295/0/28, 정면 구멍 보존, 10각 마스크 차이 0, 두 끝점 벽 차폐 대조 오차 0. 세 스틸 디코딩 RGB와 1280×720·24 fps·192프레임·8초 H.264 영상 확인 |
| 기술 비교 | 같은 조건의 시드 6쌍, 편집 12회·108스텝, 형상 보존 일반 6/6과 재투영 0/6, 재투영 0승. 쌍별·각도별 기록 대조 |

각 단계가 완료되면 `comparison-artwork.json`과 `comparison-feedback.json`에 관측값과 차이 필드가 남는다. 종료 코드 0은 등록된 로컬 기준과 일치, 2는 대조 필요다. 다른 오류로 단계가 중단되면 마지막 성공 출력과 로그를 보존한다. GPU·패키지 차이가 있으면 원본 RGB → 마스크 → 선별·OBJ → 각도표 → 스틸 → 영상 순서로 최초 차이를 찾는다. MP4 파일 해시만 다를 때는 형식과 디코딩한 192프레임을 비교한다. 디코딩 RGB까지 같으면 컨테이너 차이, 다르면 프레임별 픽셀 차이와 시작·중간·끝 육안 결과를 기록해 Astra에 전달한다.

새 OBJ 해시가 달라 E04가 멈추면 해당 생성물과 IoU 차이를 보존한다. 별도 폴더에서 보존 OBJ를 렌더하면 렌더 단계만 분리해 진단할 수 있다. 이 실행은 **저장 자산 렌더 재현**으로 표기한다. E03의 고정 입력 해시에서 멈추면 PNG·CSV·NPZ 포맷 차이인지 디코딩 마스크·숫자·배열도 다른지 확인한다. 기준 해시를 덮어써 성공 처리하지 않는다. 재시도 시 생성기의 raw 검증을 활용하고, E02 부분 실행은 보존한 뒤 빈 출력 폴더를 사용한다. E03은 개별 `run.py generate`, `run.py score`, `replay.py check-feedback` 순으로 재개할 수 있다. [단계별 명령과 출력 경로](replay.py)

**Sol 인계 지점.** 원격 환경·로그·메모리·소요 시간·비교 보고서·새 결과물을 회수하고 시작·중간·끝을 직접 연다. `runs/e05-release-check/RESULT.md`에 실제 응답과 대상별 점수, 실제 KCLOUD 장치·실행 경로·산출물 일치 여부와 차이 원인을 적는다. 인식과 재현이 함께 통과하면 E04를 포스터·발표용으로 확정한다. 응답이나 VM 접근이 대기 중이면 독립적으로 끝낸 작업과 남은 조건을 구분해 인계한다. 이후 포스터·write-up에 추가로 넣는 그림·수치도 해당 코드와 KCLOUD 재현 산출물을 연결한다.
