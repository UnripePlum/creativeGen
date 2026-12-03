# shadowgen

KAIST CreativeGen Challenge 과제 구현: 텍스트 프롬프트와 seed만으로 그림자-드로잉 아트를 만드는 파이프라인.
과제 규칙과 설계 결정은 `CLAUDE.md`에 있다.

## 구성

| 경로 | 역할 |
|---|---|
| `configs/defaults.yaml` | 모든 설정값(모델 id·revision·파일 목록·dtype·해상도·경로·GPU 대기 임계값·디스크 여유분) |
| `src/shadowgen/config.py` | 설정 로더: defaults → 실험 파일(`--exp`) → `key=value` 덮어쓰기, 불변 객체 반환 |
| `src/shadowgen/models/registry.py` | 사전학습 생성 가중치를 불러오는 유일한 곳 (`load_sdxl`, `load_sd2`) |
| `src/shadowgen/gpu_guard.py` | GPU 작업 직렬화(flock) + 다른 프로세스가 GPU를 비울 때까지 대기 |
| `src/shadowgen/manifest.py` | 실행 기록 JSONL(append-only): seed, 설정, 산출물, 점수, 시간, 최대 VRAM |
| `scripts/` | `env.sh`(환경 변수), `bootstrap.sh`(원격 설치), `remote.sh`(로컬→원격), 모델 다운로드·점검 스크립트 |

## 설치 (새 머신)

전제: Linux x86_64, NVIDIA GPU(드라이버가 CUDA 12.4 이상 지원), `curl`, `tmux`, `rsync`, ssh 접속.
시스템 Python·전역 패키지는 쓰지 않는다. uv, Python 3.10, 가상환경, 캐시는 모두 프로젝트 디렉터리 안
(`.tools/`, `.venv/`, `.cache/`)에 생긴다. 필요한 디스크: 약 16 GB.

1. 로컬에서 `.env.example`을 `.env`로 복사하고 ssh 호스트 별칭과 원격 디렉터리를 적는다.
2. 코드 올리기: `scripts/remote.sh push`
3. 원격 설치(uv → `uv sync --frozen` → 모델 다운로드):
   `scripts/remote.sh run-bg bootstrap bash scripts/bootstrap.sh`
   진행 로그: 원격 `outputs/logs/bootstrap.log`
4. 점검:
   ```
   scripts/remote.sh run uv run --frozen python -m shadowgen.gpu_guard -- python scripts/check_env.py
   scripts/remote.sh run uv run --frozen python -m shadowgen.gpu_guard -- python scripts/check_models.py
   scripts/remote.sh run uv run --frozen pytest -q
   ```

원격이 아닌 Linux GPU 머신에서 직접 쓸 때는 저장소 루트에서 `bash scripts/bootstrap.sh`를 실행하고,
명령마다 `source scripts/env.sh`를 먼저 한다.

## 원격에서 실행하기

- 짧은 명령: `scripts/remote.sh run <명령...>` (원격 프로젝트 디렉터리에서 `env.sh`를 불러온 뒤 실행)
- 긴 작업: `scripts/remote.sh run-bg <이름> <명령...>` (tmux 세션 `shadowgen-<이름>`, 접속이 끊겨도 계속 실행,
  로그는 `outputs/logs/<이름>.log`, 끝나면 마지막 줄에 `[exit N]`)
- GPU를 쓰는 명령은 항상 `python -m shadowgen.gpu_guard -- <명령>`으로 감싼다. 다른 프로젝트가 GPU를
  쓰고 있으면 비워질 때까지 기다리고, 다른 프로세스는 건드리지 않는다.
- 설정 바꾸기: 모든 스크립트가 `--exp configs/<실험>.yaml`과 `key.sub=value` 인자를 받는다.

## 그림 단계: 직접 학습한 그림자 조건 모듈 (shadowink)

그림자(회색)와 물체 자리(옅은 회색)가 그려진 종이를 조건으로 받아, 그림자를 몸통으로 쓰는 선 몇 개를
더해 주는 모듈을 SD2 base 위에 직접 학습한다. 학습 데이터는 Quick, Draw!(CC BY 4.0) 낙서다.
설정은 전부 `configs/shadowink/base.yaml`에 있다.

```
python scripts/shadowink_fetch.py --exp configs/shadowink/base.yaml     # 낙서 내려받기(약 60 MB, data/quickdraw)
python scripts/shadowink_pairs.py --exp configs/shadowink/base.yaml     # 학습 쌍 미리보기 시트
python -m shadowgen.gpu_guard -- python scripts/shadowink_train.py  --exp configs/shadowink/base.yaml
python -m shadowgen.gpu_guard -- python scripts/shadowink_sample.py --exp configs/shadowink/base.yaml
python -m shadowgen.gpu_guard -- python scripts/shadowink_rank.py   --exp configs/shadowink/base.yaml
python -m shadowgen.gpu_guard -- python scripts/shadowink_check.py  --exp configs/shadowink/base.yaml  # 진단
```

학습은 20GB GPU 한 장에서 약 2시간(12,000스텝, 배치 6)이다. 산출물은 `outputs/shadowink/<run_name>/`에
생긴다(`checkpoints/`, 학습 중 `previews/`, `samples/`, `check/`). 샘플링은 seed를 전부 남기고 고르지 않는다.

- **기준 설정**: `base.yaml`(v1)을 `experiment.sample.text_scale=9.0`으로 쓴다. `v2.yaml`·`v3.yaml`은 학습 쌍의
  선 개수·길이를 제한한 비교 실험이고, 실제 장면에서 v1보다 낫지 않았다.
- **샘플링 시작점**: `sample.start_from_condition: true`는 첫 잠재를 순수 잡음 대신 잡음 섞인 조건 이미지로
  잡는다. SD2 스케줄은 마지막 단계에도 신호가 남아 있어(Lin et al., arXiv 2305.08891) 순수 잡음에서 시작하면
  회색 바탕의 낙서가 나온다. 재학습은 필요 없다.
- **넓게 뽑기와 순위표**: `experiment.sample.all_subjects=true`면 장면마다 학습한 36개 주제를 전부 그린다.
  `shadowink_rank.py`는 같은 인자로 그 폴더를 CLIP(점수 전용)으로 채점해 `leaderboard.jsonl`(전부)과
  `top_<sort_by>.png/.tsv`(보는 순서 상위)를 만든다. 채점은 물체를 뺀 선+그림자 화면으로 한다(물체가 곧
  주제인 경우 점수가 부풀지 않게). `sort_by: need_p`는 그림자가 더해 주는 몫(선+그림자 − 선만)이라
  "선만 보면 미완성" 기준에 가깝다. 순위표는 보는 순서일 뿐이고 결과는 팀이 고른다.
- **후속 실행**: 같은 체크포인트·설정으로 다른 장면/주제/seed를 뽑을 때는 `experiment.sample.label=<이름>`을
  주어 다른 폴더에 쓴다.
- **진단**: `shadowink_check.py`는 학습 때와 같은 형태의 입력(새 seed)에서 조건 | 정답 | 샘플을 한 장에 보여 준다.

## 숨은 글자 착시 (hide_text)

가까이서는 자연 장면, 작게 줄이면 단어로 읽히는 그림을 SDXL base 하나로 학습 없이 만든다. 매 샘플링 단계에서
예측 이미지의 흐린 밝기를 코드가 그린 글자 패턴 쪽으로 당긴다(Factorized Diffusion의 저주파·고주파 분해를
잠재 모델에 맞게 다시 구현). 설정과 장면 목록은 `configs/hidden/hide_text.yaml`에 있다.

```
python -m shadowgen.gpu_guard -- python scripts/hide_text.py --exp configs/hidden/hide_text.yaml "experiment.text=KAIST"
python -m shadowgen.gpu_guard -- python scripts/hide_text.py --exp configs/hidden/hide_text.yaml "experiment.text=HELLO WORLD" "experiment.seeds=[0,1,2,3]"
```

- 글자는 영어만 된다(기본 글꼴 Aileron에 한글이 없다). 8자를 넘으면 두 줄로 나눈다.
- 산출물은 `outputs/<output_subdir>/<단어>/<장면>/s<seed>.png`이다. 같은 폴더에 자동 점수 순위표 `scores.jsonl`과
  `preview_top.png`, `preview_all.png`가 생긴다. 이미 있는 그림은 건너뛰므로 끊긴 실행은 같은 명령으로 이어진다.
- 한 장에 약 14초가 걸린다(20GB GPU). 점수는 CLIP(점수 전용)으로 순위만 매기고, 결과는 팀이 고른다.
- 장면 후보 검증은 `scripts/make_screen_config.py`로 `configs/hidden/screen/roundNN.yaml`을 만들어 같은 스크립트로
  돌린다. 기록은 `research/02-hidden-text-scene-screening.md`에 있다.

## 산출물

- 원격 `outputs/` 아래에 쌓이고 `scripts/remote.sh pull-outputs`로 로컬 `outputs/`에 받는다(git 제외).
- 모든 실행은 `outputs/manifest.jsonl`에 한 줄씩 기록한다(`shadowgen.manifest.append_record`).

## 재현과 규칙 준수 메모

- 생성 모델은 `stabilityai/stable-diffusion-xl-base-1.0`과 `Manojb/stable-diffusion-2-base` 둘뿐이며,
  `configs/defaults.yaml`에 커밋 해시(revision)와 받을 파일 목록을 고정했다. 레지스트리는 허용 목록 밖의
  repo를 거부하고 로컬 캐시에서만 불러온다.
- SDXL VAE는 fp32 가중치를 쓴다(fp16 VAE는 NaN). 별도로 학습된 "fp16-fix" VAE는 금지 모델이라 쓰지 않는다.
- 의존성 버전은 `uv.lock`으로 고정된다. gsplat은 CUDA 컴파일러 없이 쓰려고 미리 빌드된 wheel
  (`gsplat 1.5.3+pt24cu124`, Python 3.10, torch 2.4.1+cu124)을 쓴다.
- 사용한 모델·라이브러리·논문은 `research/01-citation-ledger.md`에 기록한다.
