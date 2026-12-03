# 선택 기준이 드러나지 않은 목표 표시 상황에서 VLA학습 성공률 분석

*An Analysis of VLA Learning When the Selection Criterion Is Hidden from the Target Cue*

논문의 코드, 실행 설정, 평가 결과 요약, 그림을 담은 저장소입니다.
논문 PDF는 [paper/kcc_paper_selection_cue_final_2026-12-03.pdf](paper/kcc_paper_selection_cue_final_2026-12-03.pdf)에 있습니다.

## 요약

시뮬레이션(robosuite 1.4 / MuJoCo)에서 SmolVLA를 미세조정해, 명령한 종류의 부품을 골라 상자에 옮기는 작업을 학습시켰습니다.
목표 부품을 영상 위에 색으로 칠해 알려 주는 방식 두 가지를 비교했습니다.

| | 중복색칠방식 (내부 이름 v5div) | 단일색칠방식 (내부 이름 v6focus) |
|---|---|---|
| 칠하는 부품 | 명령한 종류의 부품 모두 | 시연이 지금 집는 부품 1개 |
| 나머지 화면 | 컬러 | 흑백 |
| 여러 개 중 무엇을 집을지 | 시연에만 있음 (표시에는 없음) | 표시에 담김 |

학습 데이터(800 명령, 다변화 6항목)와 학습 방법은 같고, 칠하는 방식만 다릅니다.

| 평가 (명령 20개, seed 10000) | 중복 2만 스텝 | 중복 4만 스텝 | 단일 2만 스텝 |
|---|---|---|---|
| 명령 성공 | 2/20 | 4/20 | **19/20** |
| 옮긴 부품 | 23/67 | 40/67 | **66/67** |
| 잡기 시간 초과 | 69/143 | 47/158 | **8/136** |
| 명령 성공, YOLO 분할로 칠할 때 | 3/20 | – | **16/20** |
| 4×5 격자 (명령 10개) | 0/10 | – | **6/10** |
| 3×4 격자 (명령 10개) | 0/10 | – | **5/10** |

중복색칠방식에서는 어느 부품을 집을지 정하지 못하고 부품 위를 맴도는 실패가 대부분이었습니다.

### 판정 기준 (꼭 확인)

논문의 모든 수치는 **논문 당시의 판정**으로 계산했습니다. 이 저장소의 [taska/orchestrator/phase_judge.py](taska/orchestrator/phase_judge.py)가 그 판정입니다.
논문 이후 개발 저장소에는 "손가락 간격 8 mm 미만으로 닫히면 잡지 못한 것으로 본다"는 규칙(8 mm 규칙)이 추가되었습니다.
이 저장소에는 그 규칙이 **들어 있지 않습니다**. 8 mm 규칙으로 다시 판정하면 일부 수치가 달라질 수 있습니다.

## 폴더 구성

| 폴더 | 내용 |
|---|---|
| `taska/` | 작업 환경 (장면, 부품, 오라클 시연 정책, 단계별 진행·판정, 목표 칠하기, YOLO 분할 연결) |
| `scripts/` | 시연 수집, 샤드 병합, SmolVLA 학습(`train_smolvla.py`, `finetune_smolvla.sh`), 평가, 잡기 시험, YOLO 데이터·학습 |
| `configs/` | 환경 설정 (`default.yaml`). 실행할 때 `--override 키=값`으로 바꿉니다 |
| `reproduce/` | 논문 재현 스크립트 (아래). `original_run_scripts/`는 실제로 돌린 원본 기록이며 당시 GPU 번호·경로가 그대로 들어 있습니다 |
| `results/` | 논문에 쓴 평가의 `summary.json`, `index.md`, `config.yaml` (에피소드 기록과 영상은 제외) |
| `paper/` | 논문 PDF와 그림 |
| `huggingface/` | 학습 데이터·체크포인트를 Hugging Face에 올리고 받는 스크립트, 데이터·모델 설명 카드 |
| `tests/` | 단위 시험 (`pytest`) |

## 설치

```bash
conda env create -f environment.yml      # python 3.12, lerobot[smolvla], robosuite 1.4.0, mujoco 3.x
conda activate taska
python scripts/fetch_fonts.py             # 화면 한글 폰트 (NanumGothic, OFL). taska/assets/fonts 에 이미 포함
export MUJOCO_GL=egl                      # 화면 없는 서버에서 렌더링
pip install ultralytics                   # YOLO 분할을 쓸 때만
```

개발에 쓴 환경: Ubuntu, NVIDIA RTX A5000 / 24 GB급 GPU, lerobot 0.6.x.
SmolVLA 시작 모델 `lerobot/smolvla_base`는 처음 학습할 때 Hugging Face에서 받습니다.

## 학습 데이터와 체크포인트 받기

용량이 커서 GitHub에는 넣지 않았고 Hugging Face Hub에 있습니다.

| 이름 | Hugging Face | 크기 |
|---|---|---|
| 중복색칠방식 시연 (v5div) | `https://huggingface.co/datasets/<HF_OWNER>/selection-cue-taska-v5div` | 약 3.6 GB |
| 단일색칠방식 시연 (v6focus) | `https://huggingface.co/datasets/<HF_OWNER>/selection-cue-taska-v6focus` | 약 3.3 GB |
| SmolVLA 체크포인트 7개 + YOLO11s-seg 가중치 | `https://huggingface.co/<HF_OWNER>/selection-cue-smolvla` | 약 10 GB |

```bash
HF_OWNER=<HF_OWNER> bash huggingface/download_from_hf.sh all
# data/taska_oracle_v5div, data/taska_oracle_v6focus, checkpoints/<이름>, outputs/yolo_parts/train/weights/best.pt
```

체크포인트 폴더와 논문 용어:

| 폴더 | 논문 용어 | 명령 성공 (20개) |
|---|---|---|
| `v1_20k` | 언어 지시 1차 | 2/20 |
| `v2_60k` | 언어 지시 2차 | 7/20 |
| `v3hl_60k` | 초기 중복색칠 | 6/20 |
| `v4phvis_20k` | 단계 분할 (중복색칠) | 5/20 |
| `v5div_20k` | 중복색칠+다변화 | 2/20 |
| `v5div_40k` | 중복색칠+다변화 (학습 2배) | 4/20 |
| `v6focus_20k` | 단일색칠+다변화 | 19/20 |

## 받은 체크포인트로 평가만 하기

```bash
bash reproduce/03_evaluate.sh checkpoints/v6focus_20k single v6focus_20k
bash reproduce/03_evaluate.sh checkpoints/v5div_20k   multi  v5div_20k
```

`runs/` 아래에 명령 20개 평가(정답 분할·YOLO 분할), 잡기 시험, 두 격자 시험 결과가 생깁니다.
각 폴더의 `summary.json`을 `results/`의 같은 이름 폴더와 비교하면 됩니다.
GPU 연산 순서 때문에 에피소드 몇 개는 결과가 다를 수 있습니다.

## 처음부터 재현하기

```bash
bash reproduce/04_train_yolo.sh                  # YOLO11s-seg 부품 분할기 (부록)
bash reproduce/01_collect_data.sh multi          # 중복색칠방식 시연 800 명령 -> data/taska_oracle_v5div
bash reproduce/01_collect_data.sh single         # 단일색칠방식 시연 800 명령 -> data/taska_oracle_v6focus
bash reproduce/02_train_smolvla.sh v5div         # 2만 스텝
bash reproduce/02_train_smolvla.sh v5div continue   # 이어서 2만 스텝 (누적 4만)
bash reproduce/02_train_smolvla.sh v6focus       # 2만 스텝
bash reproduce/03_evaluate.sh outputs/smolvla_taska_v6focus_vis/checkpoints/020000/pretrained_model single v6focus_20k
```

전체 순서는 [reproduce/all_main.sh](reproduce/all_main.sh)에 있습니다.

주요 설정:

- **시연 수집**: 오라클(스크립트 정책)이 잡기·들기·놓기 단계별로 시연합니다(`--phased`). 16 샤드 × 50 명령, seed 5.
- **다변화 6항목**: 조명, 로봇 초기 자세, 장면 배치(sparse 0.3 / dense 0.4 / grid 0.3), 밀기 동작(확률 0.25) 등. [reproduce/common.sh](reproduce/common.sh)의 `VARIETY`.
- **학습**: 행동 전문가와 시각 인코더(SigLIP)·커넥터를 학습하고 언어 모델은 동결합니다. 학습 가중치는 fp32, 시각 인코더 학습률 1e-5, 배치 16.
- **실행**: 행동 묶음 50 중 10을 실행합니다(`--n-action-steps 10`).
- **평가**: 명령 20개(seed 10000), 격자 시험 명령 10개(seed 30000), 잡기 시험 30 장면(최대 200 스텝).

초기 단계(v1–v4)의 데이터·학습 명령은 `reproduce/original_run_scripts/`에 원본 그대로 있습니다.

## 결과 파일

[results/README.md](results/README.md)에 실행 이름과 논문 표·그림의 대응이 있습니다.

## 라이선스

이 저장소의 라이선스는 아직 정하지 않았습니다. 포함된 제3자 자료:

- NanumGothic 폰트: SIL Open Font License ([taska/assets/fonts/OFL.txt](taska/assets/fonts/OFL.txt))
- SmolVLA (`lerobot/smolvla_base`): Apache-2.0
- YOLO11 (Ultralytics): AGPL-3.0. 이 가중치로 미세조정한 YOLO 가중치에도 적용될 수 있습니다

## 인용

```
(학회 발표 후 추가)
```
