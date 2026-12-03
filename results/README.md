# 평가 결과 요약

논문에 쓴 평가 실행입니다. 각 폴더에는 `summary.json` (명령별·시도별 기록, 성공률), `index.md` (사람이 읽는 요약),
`config.yaml` (실행 당시 환경 설정)이 있습니다. 잡기 시험 폴더에는 `summary.json`, `runs.jsonl`이 있습니다.
에피소드별 기록과 영상은 용량 때문에 넣지 않았습니다.
모든 수치는 논문 당시 판정(8 mm 규칙 이전)으로 계산했습니다.

| 폴더 | 논문 | 체크포인트 | 설정 | 결과 |
|---|---|---|---|---|
| `eval_v1_oracle` | 표 2, 그림 3 언어 지시 1차 | v1 2만 | 명령 20개, 칠하기 없음 | 2/20 |
| `eval_v2_oracle` | 표 2, 그림 3 언어 지시 2차 | v2 6만 | 명령 20개, 칠하기 없음 | 7/20 |
| `eval_v3hl_oracle` | 표 2, 그림 3 초기 중복색칠 | v3hl 6만 | 명령 20개 | 6/20 |
| `eval_v4phvis_20k_oracle` | 표 2, 그림 3 단계 분할 | v4phvis 2만 | 명령 20개 | 5/20 |
| `eval_v5div_20k_oracle` | 표 2·3, 그림 3·4 중복 2만 | v5div 2만 | 명령 20개, 정답 분할 | 2/20 |
| `eval_v5div_40k_oracle` | 표 2·3, 그림 3·4 중복 4만 | v5div 4만 | 명령 20개, 정답 분할 | 4/20 |
| `eval_v6focus_20k_oracle` | 표 2·3, 그림 3·4 단일 2만 | v6focus 2만 | 명령 20개, 정답 분할 | 19/20 |
| `eval_v5div_20k_yolo` | 표 A1 | v5div 2만 | 명령 20개, YOLO 분할 | 3/20 |
| `eval_v6focus_20k_yolo` | 표 A1 | v6focus 2만 | 명령 20개, YOLO 분할 | 16/20 |
| `eval_v5div_mixgrid_yolo` | 표 A1 4×5 격자 | v5div 2만 | 명령 10개, seed 30000 | 0/10 |
| `eval_v6focus_20k_mixgrid_yolo` | 표 A1 4×5 격자 | v6focus 2만 | 명령 10개, seed 30000 | 6/10 |
| `eval_v5div_grid3x4_yolo` | 표 A1 3×4 격자 | v5div 2만 | 명령 10개, seed 30000 | 0/10 |
| `eval_v6focus_20k_grid3x4_yolo` | 표 A1 3×4 격자 | v6focus 2만 | 명령 10개, seed 30000 | 5/10 |
| `probe_grasp_v5div_20k` | 표 3 아래 두 줄 | v5div 2만 | 잡기 시험 30 장면 | |
| `probe_grasp_v5div_40k` | 표 3 아래 두 줄 | v5div 4만 | 잡기 시험 30 장면 | |
| `probe_grasp_v6focus_20k` | 표 3 아래 두 줄 | v6focus 2만 | 잡기 시험 30 장면 | |
| `probe_lang_v2`, `probe_hl_v3hl60k` | 4.1 이전 실험 (참고) | v2 6만, v3hl 6만 | 언어·칠하기 시험 | |

맴돌기 지표(그림 4: 잡기 시간 초과, 끝까지 안 닫은 잡기, 처음 닫는 시점)는 `eval_*_oracle/summary.json`의 `attempts`에서 계산했습니다.
