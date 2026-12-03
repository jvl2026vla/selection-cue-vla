---
license: other
base_model: lerobot/smolvla_base
tags: [LeRobot, SmolVLA, robotics]
---
# selection-cue SmolVLA 체크포인트

논문 「선택 기준이 드러나지 않은 목표 표시 상황에서 VLA학습 성공률 분석」에서 평가한 체크포인트. 코드: https://github.com/jvl2026vla/selection-cue-vla

| 폴더 | 논문 용어 | 학습 | 20 명령 성공 |
|---|---|---|---|
| `v1_20k` | 언어 지시 1차 | 2만 스텝 | 2/20 |
| `v2_60k` | 언어 지시 2차 | 6만 스텝 | 7/20 |
| `v3hl_60k` | 초기 중복색칠 | 6만 스텝 | 6/20 |
| `v4phvis_20k` | 단계 분할(중복색칠) | 2만 스텝 | 5/20 |
| `v5div_20k` | 중복색칠+다변화 | 2만 스텝 | 2/20 |
| `v5div_40k` | 중복색칠+다변화(학습 2배) | 누적 4만 스텝 | 4/20 |
| `v6focus_20k` | 단일색칠+다변화 | 2만 스텝 | 19/20 |
| `yolo11s_seg_parts/best.pt` | 부품 분할기 YOLO11s-seg | 60 에폭, 512 px | – |

v4phvis 이후는 행동 전문가 + 시각 인코더(SigLIP)·커넥터를 학습(언어 모델 동결). 행동 묶음 50, 실행 10.
성공률은 논문 당시 판정(8 mm 규칙 이전) 기준. 각 폴더는 LeRobot `pretrained_model` 형식이며
`scripts/eval_smolvla.py --ckpt <폴더>` 로 바로 평가할 수 있다.
