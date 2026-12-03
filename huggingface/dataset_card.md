---
license: other
task_categories: [robotics]
tags: [LeRobot, SmolVLA, robosuite, highlighting]
---
# selection-cue Task A 오라클 시연 ({{NAME}})

논문 「선택 기준이 드러나지 않은 목표 표시 상황에서 VLA학습 성공률 분석」의 학습 데이터.
코드: https://github.com/jvl2026vla/selection-cue-vla

- 형식: LeRobotDataset v3.0, 10 fps, 카메라 `observation.images.agentview`, `observation.images.wrist` (256², AV1)
- 상태 8차원, 행동 7차원. 오라클(스크립트 정책)이 단계별(`--phased`)로 만든 시연, 800 명령 (16 샤드 × 50, seed 5)
- v5div = 중복색칠방식(명령한 종류를 모두 칠함), v6focus = 단일색칠방식(집을 부품 하나만 칠하고 나머지 흑백)
- `taska_episodes.json` 에피소드별 명령·장면 정보, `taska_collect_stats.json` 수집 성공률

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset("local/taska_oracle_{{NAME}}", root="data/taska_oracle_{{NAME}}")  # hf download 로 받은 폴더
```
