"""Episode logging per spec §11: meta.json, steps.jsonl, video.mp4 (agentview).

With ``annotated_dir`` the logger also writes a captioned agentview+wrist video named after the
outcome into that folder (``taska.utils.episode_video``)."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import numpy as np

from taska.envs.gym_wrapper import IMAGE_KEYS


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    return o


class EpisodeLogger:
    def __init__(self, episode_dir: str | Path, fps: int = 10, save_video: bool = True,
                 annotated_dir: Optional[str | Path] = None, horizon: int = 300):
        self.dir = Path(episode_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.save_video = save_video
        self.annotated_dir = Path(annotated_dir) if annotated_dir is not None else None
        self.horizon = horizon
        self._steps_f = None
        self._frames = []
        self._wrist = []
        self._instructions = []
        self._frame_info = []
        self._step_id = 0
        self._meta = {}

    def start(self, **meta):
        self._meta = dict(meta, start_time=time.time())
        self._steps_f = open(self.dir / "steps.jsonl", "w")
        self._frames, self._wrist, self._instructions, self._frame_info = [], [], [], []
        self._step_id = 0

    def log_step(self, obs: dict, action, instruction: Optional[str] = None, extra: Optional[dict] = None):
        rec = {
            "step_id": self._step_id,
            "timestamp": time.time(),
            "instruction": instruction if instruction is not None else obs.get("instruction_text"),
            "action": np.asarray(action).tolist(),
            "observation.state": np.asarray(obs["observation.state"]).tolist(),
            "joint_positions": np.asarray(obs["joint_positions"]).tolist(),
            "gripper_state": np.asarray(obs["gripper_state"]).tolist(),
        }
        if extra:
            rec.update(_jsonable(extra))
        self._steps_f.write(json.dumps(rec) + "\n")
        if self.save_video:
            self._frames.append(obs[IMAGE_KEYS["agentview"]])
            if self.annotated_dir is not None:
                self._wrist.append(obs[IMAGE_KEYS["wrist"]])
                self._instructions.append(rec["instruction"])
                self._frame_info.append(_jsonable(extra) if extra else {})
        self._step_id += 1

    def finish(self, **meta):
        self._steps_f.close()
        self._meta.update(meta, end_time=time.time(), n_steps=self._step_id,
                          steps_path=str(self.dir / "steps.jsonl"))
        if self.save_video and self._frames:
            try:
                import imageio
                video_path = self.dir / "video.mp4"
                imageio.mimwrite(video_path, self._frames, fps=self.fps, macro_block_size=None)
                self._meta["video_path"] = str(video_path)
            except Exception as e:  # ffmpeg missing etc.
                self._meta["video_error"] = str(e)
        if self.save_video and self._frames and self.annotated_dir is not None:
            from taska.utils.episode_video import render_annotated_video, video_title
            try:
                out = self.annotated_dir / f"{video_title(self.dir.name, _jsonable(self._meta))}.mp4"
                render_annotated_video([self._frames, self._wrist], self._instructions, _jsonable(self._meta),
                                       out, fps=self.fps, horizon=self.horizon, frame_info=self._frame_info)
                self._meta["annotated_video"] = str(out.resolve())
            except Exception as e:
                self._meta["annotated_video_error"] = repr(e)
        with open(self.dir / "meta.json", "w") as f:
            json.dump(_jsonable(self._meta), f, indent=1)
        return self._meta
