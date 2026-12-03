"""Render both policy cameras (and optionally the monitor / tray cameras) after a reset and save PNGs
(visual sanity check, spec §13-8).

  MUJOCO_GL=egl python scripts/render_scene.py --seed 1 --out docs --monitor --trayview
  MUJOCO_GL=egl python scripts/render_scene.py --seed 1 --override camera.agentview_preset=over_shoulder
"""
import argparse
from pathlib import Path

from PIL import Image

from taska.envs.gym_wrapper import IMAGE_KEYS, TaskAGymEnv
from taska.utils.config import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="docs")
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--override", nargs="*", default=[])
    ap.add_argument("--monitor", action="store_true", help="also save the monitorview render")
    ap.add_argument("--trayview", action="store_true", help="also save the trayview render (VLM judge input)")
    args = ap.parse_args()

    env = TaskAGymEnv(load_config(args.config, args.override))
    obs, info = env.reset(seed=args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for cam, key in IMAGE_KEYS.items():
        Image.fromarray(obs[key]).save(out / f"scene_seed{args.seed}_{cam}.png")
    if args.monitor:
        Image.fromarray(env.render_monitor()).save(out / f"scene_seed{args.seed}_monitorview.png")
    if args.trayview:
        Image.fromarray(env.render_trayview()).save(out / f"scene_seed{args.seed}_trayview.png")
    print("command:", info["command"]["instruction_text"])
    for n, d in info["_priv_object_poses"].items():
        print(f"  {n:18s} {d['part_type']:14s} pos={d['pos'].round(3)}")
    print("saved to", out)
    env.close()


if __name__ == "__main__":
    main()
