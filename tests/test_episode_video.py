"""Outcome-named, captioned episode videos and the run index."""
import json

import numpy as np

from taska.utils.episode_video import render_annotated_video, video_title, write_run_index


def _meta(success):
    return dict(
        command={"items": [{"part_type": "hex_nut", "quantity": 2}], "instruction_text": "Put 2 hex nuts in the tray."},
        status={"success": success, "reason": "ok" if success else "hex_nut: required 2, placed 1",
                "per_item": [{"part_type": "hex_nut", "required": 2, "placed": 2 if success else 1}],
                "placed": {"hex_nut": 2 if success else 1, "gear_ring": 0 if success else 1}},
        attempts=[{"part_type": "hex_nut", "outcome": "done", "steps": 3},
                  {"part_type": "hex_nut", "outcome": "done" if success else "timeout", "steps": 2}],
    )


def test_video_title():
    assert video_title("ep0003_seed10003", _meta(True)) == "ep0003_seed10003_SUCCESS_placed2of2_hex_nut2"
    assert video_title("ep0003_seed10003", _meta(False)) == "ep0003_seed10003_FAIL_placed1of2_hex_nut2"


def test_render_and_index(tmp_path):
    import imageio

    run = tmp_path / "run"
    ep = run / "episodes" / "ep0000_seed1"
    ep.mkdir(parents=True)
    frames = [np.full((32, 32, 3), 40 * t, np.uint8) for t in range(5)]
    meta = _meta(False)
    out = render_annotated_video([frames, frames], ["pick one hex nut"] * 5, meta,
                                 run / "videos" / f"{video_title(ep.name, meta)}.mp4", horizon=300)
    video = list(imageio.v3.imiter(out))
    assert len(video) == 5 + 20 and video[0].shape[1] == 2 * 2 * 32
    meta["annotated_video"] = str(out.resolve())
    (ep / "meta.json").write_text(json.dumps(meta))
    text = write_run_index(run).read_text()
    assert "명령 성공 0/1" in text and "videos/ep0000_seed1_FAIL_placed1of2_hex_nut2.mp4" in text
    assert "완료 1, 시간 초과 1" in text
