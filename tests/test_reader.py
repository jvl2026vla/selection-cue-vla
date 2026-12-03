"""Monitor readers: name matching, JSON parsing, oracle round trip, optional HF VLM smoke test."""
import os
from pathlib import Path

import pytest

from taska.orchestrator import (
    CommandOrchestrator,
    OracleMonitorReader,
    compare_reads,
    match_part_name,
    parse_monitor_json,
)
from taska.tasks.command_sampler import Command, CommandItem


@pytest.mark.parametrize("text,expected", [
    ("플랜지 너트 (FLANGE NUT)", "flange_nut"),
    ("Flange-Nut", "flange_nut"),
    ("flange nuts", "flange_nut"),
    ("기어링", "gear_ring"),
    ("Gear Ring (기어 링)", "gear_ring"),
    ("HEX NUT ", "hex_nut"),
    ("spacer  ring", "spacer_ring"),
    ("dome nut.", "dome_nut"),
    ("돔 너트", "dome_nut"),
    ("hex_nut", "hex_nut"),
    ("washer", None),
    ("", None),
])
def test_match_part_name(text, expected):
    pt, score = match_part_name(text)
    assert pt == expected, (text, pt, score)


def test_parse_monitor_json_variants():
    fenced = '```json\n[{"part": "flange nut", "quantity": 2}, {"part": "hex nut", "quantity": 3}]\n```'
    r = parse_monitor_json(fenced)
    assert r.counts() == {"flange_nut": 2, "hex_nut": 3} and r.error is None and not r.unmatched

    prose = 'Sure! Here is the table: [{"part": "Gear Ring (기어 링)", "quantity": "1개"}] Hope this helps.'
    r = parse_monitor_json(prose)
    assert r.counts() == {"gear_ring": 1}

    broken = '{"part": "spacer ring", "quantity": 2}, {"part": "washer", "qty": 1}'   # no outer brackets
    r = parse_monitor_json(broken)
    assert r.counts() == {"spacer_ring": 2} and len(r.unmatched) == 1

    r = parse_monitor_json("I cannot read the image.")
    assert r.items == [] and r.error

    dup = '[{"part": "hex nut", "quantity": 1}, {"part": "hex nut", "quantity": 2}]'
    assert parse_monitor_json(dup).to_command().as_counts() == {"hex_nut": 3}


def test_compare_reads():
    gt = {"flange_nut": 2, "hex_nut": 1}
    assert compare_reads({"flange_nut": 2, "hex_nut": 1}, gt)["exact"]
    r = compare_reads({"flange_nut": 2, "hex_nut": 3}, gt)
    assert not r["exact"] and r["type_set_match"] and r["pair_precision"] == 0.5 and r["pair_recall"] == 0.5
    assert compare_reads({}, gt)["pair_recall"] == 0.0


def test_oracle_reader_round_trip(env):
    cmd = Command(items=[CommandItem("dome_nut", 2), CommandItem("spacer_ring", 1)], instruction_text="x")
    env.reset(seed=30, options={"command": cmd})
    plan = CommandOrchestrator(env, OracleMonitorReader(env)).plan()
    assert plan.command.as_counts() == cmd.as_counts()
    assert plan.subtasks() == ["dome_nut", "dome_nut", "spacer_ring"]
    assert plan.instructions()[0] == "pick one dome nut from the box and put it in the tray"
    assert plan.accuracy(env.command)["exact"]
    assert plan.image is not None and plan.image.ndim == 3


def _vlm_available():
    hub = Path(os.environ.get("HF_HUB_CACHE", os.environ.get("HF_HOME", Path.home() / ".cache/huggingface") / "hub"))
    if not (hub / "models--Qwen--Qwen2.5-VL-7B-Instruct").exists():
        return False
    try:
        import torch
        if not torch.cuda.is_available():
            return False
        free, _ = torch.cuda.mem_get_info(0)
        return free > 20 * 2 ** 30
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.slow
@pytest.mark.skipif(not _vlm_available(), reason="Qwen2.5-VL-7B not cached or no GPU with >= 20 GB free")
def test_hf_vlm_reader_reads_single_item(env):
    from taska.orchestrator import make_monitor_reader

    cmd = Command(items=[CommandItem("gear_ring", 2)], instruction_text="x")
    env.reset(seed=31, options={"command": cmd})
    reader = make_monitor_reader("vlm", env=env, vlm_cfg=env.env.cfg.get("vlm"))
    plan = CommandOrchestrator(env, reader).plan()
    assert plan.read.error is None, plan.read.raw_text
    assert set(plan.command.as_counts()) == {"gear_ring"}, plan.read.raw_text
