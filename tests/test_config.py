"""Config overlays: configs/comp.yaml = configs/default.yaml + the competition-part changes (``base:``)."""
from taska.utils.config import REPO_ROOT, load_config

COMP = REPO_ROOT / "configs" / "comp.yaml"


def test_comp_overlay_merges_onto_default():
    d, c = load_config(), load_config(COMP)
    assert "base" not in c
    assert d["parts"].get("catalog", "sim") == "sim" and c["parts"]["catalog"] == "comp"
    # changed values replace, untouched keys of the same dict come from the base
    assert c["scene"]["box"]["inner_size"] == [0.36, 0.25]
    assert c["scene"]["box"]["wall_height"] == d["scene"]["box"]["wall_height"]
    assert c["camera"]["presets"]["comp_front"]["fovy"] == 45
    assert set(d["camera"]["presets"]) < set(c["camera"]["presets"])
    assert c["vlm"] == d["vlm"] and c["judge"] == d["judge"]


def test_overrides_apply_after_the_overlay():
    c = load_config(COMP, ["parts.catalog=sim", "command.max_total=3"])
    assert c["parts"]["catalog"] == "sim" and c["command"]["max_total"] == 3
