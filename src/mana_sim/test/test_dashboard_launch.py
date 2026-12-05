"""The one-command launch profile (#381): the server's command from the launch arguments, with
the model files that exist and a plain word for each one that does not."""

import importlib.util
from pathlib import Path

import pytest

# not "launch": this package's own launch/ folder imports as that name without ROS
pytest.importorskip("ament_index_python")
SIM = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "dashboard_launch", SIM / "launch" / "dashboard.launch.py"
)
dashboard_launch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dashboard_launch)


def values(**override):
    given = {
        "python": "python3",
        "models": "",
        "weights": "yoloe-26n-mana.pt",
        "also_weights": "yolo26s_best.pt",
        "kws": "kws8-gpu100/model.pt",
        "vosk": "",
        "sounds": "",
        "depth": "true",
        "depth_size": "224",
        "door_signs": "true",
        "imgsz": "480",
        "frame_ms": "250",
        "sim_mic": "laptop",
        "port": "8000",
        "threads": "3",
    }
    given.update(override)
    return given


def test_models_that_exist_are_flags_and_the_missing_ones_are_said(tmp_path):
    models = tmp_path / "models"
    (models / "kws8-gpu100").mkdir(parents=True)
    (models / "yoloe-26n-mana.pt").write_bytes(b"x")
    (models / "kws8-gpu100" / "model.pt").write_bytes(b"x")
    cmd, missing = dashboard_launch.server_command(tmp_path, models, values())
    assert cmd[:5] == [cmd[0], "-m", "demo.server", "--source", "sim"]
    assert ["--weights", str(models / "yoloe-26n-mana.pt")] == cmd[cmd.index("--weights") :][:2]
    assert ["--kws", str(models / "kws8-gpu100" / "model.pt")] == cmd[cmd.index("--kws") :][:2]
    assert "--depth" in cmd and "--door-signs" in cmd
    assert missing == ["--also-weights yolo26s_best.pt"]  # not invented: said and left out
    assert "--also-weights" not in cmd and "--vosk-model" not in cmd and "--sounds" not in cmd


def test_an_emptied_model_is_off_without_a_word_and_an_absolute_path_is_taken_as_it_is(tmp_path):
    weights = tmp_path / "elsewhere" / "best.pt"
    weights.parent.mkdir()
    weights.write_bytes(b"x")
    given = values(weights=str(weights), also_weights="", kws="", depth="false", door_signs="false")
    cmd, missing = dashboard_launch.server_command(tmp_path, tmp_path / "models", given)
    assert missing == []
    assert ["--weights", str(weights)] == cmd[cmd.index("--weights") :][:2]
    assert "--depth" not in cmd and "--door-signs" not in cmd


def test_the_repo_is_found_from_this_source_tree():
    root = dashboard_launch.repo_root()
    assert root is not None and (root / "demo" / "server.py").exists()
