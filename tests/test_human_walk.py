"""What can be tested without the simulator, and one walk with it if human-walk is installed."""

import json
import os
import re
import subprocess
from pathlib import Path

import pytest

from human_walk.__main__ import FIRST, LESSONS, SCENE, SECOND, learn
from human_walk.path import OnAPath
from polar.policy import Policy
from polar.task import describe, load_task, settings_of, tasks

HERE = Path(__file__).resolve().parent.parent
CONFIG = json.loads((HERE / "trained" / "config.json").read_text())


def test_polar_finds_the_task():
    assert "human_walk" in [name for name, _, _ in tasks()] and load_task("human_walk") is OnAPath


def test_the_trained_policy_fits_the_task():
    info, policy = describe(OnAPath, settings_of(OnAPath, CONFIG)), Policy.load(HERE / "trained" / "policies" / "last.npz")
    assert len(info.observations) == 63 and len(info.actions) == 21
    assert policy.act([0.0] * 63, explore=False)[0].shape == (21,)


def test_settings_and_rewards_exist():
    info = describe(OnAPath)
    known = {s.name for s in info.settings}
    assert set(CONFIG["task"]["settings"]) == known and set(SCENE) <= known
    assert all(set(lesson["task"]) <= known and set(lesson.get("rewards", {})) <= set(CONFIG["rewards"]) for lesson in LESSONS.values())
    assert {r.name: r.weight for r in info.rewards} == CONFIG["rewards"], "a new run has the rewards of the trained robot"


def test_every_download_has_a_checksum():
    text = (HERE / "versions.sh").read_text()
    assert len(re.findall(r"_SHA256=[0-9a-f]{64}$", text, re.M)) == 3


def test_nothing_private_is_in_the_folder():
    files = [p for p in HERE.rglob("*") if p.is_file() and not {".installed", "__pycache__", ".git", ".pytest_cache"} & set(p.relative_to(HERE).parts) and p.suffix != ".pyc" and p != Path(__file__).resolve()]
    assert [p.name for p in files if re.search(rb"/Users/|/Volumes/", p.read_bytes())] == []


@pytest.mark.skipif(not (HERE / ".installed" / "yars").exists(), reason="human-walk is not installed")
def test_the_trained_robot_walks(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("POLAR", "PYTHON"))}
    said = subprocess.run([HERE / "human-walk", "check"], env=env, capture_output=True, text=True, timeout=120)
    assert said.returncode == 0 and "walked for 10 s" in said.stdout, said.stderr


def test_both_lessons_can_be_made(tmp_path, monkeypatch):
    from polar.commands import Commands

    monkeypatch.setattr(Commands, "start", lambda self, name: self.status(name))
    monkeypatch.setattr("human_walk.__main__.commands", lambda: Commands(tmp_path))
    learn(1, False)
    (tmp_path / FIRST / "policies" / "last.npz").write_bytes((HERE / "trained" / "policies" / "last.npz").read_bytes())
    status = json.loads((tmp_path / FIRST / "status.json").read_text()) | {"state": "finished", "update": 1500, "steps": 12_000_000}
    (tmp_path / FIRST / "status.json").write_text(json.dumps(status))
    learn(1, False)
    made = {run: json.loads((tmp_path / run / "config.json").read_text()) for run in LESSONS}
    assert made[FIRST]["rewards"]["shaking body"] == 0 and made[FIRST]["method"]["settings"]["pretrain_steps"] == 0
    for run in LESSONS:
        assert made[run]["method"]["settings"] | {"pretrain_steps": 0} == CONFIG["method"]["settings"]
    assert made[SECOND]["rewards"] == CONFIG["rewards"] and made[SECOND]["from"]["run"] == FIRST and made[SECOND]["task"]["settings"]["stops"] == 0.2
