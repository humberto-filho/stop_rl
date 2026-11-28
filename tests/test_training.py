from __future__ import annotations

import json
import subprocess
import sys

from stop_sim.config import PROJECT_ROOT, LearningConfig
from stop_sim.qlearning import QTable
from stop_sim.training import train


def test_training_writes_complete_artifacts(simulation, dataset, tmp_path):
    result = train(
        simulation,
        LearningConfig(episodes=1, seed=5),
        dataset,
        episodes=1,
        seed=5,
        output_dir=tmp_path,
        progress=None,
    )
    assert result.q_table_path.exists()
    assert result.history_json_path.exists()
    assert result.history_csv_path.exists()
    assert (tmp_path / "training_summary.json").exists()
    loaded, metadata = QTable.load(result.q_table_path, expected_config=simulation)
    assert loaded.q == result.q_table.q
    assert metadata["training"]["episodes"] == 1
    assert metadata["training"]["scoring_mode"] == simulation.scoring_mode
    assert metadata["simulation"]["scoring_mode"] == simulation.scoring_mode
    payload = json.loads(result.history_json_path.read_text(encoding="utf-8"))
    assert len(payload["episodes"]) == 1
    assert payload["episodes"][0]["episode"] == 1
    assert {
        "a_round_win_rate",
        "a_round_tie_rate",
        "a_round_loss_rate",
        "a_mean_round_points",
    } <= set(payload["episodes"][0])
    assert "summary" in payload


def test_training_module_does_not_import_pygame():
    code = "import sys; import stop_sim.training; print('pygame' in sys.modules)"
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert completed.stdout.strip() == "False"


def test_training_win_loss_saves_negative_reward_metadata(
    simulation, dataset, tmp_path
):
    from dataclasses import replace

    win_loss = replace(simulation, scoring_mode="win_loss")
    result = train(
        win_loss,
        LearningConfig(episodes=1, seed=5),
        dataset,
        episodes=1,
        seed=5,
        output_dir=tmp_path,
        progress=None,
    )
    loaded, metadata = QTable.load(result.q_table_path, expected_config=win_loss)
    assert loaded.config.scoring_mode == "win_loss"
    assert metadata["training"]["scoring_mode"] == "win_loss"
    assert metadata["training"]["loss_points"] == -1
    assert metadata["simulation"]["scoring_mode"] == "win_loss"
