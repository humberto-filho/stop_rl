from __future__ import annotations

import json

from stop_sim.config import SCORING_MODES, LearningConfig
from stop_sim.experiment import run_comparison_experiment


def test_comparison_pipeline_writes_reports(simulation, dataset, tmp_path):
    result = run_comparison_experiment(
        simulation,
        LearningConfig(episodes=1, eval_matches=1),
        dataset,
        episodes=1,
        matches=1,
        training_seed=11,
        eval_seed=22,
        output_root=tmp_path,
        progress=None,
    )
    assert set(result.runs) == set(SCORING_MODES)
    assert set(result.cross_evaluation) == {
        (policy, scoring) for policy in SCORING_MODES for scoring in SCORING_MODES
    }
    assert result.json_path.exists()
    assert result.markdown_path.exists()
    payload = json.loads(result.json_path.read_text(encoding="utf-8"))
    assert set(payload["own_evaluation"]) == set(SCORING_MODES)
    assert len(payload["cross_evaluation"]) == 4
    assert payload["metadata"]["training_seed"] == 11
    assert payload["metadata"]["eval_seed"] == 22
    for mode in SCORING_MODES:
        assert (tmp_path / mode / "q_table.json").exists()
        assert (tmp_path / mode / "evaluation.json").exists()
        assert result.runs[mode].q_table.config.scoring_mode == mode
        assert result.cross_evaluation[(mode, mode)].scoring_mode == mode

    markdown = result.markdown_path.read_text(encoding="utf-8")
    for expected in (
        "Comparação das regras de pontuação",
        "Treinamento (últimos 100 episódios)",
        "Avaliação na própria regra",
        "Avaliação cruzada",
        "Leitura dos resultados",
    ):
        assert expected in markdown
