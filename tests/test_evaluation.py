from __future__ import annotations

import json
from dataclasses import replace

import pytest

from stop_sim.config import LearningConfig
from stop_sim.evaluation import evaluate_both, evaluate_policy
from stop_sim.qlearning import QTable


def test_evaluate_policy_counts_and_bounds(simulation, dataset):
    metrics = evaluate_policy(
        simulation,
        dataset,
        matches=2,
        seed=2026,
        label="base",
    )
    assert metrics.label == "base"
    assert metrics.scoring_mode == "win_only"
    assert metrics.matches == 2
    assert metrics.rounds == 2 * simulation.rounds
    for value in (
        metrics.a_unique_win_rate,
        metrics.a_tie_rate,
        metrics.a_loss_rate,
        metrics.a_stop_frequency,
        metrics.a_match_win_rate,
        metrics.a_match_tie_rate,
        metrics.all_zero_round_rate,
        metrics.a_stop_at_first_decision_rate,
    ):
        assert 0.0 <= value <= 1.0
    assert (
        metrics.a_unique_win_rate + metrics.a_tie_rate + metrics.a_loss_rate
        == pytest.approx(1.0)
    )
    assert 0.0 < metrics.mean_round_duration <= simulation.max_round_time
    assert metrics.a_mean_round_points == pytest.approx(metrics.a_unique_win_rate)
    assert set(metrics.mean_scores) == set("ABCDE")
    assert set(metrics.stop_rate_by_agent) == set("ABCDE")
    assert set(metrics.mean_words_by_agent) == set("ABCDE")


def test_evaluate_policy_win_loss_points_relation(simulation, dataset):
    win_loss = replace(simulation, scoring_mode="win_loss")
    metrics = evaluate_policy(
        win_loss,
        dataset,
        matches=2,
        seed=2027,
        label="win_loss-base",
    )
    expected = metrics.a_unique_win_rate - metrics.a_loss_rate
    assert metrics.a_mean_round_points == pytest.approx(expected)
    assert metrics.scoring_mode == "win_loss"


def test_evaluate_both_writes_json_and_markdown(simulation, dataset, tmp_path):
    table = QTable(simulation)
    report = evaluate_both(
        simulation,
        LearningConfig(),
        dataset,
        table,
        {"training": {"episodes": 1}},
        matches=2,
        seed=4242,
        output_dir=tmp_path,
    )
    assert report.json_path.exists()
    assert report.markdown_path.exists()
    payload = json.loads(report.json_path.read_text(encoding="utf-8"))
    assert set(payload) == {"metadata", "random_policy", "learned_policy"}
    assert payload["metadata"]["matches"] == 2
    assert payload["metadata"]["rounds_per_policy"] == 40
    assert payload["metadata"]["scoring_mode"] == simulation.scoring_mode
    assert payload["random_policy"]["label"].startswith("A aleatório")
    assert payload["learned_policy"]["label"].startswith("A aprendido")
    markdown = report.markdown_path.read_text(encoding="utf-8")
    assert "Avaliação comparativa" in markdown
    assert "Vitória única por rodada" in markdown
    assert "Empate na liderança" in markdown


def test_markdown_report_contains_all_required_metrics(simulation, dataset, tmp_path):
    table = QTable(simulation)
    report = evaluate_both(
        simulation,
        LearningConfig(),
        dataset,
        table,
        {"training": {}},
        matches=1,
        seed=7,
        output_dir=tmp_path,
    )
    markdown = report.markdown_path.read_text(encoding="utf-8")
    for expected in (
        "Vitória única por rodada",
        "Empate na liderança por rodada",
        "Derrota por rodada",
        "Pontos de vitória médios por rodada",
        "Pontuação média de palavras de A",
        "Frequência de STOP chamado por A",
        "Tempo médio de encerramento",
        "Partida vencida por A (única)",
        "Empate na liderança da partida",
        "STOP de A já na primeira decisão",
    ):
        assert expected in markdown
