"""Avaliação comparativa: política aprendida (ε=0) versus aleatória."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import LearningConfig, SimulationConfig
from .dataset import Dataset
from .engine import run_match
from .models import AGENT_IDS, EvaluationAggregate
from .policies import QLearningPolicy, ScheduledRandomPolicy, StopPolicy
from .qlearning import QTable, utc_timestamp
from .seeding import derive_seed


@dataclass(frozen=True)
class EvaluationReport:
    random_policy: EvaluationAggregate
    learned_policy: EvaluationAggregate
    metadata: dict[str, Any]
    json_path: Path
    markdown_path: Path


def evaluate_policy(
    simulation: SimulationConfig,
    dataset: Dataset,
    *,
    matches: int,
    seed: int,
    label: str,
    q_table: QTable | None = None,
    epsilon: float = 0.0,
    tie_break: str = "random",
) -> EvaluationAggregate:
    """Roda ``matches`` partidas com A aleatório ou aprendido.

    Vitória exige pontuação de palavras estritamente maior. Empate na liderança
    não produz vencedor. A linha de base usa o mesmo agendamento
    U(t_base, T_max) de B--E; a política aprendida decide apenas nos ticks e
    com epsilon=0.
    """

    if matches < 1:
        raise ValueError("matches deve ser >= 1")
    if q_table is not None and not 0.0 <= epsilon <= 1.0:
        raise ValueError("epsilon deve estar em [0, 1]")
    if tie_break not in {"random", "wait"}:
        raise ValueError("tie_break deve ser 'random' ou 'wait'")

    rounds_seen = 0
    unique_wins = ties = losses = 0
    stop_at_first = 0
    round_points_sum = stop_sum = duration_sum = 0.0
    word_score_sum = 0.0
    all_zero_rounds = 0
    mean_scores = {agent: 0.0 for agent in AGENT_IDS}
    stops_by_agent = {agent: 0 for agent in AGENT_IDS}
    words_by_agent = {agent: 0.0 for agent in AGENT_IDS}

    match_wins = match_ties = 0
    match_points_sum = 0

    for match_index in range(matches):
        match_seed = derive_seed(seed, "eval_match", match_index)

        def factory(round_index: int, _seed: int = match_seed) -> StopPolicy:
            if q_table is None:
                return ScheduledRandomPolicy()
            return QLearningPolicy(
                q_table=q_table,
                epsilon=epsilon,
                rng=random.Random(derive_seed(_seed, "eval_policy", round_index)),
                tie_break=tie_break,
            )

        match = run_match(simulation, dataset, match_seed, factory)
        for result in match.rounds:
            rounds_seen += 1
            if result.a_won:
                unique_wins += 1
            elif result.a_tied:
                ties += 1
            else:
                losses += 1

            round_points_sum += result.reward_a
            word_score_sum += result.scores["A"]
            duration_sum += result.duration
            stop_sum += int("A" in result.stop_callers)
            if any(
                decision.action.value == "STOP"
                and decision.time <= simulation.decision_interval + 1e-9
                for decision in result.decisions
            ):
                stop_at_first += 1
            if all(score == 0 for score in result.scores.values()):
                all_zero_rounds += 1
            for agent in AGENT_IDS:
                mean_scores[agent] += result.scores[agent]
                stops_by_agent[agent] += int(agent in result.stop_callers)
                words_by_agent[agent] += len(result.words_by_agent[agent])

        match_wins += int(match.a_match_win)
        match_ties += int(match.a_match_tie)
        match_points_sum += match.victory_points["A"]

    return EvaluationAggregate(
        label=label,
        scoring_mode=simulation.scoring_mode,
        matches=matches,
        rounds=rounds_seen,
        a_unique_win_rate=unique_wins / rounds_seen,
        a_tie_rate=ties / rounds_seen,
        a_loss_rate=losses / rounds_seen,
        a_mean_round_points=round_points_sum / rounds_seen,
        a_mean_word_score=word_score_sum / rounds_seen,
        a_stop_frequency=stop_sum / rounds_seen,
        mean_round_duration=duration_sum / rounds_seen,
        a_match_win_rate=match_wins / matches,
        a_match_tie_rate=match_ties / matches,
        a_mean_match_points=match_points_sum / matches,
        mean_scores={agent: mean_scores[agent] / rounds_seen for agent in AGENT_IDS},
        stop_rate_by_agent={
            agent: stops_by_agent[agent] / rounds_seen for agent in AGENT_IDS
        },
        mean_words_by_agent={
            agent: words_by_agent[agent] / rounds_seen for agent in AGENT_IDS
        },
        all_zero_round_rate=all_zero_rounds / rounds_seen,
        a_stop_at_first_decision_rate=stop_at_first / rounds_seen,
    )


def evaluate_both(
    simulation: SimulationConfig,
    learning: LearningConfig,
    dataset: Dataset,
    q_table: QTable,
    q_metadata: dict[str, Any],
    *,
    matches: int | None = None,
    seed: int | None = None,
    output_dir: str | Path = "artifacts",
    q_table_path: str | Path | None = None,
    learned_tie_break: str = "random",
) -> EvaluationReport:
    match_count = learning.eval_matches if matches is None else matches
    eval_seed = learning.eval_seed if seed is None else seed
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    random_metrics = evaluate_policy(
        simulation,
        dataset,
        matches=match_count,
        seed=eval_seed,
        label="A aleatório (igual a B-E)",
        q_table=None,
    )
    learned_metrics = evaluate_policy(
        simulation,
        dataset,
        matches=match_count,
        seed=eval_seed,
        label="A aprendido (greedy, ε=0)",
        q_table=q_table,
        epsilon=0.0,
        tie_break=learned_tie_break,
    )

    metadata: dict[str, Any] = {
        "evaluated_at_utc": utc_timestamp(),
        "eval_seed": eval_seed,
        "matches": match_count,
        "rounds_per_policy": match_count * simulation.rounds,
        "scoring_mode": simulation.scoring_mode,
        "scoring_label": simulation.scoring_label,
        "note": (
            "As duas políticas usam as mesmas sementes de partida de avaliação, "
            "que são distintas das usadas no treino. A linha de base sorteia "
            "T_STOP exatamente como B-E; a política aprendida decide nos ticks "
            "com epsilon=0. Vitória exige pontuação de palavras estritamente "
            "maior; empate na liderança não produz vencedor."
        ),
        "dataset_digest": dataset.digest,
        "q_table_path": str(q_table_path) if q_table_path is not None else None,
        "q_training": q_metadata.get("training", {}),
        "simulation": {
            "base_time": simulation.base_time,
            "max_round_time": simulation.max_round_time,
            "decision_interval": simulation.decision_interval,
            "rounds_per_match": simulation.rounds,
            "scoring_mode": simulation.scoring_mode,
            "loss_points": simulation.loss_points,
        },
    }
    payload = {
        "metadata": metadata,
        "random_policy": random_metrics.as_dict(),
        "learned_policy": learned_metrics.as_dict(),
    }
    json_path = output_path / "evaluation.json"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    markdown_path = output_path / "evaluation.md"
    markdown_path.write_text(
        render_markdown_report(random_metrics, learned_metrics, metadata),
        encoding="utf-8",
    )
    return EvaluationReport(
        random_policy=random_metrics,
        learned_policy=learned_metrics,
        metadata=metadata,
        json_path=json_path,
        markdown_path=markdown_path,
    )


def render_markdown_report(
    random_metrics: EvaluationAggregate,
    learned_metrics: EvaluationAggregate,
    metadata: dict[str, Any],
) -> str:
    def pct(value: float) -> str:
        return f"{100.0 * value:.2f}%"

    def row(name: str, random_value: str, learned_value: str) -> str:
        return f"| {name} | {random_value} | {learned_value} |"

    lines = [
        "# Avaliação comparativa",
        "",
        f"- Partidas por política: **{metadata['matches']}**",
        f"- Rodadas por política: **{metadata['rounds_per_policy']}**",
        f"- Semente de avaliação: `{metadata['eval_seed']}`",
        f"- Pontuação: **{metadata['scoring_label']}**",
        "- A linha de base sorteia o STOP como B-E; a política aprendida usa ε=0.",
        "- Vitória = maior pontuação de palavras, sem empate na liderança.",
        "",
        "| Métrica | A aleatório | A aprendido |",
        "|---|---:|---:|",
        row(
            "Vitória única por rodada",
            pct(random_metrics.a_unique_win_rate),
            pct(learned_metrics.a_unique_win_rate),
        ),
        row(
            "Empate na liderança por rodada",
            pct(random_metrics.a_tie_rate),
            pct(learned_metrics.a_tie_rate),
        ),
        row(
            "Derrota por rodada",
            pct(random_metrics.a_loss_rate),
            pct(learned_metrics.a_loss_rate),
        ),
        row(
            "Pontos de vitória médios por rodada",
            f"{random_metrics.a_mean_round_points:+.3f}",
            f"{learned_metrics.a_mean_round_points:+.3f}",
        ),
        row(
            "Pontuação média de palavras de A",
            f"{random_metrics.a_mean_word_score:.3f}",
            f"{learned_metrics.a_mean_word_score:.3f}",
        ),
        row(
            "Frequência de STOP chamado por A",
            pct(random_metrics.a_stop_frequency),
            pct(learned_metrics.a_stop_frequency),
        ),
        row(
            "Tempo médio de encerramento (s)",
            f"{random_metrics.mean_round_duration:.3f}",
            f"{learned_metrics.mean_round_duration:.3f}",
        ),
        row(
            "Partida vencida por A (única)",
            pct(random_metrics.a_match_win_rate),
            pct(learned_metrics.a_match_win_rate),
        ),
        row(
            "Empate na liderança da partida",
            pct(random_metrics.a_match_tie_rate),
            pct(learned_metrics.a_match_tie_rate),
        ),
        row(
            "Pontos de vitória médios por partida",
            f"{random_metrics.a_mean_match_points:+.3f}",
            f"{learned_metrics.a_mean_match_points:+.3f}",
        ),
        row(
            "Rodadas com todos em zero",
            pct(random_metrics.all_zero_round_rate),
            pct(learned_metrics.all_zero_round_rate),
        ),
        row(
            "STOP de A já na primeira decisão",
            pct(random_metrics.a_stop_at_first_decision_rate),
            pct(learned_metrics.a_stop_at_first_decision_rate),
        ),
        "",
        (
            "Vitória, empate e derrota são mutuamente exclusivos e somam 100% "
            "por rodada. Empate na liderança dá 0 ponto a todos os líderes."
        ),
        "",
    ]
    return "\n".join(lines)
