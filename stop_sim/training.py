"""Treinamento headless do agente A.

Não importa Pygame. Um episódio corresponde a uma partida de 20 rodadas; cada
rodada é uma trajetória terminal independente.

A recompensa terminal depende do modo de pontuação:

* ``win_only``: +1 para vitória única; 0 para empate ou derrota;
* ``win_loss``: +1 para vitória única; 0 para empate; −1 para derrota.
"""

from __future__ import annotations

import csv
import json
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .config import LearningConfig, SimulationConfig
from .dataset import Dataset
from .engine import run_match
from .models import MatchResult, TrainingEpisodeMetrics
from .policies import QLearningPolicy, StopPolicy
from .qlearning import (
    QTable,
    make_training_metadata,
    q_learning_update_round,
    utc_timestamp,
)
from .seeding import derive_seed

# Em empates de Q durante o treino, ESPERAR permite visitar estados com
# palavras; escolher STOP em todo empate tornaria esses estados inalcançáveis
# com a exploração ε-greedy por tick. Isso nunca favorece STOP.
DEFAULT_TRAINING_TIE_BREAK: Literal["wait"] = "wait"


@dataclass(frozen=True)
class TrainingResult:
    q_table: QTable
    history: tuple[TrainingEpisodeMetrics, ...]
    summary: dict[str, object]
    metadata: dict[str, object]
    q_table_path: Path
    history_json_path: Path
    history_csv_path: Path


def _episode_metrics(
    *,
    episode: int,
    epsilon: float,
    seed: int,
    rounds: list,
    match: MatchResult,
) -> TrainingEpisodeMetrics:
    n = len(rounds)
    return TrainingEpisodeMetrics(
        episode=episode,
        epsilon=epsilon,
        seed=seed,
        a_round_win_rate=sum(result.a_won for result in rounds) / n,
        a_round_tie_rate=sum(result.a_tied for result in rounds) / n,
        a_round_loss_rate=sum(result.a_lost for result in rounds) / n,
        a_mean_round_points=sum(result.reward_a for result in rounds) / n,
        a_mean_word_score=sum(result.scores["A"] for result in rounds) / n,
        a_stop_frequency=sum("A" in result.stop_callers for result in rounds) / n,
        mean_duration=sum(result.duration for result in rounds) / n,
        a_match_win=float(match.a_match_win),
        a_match_tie=float(match.a_match_tie),
        a_match_points=float(match.victory_points["A"]),
    )


def _summarize(
    history: list[TrainingEpisodeMetrics],
    q_table: QTable,
    elapsed_seconds: float,
) -> dict[str, object]:
    n = len(history)
    window = min(100, n)
    first = history[:window]
    last = history[-window:]

    def mean(rows: list[TrainingEpisodeMetrics], attribute: str) -> float:
        return sum(float(getattr(row, attribute)) for row in rows) / len(rows)

    best_row = max(history, key=lambda row: row.a_round_win_rate)
    return {
        "episodes": n,
        "elapsed_seconds": round(elapsed_seconds, 3),
        "visited_states": q_table.visited_states,
        "num_states": q_table.config.num_states,
        "num_q_values": q_table.config.num_q_values,
        "coverage_of_state_space": q_table.visited_states / q_table.config.num_states,
        "first_window": window,
        "last_window": window,
        "a_round_win_rate_first": mean(first, "a_round_win_rate"),
        "a_round_win_rate_last": mean(last, "a_round_win_rate"),
        "a_round_tie_rate_last": mean(last, "a_round_tie_rate"),
        "a_round_loss_rate_last": mean(last, "a_round_loss_rate"),
        "a_mean_round_points_last": mean(last, "a_mean_round_points"),
        "a_mean_word_score_last": mean(last, "a_mean_word_score"),
        "a_stop_frequency_last": mean(last, "a_stop_frequency"),
        "mean_duration_last": mean(last, "mean_duration"),
        "a_match_win_rate_last": mean(last, "a_match_win"),
        "a_match_tie_rate_last": mean(last, "a_match_tie"),
        "a_match_points_last": mean(last, "a_match_points"),
        "best_episode": best_row.episode,
        "best_episode_win_rate": best_row.a_round_win_rate,
    }


def _save_history(
    history: list[TrainingEpisodeMetrics],
    metadata: dict[str, object],
    summary: dict[str, object],
    output_dir: Path,
) -> tuple[Path, Path]:
    json_path = output_dir / "training_history.json"
    csv_path = output_dir / "training_history.csv"
    payload = {
        "metadata": metadata,
        "summary": summary,
        "episodes": [row.as_dict() for row in history],
    }
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    fieldnames = list(history[0].as_dict().keys())
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in history:
            writer.writerow(row.as_dict())
    return json_path, csv_path


def train(
    simulation: SimulationConfig,
    learning: LearningConfig,
    dataset: Dataset,
    *,
    episodes: int | None = None,
    seed: int | None = None,
    output_dir: str | Path = "artifacts",
    progress: Callable[[str], None] | None = print,
    progress_every: int = 50,
    tie_break: Literal["random", "wait"] = DEFAULT_TRAINING_TIE_BREAK,
) -> TrainingResult:
    """Treina uma tabela Q do zero e grava tabela, histórico e resumo."""

    episode_count = learning.episodes if episodes is None else episodes
    if episode_count < 1:
        raise ValueError("episodes deve ser >= 1")
    training_seed = learning.seed if seed is None else seed
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    q_table = QTable(simulation)
    history: list[TrainingEpisodeMetrics] = []
    started = time.perf_counter()

    for episode in range(episode_count):
        epsilon = learning.epsilon_for_episode(episode)
        match_seed = derive_seed(training_seed, "train_match", episode)

        def factory(
            round_index: int,
            _seed: int = match_seed,
            _epsilon: float = epsilon,
        ) -> StopPolicy:
            return QLearningPolicy(
                q_table=q_table,
                epsilon=_epsilon,
                rng=random.Random(derive_seed(_seed, "policy", round_index)),
                tie_break=tie_break,
            )

        def on_round(result) -> None:  # type: ignore[no-untyped-def]
            q_learning_update_round(
                q_table=q_table,
                decisions=result.decisions,
                terminal_reward=result.reward_a,
                alpha=learning.alpha,
                gamma=learning.gamma,
            )

        match = run_match(
            simulation,
            dataset,
            seed=match_seed,
            policy_factory=factory,
            on_round=on_round,
        )
        metrics = _episode_metrics(
            episode=episode + 1,
            epsilon=epsilon,
            seed=match_seed,
            rounds=list(match.rounds),
            match=match,
        )
        history.append(metrics)

        if progress is not None and (
            (episode + 1) % progress_every == 0
            or episode == 0
            or episode + 1 == episode_count
        ):
            progress(
                f"episódio {episode + 1:>5}/{episode_count} | ε={epsilon:.3f} | "
                f"V/rodada={metrics.a_round_win_rate:.3f} | "
                f"E={metrics.a_round_tie_rate:.3f} | "
                f"D={metrics.a_round_loss_rate:.3f} | "
                f"pts={metrics.a_mean_round_points:+.3f} | "
                f"palavras={metrics.a_mean_word_score:.2f} | "
                f"STOP A={metrics.a_stop_frequency:.3f} | "
                f"duração={metrics.mean_duration:.2f}s"
            )

    elapsed_seconds = time.perf_counter() - started
    epsilon_final = learning.epsilon_for_episode(episode_count - 1)
    summary = _summarize(history, q_table, elapsed_seconds)
    metadata = make_training_metadata(
        simulation,
        dataset.digest,
        episodes=episode_count,
        alpha=learning.alpha,
        gamma=learning.gamma,
        epsilon_start=learning.epsilon_start,
        epsilon_min=learning.epsilon_min,
        epsilon_decay=learning.epsilon_decay,
        seed=training_seed,
        epsilon_final=epsilon_final,
        extra={
            "history_summary": summary,
            "training_tie_break": tie_break,
            "training_config": {
                "episodes": episode_count,
                "alpha": learning.alpha,
                "gamma": learning.gamma,
                "epsilon_start": learning.epsilon_start,
                "epsilon_min": learning.epsilon_min,
                "epsilon_decay": learning.epsilon_decay,
                "seed": training_seed,
                "tie_break": tie_break,
            },
        },
    )
    metadata["finished_at_utc"] = utc_timestamp()
    q_path = q_table.save(output_path / "q_table.json", metadata)
    history_json_path, history_csv_path = _save_history(
        history, metadata, summary, output_path
    )
    (output_path / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    if progress is not None:
        progress(
            "treino concluído | "
            f"{summary['visited_states']} estados visitados de {summary['num_states']} | "
            f"tabela: {q_path}"
        )

    return TrainingResult(
        q_table=q_table,
        history=tuple(history),
        summary=summary,
        metadata=metadata,
        q_table_path=q_path,
        history_json_path=history_json_path,
        history_csv_path=history_csv_path,
    )
