"""Experimento comparativo entre as duas regras de pontuação.

O mesmo dataset, as mesmas sementes de treino/avaliação e os mesmos
hiperparâmetros são usados nas duas variantes. Além da avaliação de cada
política sob a sua própria regra, o relatório faz avaliação cruzada: a política
treinada com uma regra é executada sob a outra regra, mantendo o mesmo
comportamento de STOP e mudando apenas a recompensa terminal.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .config import (
    SCORING_LABELS,
    SCORING_MODES,
    LearningConfig,
    SimulationConfig,
)
from .dataset import Dataset
from .evaluation import (
    EvaluationAggregate,
    EvaluationReport,
    evaluate_both,
    evaluate_policy,
)
from .qlearning import QTable, utc_timestamp
from .training import TrainingResult, train


@dataclass(frozen=True)
class ModeRun:
    scoring_mode: str
    simulation: SimulationConfig
    training: TrainingResult
    evaluation: EvaluationReport
    q_table: QTable


@dataclass(frozen=True)
class ComparisonResult:
    runs: dict[str, ModeRun]
    cross_evaluation: dict[tuple[str, str], EvaluationAggregate]
    metadata: dict[str, Any]
    json_path: Path
    markdown_path: Path


def _fmt_pct(value: float) -> str:
    return f"{100.0 * value:.2f}%"


def _fmt_signed(value: float) -> str:
    return f"{value:+.3f}"


def run_comparison_experiment(
    base_simulation: SimulationConfig,
    learning: LearningConfig,
    dataset: Dataset,
    *,
    episodes: int | None = None,
    matches: int | None = None,
    training_seed: int | None = None,
    eval_seed: int | None = None,
    output_root: str | Path = "artifacts",
    progress: Any = print,
    progress_every: int = 50,
) -> ComparisonResult:
    """Treina, avalia e compara ``win_only`` e ``win_loss``."""

    root = Path(output_root)
    ep_count = learning.episodes if episodes is None else episodes
    match_count = learning.eval_matches if matches is None else matches
    train_seed = learning.seed if training_seed is None else training_seed
    ev_seed = learning.eval_seed if eval_seed is None else eval_seed
    if ep_count < 1 or match_count < 1:
        raise ValueError("episodes e matches devem ser >= 1")

    runs: dict[str, ModeRun] = {}
    for mode in SCORING_MODES:
        simulation = replace(base_simulation, scoring_mode=mode)
        mode_dir = root / mode
        if progress is not None:
            progress(f"\n=== {mode}: {SCORING_LABELS[mode]} ===")
            progress(f"treinando {ep_count} episódios em {mode_dir}...")
        training = train(
            simulation,
            learning,
            dataset,
            episodes=ep_count,
            seed=train_seed,
            output_dir=mode_dir,
            progress=progress,
            progress_every=progress_every,
            tie_break="wait",
        )
        evaluation = evaluate_both(
            simulation,
            learning,
            dataset,
            training.q_table,
            training.metadata,
            matches=match_count,
            seed=ev_seed,
            output_dir=mode_dir,
            q_table_path=training.q_table_path,
            learned_tie_break="random",
        )
        if progress is not None:
            learned = evaluation.learned_policy
            progress(
                f"avaliação {mode}: V={_fmt_pct(learned.a_unique_win_rate)} | "
                f"E={_fmt_pct(learned.a_tie_rate)} | "
                f"D={_fmt_pct(learned.a_loss_rate)} | "
                f"pts/rodada={_fmt_signed(learned.a_mean_round_points)}"
            )
        runs[mode] = ModeRun(
            scoring_mode=mode,
            simulation=simulation,
            training=training,
            evaluation=evaluation,
            q_table=training.q_table,
        )

    # Avaliação cruzada: mantém a política e muda a regra de recompensa.
    cross: dict[tuple[str, str], EvaluationAggregate] = {}
    for policy_mode in SCORING_MODES:
        run = runs[policy_mode]
        for scoring_mode in SCORING_MODES:
            simulation = replace(base_simulation, scoring_mode=scoring_mode)
            # Evita repetir a avaliação já feita na própria regra.
            if policy_mode == scoring_mode:
                metrics = run.evaluation.learned_policy
                metrics = replace(
                    metrics,
                    label=f"política {policy_mode} avaliada sob {scoring_mode}",
                )
            else:
                target_table = QTable(simulation, q=dict(run.q_table.q))
                metrics = evaluate_policy(
                    simulation,
                    dataset,
                    matches=match_count,
                    seed=ev_seed,
                    label=f"política {policy_mode} avaliada sob {scoring_mode}",
                    q_table=target_table,
                    epsilon=0.0,
                    tie_break="random",
                )
            cross[(policy_mode, scoring_mode)] = metrics

    metadata: dict[str, Any] = {
        "created_at_utc": utc_timestamp(),
        "episodes": ep_count,
        "matches_per_evaluation": match_count,
        "training_seed": train_seed,
        "eval_seed": ev_seed,
        "rounds_per_match": base_simulation.rounds,
        "scoring_modes": list(SCORING_MODES),
        "scoring_labels": {mode: SCORING_LABELS[mode] for mode in SCORING_MODES},
        "dataset_digest": dataset.digest,
        "training_tie_break": "wait",
        "evaluation_tie_break": "random",
        "note": (
            "As políticas foram treinadas separadamente, com a mesma semente e "
            "os mesmos hiperparâmetros. A avaliação usa ε=0. A avaliação "
            "cruzada muda apenas a regra de pontos terminal; as decisões de "
            "STOP aprendidas são mantidas."
        ),
    }

    comparison_json = {
        "metadata": metadata,
        "training": {
            mode: {
                "summary": runs[mode].training.summary,
                "q_metadata": runs[mode].training.metadata,
            }
            for mode in SCORING_MODES
        },
        "own_evaluation": {
            mode: {
                "random": runs[mode].evaluation.random_policy.as_dict(),
                "learned": runs[mode].evaluation.learned_policy.as_dict(),
            }
            for mode in SCORING_MODES
        },
        "cross_evaluation": {
            f"{policy_mode}__{scoring_mode}": cross[
                (policy_mode, scoring_mode)
            ].as_dict()
            for policy_mode in SCORING_MODES
            for scoring_mode in SCORING_MODES
        },
    }

    root.mkdir(parents=True, exist_ok=True)
    json_path = root / "comparison.json"
    json_path.write_text(
        json.dumps(comparison_json, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    markdown_path = root / "comparison.md"
    markdown_path.write_text(
        _render_comparison(runs, cross, metadata), encoding="utf-8"
    )
    return ComparisonResult(
        runs=runs,
        cross_evaluation=cross,
        metadata=metadata,
        json_path=json_path,
        markdown_path=markdown_path,
    )


def _render_comparison(
    runs: dict[str, ModeRun],
    cross: dict[tuple[str, str], EvaluationAggregate],
    metadata: dict[str, Any],
) -> str:
    lines: list[str] = [
        "# Comparação das regras de pontuação",
        "",
        f"- Episódios de treino por variante: **{metadata['episodes']}**",
        f"- Partidas por avaliação: **{metadata['matches_per_evaluation']}**",
        f"- Semente de treino: `{metadata['training_seed']}`",
        f"- Semente de avaliação: `{metadata['eval_seed']}`",
        "- Vitória única: +1. Empate na liderança: 0. Derrota: 0 ou −1.",
        "- Avaliação com ε=0; empates de Q resolvidos aleatoriamente.",
        "",
        "## Treinamento (últimos 100 episódios)",
        "",
        "| Regra | Episódios | Estados Q | Vitória | Empate | Derrota | Pts/rodada | Palavras | STOP de A | Duração |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in SCORING_MODES:
        run = runs[mode]
        summary = run.training.summary
        lines.append(
            "| "
            + " | ".join(
                [
                    run.simulation.scoring_label,
                    str(summary["episodes"]),
                    f"{summary['visited_states']}/{summary['num_states']}",
                    _fmt_pct(float(summary["a_round_win_rate_last"])),
                    _fmt_pct(float(summary["a_round_tie_rate_last"])),
                    _fmt_pct(float(summary["a_round_loss_rate_last"])),
                    _fmt_signed(float(summary["a_mean_round_points_last"])),
                    f"{float(summary['a_mean_word_score_last']):.2f}",
                    _fmt_pct(float(summary["a_stop_frequency_last"])),
                    f"{float(summary['mean_duration_last']):.2f} s",
                ]
            )
            + " |"
        )

    lines += [
        "",
        "## Avaliação na própria regra",
        "",
        (
            "A linha de base é A aleatório, com STOP sorteado como B–E. A "
            "política aprendida usa ε=0."
        ),
        "",
        "| Regra | Política | Vitória | Empate | Derrota | Pts/rodada | Palavras | STOP | Duração | Partida vencida | Empate de partida |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in SCORING_MODES:
        evaluation = runs[mode].evaluation
        for metrics in (evaluation.random_policy, evaluation.learned_policy):
            lines.append(
                "| "
                + " | ".join(
                    [
                        runs[mode].simulation.scoring_label,
                        "aleatório"
                        if metrics is evaluation.random_policy
                        else "aprendido",
                        _fmt_pct(metrics.a_unique_win_rate),
                        _fmt_pct(metrics.a_tie_rate),
                        _fmt_pct(metrics.a_loss_rate),
                        _fmt_signed(metrics.a_mean_round_points),
                        f"{metrics.a_mean_word_score:.2f}",
                        _fmt_pct(metrics.a_stop_frequency),
                        f"{metrics.mean_round_duration:.2f} s",
                        _fmt_pct(metrics.a_match_win_rate),
                        _fmt_pct(metrics.a_match_tie_rate),
                    ]
                )
                + " |"
            )

    lines += [
        "",
        "## Avaliação cruzada",
        "",
        (
            "A mesma política aprendida é executada sob as duas regras. O "
            "comportamento de STOP não muda; apenas os pontos terminais são "
            "recalculados."
        ),
        "",
        "| Política treinada com | Avaliada com | Vitória | Empate | Derrota | Pts/rodada | Palavras | Duração |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for policy_mode in SCORING_MODES:
        for scoring_mode in SCORING_MODES:
            metrics = cross[(policy_mode, scoring_mode)]
            lines.append(
                "| "
                + " | ".join(
                    [
                        SCORING_LABELS[policy_mode],
                        SCORING_LABELS[scoring_mode],
                        _fmt_pct(metrics.a_unique_win_rate),
                        _fmt_pct(metrics.a_tie_rate),
                        _fmt_pct(metrics.a_loss_rate),
                        _fmt_signed(metrics.a_mean_round_points),
                        f"{metrics.a_mean_word_score:.2f}",
                        f"{metrics.mean_round_duration:.2f} s",
                    ]
                )
                + " |"
            )

    # Leitura automática dos números observados (sem prometer superioridade).
    win_only = cross[("win_only", "win_only")]
    win_only_under_loss = cross[("win_only", "win_loss")]
    win_loss = cross[("win_loss", "win_loss")]
    win_loss_under_only = cross[("win_loss", "win_only")]
    lines += [
        "",
        "## Leitura dos resultados",
        "",
        (
            f"- Regra 1/0/0: a política treinada nessa regra venceu "
            f"{_fmt_pct(win_only.a_unique_win_rate)} das rodadas e marcou "
            f"{_fmt_signed(win_only.a_mean_round_points)} ponto/rodada em média; "
            f"o aleatório marcou "
            f"{_fmt_signed(runs['win_only'].evaluation.random_policy.a_mean_round_points)}."
        ),
        (
            f"- Regra 1/0/−1: a política treinada nessa regra venceu "
            f"{_fmt_pct(win_loss.a_unique_win_rate)} das rodadas, empatou "
            f"{_fmt_pct(win_loss.a_tie_rate)} e marcou "
            f"{_fmt_signed(win_loss.a_mean_round_points)} ponto/rodada em média."
        ),
        (
            f"- A política 1/0/0, quando avaliada sob 1/0/−1, passou de "
            f"{_fmt_signed(win_only.a_mean_round_points)} para "
            f"{_fmt_signed(win_only_under_loss.a_mean_round_points)} ponto/rodada: "
            f"a mesma taxa de vitória ({_fmt_pct(win_only.a_unique_win_rate)}) "
            "agora é penalizada pelas derrotas."
        ),
        (
            f"- A política 1/0/−1, quando avaliada sob 1/0/0, marcou "
            f"{_fmt_signed(win_loss_under_only.a_mean_round_points)} ponto/rodada, "
            f"contra {_fmt_signed(win_loss.a_mean_round_points)} na sua própria "
            "regra. O comportamento observado foi conservador."
        ),
        "",
        (
            "Esses números são resultados observados para as sementes e o "
            "orçamento de treino acima. Não há garantia de que uma regra produza "
            "política superior em outra métrica ou em outro orçamento de treino."
        ),
        "",
    ]
    return "\n".join(lines)
