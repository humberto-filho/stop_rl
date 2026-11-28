"""Gera os dados estáticos usados pelo website de resultados.

Os gráficos de comportamento são agregados executando as políticas aprendidas
com as mesmas sementes de avaliação registradas em ``evaluation.json``. Nada é
retreinado; o site apenas visualiza os artefatos concluídos.
"""

from __future__ import annotations

import json
import math
import random
import statistics
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import ARTIFACTS_ROOT, SCORING_MODES, SimulationConfig
from .dataset import Dataset, load_dataset
from .engine import RoundEngine, run_match
from .evaluation import evaluate_policy
from .models import AGENT_IDS, Action
from .policies import QLearningPolicy
from .qlearning import QTable
from .seeding import derive_seed

SEED_STUDY_SEEDS: tuple[int, ...] = (11, 37, 73, 109, 151, 197, 241, 283, 337, 401)
SEED_STUDY_MATCHES = 100
T_CRIT_975_DF9 = 2.262157  # t de Student, 9 graus de liberdade
WORD_EXAMPLE_SEED = 23


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _letter_distribution() -> dict[str, Any]:
    """Distribuição exata da letra com cinco dedos U{0..5} e redraw no zero."""

    counts = [1]
    for _ in range(5):
        next_counts = [0] * (len(counts) + 5)
        for total, count in enumerate(counts):
            for fingers in range(6):
                next_counts[total + fingers] += count
        counts = next_counts

    positive = sum(counts[1:])
    letters: list[dict[str, Any]] = []
    for index in range(26):
        total = index + 1
        count = counts[total] if total < len(counts) else 0
        letters.append(
            {
                "letter": chr(ord("A") + index),
                "sum": total,
                "probability": count / positive,
            }
        )

    conditional_mean = sum(
        (index + 1) * counts[index + 1] / positive for index in range(25)
    )
    return {
        "letters": letters,
        "redraw_probability": 1 / (6**5),
        "mean_sum": conditional_mean,
        "max_sum": 25,
        "max_letter": "Y",
        "unreachable_letters": ["Z"],
        "formula": "P(S=s) = [x^s](1+x+...+x^5)^5 / (6^5 - 1), s=1..25",
    }


def _word_overlap_distribution() -> dict[str, Any]:
    """Interseção entre dois conjuntos de 5 palavras retiradas de 10."""

    total_ways = math.comb(10, 5)
    probabilities = [
        math.comb(5, shared) * math.comb(5, 5 - shared) / total_ways
        for shared in range(6)
    ]
    return {
        "n_words": 10,
        "n_chosen": 5,
        "expected_shared": 2.5,
        "no_shared_probability": probabilities[0],
        "probabilities": probabilities,
        "formula": "P(X=k) = C(5,k) C(5,5-k) / C(10,5); E[X] = 2,5",
    }


def _word_example(
    simulation: SimulationConfig,
    dataset: Dataset,
    q_table: QTable,
) -> dict[str, Any]:
    """Uma rodada real usada também na screenshot (semente 23)."""

    policy = QLearningPolicy(
        q_table=q_table,
        epsilon=0.0,
        rng=random.Random(derive_seed(WORD_EXAMPLE_SEED, "ui_policy", 0)),
        tie_break="random",
    )
    result = RoundEngine(
        config=simulation,
        dataset=dataset,
        rng=random.Random(derive_seed(WORD_EXAMPLE_SEED, "round", 0)),
        a_policy=policy,
        round_index=0,
    ).run()

    by_canonical: dict[str, dict[str, Any]] = {}
    for event in result.word_events:
        entry = by_canonical.setdefault(
            event.canonical,
            {"word": event.word, "agents": [], "frequency": 0, "points_each": 0},
        )
        entry["agents"].append(event.agent)
        entry["frequency"] += 1
    rows: list[dict[str, Any]] = []
    for entry in by_canonical.values():
        entry["agents"].sort(key=AGENT_IDS.index)
        entry["points_each"] = 10 if entry["frequency"] == 1 else 5
        entry["total_awarded"] = entry["points_each"] * entry["frequency"]
        rows.append(entry)
    rows.sort(key=lambda item: (-item["frequency"], item["word"]))

    return {
        "seed": WORD_EXAMPLE_SEED,
        "letter": result.letter,
        "duration": result.duration,
        "words": rows,
        "agent_scores": result.scores,
        "winner": result.winner,
        "leaders": result.leaders,
    }


def _summary_stats(
    values: list[float], t_critical: float = T_CRIT_975_DF9
) -> dict[str, float]:
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    ci95 = t_critical * sd / math.sqrt(len(values))
    return {
        "mean": mean,
        "sd": sd,
        "ci95": ci95,
        "min": min(values),
        "max": max(values),
    }


def _seed_study(
    base_simulation: SimulationConfig,
    dataset: Dataset,
    mode_inputs: dict[str, dict[str, Any]],
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Avalia as políticas em 10 sementes adicionais de avaliação."""

    policy_specs = [
        {
            "id": "random",
            "label": "A aleatório",
            "mode": "win_only",
            "q_table": None,
            "note": "mesmo comportamento nas duas regras; pontos abaixo na regra 1/0/0",
        },
        {
            "id": "learned_win_only",
            "label": "A aprendido · 1/0/0",
            "mode": "win_only",
            "q_table": mode_inputs["win_only"]["q_table"],
            "note": "avaliado na própria regra",
        },
        {
            "id": "learned_win_loss",
            "label": "A aprendido · 1/0/−1",
            "mode": "win_loss",
            "q_table": mode_inputs["win_loss"]["q_table"],
            "note": "avaliado na própria regra",
        },
    ]

    policies: list[dict[str, Any]] = []
    for spec in policy_specs:
        simulation = replace(base_simulation, scoring_mode=spec["mode"])
        per_seed: list[dict[str, Any]] = []
        if progress is not None:
            progress(f"  estudo de sementes: {spec['label']} ...")
        for seed in SEED_STUDY_SEEDS:
            metrics = evaluate_policy(
                simulation,
                dataset,
                matches=SEED_STUDY_MATCHES,
                seed=seed,
                label=spec["label"],
                q_table=spec["q_table"],
                epsilon=0.0,
                tie_break="random",
            )
            per_seed.append(
                {
                    "seed": seed,
                    "unique_win_rate": metrics.a_unique_win_rate,
                    "tie_rate": metrics.a_tie_rate,
                    "loss_rate": metrics.a_loss_rate,
                    "mean_round_points": metrics.a_mean_round_points,
                    "mean_word_score": metrics.a_mean_word_score,
                    "stop_frequency": metrics.a_stop_frequency,
                    "mean_duration": metrics.mean_round_duration,
                    "match_win_rate": metrics.a_match_win_rate,
                    "match_tie_rate": metrics.a_match_tie_rate,
                }
            )
        metric_names = (
            "unique_win_rate",
            "mean_round_points",
            "mean_word_score",
            "stop_frequency",
            "mean_duration",
        )
        summary = {
            metric: _summary_stats([row[metric] for row in per_seed])
            for metric in metric_names
        }
        policies.append(
            {
                "id": spec["id"],
                "label": spec["label"],
                "scoring_mode": spec["mode"],
                "note": spec["note"],
                "per_seed": per_seed,
                "summary": summary,
            }
        )

    return {
        "seeds": list(SEED_STUDY_SEEDS),
        "matches_per_seed": SEED_STUDY_MATCHES,
        "rounds_per_seed": SEED_STUDY_MATCHES * base_simulation.rounds,
        "total_matches_per_policy": SEED_STUDY_MATCHES * len(SEED_STUDY_SEEDS),
        "t_critical": T_CRIT_975_DF9,
        "ci_level": 0.95,
        "formula": "x̄ ± t(0,975; 9) · s / √10",
        "policies": policies,
    }


def _aggregate_round_behavior(
    round_states: list[tuple[float, float | None]],
    times: list[float],
) -> dict[str, Any]:
    """Composição percentual das rodadas em cada instante.

    ``round_states`` contém ``(duração_da_rodada, instante_do_STOP_de_A)``.
    Em cada t, cada rodada está em exatamente uma categoria:
    A já chamou STOP, A ainda espera, ou a rodada terminou sem STOP de A.
    """

    n = len(round_states)
    waiting: list[float] = []
    stopped: list[float] = []
    ended_other: list[float] = []
    waiting_counts: list[int] = []
    stopped_counts: list[int] = []
    ended_counts: list[int] = []

    for t in times:
        stop_count = sum(
            1
            for _duration, stop_time in round_states
            if stop_time is not None and stop_time <= t + 1e-9
        )
        other_count = sum(
            1
            for duration, stop_time in round_states
            if (stop_time is None or stop_time > t + 1e-9) and duration <= t + 1e-9
        )
        wait_count = n - stop_count - other_count
        stopped_counts.append(stop_count)
        ended_counts.append(other_count)
        waiting_counts.append(wait_count)
        stopped.append(round(100.0 * stop_count / n, 4))
        ended_other.append(round(100.0 * other_count / n, 4))
        waiting.append(round(100.0 * wait_count / n, 4))

    stop_times = [stop for _duration, stop in round_states if stop is not None]
    return {
        "times": times,
        "waiting_pct": waiting,
        "stopped_pct": stopped,
        "ended_without_a_stop_pct": ended_other,
        "waiting_counts": waiting_counts,
        "stopped_counts": stopped_counts,
        "ended_without_a_stop_counts": ended_counts,
        "rounds": n,
        "a_stop_rate": len(stop_times) / n if n else 0.0,
        "median_a_stop_time": (
            sorted(stop_times)[len(stop_times) // 2] if stop_times else None
        ),
        "a_stop_times_count": len(stop_times),
    }


def _collect_learned_rounds(
    simulation: SimulationConfig,
    dataset: Dataset,
    q_table: QTable,
    matches: int,
    eval_seed: int,
) -> tuple[list[tuple[float, float | None]], dict[str, int]]:
    round_states: list[tuple[float, float | None]] = []
    action_counts = {Action.WAIT.value: 0, Action.STOP.value: 0}

    for match_index in range(matches):
        match_seed = derive_seed(eval_seed, "eval_match", match_index)

        def factory(round_index: int, _seed: int = match_seed) -> QLearningPolicy:
            return QLearningPolicy(
                q_table=q_table,
                epsilon=0.0,
                rng=random.Random(derive_seed(_seed, "eval_policy", round_index)),
                tie_break="random",
            )

        match = run_match(simulation, dataset, match_seed, factory)
        for result in match.rounds:
            stop_time: float | None = None
            for decision in result.decisions:
                action_counts[decision.action.value] += 1
                if decision.action is Action.STOP:
                    stop_time = decision.time
                    break
            round_states.append((result.duration, stop_time))
    return round_states, action_counts


def _training_series(history: dict[str, Any], step: int = 5) -> list[dict[str, float]]:
    episodes = history.get("episodes", [])
    series: list[dict[str, float]] = []
    for index, row in enumerate(episodes):
        if index % step != 0 and index != len(episodes) - 1:
            continue
        series.append(
            {
                "episode": row["episode"],
                "epsilon": row["epsilon"],
                "stop_frequency": row["a_stop_frequency"],
                "mean_duration": row["mean_duration"],
                "win_rate": row["a_round_win_rate"],
                "tie_rate": row["a_round_tie_rate"],
                "loss_rate": row["a_round_loss_rate"],
                "points": row["a_mean_round_points"],
            }
        )
    return series


def build_website_data(
    artifacts_root: str | Path = ARTIFACTS_ROOT,
    website_dir: str | Path = "website",
    dataset: Dataset | None = None,
    base_simulation: SimulationConfig | None = None,
    progress: Callable[[str], None] | None = None,
) -> tuple[Path, Path]:
    """Lê os artefatos concluídos e grava ``data.json`` e ``data.js``."""

    root = Path(artifacts_root)
    site = Path(website_dir)
    site.mkdir(parents=True, exist_ok=True)
    dataset = dataset or load_dataset()
    base_simulation = base_simulation or SimulationConfig()
    comparison_path = root / "comparison.json"
    if not comparison_path.exists():
        raise FileNotFoundError(
            f"Comparação não encontrada em {comparison_path}. "
            "Rode `python -m stop_sim compare` primeiro."
        )
    comparison = _read_json(comparison_path)

    # Carrega tudo uma vez para manter as duas variantes consistentes.
    mode_inputs: dict[str, dict[str, Any]] = {}
    all_round_states: dict[str, list[tuple[float, float | None]]] = {}
    action_totals: dict[str, dict[str, int]] = {}
    max_duration = 0.0

    for mode in SCORING_MODES:
        mode_dir = root / mode
        evaluation = _read_json(mode_dir / "evaluation.json")
        training_history = _read_json(mode_dir / "training_history.json")
        training_summary = _read_json(mode_dir / "training_summary.json")
        simulation = replace(base_simulation, scoring_mode=mode)
        q_table, q_metadata = QTable.load(
            mode_dir / "q_table.json", expected_config=simulation
        )
        eval_meta = evaluation["metadata"]
        rounds, actions = _collect_learned_rounds(
            simulation,
            dataset,
            q_table,
            matches=int(eval_meta["matches"]),
            eval_seed=int(eval_meta["eval_seed"]),
        )
        all_round_states[mode] = rounds
        action_totals[mode] = actions
        max_duration = max(max_duration, max(d for d, _stop in rounds))
        mode_inputs[mode] = {
            "evaluation": evaluation,
            "training_history": training_history,
            "training_summary": training_summary,
            "q_metadata": q_metadata,
            "q_table": q_table,
        }

    max_t = math.ceil(round(max_duration, 6) * 10) / 10
    times = [round(i * 0.1, 10) for i in range(round(max_t * 10) + 1)]

    modes_payload: dict[str, Any] = {}
    for mode in SCORING_MODES:
        data = mode_inputs[mode]
        evaluation = data["evaluation"]
        training_summary = data["training_summary"]
        q_meta = data["q_metadata"]
        simulation = replace(base_simulation, scoring_mode=mode)
        behavior = _aggregate_round_behavior(all_round_states[mode], times)
        behavior["action_totals"] = action_totals[mode]
        behavior["action_totals_total"] = sum(action_totals[mode].values())
        modes_payload[mode] = {
            "id": mode,
            "scoring_label": simulation.scoring_label,
            "loss_points": simulation.loss_points,
            "q_states": len(q_meta.get("q", {})),
            "q_states_total": q_meta.get("num_states"),
            "training": {
                "summary": training_summary,
                "series": _training_series(data["training_history"]),
                "elapsed_seconds": q_meta.get("training", {})
                .get("history_summary", {})
                .get("elapsed_seconds"),
            },
            "evaluation": {
                "random": evaluation["random_policy"],
                "learned": evaluation["learned_policy"],
                "metadata": evaluation["metadata"],
            },
            "behavior": behavior,
        }

    if progress is not None:
        progress("  calculando exemplo de palavras e distribuições exatas ...")
    word_example = _word_example(
        replace(base_simulation, scoring_mode="win_only"),
        dataset,
        mode_inputs["win_only"]["q_table"],
    )
    letter_distribution = _letter_distribution()
    word_overlap = _word_overlap_distribution()

    if progress is not None:
        progress(
            f"  estudo de robustez: {len(SEED_STUDY_SEEDS)} sementes × "
            f"{SEED_STUDY_MATCHES} partidas × 3 políticas ..."
        )
    seed_study = _seed_study(base_simulation, dataset, mode_inputs, progress=progress)

    generated_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()  # noqa: UP017
    payload = {
        "generated_at": generated_at,
        "meta": {
            "episodes": comparison["metadata"]["episodes"],
            "matches": comparison["metadata"]["matches_per_evaluation"],
            "rounds_per_match": comparison["metadata"]["rounds_per_match"],
            "training_seed": comparison["metadata"]["training_seed"],
            "eval_seed": comparison["metadata"]["eval_seed"],
            "scoring_modes": list(SCORING_MODES),
            "dataset_digest": dataset.digest,
            "training_tie_break": comparison["metadata"]["training_tie_break"],
            "evaluation_tie_break": comparison["metadata"]["evaluation_tie_break"],
            "total_rounds_per_mode": int(
                comparison["metadata"]["matches_per_evaluation"]
            )
            * int(comparison["metadata"]["rounds_per_match"]),
        },
        "modes": modes_payload,
        "cross_evaluation": comparison["cross_evaluation"],
        "comparison_metadata": comparison["metadata"],
        "math": {
            "letter_distribution": letter_distribution,
            "word_overlap": word_overlap,
            "word_example": word_example,
        },
        "seed_study": seed_study,
    }

    json_path = site / "data.json"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    js_path = site / "data.js"
    js_path.write_text(
        "window.STOP_DATA = " + json.dumps(payload, ensure_ascii=False) + ";\n",
        encoding="utf-8",
    )
    return json_path, js_path
