"""Command line interface: treino, avaliação, comparação e interface Pygame."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from .config import (
    ARTIFACTS_ROOT,
    DEFAULT_DATASET_PATH,
    SCORING_MODES,
    SimulationConfig,
    artifacts_dir_for,
    load_config,
    q_table_path_for,
)
from .dataset import load_dataset
from .evaluation import evaluate_both
from .experiment import run_comparison_experiment
from .qlearning import QTable
from .training import train
from .website_data import build_website_data


def _add_scoring_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--scoring-mode",
        choices=SCORING_MODES,
        default=None,
        help=(
            "Regra de pontos: win_only = vitória +1, empate/derrota 0; "
            "win_loss = vitória +1, empate 0, derrota −1. "
            "Padrão: simulation.scoring_mode do JSON."
        ),
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m stop_sim",
        description="STOP/adedonha com cinco agentes e Q-learning tabular.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    common_config = argparse.ArgumentParser(add_help=False)
    common_config.add_argument(
        "--config",
        type=Path,
        default=None,
        help="JSON de configuração (padrão: config/default.json)",
    )

    train_parser = subparsers.add_parser(
        "train",
        parents=[common_config],
        help="Treina a tabela Q de A sem abrir janela.",
    )
    _add_scoring_option(train_parser)
    train_parser.add_argument(
        "--episodes", type=int, default=None, help="Sobrescreve learning.episodes."
    )
    train_parser.add_argument(
        "--seed", type=int, default=None, help="Sobrescreve learning.seed."
    )
    train_parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Diretório de artefatos (padrão: artifacts/<scoring_mode>).",
    )
    train_parser.add_argument(
        "--progress-every", type=int, default=50, help="Intervalo de log em episódios."
    )

    eval_parser = subparsers.add_parser(
        "evaluate",
        parents=[common_config],
        help="Compara A aleatório com A aprendido (ε=0).",
    )
    _add_scoring_option(eval_parser)
    eval_parser.add_argument(
        "--q-table",
        type=Path,
        default=None,
        help="Tabela Q treinada (padrão: artifacts/<scoring_mode>/q_table.json).",
    )
    eval_parser.add_argument(
        "--matches", type=int, default=None, help="Partidas por política."
    )
    eval_parser.add_argument(
        "--seed", type=int, default=None, help="Sobrescreve learning.eval_seed."
    )
    eval_parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Diretório dos relatórios (padrão: artifacts/<scoring_mode>).",
    )

    play_parser = subparsers.add_parser(
        "play", parents=[common_config], help="Abre a interface Pygame."
    )
    _add_scoring_option(play_parser)
    play_parser.add_argument(
        "--q-table",
        type=Path,
        default=None,
        help="Tabela Q (padrão: artifacts/<scoring_mode>/q_table.json).",
    )
    play_parser.add_argument(
        "--seed", type=int, default=None, help="Semente da partida exibida."
    )
    play_parser.add_argument(
        "--mode",
        choices=("learned", "random"),
        default="learned",
        help="Política inicial de A.",
    )
    play_parser.add_argument(
        "--speed", type=float, default=None, help="Velocidade inicial de reprodução."
    )

    compare_parser = subparsers.add_parser(
        "compare",
        parents=[common_config],
        help="Treina e compara as variantes 1/0/0 e 1/0/−1.",
    )
    compare_parser.add_argument(
        "--episodes", type=int, default=None, help="Episódios por variante."
    )
    compare_parser.add_argument(
        "--matches", type=int, default=None, help="Partidas por avaliação."
    )
    compare_parser.add_argument(
        "--seed", type=int, default=None, help="Semente de treino das duas variantes."
    )
    compare_parser.add_argument(
        "--eval-seed", type=int, default=None, help="Semente de avaliação."
    )
    compare_parser.add_argument(
        "--output-root",
        type=Path,
        default=ARTIFACTS_ROOT,
        help="Raiz que receberá win_only/, win_loss/ e comparison.*.",
    )
    compare_parser.add_argument(
        "--progress-every", type=int, default=100, help="Intervalo de log do treino."
    )

    site_parser = subparsers.add_parser(
        "build-site",
        parents=[common_config],
        help="Gera o website estático a partir dos artefatos concluídos.",
    )
    site_parser.add_argument(
        "--artifacts",
        type=Path,
        default=ARTIFACTS_ROOT,
        help="Raiz dos artefatos (padrão: artifacts).",
    )
    site_parser.add_argument(
        "--website",
        type=Path,
        default=Path("website"),
        help="Diretório de saída do site (padrão: website).",
    )

    subparsers.add_parser(
        "validate-dataset", help="Valida o dataset e imprime um resumo."
    )
    return parser


def _resolve_simulation(
    app_simulation: SimulationConfig, scoring_mode: str | None
) -> SimulationConfig:
    if scoring_mode is None or scoring_mode == app_simulation.scoring_mode:
        return app_simulation
    return replace(app_simulation, scoring_mode=scoring_mode)


def _print_scoring(simulation: SimulationConfig) -> None:
    print(f"Regra de pontuação: {simulation.scoring_label}")


def _cmd_train(args: argparse.Namespace) -> int:
    app = load_config(args.config)
    simulation = _resolve_simulation(app.simulation, args.scoring_mode)
    dataset = load_dataset(DEFAULT_DATASET_PATH)
    output_dir = args.output_dir or artifacts_dir_for(simulation.scoring_mode)
    _print_scoring(simulation)
    print(
        f"Dataset: {dataset.total_words} palavras, digest {dataset.digest[:16]}...\n"
        f"Treinando A com {args.episodes or app.learning.episodes} episódios "
        f"(cada episódio = partida de {simulation.rounds} rodadas)."
    )
    result = train(
        simulation,
        app.learning,
        dataset,
        episodes=args.episodes,
        seed=args.seed,
        output_dir=output_dir,
        progress_every=args.progress_every,
    )
    summary = result.summary
    print("\nResumo do treino:")
    print(f"  tempo: {summary['elapsed_seconds']} s")
    print(
        f"  estados visitados: {summary['visited_states']}/{summary['num_states']} "
        f"({100 * summary['coverage_of_state_space']:.1f}%)"
    )
    print(
        f"  vitória/rodada (últimos {summary['last_window']}): "
        f"{100 * summary['a_round_win_rate_last']:.2f}%"
    )
    print(f"  empate/rodada (últimos): {100 * summary['a_round_tie_rate_last']:.2f}%")
    print(f"  derrota/rodada (últimos): {100 * summary['a_round_loss_rate_last']:.2f}%")
    print(f"  pontos/rodada (últimos): {summary['a_mean_round_points_last']:+.3f}")
    print(f"  palavras de A (últimos): {summary['a_mean_word_score_last']:.2f}")
    print(f"  STOP de A (últimos): {100 * summary['a_stop_frequency_last']:.2f}%")
    print(f"  tabela Q: {result.q_table_path}")
    print(f"  histórico: {result.history_json_path}")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    app = load_config(args.config)
    simulation = _resolve_simulation(app.simulation, args.scoring_mode)
    dataset = load_dataset(DEFAULT_DATASET_PATH)
    q_path = args.q_table or q_table_path_for(simulation.scoring_mode)
    output_dir = args.output_dir or artifacts_dir_for(simulation.scoring_mode)
    q_table, q_metadata = QTable.load(q_path, expected_config=simulation)
    trained_mode = q_metadata.get("training", {}).get("scoring_mode") or q_metadata.get(
        "simulation", {}
    ).get("scoring_mode")
    _print_scoring(simulation)
    if trained_mode and trained_mode != simulation.scoring_mode:
        print(
            f"Aviso: a tabela Q foi treinada com {trained_mode}, mas está sendo "
            f"avaliada com {simulation.scoring_mode}; isso é uma avaliação cruzada.",
            file=sys.stderr,
        )
    report = evaluate_both(
        simulation,
        app.learning,
        dataset,
        q_table,
        q_metadata,
        matches=args.matches,
        seed=args.seed,
        output_dir=output_dir,
        q_table_path=q_path,
    )
    random_metrics = report.random_policy
    learned_metrics = report.learned_policy
    print(f"Partidas por política: {random_metrics.matches}")
    print(f"Rodadas por política: {random_metrics.rounds}\n")
    print(f"{'métrica':50s} {'aleatório':>12s} {'aprendido':>12s}")
    rows = [
        ("vitória única A/rodada", "a_unique_win_rate"),
        ("empate na liderança A/rodada", "a_tie_rate"),
        ("derrota A/rodada", "a_loss_rate"),
        ("pontos de vitória A/rodada", "a_mean_round_points"),
        ("pontuação média de palavras A", "a_mean_word_score"),
        ("frequência de STOP de A", "a_stop_frequency"),
        ("tempo médio de rodada (s)", "mean_round_duration"),
        ("partida vencida por A (única)", "a_match_win_rate"),
        ("empate na liderança da partida", "a_match_tie_rate"),
        ("rodadas com todos em zero", "all_zero_round_rate"),
    ]
    for label, attribute in rows:
        random_value = getattr(random_metrics, attribute)
        learned_value = getattr(learned_metrics, attribute)
        if attribute.endswith(("_rate", "_frequency")):
            print(
                f"{label:50s} {100 * random_value:11.2f}% {100 * learned_value:11.2f}%"
            )
        elif "duration" in attribute:
            print(f"{label:50s} {random_value:12.3f} {learned_value:12.3f}")
        else:
            print(f"{label:50s} {random_value:+12.3f} {learned_value:+12.3f}")
    print(f"\nRelatório: {report.markdown_path}")
    print(f"JSON:      {report.json_path}")
    return 0


def _cmd_play(args: argparse.Namespace) -> int:
    app = load_config(args.config)
    simulation = _resolve_simulation(app.simulation, args.scoring_mode)
    dataset = load_dataset(DEFAULT_DATASET_PATH)
    q_path = args.q_table or q_table_path_for(simulation.scoring_mode)
    q_table = None
    q_metadata = None
    _print_scoring(simulation)
    # Carrega a tabela sempre que possível para permitir alternar A em tempo real.
    if args.mode == "learned" or q_path.exists():
        try:
            q_table, q_metadata = QTable.load(q_path, expected_config=simulation)
            trained_mode = q_metadata.get("training", {}).get("scoring_mode")
            if trained_mode and trained_mode != simulation.scoring_mode:
                print(
                    f"Aviso: tabela treinada com {trained_mode}; "
                    f"executando com {simulation.scoring_mode}.",
                    file=sys.stderr,
                )
        except (ValueError, FileNotFoundError) as exc:
            if args.mode == "learned":
                raise
            print(
                f"Aviso: tabela Q não pôde ser carregada ({exc}); "
                "a interface iniciará sem a opção aprendida.",
                file=sys.stderr,
            )
    try:
        from .ui import run_ui
    except ImportError:  # pragma: no cover - depende do ambiente
        print(
            "Pygame não está instalado. Instale requirements.txt ou rode o treino/"
            "avaliação sem interface.",
            file=sys.stderr,
        )
        return 2
    return run_ui(
        simulation=simulation,
        dataset=dataset,
        ui_config=app.ui,
        q_table=q_table,
        q_metadata=q_metadata,
        seed=args.seed,
        initial_mode=args.mode,
        initial_speed=args.speed,
    )


def _cmd_compare(args: argparse.Namespace) -> int:
    app = load_config(args.config)
    dataset = load_dataset(DEFAULT_DATASET_PATH)
    print("Experimento: duas regras, mesmas sementes de treino e avaliação.")
    result = run_comparison_experiment(
        app.simulation,
        app.learning,
        dataset,
        episodes=args.episodes,
        matches=args.matches,
        training_seed=args.seed,
        eval_seed=args.eval_seed,
        output_root=args.output_root,
        progress=print,
        progress_every=args.progress_every,
    )
    print("\nComparação concluída.")
    for mode, run in result.runs.items():
        learned = run.evaluation.learned_policy
        print(
            f"  {mode:9s} | V={100 * learned.a_unique_win_rate:5.2f}% | "
            f"E={100 * learned.a_tie_rate:5.2f}% | "
            f"D={100 * learned.a_loss_rate:5.2f}% | "
            f"pts/rodada={learned.a_mean_round_points:+.3f}"
        )
    print(f"  relatório: {result.markdown_path}")
    print(f"  JSON:      {result.json_path}")
    return 0


def _cmd_build_site(args: argparse.Namespace) -> int:
    app = load_config(args.config)
    dataset = load_dataset(DEFAULT_DATASET_PATH)
    json_path, js_path = build_website_data(
        artifacts_root=args.artifacts,
        website_dir=args.website,
        dataset=dataset,
        base_simulation=app.simulation,
        progress=print,
    )
    print(f"Dados do site: {json_path}")
    print(f"Dados JS:      {js_path}")
    print(
        f"Abra {args.website / 'index.html'} no navegador ou use um servidor estático."
    )
    return 0


def _cmd_validate_dataset(_args: argparse.Namespace) -> int:
    dataset = load_dataset(DEFAULT_DATASET_PATH)
    print(f"OK: {dataset.total_words} palavras, 26 letras, 10 por letra.")
    print(f"Digest SHA-256: {dataset.digest}")
    for letter in ["K", "W", "Y"]:
        print(f"  {letter}: {', '.join(dataset.words_for(letter))}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "train":
            return _cmd_train(args)
        if args.command == "evaluate":
            return _cmd_evaluate(args)
        if args.command == "play":
            return _cmd_play(args)
        if args.command == "compare":
            return _cmd_compare(args)
        if args.command == "build-site":
            return _cmd_build_site(args)
        if args.command == "validate-dataset":
            return _cmd_validate_dataset(args)
    except (ValueError, FileNotFoundError) as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 2
    parser.error("Comando desconhecido")
    return 2
