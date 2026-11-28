"""Configuração central do projeto.

Toda a simulação (treino e interface) usa as mesmas classes de configuração.
Os valores padrão de ``config/default.json`` reproduzem as regras do enunciado.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "default.json"
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "words.json"
ARTIFACTS_ROOT = PROJECT_ROOT / "artifacts"
SCORING_MODES: tuple[str, ...] = ("win_only", "win_loss")
SCORING_LABELS: dict[str, str] = {
    "win_only": "vitória +1 · empate 0 · derrota 0",
    "win_loss": "vitória +1 · empate 0 · derrota −1",
}

# O limite T_max é definido no enunciado como 5 * 1,5 * t_base.
# Ele é mantido independente de ``max_words`` para respeitar a regra original.
TIME_LIMIT_WORD_COUNT = 5


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _check_unknown_keys(data: dict[str, Any], allowed: set[str], context: str) -> None:
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(
            f"Chaves desconhecidas em {context}: {', '.join(sorted(unknown))}"
        )


@dataclass(frozen=True, slots=True)
class SimulationConfig:
    """Parâmetros do motor de regras.

    Unidades de tempo são segundos simulados. A simulação nunca usa ``sleep``.
    """

    base_time: float = 2.0
    max_words: int = 5
    rounds: int = 20
    decision_interval: float = 0.1
    latency_min_factor: float = 0.5
    latency_max_factor: float = 1.5
    time_bucket_seconds: float = 1.0
    scoring_mode: str = "win_only"

    def __post_init__(self) -> None:
        _require(self.base_time > 0, "base_time deve ser > 0")
        _require(
            1 <= self.max_words <= 10,
            "max_words deve estar entre 1 e 10 (o dataset tem 10 palavras por letra)",
        )
        _require(self.rounds >= 1, "rounds deve ser >= 1")
        _require(self.decision_interval > 0, "decision_interval deve ser > 0")
        _require(
            0 < self.latency_min_factor < self.latency_max_factor,
            "os fatores de latência devem satisfazer 0 < min < max",
        )
        _require(self.time_bucket_seconds > 0, "time_bucket_seconds deve ser > 0")
        _require(
            self.scoring_mode in SCORING_MODES,
            f"scoring_mode deve ser um de {SCORING_MODES}",
        )

    @property
    def scoring_label(self) -> str:
        return SCORING_LABELS[self.scoring_mode]

    @property
    def loss_points(self) -> int:
        return -1 if self.scoring_mode == "win_loss" else 0

    def outcome_points(self, outcome: str) -> int:
        """Pontos de vitória por resultado: vitória +1, empate 0, derrota variável."""

        if outcome == "win":
            return 1
        if outcome == "tie":
            return 0
        if outcome == "loss":
            return self.loss_points
        raise ValueError(f"Resultado inválido: {outcome!r}")

    @property
    def latency_min(self) -> float:
        return self.latency_min_factor * self.base_time

    @property
    def latency_max(self) -> float:
        return self.latency_max_factor * self.base_time

    @property
    def max_round_time(self) -> float:
        """T_max = 5 * 1,5 * t_base (regra explícita do enunciado)."""

        return TIME_LIMIT_WORD_COUNT * self.latency_max_factor * self.base_time

    @property
    def stop_min(self) -> float:
        return self.base_time

    @property
    def stop_max(self) -> float:
        return self.max_round_time

    @property
    def latency_bounds(self) -> tuple[float, float]:
        return (self.latency_min, self.latency_max)

    @property
    def stop_bounds(self) -> tuple[float, float]:
        return (self.stop_min, self.stop_max)

    @property
    def num_time_buckets(self) -> int:
        return max(1, math.ceil(self.max_round_time / self.time_bucket_seconds))

    @property
    def num_states(self) -> int:
        return self.num_time_buckets * (self.max_words + 1) ** 2

    @property
    def num_q_values(self) -> int:
        return self.num_states * 2

    def time_bucket(self, elapsed: float) -> int:
        """Discretiza o tempo decorrido em faixas de ``time_bucket_seconds``."""

        if elapsed < 0:
            elapsed = 0.0
        bucket = int(elapsed / self.time_bucket_seconds)
        return min(bucket, self.num_time_buckets - 1)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SimulationConfig:
        allowed = {field.name for field in fields(cls)}
        _check_unknown_keys(data, allowed, "simulation")
        return cls(**data)


@dataclass(frozen=True, slots=True)
class LearningConfig:
    """Parâmetros de treinamento e avaliação."""

    episodes: int = 1200
    alpha: float = 0.1
    gamma: float = 1.0
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.995
    seed: int = 20240517
    eval_matches: int = 300
    eval_seed: int = 987654321

    def __post_init__(self) -> None:
        _require(self.episodes >= 1, "episodes deve ser >= 1")
        _require(0 < self.alpha <= 1, "alpha deve estar em (0, 1]")
        _require(0 <= self.gamma <= 1, "gamma deve estar em [0, 1]")
        _require(
            0 <= self.epsilon_min <= self.epsilon_start <= 1,
            "é necessário 0 <= epsilon_min <= epsilon_start <= 1",
        )
        _require(
            0 < self.epsilon_decay <= 1,
            "epsilon_decay deve estar em (0, 1]",
        )
        _require(self.eval_matches >= 1, "eval_matches deve ser >= 1")

    def epsilon_for_episode(self, episode_index: int) -> float:
        """Epsilon constante no episódio, com decaimento multiplicativo."""

        value = self.epsilon_start * (self.epsilon_decay**episode_index)
        return max(self.epsilon_min, value)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LearningConfig:
        allowed = {field.name for field in fields(cls)}
        _check_unknown_keys(data, allowed, "learning")
        return cls(**data)


@dataclass(frozen=True, slots=True)
class UIConfig:
    width: int = 1280
    height: int = 800
    fps: int = 60
    playback_speed: float = 4.0
    seed: int = 123456

    def __post_init__(self) -> None:
        _require(self.width >= 960, "largura mínima da janela: 960")
        _require(self.height >= 640, "altura mínima da janela: 640")
        _require(self.fps >= 15, "fps deve ser >= 15")
        _require(self.playback_speed > 0, "playback_speed deve ser > 0")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UIConfig:
        allowed = {field.name for field in fields(cls)}
        _check_unknown_keys(data, allowed, "ui")
        return cls(**data)


@dataclass(frozen=True, slots=True)
class AppConfig:
    simulation: SimulationConfig
    learning: LearningConfig
    ui: UIConfig

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AppConfig:
        _check_unknown_keys(data, {"simulation", "learning", "ui"}, "configuração raiz")
        return cls(
            simulation=SimulationConfig.from_dict(data.get("simulation", {})),
            learning=LearningConfig.from_dict(data.get("learning", {})),
            ui=UIConfig.from_dict(data.get("ui", {})),
        )

    def artifacts_dir(self) -> Path:
        return ARTIFACTS_ROOT / self.simulation.scoring_mode

    def q_table_path(self) -> Path:
        return self.artifacts_dir() / "q_table.json"

    def to_dict(self) -> dict[str, Any]:
        return {
            "simulation": {
                field.name: getattr(self.simulation, field.name)
                for field in fields(SimulationConfig)
            },
            "learning": {
                field.name: getattr(self.learning, field.name)
                for field in fields(LearningConfig)
            },
            "ui": {
                field.name: getattr(self.ui, field.name) for field in fields(UIConfig)
            },
        }


def load_config(path: str | Path | None = None) -> AppConfig:
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Configuração não encontrada: {config_path}") from exc
    if not isinstance(raw, dict):
        # ValueError é usado de propósito para que a CLI trate entrada inválida.
        raise ValueError("A configuração raiz deve ser um objeto JSON")  # noqa: TRY004
    return AppConfig.from_dict(raw)


def artifacts_dir_for(scoring_mode: str) -> Path:
    if scoring_mode not in SCORING_MODES:
        raise ValueError(f"scoring_mode inválido: {scoring_mode!r}")
    return ARTIFACTS_ROOT / scoring_mode


def q_table_path_for(scoring_mode: str) -> Path:
    return artifacts_dir_for(scoring_mode) / "q_table.json"
