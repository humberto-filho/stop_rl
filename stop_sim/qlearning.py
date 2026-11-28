"""Q-learning tabular para a política de STOP do agente A.

A tabela é esparsa: estados não visitados valem (0, 0). A discretização padrão
tem 15 faixas de tempo x 6 contagens de A x 6 contagens de adversários = 540
estados e 1.080 pares estado-ação.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import SimulationConfig
from .models import ACTION_ORDER, Action, DecisionRecord, PublicState

FORMAT_VERSION = 1
ACTION_NAMES = [action.value for action in ACTION_ORDER]
FEATURE_NAMES = ["elapsed_bucket", "a_words", "max_opp_words"]


class QTableCompatibilityError(ValueError):
    """Tabela Q carregada não é compatível com a configuração atual."""


class QTable:
    """Tabela Q esparsa com valores na ordem [ESPERAR, STOP]."""

    def __init__(
        self,
        config: SimulationConfig,
        q: dict[tuple[int, int, int], list[float]] | None = None,
    ) -> None:
        self.config = config
        self.q: dict[tuple[int, int, int], list[float]] = {}
        if q:
            for key, values in q.items():
                self._set_raw(tuple(key), values)  # type: ignore[arg-type]

    def _validate_state(
        self, state: PublicState | tuple[int, int, int]
    ) -> tuple[int, int, int]:
        key = state.as_tuple() if isinstance(state, PublicState) else tuple(state)
        if len(key) != 3:
            raise ValueError("O estado deve ter três componentes")
        bucket, a_words, max_opp = key
        if not 0 <= bucket < self.config.num_time_buckets:
            raise ValueError(
                f"Faixa de tempo fora da tabela: {bucket} "
                f"(0..{self.config.num_time_buckets - 1})"
            )
        if not 0 <= a_words <= self.config.max_words:
            raise ValueError(f"Palavras de A fora da tabela: {a_words}")
        if not 0 <= max_opp <= self.config.max_words:
            raise ValueError(f"Palavras dos adversários fora da tabela: {max_opp}")
        return (int(bucket), int(a_words), int(max_opp))

    def _set_raw(self, key: tuple[int, int, int], values: Sequence[float]) -> None:
        if len(values) != len(ACTION_ORDER):
            raise ValueError("Cada estado deve ter dois valores Q")
        self.q[key] = [float(values[0]), float(values[1])]

    def values(self, state: PublicState | tuple[int, int, int]) -> tuple[float, float]:
        key = self._validate_state(state)
        values = self.q.get(key)
        if values is None:
            return (0.0, 0.0)
        return (values[0], values[1])

    def raw_values(self, state: PublicState) -> list[float]:
        return list(self.values(state))

    def set_values(self, state: PublicState, values: Sequence[float]) -> None:
        key = self._validate_state(state)
        self._set_raw(key, values)

    def update(
        self, state: PublicState, action: Action, target: float, alpha: float
    ) -> float:
        key = self._validate_state(state)
        values = self.q.setdefault(key, [0.0, 0.0])
        index = action.index
        old = values[index]
        new = old + alpha * (target - old)
        values[index] = new
        return new

    def max_value(self, state: PublicState) -> float:
        return max(self.values(state))

    @property
    def visited_states(self) -> int:
        return len(self.q)

    def to_json_dict(self) -> dict[str, list[float]]:
        return {
            f"{bucket}|{a_words}|{max_opp}": values
            for (bucket, a_words, max_opp), values in sorted(self.q.items())
        }

    def save(
        self,
        path: str | Path,
        training_metadata: dict[str, Any] | None = None,
    ) -> Path:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": FORMAT_VERSION,
            "algorithm": "tabular_q_learning",
            "actions": ACTION_NAMES,
            "features": FEATURE_NAMES,
            "simulation": {
                "base_time": self.config.base_time,
                "max_words": self.config.max_words,
                "time_bucket_seconds": self.config.time_bucket_seconds,
                "num_time_buckets": self.config.num_time_buckets,
                "max_round_time": self.config.max_round_time,
                "scoring_mode": self.config.scoring_mode,
            },
            "num_states": self.config.num_states,
            "num_q_values": self.config.num_q_values,
            "training": training_metadata or {},
            "q": self.to_json_dict(),
        }
        output_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n",
            encoding="utf-8",
        )
        return output_path

    @classmethod
    def load(
        cls,
        path: str | Path,
        expected_config: SimulationConfig | None = None,
    ) -> tuple[QTable, dict[str, Any]]:
        table_path = Path(path)
        try:
            payload = json.loads(table_path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"Tabela Q não encontrada: {table_path}") from exc
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Tabela Q com JSON inválido: {table_path}: {exc}"
            ) from exc

        if not isinstance(payload, dict):
            raise ValueError("A tabela Q deve ser um objeto JSON")  # noqa: TRY004
        if payload.get("format_version") != FORMAT_VERSION:
            raise QTableCompatibilityError(
                "Versão de tabela Q incompatível: "
                f"{payload.get('format_version')!r} (esperada {FORMAT_VERSION})"
            )
        if payload.get("actions") != ACTION_NAMES:
            raise QTableCompatibilityError(
                f"Ações incompatíveis na tabela Q: {payload.get('actions')!r}"
            )
        if payload.get("features") != FEATURE_NAMES:
            raise QTableCompatibilityError(
                f"Features incompatíveis na tabela Q: {payload.get('features')!r}"
            )
        simulation = payload.get("simulation")
        if not isinstance(simulation, dict):
            raise QTableCompatibilityError("Metadados de simulação ausentes")

        config = expected_config or SimulationConfig(
            base_time=float(simulation["base_time"]),
            max_words=int(simulation["max_words"]),
            time_bucket_seconds=float(simulation["time_bucket_seconds"]),
        )

        if expected_config is not None:
            expected = {
                "max_words": expected_config.max_words,
                "time_bucket_seconds": expected_config.time_bucket_seconds,
                "num_time_buckets": expected_config.num_time_buckets,
            }
            actual = {
                "max_words": simulation.get("max_words"),
                "time_bucket_seconds": simulation.get("time_bucket_seconds"),
                "num_time_buckets": simulation.get("num_time_buckets"),
            }
            if expected != actual:
                raise QTableCompatibilityError(
                    "A tabela Q foi treinada com outra discretização: "
                    f"esperado {expected}, encontrado {actual}. "
                    "Use a mesma configuração de simulação ou retreine."
                )

        q_payload = payload.get("q")
        if not isinstance(q_payload, dict):
            raise ValueError("Campo 'q' ausente ou inválido")  # noqa: TRY004

        q: dict[tuple[int, int, int], list[float]] = {}
        for raw_key, raw_values in q_payload.items():
            try:
                bucket, a_words, max_opp = (int(part) for part in raw_key.split("|"))
            except (ValueError, AttributeError) as exc:
                raise ValueError(
                    f"Chave de estado inválida na tabela Q: {raw_key!r}"
                ) from exc
            if not isinstance(raw_values, list) or len(raw_values) != 2:
                raise ValueError(f"Valores Q inválidos para o estado {raw_key!r}")
            q[(bucket, a_words, max_opp)] = [float(raw_values[0]), float(raw_values[1])]

        table = cls(config=config, q=q)
        # Valida todas as chaves contra a discretização.
        for key in table.q:
            table._validate_state(key)
        return table, payload


def q_learning_update_round(
    q_table: QTable,
    decisions: Sequence[DecisionRecord],
    terminal_reward: float,
    alpha: float,
    gamma: float,
) -> int:
    """Atualiza a tabela Q ao final de uma rodada (trajetória terminal).

    Atualização cronológica padrão. A última decisão de A recebe a recompensa
    terminal, mesmo quando o STOP foi chamado por um adversário enquanto A
    esperava. Ações STOP são sempre terminais.
    """

    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha deve estar em (0, 1]")
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma deve estar em [0, 1]")

    updates = 0
    last_index = len(decisions) - 1
    for index, decision in enumerate(decisions):
        is_terminal = index == last_index or decision.action is Action.STOP
        if is_terminal:
            target = float(terminal_reward)
        else:
            next_state = decisions[index + 1].state
            target = gamma * q_table.max_value(next_state)
        q_table.update(
            state=decision.state,
            action=decision.action,
            target=target,
            alpha=alpha,
        )
        updates += 1
    return updates


def utc_timestamp() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def make_training_metadata(
    config: SimulationConfig,
    dataset_digest: str,
    *,
    episodes: int,
    alpha: float,
    gamma: float,
    epsilon_start: float,
    epsilon_min: float,
    epsilon_decay: float,
    seed: int,
    epsilon_final: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "created_at_utc": utc_timestamp(),
        "episodes": episodes,
        "alpha": alpha,
        "gamma": gamma,
        "epsilon_start": epsilon_start,
        "epsilon_min": epsilon_min,
        "epsilon_decay": epsilon_decay,
        "epsilon_final": epsilon_final,
        "training_seed": seed,
        "dataset_digest": dataset_digest,
        "num_time_buckets": config.num_time_buckets,
        "num_states": config.num_states,
        "num_q_values": config.num_q_values,
        "state_features": FEATURE_NAMES,
        "scoring_mode": config.scoring_mode,
        "loss_points": config.loss_points,
    }
    if extra:
        metadata.update(extra)
    return metadata
