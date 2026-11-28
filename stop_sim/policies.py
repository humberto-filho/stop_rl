"""Políticas de STOP.

* ``ScheduledRandomPolicy``: usada por B, C, D, E e pela linha de base de A.
  Sorteia um instante fixo U(t_base, T_max) no começo da rodada.
* ``QLearningPolicy``: usada por A durante treino/avaliação. Decide apenas em
  instantes de decisão e recebe exclusivamente ``PublicState``.

A política aprendida não faz atualizações de Q; quem atualiza é
``stop_sim.qlearning`` depois de cada rodada terminal.
"""

from __future__ import annotations

import random
from typing import Literal, Protocol

from .config import SimulationConfig
from .models import ACTION_ORDER, Action, PolicyDecision, PublicState


class QValueSource(Protocol):
    def values(self, state: PublicState) -> tuple[float, float]: ...


class StopPolicy(Protocol):
    kind: Literal["scheduled", "decision"]
    mode_label: str

    def plan_scheduled_stop(
        self, rng: random.Random, config: SimulationConfig
    ) -> float | None: ...

    def decide(self, state: PublicState) -> PolicyDecision: ...


class ScheduledRandomPolicy:
    """STOP com instante sorteado, exatamente como B--E."""

    kind: Literal["scheduled"] = "scheduled"
    mode_label = "aleatória (igual aos adversários)"

    def plan_scheduled_stop(
        self, rng: random.Random, config: SimulationConfig
    ) -> float | None:
        low, high = config.stop_bounds
        return rng.uniform(low, high)

    def decide(
        self, state: PublicState
    ) -> PolicyDecision:  # pragma: no cover - contrato
        raise RuntimeError("A política aleatória agenda o STOP, não decide em ticks")


class QLearningPolicy:
    """Política epsilon-greedy sobre uma tabela Q.

    Em empates de Q, ``tie_break="random"`` sorteia uniformemente entre as
    melhores ações. ``tie_break="wait"`` escolhe ESPERAR; isso nunca favorece
    STOP e permite que o treino chegue aos estados em que há palavras.

    A exploração ε-greedy continua sendo a única fonte de ações aleatórias.
    """

    kind: Literal["decision"] = "decision"

    def __init__(
        self,
        q_table: QValueSource,
        epsilon: float = 0.0,
        rng: random.Random | None = None,
        tie_break: Literal["random", "wait"] = "random",
    ) -> None:
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon deve estar em [0, 1]")
        if tie_break not in {"random", "wait"}:
            raise ValueError("tie_break deve ser 'random' ou 'wait'")
        self.q_table = q_table
        self.epsilon = float(epsilon)
        self.rng = rng if rng is not None else random.Random()
        self.tie_break = tie_break

    @property
    def mode_label(self) -> str:
        return f"aprendida (Q-learning, ε={self.epsilon:.3f})"

    def plan_scheduled_stop(
        self, rng: random.Random, config: SimulationConfig
    ) -> float | None:
        return None

    def decide(self, state: PublicState) -> PolicyDecision:
        q_values = tuple(float(value) for value in self.q_table.values(state))
        if len(q_values) != len(ACTION_ORDER):
            raise ValueError("A tabela Q deve ter um valor por ação")

        if self.epsilon > 0.0 and self.rng.random() < self.epsilon:
            action = self.rng.choice(ACTION_ORDER)
            return PolicyDecision(action=action, q_values=(q_values[0], q_values[1]))

        best_value = max(q_values)
        tied_indices = [
            index for index, value in enumerate(q_values) if value == best_value
        ]
        if self.tie_break == "wait" and Action.WAIT.index in tied_indices:
            chosen_index = Action.WAIT.index
        else:
            chosen_index = self.rng.choice(tied_indices)
        return PolicyDecision(
            action=ACTION_ORDER[chosen_index], q_values=(q_values[0], q_values[1])
        )
