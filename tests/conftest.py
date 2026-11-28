"""Fixtures e dublês de teste."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

import pytest

from stop_sim.config import SimulationConfig, load_config
from stop_sim.dataset import Dataset, load_dataset
from stop_sim.models import Action, PolicyDecision, PublicState


@pytest.fixture(scope="session")
def app_config():
    return load_config()


@pytest.fixture(scope="session")
def simulation(app_config) -> SimulationConfig:
    return app_config.simulation


@pytest.fixture(scope="session")
def dataset() -> Dataset:
    return load_dataset()


class ConstantDecisionPolicy:
    kind = "decision"
    mode_label = "teste (decisão constante)"

    def __init__(self, action: Action) -> None:
        self.action = action

    def plan_scheduled_stop(self, rng, config):
        return None

    def decide(self, state: PublicState) -> PolicyDecision:
        return PolicyDecision(action=self.action, q_values=(0.0, 0.0))


class RecordingDecisionPolicy(ConstantDecisionPolicy):
    def __init__(self, action: Action) -> None:
        super().__init__(action)
        self.states: list[PublicState] = []

    def decide(self, state: PublicState) -> PolicyDecision:
        self.states.append(state)
        return super().decide(state)


class WaitThenStopPolicy:
    kind = "decision"
    mode_label = "teste (espera e para)"

    def __init__(self, decisions_before_stop: int) -> None:
        self.decisions_before_stop = decisions_before_stop
        self.calls = 0

    def plan_scheduled_stop(self, rng, config):
        return None

    def decide(self, state: PublicState) -> PolicyDecision:
        self.calls += 1
        action = (
            Action.WAIT if self.calls <= self.decisions_before_stop else Action.STOP
        )
        return PolicyDecision(action=action)


class FakeRng:
    """RNG controlado para eventos determinísticos.

    A faixa de STOP (t_base..T_max) e a faixa de latência
    (0,5 t_base..1,5 t_base) são distinguíveis nos testes padrão.
    """

    def __init__(
        self,
        config: SimulationConfig,
        *,
        fingers: int = 1,
        stop_time: float | None = None,
        latency: float | None = None,
        choice_index: int = 0,
    ) -> None:
        self.config = config
        self.fingers = fingers
        self.stop_time = config.max_round_time if stop_time is None else stop_time
        self.latency = config.latency_min if latency is None else latency
        self.choice_index = choice_index
        self.stop_calls = 0
        self.latency_calls = 0

    def randint(self, a: int, b: int) -> int:
        return self.fingers

    def uniform(self, a: float, b: float) -> float:
        if math.isclose(a, self.config.stop_min) and math.isclose(
            b, self.config.stop_max
        ):
            self.stop_calls += 1
            return self.stop_time
        if math.isclose(a, self.config.latency_min) and math.isclose(
            b, self.config.latency_max
        ):
            self.latency_calls += 1
            return self.latency
        raise AssertionError(f"Faixa uniforme inesperada: ({a}, {b})")

    def choice(self, sequence: Sequence):
        if not sequence:
            raise IndexError("choice de sequência vazia")
        return sequence[self.choice_index % len(sequence)]


class SequenceFingersRng:
    def __init__(self, values: list[int]) -> None:
        self.values = list(values)
        self.position = 0

    def randint(self, a: int, b: int) -> int:
        value = self.values[self.position]
        self.position += 1
        return value


def make_random(seed: int = 42) -> random.Random:
    return random.Random(seed)
