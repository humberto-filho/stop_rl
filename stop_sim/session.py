"""Sessão de partida e reprodução, independentes de Pygame.

A rodada é simulada uma única vez pelo ``RoundEngine``; ``RoundPlayback`` só
revela a linha do tempo. Acelerar, pausar ou avançar nunca reexecuta sorteios.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from .config import SimulationConfig
from .dataset import Dataset
from .engine import RoundEngine
from .models import AGENT_IDS, MatchResult, RoundResult
from .policies import QLearningPolicy, ScheduledRandomPolicy, StopPolicy
from .qlearning import QTable
from .seeding import derive_seed, make_rng


@dataclass
class RoundPlayback:
    """Relógio de apresentação de uma rodada já simulada."""

    result: RoundResult
    speed: float = 4.0
    elapsed: float = 0.0
    paused: bool = False
    completed: bool = False

    def __post_init__(self) -> None:
        if self.speed <= 0:
            raise ValueError("speed deve ser > 0")

    @property
    def duration(self) -> float:
        return self.result.duration

    def set_speed(self, speed: float) -> None:
        if speed <= 0:
            raise ValueError("speed deve ser > 0")
        self.speed = float(speed)

    def toggle_pause(self) -> bool:
        if self.completed:
            self.paused = False
        else:
            self.paused = not self.paused
        return self.paused

    def update(self, real_dt: float) -> bool:
        """Avança o relógio visual. Retorna True se acabou de completar."""

        if real_dt < 0:
            raise ValueError("real_dt não pode ser negativo")
        if self.paused or self.completed:
            return False
        self.elapsed = min(self.duration, self.elapsed + real_dt * self.speed)
        if self.elapsed >= self.duration - 1e-12:
            self.elapsed = self.duration
            self.completed = True
            self.paused = False
            return True
        return False

    def finish(self) -> None:
        self.elapsed = self.duration
        self.completed = True
        self.paused = False


@dataclass
class MatchSession:
    simulation: SimulationConfig
    dataset: Dataset
    q_table: QTable | None = None
    seed: int = 123456
    mode: str = "learned"
    speed: float = 4.0
    current: RoundPlayback | None = field(default=None, init=False)
    completed_results: list[RoundResult] = field(default_factory=list, init=False)
    victory_points: dict[str, int] = field(
        default_factory=lambda: {agent: 0 for agent in AGENT_IDS}, init=False
    )
    current_applied: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        if self.mode not in {"learned", "random"}:
            raise ValueError("mode deve ser 'learned' ou 'random'")
        if self.mode == "learned" and self.q_table is None:
            self.mode = "random"
        if self.speed <= 0:
            raise ValueError("speed deve ser > 0")
        self.restart()

    @property
    def rounds_total(self) -> int:
        return self.simulation.rounds

    @property
    def rounds_completed(self) -> int:
        return len(self.completed_results)

    @property
    def current_round_number(self) -> int:
        if self.current is None:
            return min(self.rounds_completed + 1, self.rounds_total)
        return self.current.result.round_index + 1

    @property
    def match_over(self) -> bool:
        return (
            self.rounds_completed >= self.rounds_total
            and self.current is not None
            and self.current.completed
        )

    @property
    def match_leaders(self) -> tuple[str, ...]:
        if not self.match_over:
            return ()
        best = max(self.victory_points.values())
        return tuple(agent for agent in AGENT_IDS if self.victory_points[agent] == best)

    @property
    def match_winner(self) -> str | None:
        leaders = self.match_leaders
        return leaders[0] if len(leaders) == 1 else None

    @property
    def match_is_tie(self) -> bool:
        return len(self.match_leaders) > 1

    @property
    def mode_label(self) -> str:
        if self.mode == "learned":
            return "A aprendido (ε=0 na execução)"
        return "A aleatório (igual a B-E)"

    def _make_policy(self, round_index: int) -> StopPolicy:
        if self.mode == "learned":
            assert self.q_table is not None
            return QLearningPolicy(
                q_table=self.q_table,
                epsilon=0.0,
                rng=random.Random(derive_seed(self.seed, "ui_policy", round_index)),
                tie_break="random",
            )
        return ScheduledRandomPolicy()

    def _start_round(self) -> None:
        if self.rounds_completed >= self.rounds_total:
            return
        index = self.rounds_completed
        policy = self._make_policy(index)
        engine = RoundEngine(
            config=self.simulation,
            dataset=self.dataset,
            rng=make_rng(self.seed, "round", index),
            a_policy=policy,
            round_index=index,
        )
        result = engine.run()
        self.current = RoundPlayback(result=result, speed=self.speed)
        self.current_applied = False

    def _apply_current(self) -> None:
        if self.current is None or self.current_applied:
            return
        result = self.current.result
        for agent in AGENT_IDS:
            self.victory_points[agent] += result.victory_points[agent]
        self.completed_results.append(result)
        self.current_applied = True

    def update(self, real_dt: float) -> None:
        if self.current is None:
            return
        self.current.set_speed(self.speed)
        just_completed = self.current.update(real_dt)
        if just_completed:
            self._apply_current()

    def toggle_pause(self) -> bool:
        if self.current is None:
            return False
        return self.current.toggle_pause()

    def skip_round(self) -> None:
        """Conclui a animação da rodada atual e aplica o placar."""

        if self.current is not None and not self.current.completed:
            self.current.set_speed(self.speed)
            self.current.finish()
            self._apply_current()

    def next_round(self) -> None:
        """Avança para a próxima rodada, concluindo a atual se necessário."""

        if self.match_over:
            return
        if self.current is not None and not self.current.completed:
            self.skip_round()
            return
        if self.current_applied and self.rounds_completed >= self.rounds_total:
            return
        if self.current is not None and self.current.completed:
            self._apply_current()
        if self.rounds_completed < self.rounds_total:
            self._start_round()

    def restart(self, seed: int | None = None) -> None:
        if seed is not None:
            self.seed = int(seed)
        self.completed_results = []
        self.victory_points = {agent: 0 for agent in AGENT_IDS}
        self.current = None
        self.current_applied = False
        self._start_round()

    def toggle_mode(self) -> bool:
        """Troca a política de A para a próxima rodada."""

        if self.mode == "random":
            if self.q_table is None:
                return False
            self.mode = "learned"
            return True
        self.mode = "random"
        return True

    def set_speed(self, speed: float) -> None:
        if speed <= 0:
            raise ValueError("speed deve ser > 0")
        self.speed = float(speed)
        if self.current is not None:
            self.current.set_speed(self.speed)

    def match_result(self) -> MatchResult:
        leaders = self.match_leaders
        winner = leaders[0] if len(leaders) == 1 else None
        return MatchResult(
            seed=self.seed,
            rounds=tuple(self.completed_results),
            victory_points=dict(self.victory_points),
            leaders=leaders,
            winner=winner,
        )
