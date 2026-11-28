"""Motor de regras da simulação.

O mesmo ``RoundEngine`` é usado no treino headless e na interface. A interface
apenas reproduz a linha do tempo devolvida por uma rodada já simulada; a
velocidade de reprodução não interfere em nenhum sorteio.

Ordem determinística dos eventos em um instante ``t``:

1. limite T_max;
2. STOPs agendados (B--E e, no modo aleatório, A);
3. decisão de A, se houver tick em ``t`` (mesmo que haja STOP agendado em
   ``t``; nesse caso o STOP de A só é registrado se a ação sorteada for STOP);
4. conclusões de palavras em ``t`` -- apenas se a rodada não terminou.

Conclusões que coincidem com o encerramento são descartadas, como exige o
enunciado. O estado observado por A em uma decisão conta apenas palavras já
concluídas *antes* do instante da decisão, evitando usar uma palavra que seria
descartada caso A chamasse STOP.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from .config import SimulationConfig
from .dataset import Dataset, normalize_word
from .models import (
    AGENT_IDS,
    OPPONENT_IDS,
    Action,
    DecisionRecord,
    DiscardedWord,
    MatchResult,
    PublicState,
    RoundResult,
    WordRecord,
)
from .policies import ScheduledRandomPolicy, StopPolicy
from .seeding import derive_seed

EVENT_EPS = 1e-9


def letter_from_sum(total: int) -> str:
    """Mapeia uma soma positiva ciclicamente para A--Z: (s - 1) mod 26."""

    if total <= 0:
        raise ValueError("A soma dos dedos deve ser positiva após novo sorteio")
    return chr(ord("A") + (total - 1) % 26)


@dataclass(frozen=True, slots=True)
class FingerDrawResult:
    fingers: dict[str, int]
    total: int
    letter: str
    redraws: int


def draw_fingers_and_letter(
    rng: random.Random,
    agent_ids: Sequence[str] = AGENT_IDS,
    max_attempts: int = 10_000,
) -> FingerDrawResult:
    """Sorteia 0--5 dedos por agente e repete todo o sorteio se a soma for 0."""

    for redraws in range(max_attempts):
        fingers = {agent: int(rng.randint(0, 5)) for agent in agent_ids}
        total = sum(fingers.values())
        if total != 0:
            return FingerDrawResult(
                fingers=fingers,
                total=total,
                letter=letter_from_sum(total),
                redraws=redraws,
            )
    raise RuntimeError("Não foi possível obter soma positiva após muitos sorteios")


@dataclass(frozen=True, slots=True)
class RoundScoring:
    frequencies: dict[str, int]
    scores: dict[str, int]
    leaders: tuple[str, ...]
    winner: str | None
    victory_points: dict[str, int]

    @property
    def is_tie(self) -> bool:
        return len(self.leaders) > 1


def score_completed_words(
    canonical_by_agent: Mapping[str, Sequence[str]],
    agent_ids: Sequence[str] = AGENT_IDS,
    scoring_mode: str = "win_only",
) -> RoundScoring:
    """Calcula palavras e pontos de vitória da rodada.

    A maior pontuação de palavras vence somente se for única. Se dois ou mais
    agentes empatarem na maior pontuação, ninguém vence a rodada.

    * ``win_only``: vitória +1, empate 0, derrota 0.
    * ``win_loss``: vitória +1, empate 0, derrota −1.
    """

    if scoring_mode not in {"win_only", "win_loss"}:
        raise ValueError(f"scoring_mode inválido: {scoring_mode!r}")

    frequencies: Counter[str] = Counter()
    for agent in agent_ids:
        frequencies.update(canonical_by_agent.get(agent, ()))

    scores: dict[str, int] = {}
    for agent in agent_ids:
        total = 0
        for canonical in canonical_by_agent.get(agent, ()):
            total += 10 if frequencies[canonical] == 1 else 5
        scores[agent] = total

    best_score = max(scores.values(), default=0)
    leaders = tuple(agent for agent in agent_ids if scores[agent] == best_score)
    winner = leaders[0] if len(leaders) == 1 else None
    loss_points = -1 if scoring_mode == "win_loss" else 0
    victory_points: dict[str, int] = {}
    for agent in agent_ids:
        if winner == agent:
            victory_points[agent] = 1
        elif agent in leaders:  # empate na liderança
            victory_points[agent] = 0
        else:
            victory_points[agent] = loss_points

    return RoundScoring(
        frequencies=dict(frequencies),
        scores=scores,
        leaders=leaders,
        winner=winner,
        victory_points=victory_points,
    )


def public_state(
    config: SimulationConfig,
    elapsed: float,
    words_by_agent: Mapping[str, Sequence[WordRecord]],
) -> PublicState:
    a_words = len(words_by_agent.get("A", ()))
    max_opp = max(
        (len(words_by_agent.get(agent, ())) for agent in OPPONENT_IDS),
        default=0,
    )
    return PublicState(
        time_bucket=config.time_bucket(elapsed),
        a_words=a_words,
        max_opp_words=max_opp,
    )


@dataclass
class _AgentRuntime:
    agent: str
    completed: list[WordRecord] = field(default_factory=list)
    used: set[str] = field(default_factory=set)
    pending_word: str | None = None
    pending_canonical: str | None = None
    pending_time: float | None = None


class RoundEngine:
    """Executa uma rodada completa e devolve um ``RoundResult`` detalhado."""

    def __init__(
        self,
        config: SimulationConfig,
        dataset: Dataset,
        rng: random.Random,
        a_policy: StopPolicy,
        round_index: int = 0,
    ) -> None:
        self.config = config
        self.dataset = dataset
        self.rng = rng
        self.a_policy = a_policy
        self.round_index = round_index

        self.draw = draw_fingers_and_letter(rng)
        self.letter = self.draw.letter

        self._agents: dict[str, _AgentRuntime] = {
            agent: _AgentRuntime(agent) for agent in AGENT_IDS
        }
        self._decisions: list[DecisionRecord] = []
        self._stop_callers: set[str] = set()
        self._next_decision_index = 1  # primeira decisão em decision_interval
        self._ended_by_limit = False

        # STOPs de B--E (e de A, caso a política seja agendada), sorteados
        # independentemente no início da rodada.
        self._scheduled_stops: dict[str, float] = {
            agent: rng.uniform(*config.stop_bounds) for agent in OPPONENT_IDS
        }
        planned_a_stop = a_policy.plan_scheduled_stop(rng, config)
        if planned_a_stop is not None:
            self._scheduled_stops["A"] = planned_a_stop

        # Todos começam a lembrar a primeira palavra no instante 0.
        for agent in AGENT_IDS:
            self._start_remembering(agent, 0.0)

    @property
    def decision_mode(self) -> bool:
        return self.a_policy.kind == "decision"

    def _start_remembering(self, agent: str, now: float) -> None:
        runtime = self._agents[agent]
        if len(runtime.completed) >= self.config.max_words:
            return
        candidates = [
            word
            for word in self.dataset.words_for(self.letter)
            if normalize_word(word) not in runtime.used
        ]
        if not candidates:
            return
        word = self.rng.choice(candidates)
        canonical = normalize_word(word)
        latency = self.rng.uniform(*self.config.latency_bounds)
        runtime.pending_word = word
        runtime.pending_canonical = canonical
        runtime.pending_time = now + latency

    def _next_event_time(self, after: float) -> float:
        candidates = [self.config.max_round_time]

        for runtime in self._agents.values():
            if (
                runtime.pending_time is not None
                and runtime.pending_time > after + EVENT_EPS
            ):
                candidates.append(runtime.pending_time)

        for stop_time in self._scheduled_stops.values():
            if stop_time > after + EVENT_EPS:
                candidates.append(stop_time)

        if self.decision_mode:
            decision_time = self._next_decision_index * self.config.decision_interval
            if (
                decision_time < self.config.max_round_time - EVENT_EPS
                and decision_time > after + EVENT_EPS
            ):
                candidates.append(decision_time)

        return min(candidates)

    def _due_stops(self, time: float) -> list[str]:
        due = [
            agent
            for agent in AGENT_IDS
            if agent in self._scheduled_stops
            and abs(self._scheduled_stops[agent] - time) <= EVENT_EPS
        ]
        return sorted(due, key=AGENT_IDS.index)

    def _decision_due(self, time: float) -> bool:
        if not self.decision_mode:
            return False
        decision_time = self._next_decision_index * self.config.decision_interval
        return (
            decision_time < self.config.max_round_time - EVENT_EPS
            and abs(decision_time - time) <= EVENT_EPS
        )

    def _make_decision(self, time: float) -> Action:
        words_snapshot = {
            agent: tuple(runtime.completed) for agent, runtime in self._agents.items()
        }
        state = public_state(self.config, time, words_snapshot)
        decision = self.a_policy.decide(state)
        epsilon = float(getattr(self.a_policy, "epsilon", 0.0))
        self._decisions.append(
            DecisionRecord(
                time=time,
                state=state,
                action=decision.action,
                epsilon=epsilon,
                q_values=decision.q_values,
            )
        )
        return decision.action

    def _complete_due_words(self, time: float) -> None:
        for agent in AGENT_IDS:
            runtime = self._agents[agent]
            if runtime.pending_time is None:
                continue
            if abs(runtime.pending_time - time) > EVENT_EPS:
                continue
            if len(runtime.completed) >= self.config.max_words:
                # Defensivo: não deve ocorrer com o agendamento normal.
                runtime.pending_word = runtime.pending_canonical = None
                runtime.pending_time = None
                continue
            canonical = runtime.pending_canonical
            word = runtime.pending_word
            assert canonical is not None and word is not None
            record = WordRecord(
                agent=agent,
                word=word,
                canonical=canonical,
                time=time,
                order=len(runtime.completed),
            )
            runtime.completed.append(record)
            runtime.used.add(canonical)
            runtime.pending_word = None
            runtime.pending_canonical = None
            runtime.pending_time = None
            self._start_remembering(agent, time)

    def _finish(self, end_time: float) -> RoundResult:
        words_by_agent: dict[str, tuple[WordRecord, ...]] = {
            agent: tuple(runtime.completed) for agent, runtime in self._agents.items()
        }
        canonical_by_agent = {
            agent: [record.canonical for record in records]
            for agent, records in words_by_agent.items()
        }
        scoring = score_completed_words(
            canonical_by_agent, scoring_mode=self.config.scoring_mode
        )
        discarded = tuple(
            DiscardedWord(
                agent=agent,
                word=runtime.pending_word,
                planned_time=runtime.pending_time,
            )
            for agent, runtime in self._agents.items()
            if runtime.pending_word is not None and runtime.pending_time is not None
        )
        callers = tuple(sorted(self._stop_callers, key=AGENT_IDS.index))
        return RoundResult(
            round_index=self.round_index,
            fingers=dict(self.draw.fingers),
            finger_redraws=self.draw.redraws,
            finger_sum=self.draw.total,
            letter=self.letter,
            duration=end_time,
            ended_by_limit=self._ended_by_limit,
            stop_callers=callers,
            words_by_agent=words_by_agent,
            decisions=tuple(self._decisions),
            discarded=discarded,
            scores=dict(scoring.scores),
            leaders=scoring.leaders,
            winner=scoring.winner,
            victory_points=dict(scoring.victory_points),
            reward_a=float(scoring.victory_points["A"]),
            a_policy_mode=self.a_policy.mode_label,
        )

    def run(self) -> RoundResult:
        time = 0.0
        while True:
            time = self._next_event_time(time)

            limit_due = time >= self.config.max_round_time - EVENT_EPS
            due_stops = self._due_stops(time)
            decision_due = self._decision_due(time)

            if limit_due:
                # Não há decisão no instante exato do limite. Um STOP
                # agendado exatamente em T_max também é registrado.
                self._ended_by_limit = True
                self._stop_callers.update(due_stops)
                return self._finish(time)

            if due_stops:
                self._stop_callers.update(due_stops)
                if decision_due:
                    action = self._make_decision(time)
                    if action is Action.STOP:
                        self._stop_callers.add("A")
                # Qualquer STOP tem prioridade sobre conclusões em t.
                return self._finish(time)

            if decision_due:
                action = self._make_decision(time)
                self._next_decision_index += 1
                if action is Action.STOP:
                    self._stop_callers.add("A")
                    return self._finish(time)
                self._complete_due_words(time)
                continue

            self._complete_due_words(time)


def run_match(
    config: SimulationConfig,
    dataset: Dataset,
    seed: int,
    policy_factory: Callable[[int], StopPolicy],
    on_round: Callable[[RoundResult], None] | None = None,
) -> MatchResult:
    """Executa 20 rodadas com sementes derivadas e determinísticas."""

    rounds: list[RoundResult] = []
    victory_points = {agent: 0 for agent in AGENT_IDS}

    for index in range(config.rounds):
        round_rng = random.Random(derive_seed(seed, "round", index))
        policy = policy_factory(index)
        engine = RoundEngine(
            config=config,
            dataset=dataset,
            rng=round_rng,
            a_policy=policy,
            round_index=index,
        )
        result = engine.run()
        rounds.append(result)
        for agent in AGENT_IDS:
            victory_points[agent] += result.victory_points[agent]
        if on_round is not None:
            on_round(result)

    best = max(victory_points.values())
    leaders = tuple(agent for agent in AGENT_IDS if victory_points[agent] == best)
    winner = leaders[0] if len(leaders) == 1 else None
    return MatchResult(
        seed=seed,
        rounds=tuple(rounds),
        victory_points=victory_points,
        leaders=leaders,
        winner=winner,
    )


def random_policy_factory() -> Callable[[int], StopPolicy]:
    def factory(_round_index: int) -> StopPolicy:
        return ScheduledRandomPolicy()

    return factory
