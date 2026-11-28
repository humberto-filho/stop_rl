"""Estruturas de dados compartilhadas pelo motor, aprendizado e interface."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

AGENT_IDS: tuple[str, ...] = ("A", "B", "C", "D", "E")
OPPONENT_IDS: tuple[str, ...] = ("B", "C", "D", "E")


class Action(Enum):
    WAIT = "ESPERAR"
    STOP = "STOP"

    @property
    def index(self) -> int:
        return ACTION_ORDER.index(self)


ACTION_ORDER: tuple[Action, Action] = (Action.WAIT, Action.STOP)


class Outcome(str, Enum):
    WIN = "win"
    TIE = "tie"
    LOSS = "loss"

    @property
    def label(self) -> str:
        return {
            Outcome.WIN: "VITÓRIA",
            Outcome.TIE: "EMPATE",
            Outcome.LOSS: "DERROTA",
        }[self]


@dataclass(frozen=True, slots=True)
class PublicState:
    """Estado observável por A.

    Contém somente informação pública: faixa de tempo, quantidade de palavras
    concluídas por A e a maior quantidade de palavras concluídas entre B--E.
    Nada sobre palavras, latências ou STOPs futuros dos adversários entra aqui.
    """

    time_bucket: int
    a_words: int
    max_opp_words: int

    def as_tuple(self) -> tuple[int, int, int]:
        return (self.time_bucket, self.a_words, self.max_opp_words)


@dataclass(frozen=True, slots=True)
class WordRecord:
    agent: str
    word: str
    canonical: str
    time: float
    order: int


@dataclass(frozen=True, slots=True)
class DiscardedWord:
    """Palavra ainda em lembrança no instante do encerramento.

    É informação de análise para a interface; a política de A nunca a recebe.
    """

    agent: str
    word: str
    planned_time: float


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    action: Action
    q_values: tuple[float, float] | None = None


@dataclass(frozen=True, slots=True)
class DecisionRecord:
    time: float
    state: PublicState
    action: Action
    epsilon: float
    q_values: tuple[float, float] | None = None


@dataclass(frozen=True, slots=True)
class RoundResult:
    round_index: int
    fingers: dict[str, int]
    finger_redraws: int
    finger_sum: int
    letter: str
    duration: float
    ended_by_limit: bool
    stop_callers: tuple[str, ...]
    words_by_agent: dict[str, tuple[WordRecord, ...]]
    decisions: tuple[DecisionRecord, ...]
    discarded: tuple[DiscardedWord, ...]
    scores: dict[str, int]
    leaders: tuple[str, ...]
    winner: str | None
    victory_points: dict[str, int]
    reward_a: float
    a_policy_mode: str

    @property
    def word_events(self) -> tuple[WordRecord, ...]:
        events = [
            record
            for agent in AGENT_IDS
            for record in self.words_by_agent.get(agent, ())
        ]
        return tuple(
            sorted(events, key=lambda item: (item.time, AGENT_IDS.index(item.agent)))
        )

    def words_visible_at(self, elapsed: float) -> dict[str, tuple[WordRecord, ...]]:
        """Recorta a linha do tempo para reprodução visual."""

        result: dict[str, tuple[WordRecord, ...]] = {}
        for agent in AGENT_IDS:
            result[agent] = tuple(
                record
                for record in self.words_by_agent.get(agent, ())
                if record.time <= elapsed + 1e-12
            )
        return result

    @property
    def is_tie(self) -> bool:
        return len(self.leaders) > 1

    def outcome_for(self, agent: str) -> Outcome:
        if self.winner == agent:
            return Outcome.WIN
        if agent in self.leaders:
            return Outcome.TIE
        return Outcome.LOSS

    @property
    def a_called_stop(self) -> bool:
        return "A" in self.stop_callers

    @property
    def a_outcome(self) -> Outcome:
        return self.outcome_for("A")

    @property
    def a_won(self) -> bool:
        return self.winner == "A"

    @property
    def a_tied(self) -> bool:
        return self.a_outcome is Outcome.TIE

    @property
    def a_lost(self) -> bool:
        return self.a_outcome is Outcome.LOSS


@dataclass(frozen=True, slots=True)
class MatchResult:
    seed: int
    rounds: tuple[RoundResult, ...]
    victory_points: dict[str, int]
    leaders: tuple[str, ...]
    winner: str | None

    @property
    def is_tie(self) -> bool:
        return len(self.leaders) > 1

    @property
    def a_match_win(self) -> bool:
        return self.winner == "A"

    @property
    def a_match_tie(self) -> bool:
        return "A" in self.leaders and self.is_tie


@dataclass
class TrainingEpisodeMetrics:
    episode: int
    epsilon: float
    seed: int
    a_round_win_rate: float
    a_round_tie_rate: float
    a_round_loss_rate: float
    a_mean_round_points: float
    a_mean_word_score: float
    a_stop_frequency: float
    mean_duration: float
    a_match_win: float
    a_match_tie: float
    a_match_points: float

    def as_dict(self) -> dict[str, float | int]:
        return {
            "episode": self.episode,
            "epsilon": self.epsilon,
            "seed": self.seed,
            "a_round_win_rate": self.a_round_win_rate,
            "a_round_tie_rate": self.a_round_tie_rate,
            "a_round_loss_rate": self.a_round_loss_rate,
            "a_mean_round_points": self.a_mean_round_points,
            "a_mean_word_score": self.a_mean_word_score,
            "a_stop_frequency": self.a_stop_frequency,
            "mean_duration": self.mean_duration,
            "a_match_win": self.a_match_win,
            "a_match_tie": self.a_match_tie,
            "a_match_points": self.a_match_points,
        }


@dataclass
class EvaluationAggregate:
    label: str
    scoring_mode: str
    matches: int
    rounds: int
    a_unique_win_rate: float = 0.0
    a_tie_rate: float = 0.0
    a_loss_rate: float = 0.0
    a_mean_round_points: float = 0.0
    a_mean_word_score: float = 0.0
    a_stop_frequency: float = 0.0
    mean_round_duration: float = 0.0
    a_match_win_rate: float = 0.0
    a_match_tie_rate: float = 0.0
    a_mean_match_points: float = 0.0
    mean_scores: dict[str, float] = field(default_factory=dict)
    stop_rate_by_agent: dict[str, float] = field(default_factory=dict)
    mean_words_by_agent: dict[str, float] = field(default_factory=dict)
    all_zero_round_rate: float = 0.0
    a_stop_at_first_decision_rate: float = 0.0

    def as_dict(self) -> dict[str, object]:
        return {
            "label": self.label,
            "scoring_mode": self.scoring_mode,
            "matches": self.matches,
            "rounds": self.rounds,
            "a_unique_win_rate": self.a_unique_win_rate,
            "a_tie_rate": self.a_tie_rate,
            "a_loss_rate": self.a_loss_rate,
            "a_mean_round_points": self.a_mean_round_points,
            "a_mean_word_score": self.a_mean_word_score,
            "a_stop_frequency": self.a_stop_frequency,
            "mean_round_duration": self.mean_round_duration,
            "a_match_win_rate": self.a_match_win_rate,
            "a_match_tie_rate": self.a_match_tie_rate,
            "a_mean_match_points": self.a_mean_match_points,
            "mean_scores": self.mean_scores,
            "stop_rate_by_agent": self.stop_rate_by_agent,
            "mean_words_by_agent": self.mean_words_by_agent,
            "all_zero_round_rate": self.all_zero_round_rate,
            "a_stop_at_first_decision_rate": self.a_stop_at_first_decision_rate,
        }
