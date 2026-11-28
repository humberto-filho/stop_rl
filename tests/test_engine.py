from __future__ import annotations

import itertools
from dataclasses import replace

import pytest

from stop_sim.dataset import normalize_word
from stop_sim.engine import RoundEngine, run_match
from stop_sim.models import AGENT_IDS, Action, Outcome
from stop_sim.policies import ScheduledRandomPolicy
from stop_sim.seeding import derive_seed

from .conftest import (
    ConstantDecisionPolicy,
    FakeRng,
    RecordingDecisionPolicy,
    WaitThenStopPolicy,
)


def _engine(simulation, dataset, rng, policy, round_index=0):
    return RoundEngine(simulation, dataset, rng, policy, round_index=round_index)


def test_cards_follow_rules_and_stop_at_limit(simulation, dataset):
    rng = FakeRng(
        simulation,
        fingers=1,
        stop_time=simulation.max_round_time,
        latency=simulation.latency_min,
    )
    policy = RecordingDecisionPolicy(Action.WAIT)
    result = _engine(simulation, dataset, rng, policy).run()

    assert result.finger_sum == 5
    assert result.letter == "E"
    assert result.ended_by_limit is True
    assert result.duration == simulation.max_round_time
    assert len(policy.states) == 149  # ticks 0,1..14,9; não decide em T_max

    for agent in AGENT_IDS:
        records = result.words_by_agent[agent]
        assert len(records) == simulation.max_words
        assert [record.order for record in records] == [0, 1, 2, 3, 4]
        assert [record.time for record in records] == pytest.approx([1, 2, 3, 4, 5])
        assert len({record.canonical for record in records}) == 5
        assert all(record.canonical[0] == "e" for record in records)
        assert result.scores[agent] == 25
    assert result.leaders == AGENT_IDS
    assert result.winner is None
    assert all(point == 0 for point in result.victory_points.values())
    assert result.reward_a == 0.0
    assert result.discarded == ()
    assert set(result.stop_callers) == set("BCDE")


def test_latencies_and_word_selection_respect_bounds(simulation, dataset):
    factory = lambda _index: ScheduledRandomPolicy()
    match = run_match(
        simulation,
        dataset,
        seed=314159,
        policy_factory=factory,
    )
    total_records = 0
    for result in match.rounds:
        assert 0 < result.duration <= simulation.max_round_time + 1e-9
        for agent in AGENT_IDS:
            records = result.words_by_agent[agent]
            total_records += len(records)
            assert len(records) <= simulation.max_words
            assert len({record.canonical for record in records}) == len(records)
            if records:
                assert (
                    simulation.latency_min - 1e-9
                    <= records[0].time
                    <= simulation.latency_max + 1e-9
                )
                for previous, current in itertools.pairwise(records):
                    gap = current.time - previous.time
                    assert (
                        simulation.latency_min - 1e-9
                        <= gap
                        <= simulation.latency_max + 1e-9
                    )
            for record in records:
                assert record.time < result.duration
                assert normalize_word(record.word) in {
                    normalize_word(word) for word in dataset.words_for(result.letter)
                }
                assert record.canonical == normalize_word(record.word)
    assert total_records > 0


def test_pending_word_discarded_when_stop_happens(simulation, dataset):
    rng = FakeRng(simulation, fingers=2, stop_time=2.5, latency=1.0)
    policy = ConstantDecisionPolicy(Action.WAIT)
    result = _engine(simulation, dataset, rng, policy).run()

    assert result.duration == 2.5
    assert set(result.stop_callers) == set("BCDE")
    for agent in AGENT_IDS:
        assert [
            record.time for record in result.words_by_agent[agent]
        ] == pytest.approx([1.0, 2.0])
        assert result.scores[agent] == 10
    assert len(result.discarded) == 5
    assert all(item.planned_time == pytest.approx(3.0) for item in result.discarded)
    assert all(item.word for item in result.discarded)
    assert result.leaders == AGENT_IDS
    assert result.winner is None
    assert all(point == 0 for point in result.victory_points.values())


def test_stop_has_priority_over_simultaneous_word_completion(simulation, dataset):
    rng = FakeRng(simulation, fingers=2, stop_time=2.0, latency=1.0)
    policy = RecordingDecisionPolicy(Action.WAIT)
    result = _engine(simulation, dataset, rng, policy).run()

    assert result.duration == 2.0
    assert set(result.stop_callers) == set("BCDE")
    for agent in AGENT_IDS:
        assert [
            record.time for record in result.words_by_agent[agent]
        ] == pytest.approx([1.0])
    assert len(result.discarded) == 5
    assert all(item.planned_time == pytest.approx(2.0) for item in result.discarded)
    assert result.decisions
    assert result.decisions[-1].time == pytest.approx(2.0)
    assert result.decisions[-1].action is Action.WAIT


def test_simultaneous_stops_register_every_caller(simulation, dataset):
    rng = FakeRng(simulation, fingers=2, stop_time=2.0, latency=1.0)
    result = _engine(simulation, dataset, rng, ScheduledRandomPolicy()).run()

    assert result.stop_callers == AGENT_IDS
    assert result.ended_by_limit is False
    assert result.duration == 2.0
    for agent in AGENT_IDS:
        assert len(result.words_by_agent[agent]) == 1
    assert all(item.planned_time == pytest.approx(2.0) for item in result.discarded)


def test_immediate_stop_with_zero_words_is_a_tie_without_winner(simulation, dataset):
    rng = FakeRng(
        simulation, fingers=3, stop_time=simulation.max_round_time, latency=1.0
    )
    result = _engine(
        simulation, dataset, rng, ConstantDecisionPolicy(Action.STOP)
    ).run()

    assert result.duration == pytest.approx(simulation.decision_interval)
    assert result.decisions[0].time == pytest.approx(simulation.decision_interval)
    assert result.decisions[0].action is Action.STOP
    assert result.stop_callers == ("A",)
    assert all(
        record_count == 0
        for record_count in [len(v) for v in result.words_by_agent.values()]
    )
    assert all(score == 0 for score in result.scores.values())
    assert result.leaders == AGENT_IDS
    assert result.winner is None
    assert all(point == 0 for point in result.victory_points.values())
    assert result.reward_a == 0.0
    assert result.a_outcome is Outcome.TIE
    assert len(result.discarded) == 5


def test_first_decision_is_after_one_interval_and_grid_is_regular(simulation, dataset):
    rng = FakeRng(simulation, fingers=2, stop_time=2.5, latency=1.0)
    policy = RecordingDecisionPolicy(Action.WAIT)
    result = _engine(simulation, dataset, rng, policy).run()
    times = [decision.time for decision in result.decisions]
    assert times[0] == pytest.approx(simulation.decision_interval)
    assert times[-1] == pytest.approx(2.5)
    assert all(
        current - previous == pytest.approx(simulation.decision_interval)
        for previous, current in itertools.pairwise(times)
    )
    assert len(times) == 25


def test_agent_can_stop_after_five_words_without_auto_end(simulation, dataset):
    rng = FakeRng(
        simulation,
        fingers=1,
        stop_time=simulation.max_round_time,
        latency=simulation.latency_min,
    )
    policy = WaitThenStopPolicy(decisions_before_stop=50)
    result = _engine(simulation, dataset, rng, policy).run()

    assert result.duration == pytest.approx(5.1)
    assert result.stop_callers == ("A",)
    assert all(len(result.words_by_agent[agent]) == 5 for agent in AGENT_IDS)
    assert result.scores["A"] == 25
    assert result.leaders == AGENT_IDS
    assert result.winner is None
    assert all(point == 0 for point in result.victory_points.values())


def test_match_has_20_rounds_and_reproducible_derived_seeds(simulation, dataset):
    seeds = []
    for index in range(simulation.rounds):
        seeds.append(derive_seed(777, "round", index))
    assert len(set(seeds)) == simulation.rounds

    factory = lambda _index: ScheduledRandomPolicy()
    match = run_match(simulation, dataset, seed=777, policy_factory=factory)
    assert len(match.rounds) == 20
    assert [result.round_index for result in match.rounds] == list(range(20))
    for result in match.rounds:
        assert all(point in {0, 1} for point in result.victory_points.values())
        assert sum(1 for point in result.victory_points.values() if point == 1) in {
            0,
            1,
        }
    assert match.leaders
    assert set(match.leaders) <= set(AGENT_IDS)
    if match.winner is not None:
        assert match.leaders == (match.winner,)
    else:
        assert len(match.leaders) > 1


def test_a_stop_at_same_time_as_word_completion_discards_it(simulation, dataset):
    # A 10ª decisão ocorre em t=1,0 s, quando todas as primeiras palavras
    # terminariam. O STOP de A tem prioridade e nenhuma palavra é registrada.
    rng = FakeRng(
        simulation, fingers=1, stop_time=simulation.max_round_time, latency=1.0
    )
    policy = WaitThenStopPolicy(decisions_before_stop=9)
    result = _engine(simulation, dataset, rng, policy).run()

    assert result.duration == pytest.approx(1.0)
    assert result.stop_callers == ("A",)
    assert result.decisions[-1].action is Action.STOP
    assert all(len(result.words_by_agent[agent]) == 0 for agent in AGENT_IDS)
    assert all(score == 0 for score in result.scores.values())
    assert result.leaders == AGENT_IDS
    assert result.winner is None
    assert all(point == 0 for point in result.victory_points.values())
    assert len(result.discarded) == 5
    assert all(item.planned_time == pytest.approx(1.0) for item in result.discarded)


def test_word_completing_exactly_at_t_max_is_discarded(simulation, dataset):
    # Com latência máxima 3,0 s, a quinta palavra terminaria exatamente em 15 s.
    rng = FakeRng(
        simulation,
        fingers=1,
        stop_time=simulation.max_round_time,
        latency=simulation.latency_max,
    )
    result = _engine(
        simulation, dataset, rng, ConstantDecisionPolicy(Action.WAIT)
    ).run()

    assert result.ended_by_limit is True
    assert result.duration == pytest.approx(simulation.max_round_time)
    for agent in AGENT_IDS:
        records = result.words_by_agent[agent]
        assert len(records) == 4
        assert [record.time for record in records] == pytest.approx([3, 6, 9, 12])
        assert result.scores[agent] == 20
    assert result.leaders == AGENT_IDS
    assert result.winner is None
    assert all(point == 0 for point in result.victory_points.values())
    assert len(result.discarded) == 5
    assert all(item.planned_time == pytest.approx(15.0) for item in result.discarded)


def test_a_decision_stop_simultaneous_with_scheduled_stops_registers_all(
    simulation, dataset
):
    rng = FakeRng(simulation, fingers=2, stop_time=2.0, latency=1.0)
    policy = WaitThenStopPolicy(decisions_before_stop=19)
    result = _engine(simulation, dataset, rng, policy).run()

    assert result.duration == pytest.approx(2.0)
    assert result.stop_callers == AGENT_IDS
    assert result.decisions[-1].action is Action.STOP
    assert result.decisions[-1].time == pytest.approx(2.0)
    assert all(len(result.words_by_agent[agent]) == 1 for agent in AGENT_IDS)


def test_win_loss_round_points_follow_unique_winner_tie_loss(simulation, dataset):
    win_loss = replace(simulation, scoring_mode="win_loss")
    rng = FakeRng(win_loss, fingers=2, stop_time=2.0, latency=1.0)
    result = _engine(win_loss, dataset, rng, ConstantDecisionPolicy(Action.WAIT)).run()
    # Todos concluem uma palavra igual; é empate na liderança.
    assert result.leaders == AGENT_IDS
    assert result.winner is None
    assert all(point == 0 for point in result.victory_points.values())
    assert result.reward_a == 0.0

    factory = lambda _index: ScheduledRandomPolicy()
    match = run_match(win_loss, dataset, seed=777, policy_factory=factory)
    for result in match.rounds:
        assert set(result.victory_points.values()) <= {-1, 0, 1}
        if result.winner is not None:
            assert result.victory_points[result.winner] == 1
            losers = [a for a in AGENT_IDS if a != result.winner]
            assert all(result.victory_points[a] == -1 for a in losers)
        else:
            assert all(result.victory_points[a] == 0 for a in result.leaders)
            for agent in AGENT_IDS:
                if agent not in result.leaders:
                    assert result.victory_points[agent] == -1


def test_engine_unique_winner_rewards_in_both_scoring_modes(simulation, dataset):
    import math

    class PerAgentLatencyFake(FakeRng):
        def uniform(self, a, b):
            if math.isclose(a, self.config.stop_min) and math.isclose(
                b, self.config.stop_max
            ):
                self.stop_calls += 1
                return self.stop_time
            if math.isclose(a, self.config.latency_min) and math.isclose(
                b, self.config.latency_max
            ):
                self.latency_calls += 1
                # Primeira latência de A = 1,0 s; de B-E = 3,0 s.
                return 1.0 if self.latency_calls == 1 else 3.0
            raise AssertionError("faixa inesperada")

    for mode, loser_points in (("win_only", 0), ("win_loss", -1)):
        config = replace(simulation, scoring_mode=mode)
        rng = PerAgentLatencyFake(
            config,
            fingers=1,
            stop_time=config.max_round_time,
            latency=1.0,
        )
        policy = WaitThenStopPolicy(decisions_before_stop=10)  # STOP em t=1,1
        result = _engine(config, dataset, rng, policy).run()
        assert result.duration == pytest.approx(1.1)
        assert result.stop_callers == ("A",)
        assert result.scores["A"] == 10
        assert all(result.scores[agent] == 0 for agent in AGENT_IDS if agent != "A")
        assert result.leaders == ("A",)
        assert result.winner == "A"
        assert result.victory_points["A"] == 1
        assert all(
            result.victory_points[agent] == loser_points
            for agent in AGENT_IDS
            if agent != "A"
        )
        assert result.reward_a == 1.0
