from __future__ import annotations

import json
import random

import pytest

from stop_sim.models import Action, DecisionRecord, PublicState
from stop_sim.policies import QLearningPolicy
from stop_sim.qlearning import (
    QTable,
    QTableCompatibilityError,
    q_learning_update_round,
)


def decision(time: float, state: PublicState, action: Action) -> DecisionRecord:
    return DecisionRecord(time=time, state=state, action=action, epsilon=0.0)


def test_terminal_stop_update(simulation):
    table = QTable(simulation)
    s1 = PublicState(0, 0, 0)
    s2 = PublicState(0, 1, 0)
    updates = q_learning_update_round(
        table,
        [decision(0.1, s1, Action.WAIT), decision(0.2, s2, Action.STOP)],
        terminal_reward=1.0,
        alpha=0.5,
        gamma=1.0,
    )
    assert updates == 2
    # A primeira transição usa max Q(s2), ainda zero nesta atualização cronológica.
    assert table.values(s1) == pytest.approx((0.0, 0.0))
    assert table.values(s2) == pytest.approx((0.0, 0.5))


def test_negative_terminal_reward_updates_q(simulation):
    table = QTable(simulation)
    state = PublicState(2, 1, 0)
    q_learning_update_round(
        table,
        [decision(2.0, state, Action.WAIT)],
        terminal_reward=-1.0,
        alpha=0.5,
        gamma=1.0,
    )
    assert table.values(state) == pytest.approx((-0.5, 0.0))


def test_last_wait_transition_gets_terminal_reward_when_opponent_stops(simulation):
    table = QTable(simulation)
    state = PublicState(3, 1, 2)
    q_learning_update_round(
        table,
        [decision(3.0, state, Action.WAIT)],
        terminal_reward=-1.0,
        alpha=0.5,
        gamma=1.0,
    )
    assert table.values(state) == pytest.approx((-0.5, 0.0))


def test_nonterminal_transition_uses_discounted_next_max(simulation):
    table = QTable(simulation)
    s1 = PublicState(0, 0, 0)
    s2 = PublicState(1, 1, 0)
    table.set_values(s2, [0.0, 2.0])
    q_learning_update_round(
        table,
        [decision(0.1, s1, Action.WAIT), decision(1.0, s2, Action.STOP)],
        terminal_reward=1.0,
        alpha=0.5,
        gamma=0.5,
    )
    assert table.values(s1) == pytest.approx((0.5, 0.0))
    assert table.values(s2)[1] == pytest.approx(1.5)


def test_empty_decisions_do_not_update(simulation):
    table = QTable(simulation)
    assert q_learning_update_round(table, [], 1.0, 0.1, 1.0) == 0
    assert table.visited_states == 0


def test_greedy_policy_uses_best_action(simulation):
    table = QTable(simulation)
    state = PublicState(2, 1, 0)
    table.set_values(state, [3.0, 1.0])
    policy = QLearningPolicy(table, epsilon=0.0, rng=random.Random(1))
    chosen = policy.decide(state)
    assert chosen.action is Action.WAIT
    assert chosen.q_values == (3.0, 1.0)


def test_greedy_policy_can_choose_negative_best_action(simulation):
    table = QTable(simulation)
    state = PublicState(2, 1, 0)
    table.set_values(state, [-0.2, -0.5])
    policy = QLearningPolicy(table, epsilon=0.0, rng=random.Random(1))
    assert policy.decide(state).action is Action.WAIT


def test_tie_break_does_not_systematically_favor_stop(simulation):
    table = QTable(simulation)
    state = PublicState(0, 0, 0)
    policy = QLearningPolicy(table, epsilon=0.0, rng=random.Random(2024))
    actions = [policy.decide(state).action for _ in range(200)]
    assert actions.count(Action.WAIT) > 50
    assert actions.count(Action.STOP) > 50


def test_wait_tie_break_selects_wait_without_favoring_stop(simulation):
    table = QTable(simulation)
    state = PublicState(0, 0, 0)
    policy = QLearningPolicy(
        table, epsilon=0.0, rng=random.Random(2024), tie_break="wait"
    )
    assert all(policy.decide(state).action is Action.WAIT for _ in range(50))


def test_exploration_epsilon_one_is_not_greedy(simulation):
    table = QTable(simulation)
    state = PublicState(0, 0, 0)
    table.set_values(state, [100.0, -100.0])
    policy = QLearningPolicy(table, epsilon=1.0, rng=random.Random(7))
    actions = {policy.decide(state).action for _ in range(100)}
    assert actions == {Action.WAIT, Action.STOP}


def test_invalid_tie_break_is_rejected(simulation):
    with pytest.raises(ValueError, match="tie_break"):
        QLearningPolicy(QTable(simulation), tie_break="stop")


def test_save_and_load_round_trip(simulation, tmp_path):
    table = QTable(simulation)
    table.set_values(PublicState(0, 0, 0), [0.25, -0.5])
    table.set_values(PublicState(14, 5, 4), [1.0, 2.0])
    path = table.save(tmp_path / "q_table.json", {"episodes": 12})

    loaded, payload = QTable.load(path, expected_config=simulation)
    assert loaded.q == table.q
    assert payload["training"]["episodes"] == 12
    assert payload["actions"] == ["ESPERAR", "STOP"]
    assert payload["features"] == ["elapsed_bucket", "a_words", "max_opp_words"]
    assert payload["simulation"]["scoring_mode"] == simulation.scoring_mode


def test_load_rejects_incompatible_discretization(simulation, tmp_path):
    table = QTable(simulation)
    path = table.save(tmp_path / "q_table.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["simulation"]["max_words"] = 4
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(QTableCompatibilityError):
        QTable.load(path, expected_config=simulation)


def test_q_table_rejects_out_of_range_state(simulation):
    table = QTable(simulation)
    with pytest.raises(ValueError):
        table.values(PublicState(15, 0, 0))
    with pytest.raises(ValueError):
        table.values(PublicState(0, 6, 0))
    with pytest.raises(ValueError):
        table.values(PublicState(0, 0, 6))


def test_alpha_and_gamma_validation(simulation):
    table = QTable(simulation)
    state = PublicState(0, 0, 0)
    decisions = [decision(0.1, state, Action.WAIT)]
    with pytest.raises(ValueError):
        q_learning_update_round(table, decisions, 1.0, 0.0, 1.0)
    with pytest.raises(ValueError):
        q_learning_update_round(table, decisions, 1.0, 0.1, 1.1)
