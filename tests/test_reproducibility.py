from __future__ import annotations

import json
import random
from dataclasses import replace

from stop_sim.config import LearningConfig
from stop_sim.engine import run_match
from stop_sim.evaluation import evaluate_policy
from stop_sim.policies import QLearningPolicy
from stop_sim.qlearning import QTable
from stop_sim.seeding import derive_seed
from stop_sim.session import MatchSession
from stop_sim.training import train


def _factory(table, seed):
    def factory(round_index: int):
        return QLearningPolicy(
            table,
            epsilon=0.0,
            rng=random.Random(derive_seed(seed, "policy", round_index)),
        )

    return factory


def test_same_seed_same_match(simulation, dataset):
    table_a = QTable(simulation)
    table_b = QTable(simulation)
    match_a = run_match(simulation, dataset, 12345, _factory(table_a, 12345))
    match_b = run_match(simulation, dataset, 12345, _factory(table_b, 12345))
    assert match_a == match_b
    assert match_a.victory_points == match_b.victory_points


def test_different_seed_changes_match(simulation, dataset):
    table = QTable(simulation)
    match_a = run_match(simulation, dataset, 12345, _factory(table, 12345))
    match_b = run_match(simulation, dataset, 54321, _factory(table, 54321))
    assert match_a != match_b


def test_training_is_reproducible(simulation, dataset, tmp_path):
    learning = LearningConfig(episodes=2, seed=99)
    result_a = train(
        simulation,
        learning,
        dataset,
        episodes=2,
        seed=99,
        output_dir=tmp_path / "a",
        progress=None,
    )
    result_b = train(
        simulation,
        learning,
        dataset,
        episodes=2,
        seed=99,
        output_dir=tmp_path / "b",
        progress=None,
    )
    assert result_a.q_table.q == result_b.q_table.q
    assert [row.as_dict() for row in result_a.history] == [
        row.as_dict() for row in result_b.history
    ]
    q_json_a = json.loads(result_a.q_table_path.read_text(encoding="utf-8"))["q"]
    q_json_b = json.loads(result_b.q_table_path.read_text(encoding="utf-8"))["q"]
    assert q_json_a == q_json_b


def test_playback_speed_does_not_change_results(simulation, dataset):
    sessions = [
        MatchSession(simulation, dataset, None, seed=2468, mode="random", speed=1.0),
        MatchSession(simulation, dataset, None, seed=2468, mode="random", speed=20.0),
    ]
    for session in sessions:
        guard = 0
        while not session.match_over:
            guard += 1
            assert guard < 100_000
            session.update(0.05)
            if session.current is not None and session.current.completed:
                session.next_round()
            if session.current is not None and session.current.paused:
                session.current.paused = False
    assert sessions[0].completed_results == sessions[1].completed_results
    assert sessions[0].victory_points == sessions[1].victory_points
    assert sessions[0].match_leaders == sessions[1].match_leaders
    assert sessions[0].match_winner == sessions[1].match_winner
    assert len(sessions[0].completed_results) == simulation.rounds


def test_changing_speed_mid_playback_does_not_change_results(simulation, dataset):
    baseline = MatchSession(
        simulation, dataset, None, seed=13579, mode="random", speed=100.0
    )
    while not baseline.match_over:
        baseline.update(0.1)
        if baseline.current is not None and baseline.current.completed:
            baseline.next_round()

    changed = MatchSession(
        simulation, dataset, None, seed=13579, mode="random", speed=0.5
    )
    while not changed.match_over:
        changed.update(0.05)
        if changed.current is not None and changed.current.completed:
            changed.next_round()
        elif changed.current is not None and changed.current.elapsed > 0.2:
            changed.set_speed(12.0)
    assert changed.completed_results == baseline.completed_results
    assert changed.victory_points == baseline.victory_points


def test_evaluation_is_reproducible(simulation, dataset):
    table = QTable(simulation)
    a = evaluate_policy(
        simulation,
        dataset,
        matches=2,
        seed=1010,
        label="learned",
        q_table=table,
        epsilon=0.0,
    )
    b = evaluate_policy(
        simulation,
        dataset,
        matches=2,
        seed=1010,
        label="learned",
        q_table=table,
        epsilon=0.0,
    )
    assert a.as_dict() == b.as_dict()
    assert a.matches == 2
    assert a.rounds == 2 * simulation.rounds
    assert a.scoring_mode == simulation.scoring_mode


def test_session_toggle_between_random_and_learned(simulation, dataset):
    session = MatchSession(
        simulation,
        dataset,
        QTable(simulation),
        seed=1,
        mode="random",
        speed=4.0,
    )
    assert session.mode == "random"
    assert session.toggle_mode() is True
    assert session.mode == "learned"
    assert session.toggle_mode() is True
    assert session.mode == "random"


def test_same_seed_same_training_in_win_loss(simulation, dataset, tmp_path):
    win_loss = replace(simulation, scoring_mode="win_loss")
    learning = LearningConfig(episodes=1, seed=77)
    result_a = train(
        win_loss,
        learning,
        dataset,
        episodes=1,
        seed=77,
        output_dir=tmp_path / "a",
        progress=None,
    )
    result_b = train(
        win_loss,
        learning,
        dataset,
        episodes=1,
        seed=77,
        output_dir=tmp_path / "b",
        progress=None,
    )
    assert result_a.q_table.q == result_b.q_table.q
    assert [row.as_dict() for row in result_a.history] == [
        row.as_dict() for row in result_b.history
    ]
