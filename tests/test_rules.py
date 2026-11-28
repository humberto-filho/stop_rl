from __future__ import annotations

from dataclasses import replace

import pytest

from stop_sim.config import SCORING_LABELS
from stop_sim.engine import (
    draw_fingers_and_letter,
    letter_from_sum,
    score_completed_words,
)
from stop_sim.models import AGENT_IDS

from .conftest import SequenceFingersRng


@pytest.mark.parametrize(
    ("total", "letter"),
    [
        (1, "A"),
        (2, "B"),
        (25, "Y"),
        (26, "Z"),
        (27, "A"),
        (28, "B"),
        (52, "Z"),
        (53, "A"),
        (5 * 5, "Y"),
    ],
)
def test_letter_mapping(total, letter):
    assert letter_from_sum(total) == letter


def test_letter_mapping_rejects_zero():
    with pytest.raises(ValueError):
        letter_from_sum(0)
    with pytest.raises(ValueError):
        letter_from_sum(-1)


def test_zero_sum_redraws_all_fingers():
    rng = SequenceFingersRng([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    result = draw_fingers_and_letter(rng)
    assert result.redraws == 1
    assert result.fingers == {agent: 1 for agent in AGENT_IDS}
    assert result.total == 5
    assert result.letter == "E"


def test_draw_always_produces_positive_sum():
    rng = SequenceFingersRng([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 0, 0, 0])
    result = draw_fingers_and_letter(rng)
    assert result.redraws == 2
    assert result.total == 3
    assert result.letter == "C"


def test_scoring_mode_configuration(simulation):
    assert simulation.scoring_mode == "win_only"
    assert simulation.outcome_points("win") == 1
    assert simulation.outcome_points("tie") == 0
    assert simulation.outcome_points("loss") == 0
    loss = replace(simulation, scoring_mode="win_loss")
    assert loss.outcome_points("win") == 1
    assert loss.outcome_points("tie") == 0
    assert loss.outcome_points("loss") == -1
    assert SCORING_LABELS["win_loss"].endswith("derrota −1")


def test_unique_and_shared_scoring_win_only():
    result = score_completed_words(
        {
            "A": ["gato"],
            "B": ["gato"],
            "C": ["casa"],
            "D": [],
            "E": ["casa", "pato"],
        },
        scoring_mode="win_only",
    )
    assert result.frequencies == {"gato": 2, "casa": 2, "pato": 1}
    assert result.scores == {"A": 5, "B": 5, "C": 5, "D": 0, "E": 15}
    assert result.leaders == ("E",)
    assert result.winner == "E"
    assert result.victory_points == {"A": 0, "B": 0, "C": 0, "D": 0, "E": 1}


def test_unique_winner_win_loss_gives_minus_one_to_everyone_else():
    result = score_completed_words(
        {"A": ["gato"], "B": [], "C": [], "D": [], "E": []},
        scoring_mode="win_loss",
    )
    assert result.leaders == ("A",)
    assert result.winner == "A"
    assert result.victory_points == {"A": 1, "B": -1, "C": -1, "D": -1, "E": -1}


def test_three_agents_sharing_word_form_a_tie_without_winner():
    result = score_completed_words(
        {"A": ["uva"], "B": ["uva"], "C": ["uva"], "D": [], "E": []},
        scoring_mode="win_loss",
    )
    assert result.scores["A"] == result.scores["B"] == result.scores["C"] == 5
    assert result.leaders == ("A", "B", "C")
    assert result.winner is None
    assert result.victory_points == {"A": 0, "B": 0, "C": 0, "D": -1, "E": -1}


def test_tied_max_scores_do_not_produce_a_winner():
    result = score_completed_words(
        {"A": ["gato"], "B": ["casa"], "C": [], "D": [], "E": []},
        scoring_mode="win_only",
    )
    assert result.scores == {"A": 10, "B": 10, "C": 0, "D": 0, "E": 0}
    assert result.leaders == ("A", "B")
    assert result.winner is None
    assert all(point == 0 for point in result.victory_points.values())


def test_all_zero_is_a_tie_for_everyone_and_nobody_wins():
    result = score_completed_words(
        {agent: [] for agent in AGENT_IDS}, scoring_mode="win_loss"
    )
    assert all(score == 0 for score in result.scores.values())
    assert result.leaders == AGENT_IDS
    assert result.winner is None
    assert all(point == 0 for point in result.victory_points.values())


def test_score_does_not_depend_on_write_order_or_agent_order():
    result_a = score_completed_words(
        {"A": ["xadrez"], "B": ["xadrez", "xícara"], "C": [], "D": [], "E": []}
    )
    result_b = score_completed_words(
        {"A": ["xadrez"], "B": ["xadrez", "xícara"], "C": [], "D": [], "E": []}
    )
    assert result_a.scores == result_b.scores
    assert result_a.leaders == ("B",)
    assert result_a.winner == "B"


def test_invalid_scoring_mode_is_rejected():
    with pytest.raises(ValueError, match="scoring_mode"):
        score_completed_words({}, scoring_mode="invalid")


def test_time_bucket_discretization_and_table_size(simulation):
    assert simulation.latency_bounds == (1.0, 3.0)
    assert simulation.stop_bounds == (2.0, 15.0)
    assert simulation.max_round_time == 15.0
    assert simulation.num_time_buckets == 15
    assert simulation.num_states == 15 * 6 * 6 == 540
    assert simulation.num_q_values == 1080
    assert simulation.time_bucket(0.0) == 0
    assert simulation.time_bucket(0.99) == 0
    assert simulation.time_bucket(1.0) == 1
    assert simulation.time_bucket(14.9) == 14
    assert simulation.time_bucket(15.0) == 14
    assert simulation.time_bucket(999.0) == 14
