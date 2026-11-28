from __future__ import annotations

import pytest

from stop_sim.website_data import _aggregate_round_behavior


def test_aggregate_round_behavior_tracks_wait_stop_and_other_endings():
    rounds = [
        (2.0, 1.0),  # A chamou STOP em 1,0 s
        (3.0, None),  # rodada terminou sem STOP de A
        (1.0, 1.0),  # STOP de A no mesmo instante do fim
        (4.0, None),  # ainda em espera até terminar sem STOP de A
    ]
    result = _aggregate_round_behavior(rounds, [0.0, 1.0, 2.0, 3.0, 4.0])

    assert result["waiting_pct"] == [100.0, 50.0, 50.0, 25.0, 0.0]
    assert result["stopped_pct"] == [0.0, 50.0, 50.0, 50.0, 50.0]
    assert result["ended_without_a_stop_pct"] == [0.0, 0.0, 0.0, 25.0, 50.0]
    assert result["waiting_counts"] == [4, 2, 2, 1, 0]
    assert result["stopped_counts"] == [0, 2, 2, 2, 2]
    assert result["ended_without_a_stop_counts"] == [0, 0, 0, 1, 2]
    assert result["a_stop_rate"] == pytest.approx(0.5)
    assert result["median_a_stop_time"] == pytest.approx(1.0)
    for index in range(len(result["times"])):
        total = (
            result["waiting_pct"][index]
            + result["stopped_pct"][index]
            + result["ended_without_a_stop_pct"][index]
        )
        assert total == pytest.approx(100.0)


def test_aggregate_round_behavior_without_any_a_stop():
    result = _aggregate_round_behavior([(2.0, None), (3.0, None)], [0.0, 2.0, 3.0])
    assert result["a_stop_rate"] == 0.0
    assert result["median_a_stop_time"] is None
    assert result["ended_without_a_stop_pct"] == [0.0, 50.0, 100.0]


from math import comb

from stop_sim.website_data import (
    _letter_distribution,
    _summary_stats,
    _word_overlap_distribution,
)


def test_letter_distribution_is_exact_and_z_is_unreachable():
    distribution = _letter_distribution()
    letters = distribution["letters"]
    assert len(letters) == 26
    assert [entry["letter"] for entry in letters] == list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    assert sum(entry["probability"] for entry in letters) == pytest.approx(1.0)
    assert letters[-1]["letter"] == "Z"
    assert letters[-1]["probability"] == 0.0
    assert distribution["max_sum"] == 25
    assert distribution["max_letter"] == "Y"
    assert distribution["unreachable_letters"] == ["Z"]
    assert distribution["redraw_probability"] == pytest.approx(1 / 7776)
    assert distribution["mean_sum"] == pytest.approx(12.50160771704183)
    assert max(entry["probability"] for entry in letters) == pytest.approx(
        0.100321, abs=1e-5
    )


def test_word_overlap_distribution_matches_hypergeometric():
    distribution = _word_overlap_distribution()
    probabilities = distribution["probabilities"]
    assert len(probabilities) == 6
    assert sum(probabilities) == pytest.approx(1.0)
    assert distribution["expected_shared"] == pytest.approx(2.5)
    assert distribution["no_shared_probability"] == pytest.approx(1 / 252)
    assert probabilities[2] == pytest.approx(comb(5, 2) * comb(5, 3) / comb(10, 5))


def test_summary_stats_mean_sd_and_ci():
    stats = _summary_stats([0.1, 0.2, 0.3])
    assert stats["mean"] == pytest.approx(0.2)
    assert stats["sd"] == pytest.approx(0.1)
    assert stats["ci95"] > 0
    assert stats["min"] == pytest.approx(0.1)
    assert stats["max"] == pytest.approx(0.3)
