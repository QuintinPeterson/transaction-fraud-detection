import pandas as pd

from src.models.cost import best_cutoff, count_outcomes, total_cost


def test_count_outcomes():
    result = count_outcomes([1, 1, 0, 0], [0.9, 0.2, 0.6, 0.1], cutoff=0.5)
    assert result == {"caught": 1, "missed": 1, "false_alarms": 1, "cleared": 1}


def test_total_cost():
    assert total_cost(missed=2, false_alarms=3) == 20_150


def test_best_cutoff_depends_on_costs():
    table = pd.DataFrame({"cutoff": [0.1, 0.9], "missed": [0, 1], "false_alarms": [300, 0]})
    assert best_cutoff(table) == 0.9
    assert best_cutoff(table, missed_cost=20_000) == 0.1
