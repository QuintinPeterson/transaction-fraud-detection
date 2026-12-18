import numpy as np
import pandas as pd

# Cost assumptions for the bank
MISSED_FRAUD_COST = 10_000
FALSE_ALARM_COST = 50

# Extra small steps near 0 because an unbalanced model gives most fraud a low score
CUTOFFS = np.round(np.concatenate([np.arange(0.001, 0.01, 0.001), np.arange(0.01, 1.0, 0.01)]), 3)


def count_outcomes(y_true, scores, cutoff):
    """Count each outcome when every score at or above the cutoff is flagged as fraud."""
    y_true = np.asarray(y_true)
    flagged = np.asarray(scores) >= cutoff

    return {
        "caught": int((flagged & (y_true == 1)).sum()),
        "missed": int((~flagged & (y_true == 1)).sum()),
        "false_alarms": int((flagged & (y_true == 0)).sum()),
        "cleared": int((~flagged & (y_true == 0)).sum()),
    }


def total_cost(missed, false_alarms, missed_cost=MISSED_FRAUD_COST, alarm_cost=FALSE_ALARM_COST):
    return missed * missed_cost + false_alarms * alarm_cost


def cutoff_table(y_true, scores):
    """Outcome counts at every cutoff, one row per cutoff."""
    return pd.DataFrame([{"cutoff": c, **count_outcomes(y_true, scores, c)} for c in CUTOFFS])


def best_cutoff(table, missed_cost=MISSED_FRAUD_COST, alarm_cost=FALSE_ALARM_COST):
    """Cutoff with the lowest total cost."""
    costs = total_cost(table["missed"], table["false_alarms"], missed_cost, alarm_cost)
    return float(table.loc[costs.idxmin(), "cutoff"])
