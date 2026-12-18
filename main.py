from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.models.build_models import build_models
from src.models.cost import best_cutoff, cutoff_table, total_cost
from src.preprocessing.clean import load_data
from src.preprocessing.split import split_data

DATA_PATH = "data/creditcard_fraud_detection.csv"
REPORTS = Path("reports")


def main():
    data = load_data(DATA_PATH)
    X_train, X_test, y_train, y_test = split_data(data)
    print(f"Training on {len(X_train):,} transactions, testing on {len(X_test):,} "
          f"({y_test.sum()} of them fraud)\n")

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    tables, summary, trained = [], [], {}

    for name, model in build_models().items():
        # Score the training data with cross-validation and pick the cutoff from those
        # scores. The test set plays no part in choosing the cutoff or the model.
        cv_scores = cross_val_predict(model, X_train, y_train, cv=folds, method="predict_proba")[:, 1]
        cv_table = cutoff_table(y_train, cv_scores)
        cutoff = best_cutoff(cv_table)

        # Retrain on all of the training data, then measure on the test set
        model.fit(X_train, y_train)
        test_table = cutoff_table(y_test, model.predict_proba(X_test)[:, 1])
        trained[name] = model

        tables.append(cv_table.assign(model=name, data="cross-validation"))
        tables.append(test_table.assign(model=name, data="test"))

        cv_row = cv_table[cv_table["cutoff"] == cutoff].iloc[0]
        for label, c in [("default", 0.5), ("tuned", cutoff)]:
            row = test_table[test_table["cutoff"] == c].iloc[0]
            summary.append({
                "model": name,
                "setting": label,
                "cutoff": c,
                "caught": int(row["caught"]),
                "missed": int(row["missed"]),
                "false_alarms": int(row["false_alarms"]),
                "test_cost": int(total_cost(row["missed"], row["false_alarms"])),
                "cv_cost": int(total_cost(cv_row["missed"], cv_row["false_alarms"])) if label == "tuned" else None,
            })
        print(f"{name}: best cutoff {cutoff}")

    summary = pd.DataFrame(summary)
    REPORTS.mkdir(exist_ok=True)
    pd.concat(tables).to_csv(REPORTS / "cutoffs.csv", index=False)
    summary.to_csv(REPORTS / "summary.csv", index=False)

    # Keep the model with the lowest cross-validation cost
    winner = summary.loc[summary["cv_cost"].idxmin()]
    joblib.dump({"model": trained[winner["model"]], "cutoff": winner["cutoff"]}, "fraud_model.joblib")

    print("\nTest results:\n", summary.drop(columns="cv_cost").to_string(index=False))
    print(f"\nChosen model: {winner['model']} at cutoff {winner['cutoff']}")


if __name__ == "__main__":
    main()
