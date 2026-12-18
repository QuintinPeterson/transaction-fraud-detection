from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def build_models():
    """Return the models to compare.

    Scaling and SMOTE sit inside the pipelines, so during cross-validation they
    only ever see the training folds. SMOTE is skipped when predicting.
    """
    return {
        "Logistic regression": Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=10000)),
        ]),
        "Logistic regression + SMOTE": Pipeline([
            ("scale", StandardScaler()),
            ("smote", SMOTE(sampling_strategy="minority", random_state=42)),
            ("model", LogisticRegression(max_iter=10000)),
        ]),
        "Random forest": Pipeline([
            ("model", RandomForestClassifier(
                n_estimators=100,
                min_samples_leaf=5,
                max_samples=0.5,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=42,
            )),
        ]),
    }
