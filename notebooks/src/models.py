import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import cross_validate


RANDOM_STATE = 42
SCORING = ["average_precision", "roc_auc", "neg_log_loss", "neg_brier_score"]


#1
class SegmentWinRate(ClassifierMixin, BaseEstimator):
    # Title: The win-rate table most SaaS teams already use
    # Explanation: Historical conversion per segment and channel, pulled toward the overall rate when a cell is small.
    def __init__(self, keys=("segment", "channel"), smoothing=20):
        self.keys = keys
        self.smoothing = smoothing

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.array([0, 1])
        self.overall_ = y.mean()
        cells = pd.DataFrame({"y": y}, index=pd.MultiIndex.from_frame(X[list(self.keys)].astype(str)))
        stats = cells.groupby(level=list(range(len(self.keys))))["y"].agg(["sum", "size"])
        self.table_ = (stats["sum"] + self.smoothing * self.overall_) / (stats["size"] + self.smoothing)
        return self

    def predict_proba(self, X):
        index = pd.MultiIndex.from_frame(X[list(self.keys)].astype(str))
        p = self.table_.reindex(index).fillna(self.overall_).to_numpy()
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


#2
def train_and_validate_model(X, y, cv, model):
    # Title: Cross-validate one model on the training quarters
    # Explanation: Every fold reports ranking and calibration scores, so the spread shows stability.
    return cross_validate(model, X, y, cv=cv, scoring=SCORING)


#3
def organize_results(results):
    # Title: Turn the fold scores into one long table
    # Explanation: One row per model and fold, ready for boxplots and summaries.
    for key, value in results.items():
        results[key]["time_seconds"] = results[key]["fit_time"] + results[key]["score_time"]

    results_df = pd.DataFrame(results).T.reset_index().rename(columns={"index": "model"})
    results_expanded = results_df.explode(results_df.columns[1:].to_list()).reset_index(drop=True)
    for column in results_expanded.columns[1:]:
        results_expanded[column] = pd.to_numeric(results_expanded[column])
    return results_expanded


#4
def summarize_folds(df_results):
    # Title: Summarize mean and spread across folds
    # Explanation: A small standard deviation means the score does not depend on the split.
    metrics = {
        "test_average_precision": "average_precision",
        "test_roc_auc": "roc_auc",
        "test_neg_log_loss": "log_loss",
        "test_neg_brier_score": "brier",
    }
    table = df_results.rename(columns=metrics)
    table["log_loss"] = -table["log_loss"]
    table["brier"] = -table["brier"]
    return table.groupby("model")[list(metrics.values())].agg(["mean", "std"]).round(4)


#5
def holdout_scores(y_true, probabilities):
    # Title: Score each model on the out-of-time quarter
    # Explanation: Ranking, calibration, and the forecast error on expected wins.
    rows = {}
    for name, p in probabilities.items():
        rows[name] = {
            "average_precision": average_precision_score(y_true, p),
            "roc_auc": roc_auc_score(y_true, p),
            "log_loss": log_loss(y_true, p),
            "brier": brier_score_loss(y_true, p),
            "expected_wins": p.sum(),
            "actual_wins": int(np.sum(y_true)),
        }
    out = pd.DataFrame(rows).T
    out["forecast_error_pct"] = 100 * (out["expected_wins"] - out["actual_wins"]) / out["actual_wins"]
    return out


#6
def paired_bootstrap(y_true, p_model, p_baseline, n_resamples=1000, seed=RANDOM_STATE):
    # Title: Bootstrap the gain over the baseline
    # Explanation: Same resampled deals for both scores, so the interval is about the gain itself.
    rng = np.random.default_rng(seed)
    y_true, p_model, p_baseline = map(np.asarray, (y_true, p_model, p_baseline))
    gains = {"average_precision": [], "log_loss": []}
    for _ in range(n_resamples):
        idx = rng.integers(0, len(y_true), len(y_true))
        gains["average_precision"].append(
            average_precision_score(y_true[idx], p_model[idx])
            - average_precision_score(y_true[idx], p_baseline[idx])
        )
        gains["log_loss"].append(log_loss(y_true[idx], p_baseline[idx]) - log_loss(y_true[idx], p_model[idx]))
    return pd.DataFrame(
        {
            metric: {
                "gain": np.mean(values),
                "ci_low": np.percentile(values, 2.5),
                "ci_high": np.percentile(values, 97.5),
                "share_of_resamples_above_zero": np.mean(np.array(values) > 0),
            }
            for metric, values in gains.items()
        }
    ).T


#7
def capture_at_top(y_true, probability, share=0.2):
    # Title: Share of wins in the top-scored deals
    # Explanation: How many of the real wins sit in the top 20% of the list.
    order = np.argsort(-np.asarray(probability))
    top = order[: int(len(order) * share)]
    return np.asarray(y_true)[top].sum() / np.sum(y_true)


#8
def won_within(frame, horizon_days):
    # Title: Mark wins that landed inside the horizon
    # Explanation: A win after the window counts as a loss for this question.
    won = frame["converted"].to_numpy() == 1
    inside = frame["sales_cycle_days"].to_numpy() <= horizon_days
    return (won & inside).astype(int)


#9
def mature_by(frame, as_of, horizon_days):
    # Title: Keep deals whose horizon has already closed
    # Explanation: On the cutoff morning, a later window has no label yet.
    created = pd.to_datetime(frame["created_date"])
    return created + pd.Timedelta(days=int(horizon_days)) < pd.Timestamp(as_of)


#10
def expected_vs_actual(frame, probability, dimension, outcome="converted"):
    # Title: Compare forecast and actual wins by group
    # Explanation: A forecast that misses one group points at the same place as the diagnosis.
    table = frame.assign(expected=probability, _outcome=frame[outcome]).groupby(dimension, observed=True).agg(
        deals=("_outcome", "size"),
        actual_wins=("_outcome", "sum"),
        expected_wins=("expected", "sum"),
    )
    table["gap_pct"] = 100 * (table["actual_wins"] - table["expected_wins"]) / table["expected_wins"]
    return table.sort_values("gap_pct")
