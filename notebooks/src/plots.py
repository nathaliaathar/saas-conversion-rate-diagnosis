import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import IMAGES_DIR

sns.set_theme(style="whitegrid", palette="bright")

HIGHLIGHT = "#6D28D9"
MUTED = "#8C9DB5"
WARNING = "#C44E52"
APPROACH_COLORS = {
    "Quarter-over-quarter read": MUTED,
    "Global test, then Holm": "#C47B2B",
    "Diagnosis engine": HIGHLIGHT,
}


#1
def _save(fig, name):
    # Title: Save a chart next to the report
    # Explanation: Every chart lands in reports/images with the same resolution.
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES_DIR / name, dpi=150, bbox_inches="tight")


#2
def plot_conversion_by_quarter(df, compared):
    # Title: Plot conversion by quarter with a 95% band
    # Explanation: The band is the Wilson interval, so a dip inside it can be noise.
    table = df.groupby("quarter")["converted"].agg(["sum", "size"])
    p, n, z = table["sum"] / table["size"], table["size"], 1.96
    center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.fill_between(table.index, 100 * (center - half), 100 * (center + half), color=MUTED, alpha=0.3)
    ax.plot(table.index, 100 * p, marker="o", color=HIGHLIGHT)
    for quarter in compared:
        ax.axvline(quarter, color="gray", linestyle="--", linewidth=0.8)
    for x, y in zip(table.index, 100 * p):
        ax.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(0, 8), ha="center")
    ax.set_ylabel("Conversion rate (%)")
    ax.set_xlabel("Quarter the opportunity was created")
    ax.set_title("Conversion held near 31% for five quarters, then fell in 2026-Q2")
    fig.tight_layout()
    _save(fig, "conversion_by_quarter.png")
    plt.show()


#3
def plot_rate_by_dimension(df, dimensions):
    # Title: Plot conversion by group for each dimension
    # Explanation: The dashed line is the file average, so the gaps that matter stand out.
    average = 100 * df["converted"].mean()
    fig, axs = plt.subplots(1, len(dimensions), figsize=(4.2 * len(dimensions), 4), sharey=True)
    for ax, dimension in zip(np.atleast_1d(axs), dimensions):
        rates = df.groupby(dimension, observed=True)["converted"].mean().mul(100).sort_values()
        colors = [HIGHLIGHT if rate == rates.max() else MUTED for rate in rates]
        ax.barh(rates.index.astype(str), rates.values, color=colors)
        ax.axvline(average, color="gray", linestyle="--", linewidth=0.8)
        ax.set_title(dimension.capitalize())
        ax.set_xlabel("Conversion rate (%)")
    fig.suptitle("Segment and channel set most of the baseline rate")
    fig.tight_layout()
    _save(fig, "conversion_by_dimension.png")
    plt.show()


#4
def plot_leakage_check(scores):
    # Title: Compare an honest model with a leaky one
    # Explanation: A score that jumps when after-the-fact columns are added is a leak, not skill.
    fig, ax = plt.subplots(figsize=(8, 3.6))
    colors = [MUTED, WARNING]
    ax.barh(scores.index, scores.values, color=colors[: len(scores)])
    for y, value in enumerate(scores.values):
        ax.text(value + 0.01, y, f"{value:.2f}", va="center")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Average precision, 5-fold cross-validation")
    ax.set_title("Columns filled in during the deal make the model look far better than it is")
    fig.tight_layout()
    _save(fig, "leakage_check.png")
    plt.show()


#5
def plot_mix_vs_performance(mix):
    # Title: Split the drop into mix and performance per dimension
    # Explanation: A short mix bar means groups kept their size and the rates moved.
    table = mix.set_index("dimension")[["mix", "performance", "interaction"]].mul(100)
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    table.plot.barh(stacked=True, ax=ax, color=[MUTED, HIGHLIGHT, "#D4D4D8"])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Contribution to the change (percentage points)")
    ax.set_ylabel("")
    ax.set_title("Almost all of the drop is performance, not mix")
    ax.legend(title="", frameon=False, loc="lower left")
    fig.tight_layout()
    _save(fig, "mix_vs_performance.png")
    plt.show()


#6
def plot_group_drops(candidates, naive_pick, engine_pick, top=12):
    # Title: Plot the groups with the largest raw drops
    # Explanation: Gray failed the multiple-testing check. Violet is the engine's driver.
    table = candidates.nsmallest(top, "change_inside").iloc[::-1]
    labels = table["dimension"] + ": " + table["category"].astype(str)
    colors = [
        HIGHLIGHT if c == engine_pick else (WARNING if c == naive_pick else (MUTED if p >= 0.05 else "#4B5563"))
        for c, p in zip(table["category"], table["p_holm"])
    ]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(labels, 100 * table["change_inside"], color=colors)
    ax.set_xlabel("Change in conversion, 2026-Q1 to 2026-Q2 (percentage points)")
    ax.set_title("The largest raw drop is not always the group to fix")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=HIGHLIGHT),
        plt.Rectangle((0, 0), 1, 1, color=WARNING),
        plt.Rectangle((0, 0), 1, 1, color="#4B5563"),
        plt.Rectangle((0, 0), 1, 1, color=MUTED),
    ]
    ax.legend(
        handles,
        ["Engine's driver", "Largest raw drop", "Passes the Holm check", "Could be noise"],
        frameon=False,
        loc="lower left",
    )
    fig.tight_layout()
    _save(fig, "group_drops.png")
    plt.show()


#7
def plot_bootstrap_answers(answers, top=6):
    # Title: Plot how often each approach gives each answer
    # Explanation: Each bar is the share of resampled quarters that produced that answer.
    fig, axs = plt.subplots(1, len(answers), figsize=(6.5 * len(answers), 4), sharex=True)
    for ax, (name, freq) in zip(np.atleast_1d(axs), answers.items()):
        freq = freq.head(top).iloc[::-1]
        ax.barh(freq.index, 100 * freq.values, color=APPROACH_COLORS.get(name, MUTED))
        for y, value in enumerate(freq.values):
            ax.text(100 * value + 1, y, f"{100 * value:.1f}%", va="center")
        ax.set_xlim(0, 110)
        ax.set_title(name)
        ax.set_xlabel("Share of 200 resampled quarters (%)")
    fig.suptitle("Same file, resampled 200 times: which answer comes back?")
    fig.tight_layout()
    _save(fig, "bootstrap_answers.png")
    plt.show()


#8
def plot_scenario_lab(lab, scenario_names):
    # Title: Plot accuracy per hidden scenario
    # Explanation: Each bar is the share of seeds where the approach named the true cause.
    table = lab.groupby(["scenario", "approach"])["correct"].mean().mul(100).unstack()
    table.index = [f"{s}. {scenario_names[s]}" for s in table.index]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    table[list(APPROACH_COLORS)].plot.barh(ax=ax, color=list(APPROACH_COLORS.values()), width=0.75)
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel("Correct diagnoses (%)")
    ax.set_ylabel("")
    seeds = lab["seed"].nunique()
    ax.set_title(f"Six hidden scenarios, {seeds} seeds each")
    ax.legend(title="", frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)
    fig.tight_layout()
    _save(fig, "scenario_lab.png")
    plt.show()


#9
def plot_compare_metrics_model(df_results):
    # Title: Compare the models across all folds
    # Explanation: Each box is 25 folds. A narrow box is a stable score.
    metrics = {
        "test_average_precision": "Average precision (higher is better)",
        "test_roc_auc": "ROC-AUC (higher is better)",
        "test_neg_log_loss": "Log loss (lower is better)",
        "test_neg_brier_score": "Brier score (lower is better)",
    }
    table = df_results.copy()
    table["test_neg_log_loss"] = -table["test_neg_log_loss"]
    table["test_neg_brier_score"] = -table["test_neg_brier_score"]
    fig, axs = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    for ax, (metric, name) in zip(axs.flatten(), metrics.items()):
        sns.boxplot(data=table, x="model", y=metric, ax=ax, showmeans=True, color=MUTED)
        ax.set_title(name)
        ax.set_ylabel("")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    _save(fig, "model_comparison.png")
    plt.show()


#10
def plot_capture_curve(y_true, probabilities):
    # Title: Plot the share of wins reached by working the list from the top
    # Explanation: The diagonal is a random order. Higher is a better ranked pipeline.
    fig, ax = plt.subplots(figsize=(7, 5))
    y_true = np.asarray(y_true)
    shares = np.linspace(0, 1, 101)
    for name, p in probabilities.items():
        order = np.argsort(-np.asarray(p))
        cumulative = np.concatenate([[0], np.cumsum(y_true[order]) / y_true.sum()])
        positions = (shares * len(order)).astype(int)
        ax.plot(100 * shares, 100 * cumulative[positions], label=name)
    ax.plot([0, 100], [0, 100], color="gray", linestyle="--", linewidth=0.8, label="Random order")
    ax.axvline(20, color="gray", linestyle=":", linewidth=0.8)
    ax.set_xlabel("Share of open deals worked, best score first (%)")
    ax.set_ylabel("Share of the quarter's wins reached (%)")
    ax.set_title("Working the pipeline from the top, 2026-Q1")
    ax.legend(frameon=False)
    fig.tight_layout()
    _save(fig, "capture_curve.png")
    plt.show()


#11
def plot_forecast_gap(table, title):
    # Title: Plot forecast against actual wins per group
    # Explanation: Bars below zero are groups that won fewer deals than the model expected.
    data = table["gap_pct"]
    colors = [WARNING if gap == data.min() else MUTED for gap in data]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.barh(data.index.astype(str), data.values, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    for y, value in enumerate(data.values):
        if value >= 0:
            ax.text(value + 1, y, f"{value:+.0f}%", va="center", ha="left")
        else:
            ax.text(value + 1, y, f"{value:+.0f}%", va="center", ha="left", color="white", fontweight="bold")
    ax.set_xlabel("Actual wins against the forecast (%)")
    ax.set_title(title)
    fig.tight_layout()
    _save(fig, "forecast_gap.png")
    plt.show()
