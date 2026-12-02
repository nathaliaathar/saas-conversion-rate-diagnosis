import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests


DIMENSIONS = ["segment", "channel", "source", "region", "territory", "product", "industry", "sdr"]
MIX_DIMENSIONS = ["segment", "channel", "source", "region", "product", "industry"]
CONTROL_DIMENSIONS = ["segment", "channel", "region", "product"]
MIN_GROUP = 30
ALPHA = 0.05
MATERIAL_DROP = 0.01
MIX_SHARE = 0.5
MAX_CANDIDATES = 6


#1
def two_quarters(df, previous, current):
    # Title: Keep the two quarters being compared
    # Explanation: Add a 0/1 flag for the current quarter, used by every test below.
    work = df[df["quarter"].isin([previous, current])].copy()
    work["is_current"] = (work["quarter"] == current).astype(int)
    return work


#2
def overall_change(work):
    # Title: Test whether the overall rate moved
    # Explanation: Two-proportion z-test and a 95% interval for the change in points.
    prev = work.loc[work["is_current"] == 0, "converted"]
    curr = work.loc[work["is_current"] == 1, "converted"]
    p0, p1, n0, n1 = prev.mean(), curr.mean(), len(prev), len(curr)
    pooled = (prev.sum() + curr.sum()) / (n0 + n1)
    se_pooled = np.sqrt(pooled * (1 - pooled) * (1 / n0 + 1 / n1))
    se = np.sqrt(p0 * (1 - p0) / n0 + p1 * (1 - p1) / n1)
    diff = p1 - p0
    return {
        "n_previous": n0,
        "n_current": n1,
        "rate_previous": p0,
        "rate_current": p1,
        "change": diff,
        "ci_low": diff - 1.96 * se,
        "ci_high": diff + 1.96 * se,
        "p_value": 2 * norm.sf(abs(diff / se_pooled)),
    }


#3
def kitagawa(work, dimension):
    # Title: Split the change into mix and performance
    # Explanation: Mix is groups changing size. Performance is groups changing rate.
    table = (
        work.groupby([dimension, "is_current"])["converted"]
        .agg(["sum", "size"])
        .unstack("is_current", fill_value=0)
    )
    n0, n1 = table[("size", 0)], table[("size", 1)]
    r0 = (table[("sum", 0)] / n0.replace(0, np.nan)).fillna(0)
    r1 = (table[("sum", 1)] / n1.replace(0, np.nan)).fillna(0)
    r0 = r0.where(n0 > 0, r1)
    r1 = r1.where(n1 > 0, r0)
    w0, w1 = n0 / n0.sum(), n1 / n1.sum()
    out = pd.DataFrame(
        {
            "share_previous": w0,
            "share_current": w1,
            "rate_previous": r0,
            "rate_current": r1,
            "mix": (w1 - w0) * r0,
            "performance": w0 * (r1 - r0),
            "interaction": (w1 - w0) * (r1 - r0),
        }
    )
    out["contribution"] = out[["mix", "performance", "interaction"]].sum(axis=1)
    return out.sort_values("contribution")


#4
def mix_summary(work, dimensions=MIX_DIMENSIONS):
    # Title: Measure how much of the change is mix, per dimension
    # Explanation: A mix share near 1 means the rates held and the composition moved.
    change = overall_change(work)["change"]
    rows = []
    for dimension in [d for d in dimensions if d in work.columns]:
        table = kitagawa(work, dimension)
        rows.append(
            {
                "dimension": dimension,
                "mix": table["mix"].sum(),
                "performance": table["performance"].sum(),
                "interaction": table["interaction"].sum(),
                "mix_share_of_change": table["mix"].sum() / change if change else 0.0,
                "largest_mix_group": table["mix"].idxmin(),
                "grew_most": (table["share_current"] - table["share_previous"]).idxmax(),
            }
        )
    return pd.DataFrame(rows).sort_values("mix_share_of_change", ascending=False)


#5
def _group_change(work, mask):
    # Title: Measure one group's change between quarters
    # Explanation: The change in rate and its variance, for the z-test against the rest.
    rows = work[mask]
    prev = rows.loc[rows["is_current"] == 0, "converted"]
    curr = rows.loc[rows["is_current"] == 1, "converted"]
    if len(prev) == 0 or len(curr) == 0:
        return np.nan, np.inf, 0, 0
    var = prev.mean() * (1 - prev.mean()) / len(prev) + curr.mean() * (1 - curr.mean()) / len(curr)
    return curr.mean() - prev.mean(), var, len(prev), len(curr)


#6
def _inside_vs_outside(work, mask):
    # Title: Compare a group's change with everyone else's
    # Explanation: A negative z means the group fell further than the rest of the file.
    delta_in, var_in, n0, n1 = _group_change(work, mask)
    delta_out, var_out, _, _ = _group_change(work, ~mask)
    gap = delta_in - delta_out
    z = gap / np.sqrt(var_in + var_out) if var_in + var_out > 0 else 0.0
    return delta_in, delta_out, gap, z, min(n0, n1)


#7
def group_candidates(work, dimensions=DIMENSIONS):
    # Title: Test every group against the rest of the file
    # Explanation: A group is a candidate if its rate fell more than everyone else's, after Holm correction.
    rows = []
    for dimension in [d for d in dimensions if d in work.columns]:
        for category in work[dimension].dropna().unique():
            mask = (work[dimension] == category).to_numpy()
            delta_in, delta_out, gap, z, n_min = _inside_vs_outside(work, mask)
            if n_min < MIN_GROUP:
                continue
            rows.append(
                {
                    "dimension": dimension,
                    "category": category,
                    "n_smallest_quarter": n_min,
                    "change_inside": delta_in,
                    "change_outside": delta_out,
                    "gap": gap,
                    "z": z,
                    "p_value": 2 * norm.sf(abs(z)),
                }
            )
    out = pd.DataFrame(rows)
    out["p_holm"] = multipletests(out["p_value"], method="holm")[1]
    return out.sort_values("z").reset_index(drop=True)


#8
def resolve_nested(work, candidates):
    # Title: Choose between a group and the group inside it
    # Explanation: Keep the parent only if its rows outside the child also dropped.
    keep = candidates.copy()
    masks = {i: (work[r.dimension] == r.category).to_numpy() for i, r in keep.iterrows()}
    changed = True
    while changed:
        changed = False
        for i in list(keep.index):
            for j in list(keep.index):
                if i == j or i not in keep.index or j not in keep.index:
                    continue
                parent, child = masks[i], masks[j]
                if child.sum() >= parent.sum() or (child & ~parent).any():
                    continue
                remainder = parent & ~child
                _, _, _, z, n_min = _inside_vs_outside(work[~child], remainder[~child])
                remainder_drops = n_min >= MIN_GROUP and z < 0 and 2 * norm.sf(abs(z)) < ALPHA
                keep = keep.drop(index=j if remainder_drops else i)
                changed = True
    return keep


#9
def adjusted_drivers(work, candidates):
    # Title: Keep the drivers that survive the other candidates
    # Explanation: One logistic model holds the mix and the other candidates fixed, so a confounded group drops out.
    candidates = candidates.head(MAX_CANDIDATES).reset_index(drop=True)
    controls = [d for d in CONTROL_DIMENSIONS if d in work.columns]
    design = pd.get_dummies(work[controls], drop_first=True, dtype=float)
    design["is_current"] = work["is_current"].astype(float)
    for i, row in candidates.iterrows():
        flag = (work[row.dimension] == row.category).astype(float)
        if row.dimension not in controls:
            design[f"group_{i}"] = flag
        design[f"current_x_group_{i}"] = flag * design["is_current"]
    design = sm.add_constant(design.loc[:, design.std() > 0], has_constant="add")
    fit = sm.Logit(work["converted"].astype(float), design).fit(disp=False, maxiter=200)
    candidates["adjusted_coef"] = [fit.params.get(f"current_x_group_{i}", np.nan) for i in candidates.index]
    candidates["adjusted_p"] = [fit.pvalues.get(f"current_x_group_{i}", np.nan) for i in candidates.index]
    limit = ALPHA / max(len(candidates), 1)
    candidates["survives"] = (candidates["adjusted_coef"] < 0) & (candidates["adjusted_p"] < limit)
    return candidates


#10
def diagnose(work):
    # Title: Run the full diagnosis in a fixed order
    # Explanation: Real change first, then mix, then local groups, then confounders. Otherwise systemic.
    overall = overall_change(work)
    result = {"overall": overall, "dimension": None, "category": None, "drivers": []}
    if overall["p_value"] >= ALPHA or overall["change"] > -MATERIAL_DROP:
        return {**result, "label": "No meaningful change"}

    mix = mix_summary(work)
    top_mix = mix.iloc[0]
    if top_mix["mix_share_of_change"] >= MIX_SHARE:
        return {
            **result,
            "label": "Mix shift",
            "dimension": top_mix["dimension"],
            "category": top_mix["grew_most"],
        }

    candidates = group_candidates(work)
    significant = candidates[(candidates["z"] < 0) & (candidates["p_holm"] < ALPHA)]
    if significant.empty:
        return {**result, "label": "Systemic decline"}

    significant = resolve_nested(work, significant)
    adjusted = adjusted_drivers(work, significant)
    drivers = adjusted[adjusted["survives"]].sort_values("z")
    if drivers.empty:
        return {**result, "label": "Systemic decline"}

    first = drivers.iloc[0]
    same_dimension = drivers[drivers["dimension"] == first["dimension"]]
    return {
        **result,
        "label": "Localized decline",
        "dimension": first["dimension"],
        "category": first["category"],
        "drivers": list(same_dimension["category"]),
    }


#11
def screened_diagnose(work, dimensions=DIMENSIONS):
    # Title: Test the drop, then correct the group tests
    # Explanation: This can say nothing changed, or that no single group stands out.
    overall = overall_change(work)
    result = {"overall": overall, "dimension": None, "category": None, "drivers": []}
    if overall["p_value"] >= ALPHA or overall["change"] > -MATERIAL_DROP:
        return {**result, "label": "No meaningful change"}
    candidates = group_candidates(work, dimensions)
    significant = candidates[(candidates["z"] < 0) & (candidates["p_holm"] < ALPHA)]
    if significant.empty:
        return {**result, "label": "Systemic decline"}
    first = significant.sort_values("change_inside").iloc[0]
    return {
        **result,
        "label": "Localized decline",
        "dimension": first["dimension"],
        "category": first["category"],
        "drivers": [first["category"]],
    }


#12
def naive_diagnose(work, dimensions=DIMENSIONS):
    # Title: The quarter-over-quarter read most teams use
    # Explanation: If the rate fell, blame the group with the largest raw drop.
    overall = overall_change(work)
    result = {"overall": overall, "dimension": None, "category": None, "drivers": []}
    if overall["change"] >= 0:
        return {**result, "label": "No meaningful change"}
    worst = None
    for dimension in [d for d in dimensions if d in work.columns]:
        rates = work.groupby([dimension, "is_current"])["converted"].agg(["mean", "size"]).unstack()
        rates = rates[(rates[("size", 0)] >= MIN_GROUP) & (rates[("size", 1)] >= MIN_GROUP)]
        drops = rates[("mean", 1)] - rates[("mean", 0)]
        if len(drops) and (worst is None or drops.min() < worst[2]):
            worst = (dimension, drops.idxmin(), drops.min())
    return {
        **result,
        "label": "Localized decline",
        "dimension": worst[0],
        "category": worst[1],
        "drivers": [worst[1]],
    }


#13
def is_correct(result, truth):
    # Title: Score a diagnosis against the hidden truth
    # Explanation: The label must match. A local drop must also name a true group.
    if result["label"] != truth["label"]:
        return False
    if truth["label"] == "Localized decline":
        return result["category"] in truth["categories"]
    if truth["label"] == "Mix shift":
        return result["dimension"] == truth["dimension"]
    return True


#14
def scenario_lab(simulate, truths, seeds, approaches):
    # Title: Run every approach on many simulated quarters
    # Explanation: Each row is one seed of one scenario, with the answer and whether it was right.
    rows = []
    for scenario, truth in truths.items():
        for seed in seeds:
            work = simulate(scenario, seed)
            for name, approach in approaches.items():
                result = approach(work)
                rows.append(
                    {
                        "scenario": scenario,
                        "seed": seed,
                        "approach": name,
                        "label": result["label"],
                        "category": result["category"],
                        "correct": is_correct(result, truth),
                    }
                )
    return pd.DataFrame(rows)


#15
def bootstrap_drivers(work, approach, n_resamples=200, seed=42):
    # Title: Rerun a diagnosis on resampled copies of the quarters
    # Explanation: A stable answer should name the same driver on most copies.
    rng = np.random.default_rng(seed)
    groups = [work[work["is_current"] == k] for k in (0, 1)]
    answers = []
    for _ in range(n_resamples):
        sample = pd.concat(
            [g.iloc[rng.integers(0, len(g), len(g))] for g in groups], ignore_index=True
        )
        result = approach(sample)
        name = result["category"] if result["category"] is not None else "(none)"
        answers.append(f"{result['label']}: {name}")
    return pd.Series(answers).value_counts(normalize=True)
