import numpy as np
import pandas as pd


REGIONS = {
    "North America": ["Northeast", "West", "Central", "Southeast"],
    "EMEA": ["UKI", "DACH", "Southern Europe", "Nordics"],
    "APAC": ["ANZ", "Southeast Asia", "Japan"],
}
SEGMENTS = ["SMB", "Mid-Market", "Enterprise"]
CHANNELS = ["Inbound", "Outbound", "Partner", "Product-Led"]
SOURCES = {
    "Inbound": ["Organic", "Paid Search", "Content"],
    "Outbound": ["Cold Outreach", "Paid Social"],
    "Partner": ["Partner Referral", "Reseller"],
    "Product-Led": ["Product Signup", "Trial"],
}
PRODUCTS = ["Analytics Cloud", "Workflow Suite", "Data Platform"]
SDRS = [f"SDR {i:02d}" for i in range(1, 19)]
WEAK_SDRS = ["SDR 06", "SDR 09", "SDR 16", "SDR 17"]

SEGMENT_EFFECT = {"SMB": 0.38, "Mid-Market": 0.04, "Enterprise": -0.52}
CHANNEL_EFFECT = {"Inbound": 0.22, "Outbound": -0.18, "Partner": 0.42, "Product-Led": 0.08}
REGION_EFFECT = {"North America": 0.08, "EMEA": 0.00, "APAC": -0.10}
PRODUCT_EFFECT = {"Analytics Cloud": 0.05, "Workflow Suite": 0.00, "Data Platform": -0.08}
ACV_PARAMS = {"SMB": (8.8, 0.45), "Mid-Market": (10.1, 0.40), "Enterprise": (11.3, 0.38)}

SCENARIOS = {
    "A": "Outbound gets worse",
    "B": "DACH gets worse",
    "C": "Four SDRs get worse",
    "D": "More Enterprise, same rates",
    "E": "Every group drops the same",
    "F": "Small sample, no real change",
}

TRUTH = {
    "A": {"label": "Localized decline", "dimension": "channel", "categories": ["Outbound"] + SOURCES["Outbound"]},
    "B": {"label": "Localized decline", "dimension": "territory", "categories": ["DACH"]},
    "C": {"label": "Localized decline", "dimension": "sdr", "categories": WEAK_SDRS},
    "D": {"label": "Mix shift", "dimension": "segment", "categories": ["Enterprise"]},
    "E": {"label": "Systemic decline", "dimension": None, "categories": []},
    "F": {"label": "No meaningful change", "dimension": None, "categories": []},
}


#1
def _pick(rng, options, size, p=None):
    # Title: Draw one option per row
    # Explanation: A vectorized choice, so thousands of opportunities are drawn at once.
    return np.asarray(options, dtype=object)[rng.choice(len(options), size=size, p=p)]


#2
def simulate_two_quarters(scenario, seed, n_per_quarter=6000):
    # Title: Simulate a previous and a current quarter
    # Explanation: Same rules as the portfolio file, with one hidden change in the current quarter.
    if scenario == "F":
        n_per_quarter = 250
    rng = np.random.default_rng(seed)
    n = 2 * n_per_quarter
    is_current = np.repeat([0, 1], n_per_quarter)

    region_p = [0.32, 0.52, 0.16] if scenario == "B" else [0.48, 0.34, 0.18]
    region = _pick(rng, list(REGIONS), n, region_p)
    territory = np.empty(n, dtype=object)
    for name, options in REGIONS.items():
        rows = region == name
        weights = [0.12, 0.58, 0.15, 0.15] if scenario == "B" and name == "EMEA" else None
        territory[rows] = _pick(rng, options, rows.sum(), weights)

    if scenario == "D":
        segment = np.where(
            is_current == 1,
            _pick(rng, SEGMENTS, n, [0.30, 0.20, 0.50]),
            _pick(rng, SEGMENTS, n, [0.70, 0.18, 0.12]),
        )
    else:
        segment = _pick(rng, SEGMENTS, n, [0.52, 0.28, 0.20])

    channel = _pick(rng, CHANNELS, n, [0.34, 0.32, 0.18, 0.16])
    if scenario == "A":
        shifted = (is_current == 1) & (territory == "DACH")
        channel[shifted] = _pick(rng, CHANNELS, shifted.sum(), [0.18, 0.58, 0.12, 0.12])

    source = np.empty(n, dtype=object)
    for name, options in SOURCES.items():
        rows = channel == name
        source[rows] = _pick(rng, options, rows.sum())

    product = _pick(rng, PRODUCTS, n, [0.42, 0.33, 0.25])
    sdr = _pick(rng, SDRS, n)
    acv = np.empty(n)
    for name, (mean, sigma) in ACV_PARAMS.items():
        rows = segment == name
        acv[rows] = np.clip(rng.lognormal(mean, sigma, rows.sum()), 4_000, 250_000)

    sdr_effect = dict(zip(SDRS, rng.normal(0, 0.12, len(SDRS))))
    territories = [t for options in REGIONS.values() for t in options]
    territory_effect = dict(zip(territories, rng.normal(0, 0.08, len(territories))))

    logit = (
        -1.05
        + pd.Series(segment).map(SEGMENT_EFFECT).to_numpy()
        + pd.Series(channel).map(CHANNEL_EFFECT).to_numpy()
        + pd.Series(region).map(REGION_EFFECT).to_numpy()
        + pd.Series(product).map(PRODUCT_EFFECT).to_numpy()
        + pd.Series(territory).map(territory_effect).to_numpy()
        + pd.Series(sdr).map(sdr_effect).to_numpy()
        - 0.12 * np.log(acv / 18_000)
    )
    current = is_current == 1
    if scenario == "A":
        logit[current & (channel == "Outbound")] -= 0.88
    if scenario == "B":
        logit[current & (territory == "DACH")] -= 0.95
    if scenario == "C":
        logit[current & np.isin(sdr, WEAK_SDRS)] -= 1.15

    probability = 1 / (1 + np.exp(-logit))
    if scenario == "E":
        probability[current] = np.clip(probability[current] - 0.055, 0.02, 0.98)

    return pd.DataFrame(
        {
            "quarter": np.where(current, "2026-Q2", "2026-Q1"),
            "is_current": is_current,
            "converted": (rng.random(n) < probability).astype(int),
            "region": region,
            "territory": territory,
            "segment": segment,
            "channel": channel,
            "source": source,
            "product": product,
            "sdr": sdr,
            "acv": acv.round(2),
        }
    )
