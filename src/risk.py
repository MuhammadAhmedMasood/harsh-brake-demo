"""From harsh-brake counts to a claim-frequency pricing signal.

Everything here is simulated and illustrative: the "true" claim model below is
invented for the demo and says nothing about real drivers or real insurers.

Units: exposure is measured in 10,000 km; claim rates are claims per 10,000 km;
harsh-brake rates are events per 100 km.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

# ---------------------------------------------------------------------------
# "True" world (the simulator's ground truth; the model never sees these)
# ---------------------------------------------------------------------------
VEHICLE_SHARES = {"car": 0.70, "van": 0.20, "truck": 0.10}
KM_MEDIAN = {"car": 12_000, "van": 20_000, "truck": 50_000}   # km per year
KM_SIGMA = 0.5                                                # lognormal spread
KM_CLIP = (2_000, 150_000)
EXPOSURE_UNIT_KM = 10_000                                     # 1 exposure = 10,000 km

HARSH_MEDIAN = 0.3       # true harsh brakes per 100 km, median driver
HARSH_SIGMA = 0.8
NIGHT_BETA = (2, 10)     # Beta(a, b): mean share of night driving = 2/12 ≈ 0.17

TRUE_BASE_RATE = 0.08            # claims per 10,000 km for a car, 0 harsh, 0 night
TRUE_HARSH_RELATIVITY = 1.8      # x1.8 claim rate per +1 harsh brake / 100 km
TRUE_NIGHT_COEF = 1.0            # log-rate per unit night share (all-night = x e)
TRUE_VEHICLE_RELATIVITY = {"car": 1.0, "van": 1.1, "truck": 1.2}

# Measurement models for the two detection pipelines (from tab 1 / notebook 03).
CALIBRATED_RECALL = 0.97
CALIBRATED_FALSE_PER_100KM = 0.02
NAIVE_RECALL_RANGE = (0.2, 1.0)        # per driver: depends on their mounting angle
NAIVE_FALSE_PER_100KM_RANGE = (0.0, 1.0)

HARSH_COLS = {"calibrated": "harsh_per_100km_calibrated", "naive": "harsh_per_100km_naive"}


def true_claim_rate(harsh_per_100km, night_share, vehicle_type):
    """True claims per 10,000 km (log-linear, like the GLM we will fit).

    Physics-free here: this is the invented 'real world'. Each term multiplies
    the rate: log(rate) = log(base) + log(1.8)*harsh + 1.0*night + log(vehicle).
    """
    vehicle_rel = pd.Series(vehicle_type).map(TRUE_VEHICLE_RELATIVITY).to_numpy()
    return np.exp(np.log(TRUE_BASE_RATE)
                  + np.log(TRUE_HARSH_RELATIVITY) * np.asarray(harsh_per_100km)
                  + TRUE_NIGHT_COEF * np.asarray(night_share)
                  + np.log(vehicle_rel))


def simulate_portfolio(n_drivers=20_000, seed=0):
    """One row per driver: exposure, true risk, claims, and two observed harsh rates.

    Lognormal with median m and spread sigma: rng.lognormal(mean=log(m), sigma)
    (the median of a lognormal is exp(mean)). Poisson draws turn a rate times
    an amount of driving into a whole-number count.
    """
    rng = np.random.default_rng(seed)
    n = n_drivers

    vehicle = rng.choice(list(VEHICLE_SHARES), size=n, p=list(VEHICLE_SHARES.values()))
    km_median = pd.Series(vehicle).map(KM_MEDIAN).to_numpy()
    annual_km = np.clip(rng.lognormal(np.log(km_median), KM_SIGMA), *KM_CLIP)
    exposure = annual_km / EXPOSURE_UNIT_KM

    true_harsh = rng.lognormal(np.log(HARSH_MEDIAN), HARSH_SIGMA, size=n)
    night_share = rng.beta(*NIGHT_BETA, size=n)
    true_rate = true_claim_rate(true_harsh, night_share, vehicle)

    claims = rng.poisson(exposure * true_rate)
    hundreds_km = annual_km / 100
    true_events = rng.poisson(true_harsh * hundreds_km)

    # Calibrated pipeline: keeps each real event with prob 0.97 (binomial
    # thinning) and adds a few false alarms (Poisson per 100 km).
    calib_events = (rng.binomial(true_events, CALIBRATED_RECALL)
                    + rng.poisson(CALIBRATED_FALSE_PER_100KM * hundreds_km))

    # Naive pipeline: each driver's camera angle gives them their own recall
    # and false-alarm rate, drawn independently of how risky they are.
    naive_recall = rng.uniform(*NAIVE_RECALL_RANGE, size=n)
    naive_false = rng.uniform(*NAIVE_FALSE_PER_100KM_RANGE, size=n)
    naive_events = (rng.binomial(true_events, naive_recall)
                    + rng.poisson(naive_false * hundreds_km))

    return pd.DataFrame({
        "driver_id": np.arange(n),
        "vehicle_type": vehicle,
        "annual_km": annual_km,
        "exposure": exposure,
        "night_share": night_share,
        "true_harsh_per_100km": true_harsh,
        "true_rate": true_rate,
        "claims": claims,
        "true_events": true_events,
        "calibrated_events": calib_events,
        "naive_events": naive_events,
        "harsh_per_100km_calibrated": calib_events / hundreds_km,
        "harsh_per_100km_naive": naive_events / hundreds_km,
    })


def fit_frequency_model(df, harsh_col, seed=0):
    """Poisson GLM for claim frequency on a 70 % training split.

    Returns a dict: model, train, test, relativities, dispersion.

    log(E[claims]) = log(exposure) + b0 + b1*harsh + b2*night + b_vehicle
    The log(exposure) "offset" has its coefficient fixed at 1, so the other
    terms model claims *per 10,000 km*; a driver who drives twice as far is
    expected to have twice the claims at the same rate.
    """
    # A separate random stream for the split. With plain default_rng(seed),
    # seed=0 here would replay the exact uniforms simulate_portfolio(seed=0)
    # used to pick vehicle types (car if u < 0.7), so "train" would be every
    # car and nothing else. Seeding with [seed, 1] gives an independent stream.
    rng = np.random.default_rng([seed, 1])
    is_train = rng.random(len(df)) < 0.7          # split by driver (one row each)
    train, test = df[is_train].copy(), df[~is_train].copy()

    # C(vehicle_type, Treatment("car")) = dummy variables for van and truck,
    # with car as the baseline (relativity 1.0).
    formula = f'claims ~ {harsh_col} + night_share + C(vehicle_type, Treatment("car"))'
    model = smf.glm(formula, data=train, family=sm.families.Poisson(),
                    offset=np.log(train["exposure"])).fit()

    # exp(coef) turns additive log-effects into multiplicative relativities.
    ci = np.exp(model.conf_int())
    relativities = pd.DataFrame({
        "relativity": np.exp(model.params),
        "ci_low": ci[0],
        "ci_high": ci[1],
        "p_value": model.pvalues,
    })
    relativities.index = [_pretty_term(t, harsh_col) for t in relativities.index]

    # Pearson chi2 / residual df ≈ 1 when the Poisson variance assumption holds;
    # well above 1 means overdispersion (standard errors too optimistic).
    dispersion = model.pearson_chi2 / model.df_resid
    return {"model": model, "train": train, "test": test,
            "relativities": relativities, "dispersion": dispersion}


def _pretty_term(term, harsh_col):
    """Readable names for the GLM's coefficient labels."""
    if term == "Intercept":
        return "base rate (car, 0 harsh, 0 night)"
    if term == harsh_col:
        return "harsh brakes (per +1 / 100 km)"
    if term == "night_share":
        return "night share (0 → 1)"
    if "T." in term:                                  # e.g. C(...)[T.van]
        return "vehicle: " + term.split("T.")[1].rstrip("]")
    return term


def predict_rate(model, df):
    """Predicted claims per 10,000 km: the model with the offset set to 0 (= 1 unit)."""
    return np.asarray(model.predict(df, offset=np.zeros(len(df))))


def rate_from_relativities(relativities, harsh_per_100km, night_share, vehicle_type):
    """Claims per 10,000 km computed straight from the relativity table.

    A log-link GLM is multiplicative, so the price is a product of factors:
        rate = base × harsh_rel^harsh × night_rel^night × vehicle_rel
    (a continuous variable's relativity is "per +1 unit", hence the power).
    Gives exactly what model.predict gives, but needs only a small table,
    which is easy to cache, show and explain.
    """
    rel = relativities["relativity"]
    vehicle_rel = 1.0 if vehicle_type == "car" else rel[f"vehicle: {vehicle_type}"]
    return (rel["base rate (car, 0 harsh, 0 night)"]
            * rel["harsh brakes (per +1 / 100 km)"] ** harsh_per_100km
            * rel["night share (0 → 1)"] ** night_share
            * vehicle_rel)


def gini(rate, exposure, claims):
    """Exposure-weighted Gini of the ordered Lorenz curve.

    Sort drivers from lowest to highest predicted rate. Walk along them adding
    up exposure (x) and claims (y), each as a share of the total. A useless
    model gives y = x (Gini 0); a model that ranks risk well keeps y low until
    the riskiest drivers at the end, so the curve sags below the diagonal.
    Gini = 1 - 2 * area under the curve; np.trapezoid integrates it.
    """
    order = np.argsort(rate, kind="stable")
    x = np.concatenate([[0], np.cumsum(np.asarray(exposure)[order])])
    y = np.concatenate([[0], np.cumsum(np.asarray(claims)[order])])
    x, y = x / x[-1], y / y[-1]
    return 1 - 2 * np.trapezoid(y, x)


def evaluate(model, test, harsh_col):
    """Holdout performance: decile table, Gini vs oracle, top-decile lift.

    harsh_col is not needed for prediction (the model's formula already names
    it); it is kept in the signature so results say which measurement was used.
    """
    test = test.copy()
    test["pred_rate"] = predict_rate(model, test)
    test["pred_claims"] = test["pred_rate"] * test["exposure"]

    # 10 equal-count groups by predicted rate. rank(method="first") breaks ties
    # so qcut can always make exactly 10 groups.
    test["decile"] = pd.qcut(test["pred_rate"].rank(method="first"), 10, labels=range(1, 11))
    g = test.groupby("decile", observed=True)
    deciles = pd.DataFrame({
        "drivers": g.size(),
        "exposure": g["exposure"].sum(),
        "actual_freq": g["claims"].sum() / g["exposure"].sum(),
        "predicted_freq": g["pred_claims"].sum() / g["exposure"].sum(),
    })
    deciles["A/E"] = deciles["actual_freq"] / deciles["predicted_freq"]

    overall_freq = test["claims"].sum() / test["exposure"].sum()
    return {
        "harsh_col": harsh_col,
        "pred_rate": test["pred_rate"],
        "deciles": deciles,
        "gini": gini(test["pred_rate"], test["exposure"], test["claims"]),
        # Same holdout, ranked by the TRUE rate: the best any model could do.
        "oracle_gini": gini(test["true_rate"], test["exposure"], test["claims"]),
        "top_decile_lift": deciles["actual_freq"].iloc[-1] / overall_freq,
    }


def risk_score(rate, reference_rates):
    """0-100 score, 100 = safest: 100 * (1 - percentile rank among reference_rates).

    np.searchsorted on the sorted reference finds how many reference rates sit
    below (side="left") and at-or-below (side="right") each rate; averaging
    the two handles ties fairly (the "mid-rank").
    """
    ref = np.sort(np.asarray(reference_rates))
    below = np.searchsorted(ref, rate, side="left")
    at_or_below = np.searchsorted(ref, rate, side="right")
    pct_rank = (below + at_or_below) / 2 / len(ref)
    return 100 * (1 - pct_rank)
