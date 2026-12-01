"""Streamlit demo: harsh-brake detection on simulated dashcam data.

Run locally:  streamlit run app.py
All data is simulated; nothing shown here is a real-world result.
"""

import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.spatial.transform import Rotation

# src/ is not an installed package, so add it to the import path.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from calibrate import apply_calibration, calibrate  # noqa: E402
from detect import (  # noqa: E402
    DETECT_LOWPASS_HZ,
    FIXED_THRESHOLD_G,
    THRESHOLDS_G,
    detect_harsh_brakes,
    evaluate,
    lowpass_causal,
)
from risk import (  # noqa: E402
    HARSH_COLS,
    TRUE_HARSH_RELATIVITY,
    fit_frequency_model,
    predict_rate,
    rate_from_relativities,
    risk_score,
    simulate_portfolio,
)
# detect.py also has an evaluate(), used by tab 1, so give this one its own name.
from risk import evaluate as evaluate_risk  # noqa: E402
from simulate import G, make_trip  # noqa: E402

GITHUB_URL = "https://github.com/MuhammadAhmedMasood/harsh-brake-demo"
DISPLAY_FS = 10  # Hz, plotting only

COLORS = {
    "naive": "#6f6e69",
    "signal": "#2a78d6",
    "missed": "#d03b3b",
    "harsh": "#eb6834",
    "pothole": "#1baf7a",
    "detected": "#0b0b0b",
    "threshold": "#52514e",
}


# ---------------------------------------------------------------------------
# Computation (cached)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Simulating, calibrating and detecting…")
def run_demo(vehicle_type, roll_deg, pitch_deg, yaw_deg, seed):
    """Simulate one trip, calibrate it, run both detectors, and score them.

    st.cache_data stores the return value keyed by the arguments. Streamlit
    re-runs this whole script on every widget change, but if the arguments
    match an earlier call, the stored result comes back instantly instead of
    recomputing. The return value must be picklable data (DataFrames, numbers,
    dicts), so we return only what the page needs.
    """
    trip = make_trip(vehicle_type, roll_deg, pitch_deg, yaw_deg, seed=seed)
    imu, gps, events = trip["imu"], trip["gps"], trip["events"]
    potholes, fs = trip["meta"]["potholes"], trip["meta"]["fs"]

    # Calibration: estimate the mounting, then score it against the truth.
    R_est, _ = calibrate(imu, gps)
    R_true = Rotation.from_euler("xyz", [roll_deg, pitch_deg, yaw_deg], degrees=True)
    calib_error_deg = float(np.degrees((R_est.inv() * R_true).magnitude()))
    veh = apply_calibration(imu, R_est)

    # Both detectors run on the full 100 Hz signals.
    class_threshold = THRESHOLDS_G[vehicle_type]
    naive_det = detect_harsh_brakes(imu.t, imu.ax, fs, FIXED_THRESHOLD_G)
    calib_det = detect_harsh_brakes(veh.t, veh.f_x, fs, class_threshold)
    naive_eval = evaluate(naive_det, events, potholes)
    calib_eval = evaluate(calib_det, events, potholes)

    # Display copies: filter at 100 Hz first (same causal filter the detector
    # uses), THEN keep every 10th sample. Downsampling only makes the browser
    # plot lighter; it does not affect detection, which already ran above.
    step = fs // DISPLAY_FS
    t_disp = imu.t.to_numpy()[::step]
    naive_disp = lowpass_causal(imu.ax.to_numpy(), DETECT_LOWPASS_HZ, fs)[::step] / G
    calib_disp = lowpass_causal(veh.f_x.to_numpy(), DETECT_LOWPASS_HZ, fs)[::step] / G

    pothole_fp = int((calib_eval["table"].cause == "pothole").sum())

    # Harsh events the naive pipeline missed. evaluate() records each match in
    # the "cause" column as "harsh event <index>", so collect those indices and
    # keep the harsh events that never appear. This reuses evaluate's own
    # matching rule instead of re-implementing it here.
    naive_tab = naive_eval["table"]
    caught = {int(c.split()[-1]) for c in naive_tab.cause[naive_tab.label == "TP"]}
    harsh_events = events[events.is_harsh]
    naive_missed = harsh_events[~harsh_events.index.isin(caught)]
    return {
        "calib_error_deg": calib_error_deg,
        "n_harsh": int(events.is_harsh.sum()),
        "naive_tp": naive_eval["TP"],
        "naive_fp": naive_eval["FP"],
        "calib_tp": calib_eval["TP"],
        "calib_fp": calib_eval["FP"],
        "n_potholes": len(potholes),
        "potholes_rejected": len(potholes) - pothole_fp,
        "class_threshold": class_threshold,
        "t": t_disp,
        "naive": naive_disp,
        "calib": calib_disp,
        "naive_det": naive_det,
        "calib_det": calib_det,
        "harsh_events": harsh_events,
        "naive_missed": naive_missed,
        "pothole_t": [p["t_start"] for p in potholes],
    }


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
def make_figure(res):
    """Two stacked panels (naive on top, calibrated below) sharing the time axis."""
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
        subplot_titles=(
            f"Naive: raw camera axis, one {FIXED_THRESHOLD_G} g threshold",
            "Calibrated + vehicle-specific threshold",
        ),
    )
    # (row, signal, threshold, detections, missed events to flag, trace name, colour, y label)
    no_missed = res["harsh_events"].iloc[0:0]   # empty: the calibrated panel shows no "missed" marks
    panels = [
        (1, res["naive"], FIXED_THRESHOLD_G, res["naive_det"], res["naive_missed"],
         "raw device ax (2 Hz)", COLORS["naive"], "raw camera x-axis (g)"),
        (2, res["calib"], res["class_threshold"], res["calib_det"], no_missed,
         "calibrated f_x (2 Hz)", COLORS["signal"], "longitudinal accel (g)"),
    ]
    t = res["t"]

    def below_signal(signal, t0, t1, gap=0.07):
        """y just under the lowest point of the signal between t0 and t1."""
        window = (t >= t0) & (t <= t1)
        return signal[window].min() - gap

    for row, signal, threshold, det, missed, name, color, ylabel in panels:
        # Potholes go in a band under everything else so they never cover the signal.
        y_pot = min(signal.min(), -threshold) - 0.17

        for _, ev in res["harsh_events"].iterrows():
            fig.add_vrect(x0=ev.t_start, x1=ev.t_end, fillcolor=COLORS["harsh"],
                          opacity=0.2, line_width=0, row=row, col=1)

        fig.add_trace(go.Scatter(x=t, y=signal, mode="lines", name=name,
                                 hovertemplate="%{y:.2f} g",
                                 line=dict(color=color, width=1.5)), row=row, col=1)
        fig.add_hline(y=-threshold, line_dash="dash", line_color=COLORS["threshold"], line_width=1,
                      annotation_text=f"−{threshold} g", annotation_position="bottom right",
                      row=row, col=1)

        # One large marker per detection, centred in time, just under that brake's dip.
        fig.add_trace(go.Scatter(
            x=[(d.start + d.end) / 2 for _, d in det.iterrows()],
            y=[below_signal(signal, d.start, d.end) for _, d in det.iterrows()],
            mode="markers", name="detected harsh brake", showlegend=False,
            hoverinfo="skip",
            marker=dict(symbol="triangle-up", size=15, color=COLORS["detected"],
                        line=dict(color="white", width=1.5)),
        ), row=row, col=1)

        # Red X under each true harsh brake this pipeline missed (naive panel only).
        fig.add_trace(go.Scatter(
            x=[(ev.t_start + ev.t_end) / 2 for _, ev in missed.iterrows()],
            y=[below_signal(signal, ev.t_start, ev.t_end) for _, ev in missed.iterrows()],
            mode="markers", name="missed harsh brake", showlegend=False,
            hoverinfo="skip",
            marker=dict(symbol="x", size=15, color=COLORS["missed"],
                        line=dict(color="white", width=1)),
        ), row=row, col=1)

        fig.add_trace(go.Scatter(x=res["pothole_t"], y=[y_pot] * len(res["pothole_t"]),
                                 mode="markers", name="pothole", hoverinfo="skip",
                                 marker=dict(symbol="triangle-up", size=8, color=COLORS["pothole"]),
                                 showlegend=False), row=row, col=1)

        fig.update_yaxes(title_text=ylabel, row=row, col=1)

    # Legend-only stand-ins (x=[None] draws nothing). Shaded rectangles never get a
    # legend entry, and a marker trace with no points would drop out of the legend,
    # so these entries are added once, independent of the data.
    legend_items = [
        ("true harsh brake", dict(mode="markers", marker=dict(symbol="square", size=12,
                                                              color=COLORS["harsh"], opacity=0.35))),
        ("detected harsh brake", dict(mode="markers", marker=dict(symbol="triangle-up", size=13,
                                                                  color=COLORS["detected"]))),
        ("missed harsh brake", dict(mode="markers", marker=dict(symbol="x", size=13,
                                                                color=COLORS["missed"]))),
        ("pothole", dict(mode="markers", marker=dict(symbol="triangle-up", size=8,
                                                     color=COLORS["pothole"]))),
    ]
    for name, style in legend_items:
        fig.add_trace(go.Scatter(x=[None], y=[None], name=name, **style))

    fig.update_yaxes(gridcolor="#e4e3df", zeroline=False)
    fig.update_xaxes(gridcolor="#e4e3df")
    fig.update_xaxes(title_text="time (s)", row=2, col=1)
    fig.update_layout(template="plotly_white", height=620, margin=dict(l=10, r=10, t=60, b=10),
                      legend=dict(orientation="h", y=1.1, x=0), hovermode="x unified",
                      hoverlabel=dict(namelength=-1))
    # Tooltip formatting: time to 0.1 s; full trace names (namelength=-1 = never
    # truncate); signal values in g. Marker traces use hoverinfo="skip": in
    # unified hover they would otherwise report the nearest marker even when it
    # is far away, and their y value is only a drawing position.
    fig.update_xaxes(hoverformat=".1f")
    return fig


# ---------------------------------------------------------------------------
# Risk score tab: computation (cached) and lift chart
# ---------------------------------------------------------------------------
HARSH_TERM = "harsh brakes (per +1 / 100 km)"


@st.cache_data(show_spinner="Simulating 20,000 drivers…")
def load_portfolio():
    """The simulated portfolio, built once per server and reused by every rerun."""
    return simulate_portfolio(n_drivers=20_000, seed=0)


@st.cache_data(show_spinner="Fitting the claim-frequency model…")
def run_risk(pipeline):
    """Fit and evaluate the frequency GLM on one pipeline's harsh-brake counts.

    pipeline is "calibrated" or "naive" (the keys of risk.HARSH_COLS), so the
    cache holds two results. The fitted statsmodels object is not returned:
    cache_data stores results by pickling them, and formula-based models don't
    pickle reliably. Everything the page needs is plain tables and numbers;
    pricing a new driver only needs the relativity table.
    """
    df = load_portfolio()
    col = HARSH_COLS[pipeline]
    fit = fit_frequency_model(df, col, seed=0)
    ev = evaluate_risk(fit["model"], fit["test"], col)

    # Every driver's predicted rate: the reference for the 0-100 score and for
    # "relativity vs portfolio average" (exposure-weighted, i.e. total expected
    # claims / total exposure).
    all_rates = predict_rate(fit["model"], df)
    avg_rate = float((all_rates * df["exposure"]).sum() / df["exposure"].sum())
    return {
        "relativities": fit["relativities"],
        "dispersion": float(fit["dispersion"]),
        "deciles": ev["deciles"],
        "gini": float(ev["gini"]),
        "oracle_gini": float(ev["oracle_gini"]),
        "top_decile_lift": float(ev["top_decile_lift"]),
        "reference_rates": all_rates,
        "avg_rate": avg_rate,
    }


def make_lift_figure(deciles, bar_color, y_max):
    """Bars = actual claims per 10,000 km per decile; markers = model prediction.

    y_max is shared by both pipelines so switching between them shows the bars
    really changing, rather than the axis silently rescaling.
    """
    x = deciles.index.astype(int)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=x, y=deciles["actual_freq"], name="actual", marker_color=bar_color,
                         hovertemplate="decile %{x}: %{y:.3f} actual<extra></extra>"))
    fig.add_trace(go.Scatter(x=x, y=deciles["predicted_freq"], name="predicted", mode="markers",
                             marker=dict(size=11, color=COLORS["detected"],
                                         line=dict(color="white", width=1.5)),
                             hovertemplate="decile %{x}: %{y:.3f} predicted<extra></extra>"))
    fig.update_xaxes(title_text="predicted-risk decile (1 = safest)", tickmode="linear", dtick=1,
                     gridcolor="#e4e3df")
    fig.update_yaxes(title_text="claims per 10,000 km", gridcolor="#e4e3df", range=[0, y_max])
    fig.update_layout(template="plotly_white", height=360, margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=1.1, x=0), bargap=0.15)
    return fig


def relativity_display(relativities):
    """Relativity table rounded for reading; tiny p-values shown as '<0.001'."""
    out = relativities.round(3)
    out["p_value"] = [("<0.001" if p < 0.001 else f"{p:.3f}") for p in relativities["p_value"]]
    return out


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Harsh-brake detection prototype", layout="wide")
st.title("Harsh-brake detection that works however the camera is mounted")
st.caption("Prototype on simulated dashcam data (accelerometer + 1 Hz GPS). Not real-world results.")

tab_brake, tab_risk = st.tabs(["Harsh braking", "Risk score"])

with tab_brake:
    # Widgets return their current value; changing any of them re-runs the script.
    c1, c2, c3, c4, c5 = st.columns(5)
    vehicle = c1.selectbox("Vehicle type", ["car", "van", "truck"], index=1)
    roll = c2.slider("Roll (°)", -15, 15, 5)
    pitch = c3.slider("Pitch (°)", -20, 20, -10)
    yaw = c4.slider("Yaw (°)", -60, 60, 30)
    seed = c5.number_input("Trip seed", min_value=0, value=0, step=1)

    res = run_demo(vehicle, roll, pitch, yaw, int(seed))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Calibration error", f"{res['calib_error_deg']:.1f}°")
    m2.metric("Harsh brakes caught",
              f"{res['naive_tp']}/{res['n_harsh']} → {res['calib_tp']}/{res['n_harsh']}",
              help="naive → calibrated")
    m3.metric("False alarms (naive → calibrated)", f"{res['naive_fp']} → {res['calib_fp']}")
    m4.metric("Potholes rejected", f"{res['potholes_rejected']}/{res['n_potholes']}")

    st.caption("Drag pitch or yaw: the naive panel misses or invents harsh brakes; the calibrated one doesn't.")
    # Hide Plotly's hover toolbar: it covers the legend while screen-sharing.
    # Click-drag still zooms and double-click still resets the view.
    st.plotly_chart(make_figure(res), config={"displayModeBar": False})

    with st.expander("How it works"):
        st.markdown(
            "- **Simulate**: a 10-minute trip at 100 Hz with 5 normal and 3 harsh brakes, turns, stops, "
            "engine vibration, sensor noise and potholes, seen through a camera mounted at the angles above.\n"
            "- **Calibrate with gravity + GPS**: during stops the accelerometer only feels gravity, which fixes "
            "roll and pitch; when GPS speed changes, the direction the IMU feels it in fixes yaw.\n"
            "- **Detect with threshold + minimum duration**: low-pass the forward signal at 2 Hz, flag "
            "deceleration beyond the vehicle-class threshold, and keep only episodes lasting ≥ 0.5 s, "
            "which rejects short pothole jolts.\n"
            "- **Limitations**: flat roads only (hills add gravity to the forward axis); real GPS lags and drops "
            "out; real vibration is broadband, not one 20 Hz tone; mounts can shift during a trip; and real "
            "labels would need video review rather than simulator ground truth."
        )

with tab_risk:
    st.caption("Simulated 20,000-driver portfolio. Illustrative only.")

    # key= gives each widget a unique identity; tab 1 has a "Vehicle type"
    # selectbox too, and two identical widgets on one page would clash.
    choice = st.radio("Harsh-brake counts from", ["Calibrated pipeline", "Naive pipeline"],
                      horizontal=True, key="risk_pipeline")
    pipeline = "calibrated" if choice.startswith("Calibrated") else "naive"
    rr = run_risk(pipeline)
    harsh_rel = rr["relativities"].loc[HARSH_TERM, "relativity"]

    m1, m2, m3 = st.columns(3)
    # delta_color/delta_arrow "off" turn the delta into a plain grey note.
    m1.metric("Holdout Gini", f"{rr['gini']:.3f}", delta=f"oracle {rr['oracle_gini']:.3f}",
              delta_color="off", delta_arrow="off",
              help="How well the model ranks drivers on unseen data (0 = random). "
                   "Oracle = ranking by the true simulated rate, the best possible.")
    m2.metric("Top-decile lift", f"{rr['top_decile_lift']:.2f}×",
              help="Claim frequency of the riskiest 10 % of drivers vs the holdout average.")
    m3.metric("Harsh-brake relativity", f"×{harsh_rel:.2f}",
              delta=f"true ×{TRUE_HARSH_RELATIVITY}" if pipeline == "calibrated" else None,
              delta_color="off", delta_arrow="off",
              help="Claim-rate multiplier per +1 harsh brake per 100 km.")
    if pipeline == "naive":
        st.caption("Naive counts are on a different scale (missed + invented brakes), "
                   "so compare Gini and lift, not the relativity.")

    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Holdout lift chart** (claims per 10,000 km by predicted-risk decile)")
        bar_color = COLORS["signal"] if pipeline == "calibrated" else COLORS["naive"]
        # Same y-axis for both pipelines: the tallest bar or marker in either, plus 10 % headroom.
        y_max = 1.1 * max(run_risk(p)["deciles"][["actual_freq", "predicted_freq"]].to_numpy().max()
                          for p in HARSH_COLS)
        st.plotly_chart(make_lift_figure(rr["deciles"], bar_color, y_max),
                        config={"displayModeBar": False})
        st.caption("Switch to Naive: the lift flattens and Gini drops. "
                   "Noisy measurements weaken the price signal.")
    with right:
        st.markdown("**Relativities** (exp of GLM coefficients, 95 % CI)")
        st.dataframe(relativity_display(rr["relativities"]))
        st.caption(f"Dispersion (Pearson χ² / df): {rr['dispersion']:.2f}. Near 1 means the Poisson "
                   "assumption holds.")

    # Scoring always uses the calibrated model, whatever the radio says.
    with st.container(border=True):
        st.markdown("**Score a driver** (calibrated model)")
        calib = run_risk("calibrated")
        s1, s2, s3, s4 = st.columns(4)
        harsh_in = s1.slider("Harsh brakes per 100 km", 0.0, 2.0, 0.3, 0.05, key="risk_harsh")
        night_in = s2.slider("Night share", 0.0, 0.5, 0.15, 0.01, key="risk_night")
        vehicle_in = s3.selectbox("Vehicle", ["car", "van", "truck"], key="risk_vehicle")
        km_in = s4.slider("Annual km", 2_000, 100_000, 15_000, 1_000, key="risk_km")

        # rate per 10,000 km = product of relativities; claims scale with distance.
        rate = rate_from_relativities(calib["relativities"], harsh_in, night_in, vehicle_in)
        expected_claims = rate * km_in / 10_000
        score = float(risk_score(rate, calib["reference_rates"]))

        o1, o2, o3 = st.columns(3)
        o1.metric("Expected claims per year", f"{expected_claims:.3f}")
        o2.metric("Rate vs portfolio average", f"{rate / calib['avg_rate']:.2f}×",
                  help="Claims per km relative to the average driver in the portfolio.")
        o3.metric("Score (100 = safest)", f"{score:.0f}")
        st.caption("Score reflects how you drive (rate per km). "
                   "Price reflects how you drive × how much you drive.")

st.divider()
st.markdown(f"Source code: [{GITHUB_URL}]({GITHUB_URL})")
