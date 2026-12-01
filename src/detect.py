"""Harsh-brake detection on the (calibrated) longitudinal signal, plus evaluation.

Works on simulated data from simulate.py; results say nothing about real vehicles.
"""

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt

from calibrate import apply_calibration, calibrate

G = 9.81  # m/s²

# Per-class thresholds (g). Each sits between the typical normal-brake peak and
# the typical harsh-brake peak for that class in simulate.VEHICLES:
#   car   normal 0.15-0.25, harsh 0.45  -> 0.35 (midway)
#   van   normal 0.12-0.20, harsh 0.35  -> 0.28 (midway)
#   truck normal 0.08-0.15, harsh 0.25  -> 0.20 (midway)
# A single car-style 0.35 g threshold would sit at or above a van's and far
# above a truck's harsh braking, so those would go undetected.
THRESHOLDS_G = {"car": 0.35, "van": 0.28, "truck": 0.20}
FIXED_THRESHOLD_G = 0.35   # the "one size fits all" threshold for pipelines a and b
DETECT_LOWPASS_HZ = 2.0

PIPELINES = ("naive", "calibrated_fixed", "calibrated_per_class")


def lowpass_causal(x, cutoff_hz, fs, order=4):
    """4th-order Butterworth low-pass, run forward only (causal).

    A causal filter only uses the current and past samples, which is all a live
    device has. The price is lag: a low-pass filter is a weighted average of
    recent history, so its output responds late. A 4th-order 2 Hz Butterworth
    delays slow signals by roughly 0.1-0.2 s.

    calibrate.py could use sosfiltfilt (forward + backward pass) because it
    runs offline on the whole recording: the backward pass cancels the lag
    exactly, but it needs *future* samples, which a live detector doesn't have.
    """
    sos = butter(order, cutoff_hz, btype="low", fs=fs, output="sos")
    return sosfilt(sos, x)


def _find_runs(mask):
    """Return (starts, ends) of runs of True; ends are exclusive indices.

    Same trick as calibrate._long_runs: pad with False, np.diff of the ints is
    +1 where a run starts and -1 one sample after it ends.
    """
    padded = np.concatenate([[0], mask.astype(int), [0]])
    edges = np.diff(padded)
    return np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)


def detect_harsh_brakes(t, f_x, fs, threshold_g, min_duration_s=0.5, merge_gap_s=0.5):
    """Find harsh-braking episodes in a longitudinal specific-force signal.

    t, f_x : arrays (s, m/s²); braking makes f_x negative.
    Returns a DataFrame with start, end (s), duration_s and peak_decel_g (positive).
    """
    t = np.asarray(t)
    f_filt = lowpass_causal(np.asarray(f_x), DETECT_LOWPASS_HZ, fs)

    # Braking = deceleration = negative longitudinal force.
    below = f_filt < -threshold_g * G
    starts, ends = _find_runs(below)

    # Merge runs whose gap is shorter than merge_gap_s, so one brake that
    # wobbles around the threshold counts once.
    merged = []
    for s, e in zip(starts, ends):
        if merged and s - merged[-1][1] < merge_gap_s * fs:
            merged[-1][1] = e                     # extend the previous run
        else:
            merged.append([s, e])

    # Drop short runs. A pothole jolt lasts ~0.1 s, a real brake seconds.
    rows = []
    for s, e in merged:
        duration = (e - s) / fs
        if duration < min_duration_s:
            continue
        rows.append({
            "start": t[s],
            "end": t[e - 1],
            "duration_s": duration,
            "peak_decel_g": -f_filt[s:e].min() / G,
        })
    return pd.DataFrame(rows, columns=["start", "end", "duration_s", "peak_decel_g"])


def _overlaps(a_start, a_end, b_start, b_end, tol):
    """True if [a_start, a_end] and [b_start, b_end] overlap after widening b by tol."""
    return a_start <= b_end + tol and a_end >= b_start - tol


def evaluate(detected, events, potholes, tolerance_s=1.0):
    """Score detections against ground truth.

    detected : DataFrame from detect_harsh_brakes
    events   : truth events from make_trip (t_start, t_end, is_harsh)
    potholes : meta["potholes"], a list of {"t_start", "duration"} (or DataFrame)

    A detection is a TP if it overlaps a not-yet-matched harsh event (±tolerance);
    each truth event can be matched once. Anything else is an FP, labelled by
    what it overlaps: an already-matched harsh event ("duplicate"), a normal
    brake, a pothole, or nothing ("other"). Unmatched harsh events are FNs.
    """
    potholes = pd.DataFrame(potholes, columns=["t_start", "duration"])
    harsh = events[events.is_harsh]
    normal = events[~events.is_harsh]
    matched = set()          # index labels of harsh events already used
    rows = []

    for _, d in detected.iterrows():
        hit = [i for i, ev in harsh.iterrows()
               if _overlaps(d.start, d.end, ev.t_start, ev.t_end, tolerance_s)]
        free = [i for i in hit if i not in matched]
        if free:
            matched.add(free[0])
            label, cause = "TP", f"harsh event {free[0]}"
        else:
            label = "FP"
            if hit:
                cause = "duplicate"
            elif any(_overlaps(d.start, d.end, ev.t_start, ev.t_end, tolerance_s)
                     for _, ev in normal.iterrows()):
                cause = "normal brake"
            elif any(_overlaps(d.start, d.end, p.t_start, p.t_start + p.duration, tolerance_s)
                     for _, p in potholes.iterrows()):
                cause = "pothole"
            else:
                cause = "other"
        rows.append({**d.to_dict(), "label": label, "cause": cause})

    table = pd.DataFrame(rows, columns=[*detected.columns, "label", "cause"])
    tp = int((table.label == "TP").sum())
    fp = int((table.label == "FP").sum())
    fn = len(harsh) - len(matched)
    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        # With no detections precision is undefined (0/0); NaN says so honestly.
        "precision": tp / (tp + fp) if tp + fp else np.nan,
        "recall": tp / len(harsh) if len(harsh) else np.nan,
        "table": table,
    }


def run_pipeline(trip, pipeline):
    """Run one of the three detection pipelines on a make_trip() result.

    naive                : raw device ax, fixed 0.35 g, no calibration
    calibrated_fixed     : calibrate -> f_x, fixed 0.35 g
    calibrated_per_class : calibrate -> f_x, THRESHOLDS_G[vehicle_type]
    """
    imu, fs = trip["imu"], trip["meta"]["fs"]
    if pipeline == "naive":
        # Device x is *not* vehicle forward: it mixes in gravity (from pitch)
        # and lateral motion (from yaw). This is the baseline to beat.
        return detect_harsh_brakes(imu.t, imu.ax, fs, FIXED_THRESHOLD_G)

    R, _ = calibrate(imu, trip["gps"])
    veh = apply_calibration(imu, R)
    if pipeline == "calibrated_fixed":
        threshold = FIXED_THRESHOLD_G
    elif pipeline == "calibrated_per_class":
        threshold = THRESHOLDS_G[trip["meta"]["vehicle_type"]]
    else:
        raise ValueError(f"pipeline must be one of {PIPELINES}")
    return detect_harsh_brakes(veh.t, veh.f_x, fs, threshold)
