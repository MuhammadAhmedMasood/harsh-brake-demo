"""Simulated dashcam trip: IMU (100 Hz) + GPS speed (1 Hz) with labelled braking events.

Everything here is synthetic. Nothing in this file represents real-world measurements.

Conventions
-----------
* Units: m/s² and m/s internally (plots convert to g).
* Vehicle frame: x forward, y left, z up.
* An accelerometer measures *specific force* (acceleration minus gravity), so a
  perfectly level device at rest reads +9.81 m/s² on its up axis.
"""

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

G = 9.81          # m/s², one g
FS_IMU = 100      # Hz, accelerometer sample rate
FS_GPS = 1        # Hz, GPS speed sample rate

# Per-vehicle magnitudes, all in g.
#   normal: range for ordinary braking peaks
#   harsh:  typical harsh-braking peak
#   accel:  range for ordinary acceleration (speeding up)
#   vib:    engine vibration amplitude at 20 Hz
VEHICLES = {
    "car":   {"normal": (0.15, 0.25), "harsh": 0.45, "accel": (0.12, 0.18), "vib": 0.05},
    "van":   {"normal": (0.12, 0.20), "harsh": 0.35, "accel": (0.10, 0.15), "vib": 0.05},
    "truck": {"normal": (0.08, 0.15), "harsh": 0.25, "accel": (0.06, 0.10), "vib": 0.08},
}

# The route, as an ordered script of (kind, argument). Speeds are in m/s.
#   stationary  : stand still for `arg` seconds (used later for gravity calibration)
#   speed       : accelerate to `arg` m/s
#   brake_normal / brake_harsh : brake down to `arg` m/s (a labelled event)
#   stop        : stand still 10-15 s (random)
#   cruise      : constant speed; lengths are filled in so the trip hits duration_s
#   turn        : constant-speed turn; "optional" turns are kept with 50 % chance
# Totals: 5 normal brakes, 3 harsh brakes, 2 stops, 2-3 turns.
ROUTE = [
    ("stationary", 20.0),
    ("speed", 15.0),
    ("cruise", None),
    ("brake_normal", 10.0),
    ("cruise", None),
    ("turn", "always"),
    ("cruise", None),
    ("speed", 20.0),
    ("cruise", None),
    ("brake_harsh", 8.0),
    ("cruise", None),
    ("brake_normal", 0.0),
    ("stop", None),
    ("speed", 16.0),
    ("cruise", None),
    ("turn", "always"),
    ("cruise", None),
    ("brake_normal", 11.0),
    ("cruise", None),
    ("speed", 22.0),
    ("cruise", None),
    ("brake_harsh", 0.0),
    ("stop", None),
    ("speed", 14.0),
    ("cruise", None),
    ("brake_normal", 9.0),
    ("cruise", None),
    ("turn", "optional"),
    ("cruise", None),
    ("speed", 18.0),
    ("cruise", None),
    ("brake_harsh", 6.0),
    ("cruise", None),
    ("speed", 15.0),
    ("cruise", None),
    ("brake_normal", 10.0),
    ("cruise", None),
]

BRAKE_RAMP_S = 0.5     # smooth ramp into / out of each brake or acceleration
TURN_RAMP_S = 1.0      # smooth ramp into / out of each turn
MIN_CRUISE_S = 5.0     # every cruise lasts at least this long
N_POTHOLES = 6


def _smooth_pulse(peak, plateau_s, ramp_s, fs):
    """Trapezoid-like pulse: raised-cosine rise, flat top, raised-cosine fall.

    The rise is 0.5 * (1 - cos(pi * k / n)), which goes smoothly from 0 to 1 with
    zero slope at both ends, so there is no step change in acceleration (no
    infinite jerk). Sampling the cosine at mid-points (k + 0.5) makes the rise
    sum to exactly n/2, so the pulse area is peak * (plateau + ramp).
    """
    n_ramp = int(round(ramp_s * fs))
    n_flat = int(round(plateau_s * fs))
    k = np.arange(n_ramp)
    rise = 0.5 * (1 - np.cos(np.pi * (k + 0.5) / n_ramp))
    return peak * np.concatenate([rise, np.ones(n_flat), rise[::-1]])


def _speed_change(v_from, v_to, accel_mag, fs, ramp_s=BRAKE_RAMP_S):
    """Longitudinal acceleration samples that take the vehicle from v_from to v_to.

    Physics: speed change = integral of acceleration = pulse area.
    For our pulse, area = peak * (plateau + ramp), so
        plateau = |dv| / peak - ramp.
    Rounding to whole samples leaves a tiny area error, so we rescale the pulse
    to make sum(a) / fs equal dv exactly. That way integrated speed lands on
    v_to precisely (important for stops at exactly 0 m/s).
    """
    dv = v_to - v_from
    plateau_s = max(abs(dv) / accel_mag - ramp_s, 0.0)
    a = _smooth_pulse(np.sign(dv) * accel_mag, plateau_s, ramp_s, fs)
    a *= dv / (a.sum() / fs)
    return a


def _allocate_cruises(n_cruise, n_free, n_min, rng):
    """Split n_free spare samples randomly across n_cruise cruise segments.

    rng.dirichlet(ones) returns n random positive weights that sum to 1, a
    simple way to cut a fixed total into random-sized pieces. Each cruise gets
    n_min plus its share; the last cruise absorbs the rounding remainder so the
    total is exact.
    """
    weights = rng.dirichlet(np.ones(n_cruise))
    lengths = n_min + np.floor(weights * n_free).astype(int)
    lengths[-1] += n_free + n_cruise * n_min - lengths.sum()
    return lengths


def _add_potholes(f_veh, speed, events, fs, rng):
    """Add N_POTHOLES short vertical jolts to the vehicle-frame specific force.

    Physics of one pothole: the wheel drops into the hole (vertical force dips
    below 1 g), then hits the far edge (force jumps above 1 g). We model that as
    one full sine cycle, -A * sin(2*pi*k/n), lasting 0.05-0.1 s with A = 0.5-1.0 g.
    It is mostly along z with a little x/y, so after mounting rotation it shows
    up on every device axis.

    Potholes are only placed while moving (speed > 2 m/s), at least 1 s away
    from any braking event, and at least 2 s apart from each other.

    Returns the modified f_veh and a list of {"t_start", "duration"} dicts (s).
    """
    n = len(speed)
    allowed = speed > 2.0
    allowed[-fs:] = False                      # keep the last second clear
    for _, ev in events.iterrows():
        lo = max(int((ev.t_start - 1.0) * fs), 0)
        hi = int((ev.t_end + 1.0) * fs)
        allowed[lo:hi] = False

    potholes = []
    for _ in range(N_POTHOLES):
        i = rng.choice(np.flatnonzero(allowed))
        n_bump = int(round(rng.uniform(0.05, 0.10) * fs))
        amp = rng.uniform(0.5, 1.0) * G
        direction = np.array([rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), 1.0])
        shape = -np.sin(2 * np.pi * np.arange(n_bump) / n_bump)
        # np.outer turns (n_bump,) shape and (3,) direction into an (n_bump, 3) block
        f_veh[i:i + n_bump] += amp * np.outer(shape, direction)
        allowed[max(i - 2 * fs, 0):min(i + 2 * fs, n)] = False
        potholes.append({"t_start": i / fs, "duration": n_bump / fs})
    return f_veh, potholes


def make_trip(vehicle_type="car", roll_deg=0, pitch_deg=0, yaw_deg=0, duration_s=600, seed=0):
    """Simulate one dashcam trip and return IMU, GPS, ground truth and brake events.

    Parameters
    ----------
    vehicle_type : "car", "van" or "truck" (sets braking / vibration magnitudes)
    roll_deg, pitch_deg, yaw_deg : how the camera is mounted relative to the vehicle
    duration_s : total trip length in seconds
    seed : random seed; the same seed always gives the same trip

    Returns
    -------
    dict with keys imu, gps, truth, events, meta (see bottom of function).
    """
    if vehicle_type not in VEHICLES:
        raise ValueError(f"vehicle_type must be one of {list(VEHICLES)}")
    spec = VEHICLES[vehicle_type]
    rng = np.random.default_rng(seed)
    fs = FS_IMU

    # ---- 1. Build the route piece by piece -------------------------------------
    # Each piece holds a_long (m/s²) and yaw_rate (rad/s) arrays for its samples.
    # Cruise lengths are unknown until we know how much time is left, so they
    # are stored as None placeholders and filled in afterwards.
    pieces = []          # list of [a_long, yaw_rate] or None for cruise
    brake_info = []      # (piece index, is_harsh)
    v = 0.0              # current speed, m/s

    for kind, arg in ROUTE:
        if kind == "cruise":
            pieces.append(None)
            continue

        if kind == "stationary":
            a = np.zeros(int(arg * fs))
        elif kind == "stop":
            a = np.zeros(int(rng.uniform(10, 15) * fs))
        elif kind == "speed":
            a = _speed_change(v, arg, rng.uniform(*spec["accel"]) * G, fs)
            v = arg
        elif kind in ("brake_normal", "brake_harsh"):
            is_harsh = kind == "brake_harsh"
            if is_harsh:
                peak_g = spec["harsh"] * rng.uniform(1.0, 1.1)
            else:
                peak_g = rng.uniform(*spec["normal"])
            a = _speed_change(v, arg, peak_g * G, fs)
            brake_info.append((len(pieces), is_harsh))
            v = arg
        elif kind == "turn":
            if arg == "optional" and rng.random() < 0.5:
                continue
            # Constant-speed turn. Lateral (centripetal) accel a_lat = v * yaw_rate,
            # so pick a target a_lat and back out the yaw rate. Sign: + = left turn.
            lat_peak = rng.uniform(0.10, 0.25) * G
            turn_s = rng.uniform(8, 12)
            direction = rng.choice([-1.0, 1.0])
            yaw = _smooth_pulse(direction * lat_peak / v, turn_s - 2 * TURN_RAMP_S, TURN_RAMP_S, fs)
            pieces.append([np.zeros_like(yaw), yaw])
            continue

        pieces.append([a, np.zeros_like(a)])

    # ---- 2. Fill cruise lengths so the trip is exactly duration_s ---------------
    n_total = int(round(duration_s * fs))
    n_fixed = sum(len(p[0]) for p in pieces if p is not None)
    cruise_idx = [i for i, p in enumerate(pieces) if p is None]
    n_min = int(MIN_CRUISE_S * fs)
    n_free = n_total - n_fixed - len(cruise_idx) * n_min
    if n_free < 0:
        min_s = (n_fixed + len(cruise_idx) * n_min) / fs
        raise ValueError(f"duration_s too short for this route; need at least {min_s:.0f} s")
    for i, n in zip(cruise_idx, _allocate_cruises(len(cruise_idx), n_free, n_min, rng)):
        pieces[i] = [np.zeros(n), np.zeros(n)]

    # Start sample of every piece = running total of the lengths before it.
    lengths = np.array([len(p[0]) for p in pieces])
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])

    a_long = np.concatenate([p[0] for p in pieces])
    yaw_rate = np.concatenate([p[1] for p in pieces])
    t = np.arange(n_total) / fs

    # ---- 3. True vehicle-frame motion ------------------------------------------
    # Speed is the running integral of acceleration: v[i] = sum(a[0..i]) * dt.
    # Clip removes tiny negative float round-off at stops.
    speed = np.clip(np.cumsum(a_long) / fs, 0.0, None)
    a_lat = speed * yaw_rate                      # centripetal accel, + = left

    events = pd.DataFrame([
        {
            "t_start": starts[i] / fs,
            "t_end": (starts[i] + lengths[i]) / fs,
            # deceleration is reported as a positive number (m/s²)
            "peak_decel": -a_long[starts[i]:starts[i] + lengths[i]].min(),
            "is_harsh": is_harsh,
        }
        for i, is_harsh in brake_info
    ])

    # Specific force a perfectly mounted accelerometer would read, shape (N, 3).
    # z = +G because the accelerometer feels the road pushing up against gravity.
    f_veh = np.column_stack([a_long, a_lat, np.full(n_total, G)])
    f_veh, potholes = _add_potholes(f_veh, speed, events, fs, rng)

    # ---- 4. Mounting rotation ----------------------------------------------------
    # R describes the device's orientation in the vehicle frame: it maps a vector
    # written in device axes into vehicle axes. We have vehicle-frame vectors and
    # want device-frame readings, so we apply the inverse. "xyz" (lowercase) means
    # extrinsic rotations about the fixed x, then y, then z axes.
    R = Rotation.from_euler("xyz", [roll_deg, pitch_deg, yaw_deg], degrees=True)
    f_dev = R.inv().apply(f_veh)

    # ---- 5. Sensor imperfections (device frame) -------------------------------
    white = rng.normal(0.0, 0.02 * G, size=(n_total, 3))
    bias = rng.normal(0.0, 0.01 * G, size=3)           # constant per axis
    phase = rng.uniform(0, 2 * np.pi, size=3)          # different per axis
    # t[:, None] makes a column so it broadcasts against the 3 phases -> (N, 3)
    vib = spec["vib"] * G * np.sin(2 * np.pi * 20.0 * t[:, None] + phase)
    f_dev = f_dev + white + bias + vib

    # ---- 6. GPS speed at 1 Hz -----------------------------------------------------
    t_gps = np.arange(0, duration_s, 1 / FS_GPS)
    idx = np.round(t_gps * fs).astype(int)
    gps_speed = np.clip(speed[idx] + rng.normal(0.0, 0.2, size=len(idx)), 0.0, None)

    # ---- 7. Package -------------------------------------------------------------
    return {
        "imu": pd.DataFrame({"t": t, "ax": f_dev[:, 0], "ay": f_dev[:, 1], "az": f_dev[:, 2]}),
        "gps": pd.DataFrame({"t": t_gps, "speed": gps_speed}),
        "truth": pd.DataFrame({"t": t, "speed": speed, "a_long": a_long, "a_lat": a_lat}),
        "events": events,
        "meta": {
            "vehicle_type": vehicle_type,
            "roll_deg": roll_deg,
            "pitch_deg": pitch_deg,
            "yaw_deg": yaw_deg,
            "fs": fs,
            "potholes": potholes,
        },
    }
