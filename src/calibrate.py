"""Estimate how a dashcam is mounted, using only its own IMU and GPS speed.

Works on simulated data from simulate.py; nothing here is validated on real vehicles.

Convention: the returned Rotation R maps device-frame vectors to vehicle-frame
vectors (x forward, y left, z up), i.e. f_vehicle = R.apply(f_device).
This matches simulate.py, where the true mounting R_true satisfies
f_device = R_true.inv().apply(f_vehicle).
"""

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

G = 9.81                 # m/s²
STATIONARY_SPEED = 0.5   # m/s, below this the vehicle counts as stopped
STATIONARY_MIN_S = 3.0   # s, a stop must last this long to be trusted
YAW_ACCEL_MIN_G = 0.05   # only use seconds where |GPS accel| exceeds this
YAW_LOWPASS_HZ = 1.0     # low-pass cutoff before 1 s binning


def lowpass(x, cutoff_hz, fs, order=4):
    """Zero-phase Butterworth low-pass filter along the first axis.

    butter(..., output="sos") designs the filter as second-order sections,
    which is numerically more stable than (b, a) coefficients.
    sosfiltfilt runs the filter forward then backward, so the phase shifts
    cancel and events stay at the right time. That needs the whole signal in
    advance, which is fine for offline analysis but not for a live detector.
    """
    sos = butter(order, cutoff_hz, btype="low", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=0)


def _long_runs(mask, n_min):
    """Keep only runs of consecutive True values that are at least n_min long.

    Trick: pad the mask with False at both ends and take np.diff of it as ints.
    +1 marks where a run starts, -1 marks one past where it ends.
    """
    padded = np.concatenate([[0], mask.astype(int), [0]])
    edges = np.diff(padded)
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    out = np.zeros_like(mask, dtype=bool)
    for s, e in zip(starts, ends):
        if e - s >= n_min:
            out[s:e] = True
    return out


def calibrate(imu, gps):
    """Estimate the device-to-vehicle rotation from IMU (device frame) + GPS speed.

    Step A (roll, pitch): when the vehicle is stopped, the accelerometer only
    feels gravity, so the average reading points "up". Rotate it onto +z.
    Step B (yaw): once level, speeding up / slowing down shows up in the
    horizontal plane along the vehicle's forward axis. Find that direction by
    regressing the two horizontal IMU axes on GPS acceleration.

    Returns
    -------
    R : scipy Rotation, device -> vehicle
    info : dict with psi_deg (heading correction), n_stationary (IMU samples
           used for gravity), n_seconds (GPS seconds used for yaw)
    """
    t = imu["t"].to_numpy()
    f_dev = imu[["ax", "ay", "az"]].to_numpy()
    fs = 1.0 / np.median(np.diff(t))

    # ---- Step A: gravity -> roll and pitch --------------------------------
    # np.interp linearly interpolates the 1 Hz GPS speed onto every IMU time.
    speed = np.interp(t, gps["t"].to_numpy(), gps["speed"].to_numpy())
    stationary = _long_runs(speed < STATIONARY_SPEED, int(STATIONARY_MIN_S * fs))
    if not stationary.any():
        raise ValueError("no stationary period of at least 3 s found")

    # Averaging thousands of samples cancels zero-mean noise and the 20 Hz
    # vibration, leaving gravity (+ small bias): the "up" direction.
    up_dev = f_dev[stationary].mean(axis=0)

    # align_vectors(a, b) returns the rotation C that best satisfies
    # a ≈ C.apply(b). With a single vector pair it gives the smallest rotation
    # that turns up_dev onto [0, 0, 1]. Rotation about z is left undetermined
    # (gravity says nothing about heading), so after R1 the frame is level
    # but still pointing in an unknown horizontal direction.
    R1, _ = Rotation.align_vectors([[0.0, 0.0, 1.0]], [up_dev])

    # ---- Step B: forward direction -> yaw ---------------------------------
    level = R1.apply(f_dev)                       # level frame, unknown heading
    horiz = lowpass(level[:, :2], YAW_LOWPASS_HZ, fs)

    # GPS acceleration over each second [t_k, t_k+1): (v_{k+1} - v_k) / dt.
    t_gps = gps["t"].to_numpy()
    v_gps = gps["speed"].to_numpy()
    a_gps = np.diff(v_gps) / np.diff(t_gps)

    # Average the horizontal IMU signal over the same 1 s windows so both
    # sides of the regression describe the same time span.
    # np.searchsorted finds the IMU index where each GPS time would be inserted.
    edges = np.searchsorted(t, t_gps)
    h = np.array([horiz[edges[k]:edges[k + 1]].mean(axis=0) for k in range(len(a_gps))])

    # Keep seconds where the speed is clearly changing. Constant-speed turns
    # have a_gps ≈ 0, so lateral (cornering) acceleration is excluded too.
    use = np.abs(a_gps) > YAW_ACCEL_MIN_G * G
    if use.sum() < 5:
        raise ValueError("too few seconds with speed changes to estimate yaw")

    # Physics: if forward lies at angle psi in the level frame, then while the
    # vehicle speeds up or slows down the horizontal IMU signal is
    #     h ≈ a_long * [cos(psi), sin(psi)]
    # so we fit h_x ≈ c * a_gps and h_y ≈ s * a_gps by least squares.
    # lstsq solves both columns at once: it finds the 1x2 row [c, s] that
    # minimises sum((a_gps * [c, s] - h)^2). Only the direction of (c, s)
    # matters, so atan2 gives the angle and ignores any scale error.
    #
    # Why not the other way round (a_gps ≈ c*h_x + s*h_y)? In these seconds
    # h_x and h_y move in lock-step (they are the same signal projected on two
    # axes), so that fit only pins down (c, s) along the signal direction; the
    # perpendicular part is set by noise and skews the angle by 10°+.
    # Regressing on the single, scalar a_gps is well-posed.
    coef, *_ = np.linalg.lstsq(a_gps[use, None], h[use], rcond=None)
    c, s = coef[0]
    psi = np.arctan2(s, c)

    # Rotating by -psi about z swings the forward direction onto +x.
    R2 = Rotation.from_euler("z", -psi)

    # Composition: (R2 * R1).apply(v) == R2.apply(R1.apply(v)),
    # i.e. first level the device (R1), then fix the heading (R2).
    R = R2 * R1

    info = {
        "psi_deg": float(np.degrees(psi)),
        "n_stationary": int(stationary.sum()),
        "n_seconds": int(use.sum()),
    }
    return R, info


def apply_calibration(imu, R):
    """Rotate device-frame IMU samples into the vehicle frame.

    Returns a DataFrame with t, f_x (longitudinal specific force, + = speeding
    up), f_y (lateral, + = left) and f_z (vertical, ≈ +9.81 m/s² on flat road).
    """
    f_veh = R.apply(imu[["ax", "ay", "az"]].to_numpy())
    return pd.DataFrame({"t": imu["t"].to_numpy(),
                         "f_x": f_veh[:, 0], "f_y": f_veh[:, 1], "f_z": f_veh[:, 2]})
