"""Calibration should recover random simulated mountings to within 3 degrees."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

# src/ is not an installed package, so put it on the import path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from calibrate import calibrate  # noqa: E402
from simulate import make_trip   # noqa: E402

MAX_ERROR_DEG = 3.0


@pytest.mark.parametrize("seed", range(5))
def test_calibration_error_below_3_deg(seed):
    # Draw a random mounting from the same ranges as notebook 02.
    rng = np.random.default_rng(1000 + seed)
    roll, pitch, yaw = rng.uniform(-10, 10), rng.uniform(-15, 15), rng.uniform(-45, 45)
    vehicle = ["car", "van", "truck"][seed % 3]

    trip = make_trip(vehicle, roll_deg=roll, pitch_deg=pitch, yaw_deg=yaw, seed=seed)
    R_est, _ = calibrate(trip["imu"], trip["gps"])

    # R_est.inv() * R_true is the leftover rotation; identity if perfect.
    R_true = Rotation.from_euler("xyz", [roll, pitch, yaw], degrees=True)
    error_deg = np.degrees((R_est.inv() * R_true).magnitude())

    assert error_deg < MAX_ERROR_DEG, f"{vehicle} r={roll:.1f} p={pitch:.1f} y={yaw:.1f}: {error_deg:.2f}°"
