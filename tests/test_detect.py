"""Unit tests for detect_harsh_brakes on hand-made signals (no simulator needed)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from detect import G, THRESHOLDS_G, detect_harsh_brakes  # noqa: E402

FS = 100


def _quiet_signal(duration_s=10.0):
    """Time axis and an all-zero f_x (vehicle cruising, no acceleration)."""
    t = np.arange(0, duration_s, 1 / FS)
    return t, np.zeros_like(t)


def test_brake_detected_once():
    # 1.5 s at -0.4 g: harsher than the car threshold (0.35 g), long enough to count.
    t, f_x = _quiet_signal()
    f_x[(t >= 4.0) & (t < 5.5)] = -0.4 * G
    found = detect_harsh_brakes(t, f_x, FS, threshold_g=THRESHOLDS_G["car"])
    assert len(found) == 1
    assert found.start.iloc[0] == pytest.approx(4.0, abs=0.5)
    assert found.peak_decel_g.iloc[0] == pytest.approx(0.4, abs=0.05)


@pytest.mark.parametrize("vehicle", ["car", "van", "truck"])
def test_short_spike_not_detected(vehicle):
    # 0.1 s at -1 g, a pothole-like jolt. The 2 Hz filter shrinks it and the
    # 0.5 s minimum duration rejects what is left, even at the truck's low threshold.
    t, f_x = _quiet_signal()
    f_x[(t >= 4.0) & (t < 4.1)] = -1.0 * G
    found = detect_harsh_brakes(t, f_x, FS, threshold_g=THRESHOLDS_G[vehicle])
    assert len(found) == 0
