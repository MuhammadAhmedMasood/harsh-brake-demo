# Harsh-brake demo

Detecting harsh braking from a dashcam IMU that is mounted at any angle, and using it as a claim-frequency rating factor.

**Live demo:** https://harsh-brake.dizzlerai.com

> **All data is simulated. No real-world results.** Every number below describes the simulator, not real vehicles or drivers.

## Problem

Dashcams are stuck to the windscreen at whatever angle the driver chooses, so the camera's x-axis is not the car's
forward axis:

- **Pitch** tips the camera, so part of gravity (about sin(pitch) × 1 g) leaks into the "forward" reading.
  A 10° tilt adds about 0.17 g, which is half the gap between a normal brake and a harsh one.
- **Yaw** turns the camera, so the camera's x-axis picks up only about cos(yaw) of the braking signal, plus some cornering.

A fixed threshold on the raw axis therefore **misses** harsh brakes or **invents** them. Since harsh-brake counts
feed into risk pricing, these errors turn into wrong prices.

## Approach

1. **Simulate** (`src/simulate.py`): a 10-minute trip for a car, van or truck. It has normal and harsh brakes,
   stops and turns, potholes, noise, sensor bias and 20 Hz vibration. The camera mounting is any roll, pitch or yaw.
   GPS speed is recorded at 1 Hz.
2. **Calibrate** (`src/calibrate.py`):
   - Up comes from gravity: the accelerometer reading averaged over the stops, rotated onto +z with `align_vectors`.
   - Heading comes from GPS: the horizontal axes are regressed on the speed change GPS sees.
   - The two are composed into one rotation, `R = R2 · R1`.
3. **Detect** (`src/detect.py`):
   - A causal 2 Hz low-pass filter, as a live device would run it.
   - A threshold per vehicle class: car 0.35 g, van 0.28 g, truck 0.20 g.
   - Runs closer than 0.5 s are merged, and anything shorter than 0.5 s is dropped. Pothole jolts last about 0.1 s.
4. **Risk model** (`src/risk.py`): a simulated portfolio of 20,000 drivers.
   - Model: a Poisson GLM for claims, `log E[claims] = log(exposure) + b0 + b1·harsh + b2·night + vehicle`.
     The log-exposure offset makes the other terms model claims per 10,000 km.
   - Training uses a 70% split. Evaluation is on the 30% holdout: Gini vs an oracle, decile lift, and dispersion.

The pipelines compared below:

- **naive**: the raw camera x-axis with a 0.35 g threshold.
- **calibrated fixed**: calibrated forward axis with a 0.35 g threshold.
- **calibrated per-class**: calibrated forward axis with the per-vehicle threshold.

## Results (simulated)

### Detection

Setup: 20 random mountings per vehicle (roll ±10°, pitch ±15°, yaw ±45°), 3 harsh brakes per trip, so 60 harsh
brakes per vehicle type. The setup matches notebook 03.

| Vehicle | Naive: recall | Naive: false alarms | Cal. fixed: recall | Cal. fixed: false alarms | Cal. per-class: recall | Cal. per-class: false alarms |
|---|---|---|---|---|---|---|
| car   | 0.65 | 20 | 1.00 | 0 | 1.00 | 0 |
| van   | 0.45 | 12 | 1.00 | 2 | 1.00 | 0 |
| truck | 0.30 | 8  | 0.00 | 0 | 1.00 | 0 |

- A fixed 0.35 g threshold never fires for trucks, whose harsh brakes peak at about 0.25 g.
- The two van false alarms are duplicates. A brake hovering right at 0.35 g got split in two.

**Calibration error** is the angle between the estimated and true rotation, across the same 60 mountings:
mean **0.79°**, max **1.63°**.

### Risk model

Setup: portfolio seed 0, 30% holdout. The simulator's true harsh-brake relativity is ×1.8 per +1 harsh brake per 100 km.

| | Calibrated | Naive |
|---|---|---|
| Harsh-brake relativity | 1.805 (95% CI 1.73–1.89) | 1.665 (1.56–1.78) |
| Holdout Gini | 0.147 | 0.100 |
| Oracle Gini (ranked by true rate) | 0.146 | 0.146 |
| Top-decile lift | 1.70 | 1.50 |
| Dispersion (Pearson χ²/df) | 1.005 | 1.031 |

- **Calibrated counts recover the true effect and rank drivers as well as the oracle.** The oracle ranks by the
  true rate, which is the best any model can do here.
- **Naive counts keep about two-thirds of the ranking power.** The naive relativity is on a different scale, because
  naive counts include false alarms and per-driver recall noise.
- **Ginis are modest because claims are rare and Poisson-noisy.**

These numbers are produced by notebooks 03 and 04.

## Limitations with real data

The simulator is built so that the model is correct. Real data would need:

- **Overdispersion:** real claim counts vary more than Poisson allows. Use a negative binomial or quasi-Poisson
  model, or the standard errors will be too optimistic.
- **Confounding:** urban and stop-start driving, road type and traffic raise both harsh braking and claims. Without
  controlling for them, the harsh-brake relativity absorbs their effect.
- **Severity is not modelled:** this is frequency only. Pricing needs claim cost too, with a Gamma severity model or a
  Tweedie pure-premium model.
- **Credibility:** a driver with 2,000 km has very few observed events, so their rate is noisy. Shrink it towards the
  portfolio or class mean.
- **Orientation drift:** mounts shift and cameras get knocked. Use the gyroscope plus an EKF, or recalibrate
  continuously, rather than one calibration per trip.
- **Real false alarms:** speed bumps, potholes stronger than simulated, phone handling, and the camera being adjusted
  mid-trip.
- **GDPR:** location and driving behaviour are personal data. They need a lawful basis, data minimisation,
  retention limits, and a clear explanation to drivers of how scores affect prices.

## Repo layout

```
src/simulate.py      make_trip: simulated IMU + GPS trip with ground truth
src/calibrate.py     calibrate, apply_calibration: camera frame -> vehicle frame
src/detect.py        detect_harsh_brakes, evaluate, run_pipeline (3 pipelines)
src/risk.py          simulate_portfolio, fit_frequency_model, evaluate, risk_score
notebooks/01-04      one notebook per stage, with plots
tests/               pytest: calibration accuracy, detection edge cases, risk model
app.py               Streamlit app (detection tab + risk score tab)
Dockerfile           container for Cloud Run (listens on $PORT, default 8080)
requirements.txt     app dependencies (pinned); requirements-dev.txt adds jupyter + pytest
```

## How to run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt

pytest                    # 13 tests
jupyter lab notebooks/    # optional: run notebooks 01-04
streamlit run app.py      # http://localhost:8501
```

With Docker:

```bash
docker build -t harsh-brake-demo .
docker run --rm -p 8080:8080 harsh-brake-demo   # http://localhost:8080
```

To deploy to Google Cloud Run, which builds from the Dockerfile:

```bash
gcloud run deploy harsh-brake-demo --source . --region europe-west1 --allow-unauthenticated
```
