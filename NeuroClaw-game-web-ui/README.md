# NeuroClaw Web UI Prototype

This is a runnable browser UI converted from the PPT concept into a continuous workflow:

1. Connect
2. EEG Rest Calibration
3. EEG Task Calibration
4. IMU Calibration
5. PPG Baseline
6. Game Runtime

The right rail keeps the global robot view and wrist camera view fixed across all stages.
The left workspace switches between calibration and gameplay states.

## Run

Open `index.html` directly in a browser, or serve the folder:

```bash
python -m http.server 8080
```

Then open:

```text
http://localhost:8080
```

## Data Integration Plan

Replace mock values in `app.js` with SDK/WebSocket updates:

- EEG: `intent`, `confidence`, `quality`
- IMU: `direction`, `roll`, `pitch`, `yaw`, `velocity`
- PPG: `heart_rate`, `spo2`, `pi`, `status`
- Camera: robot global view and wrist camera stream URLs

Recommended payload:

```json
{
  "timestamp_ms": 123456,
  "eeg": {"intent": "grasp", "confidence": 0.84},
  "imu": {"direction": "left", "velocity": [0.02, 0, 0]},
  "ppg": {"heart_rate": 96, "spo2": 98, "pi": 3.5},
  "game": {"score": 86, "phase": "game"}
}
```
