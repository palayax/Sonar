# 📶 Sonar Presence Detector

A zero-install web app that detects the **physical presence of a person in front of the
computer using sound-wave echoes** (active sonar): the speakers emit a continuous
near-ultrasonic tone and the microphone listens for Doppler-shifted reflections caused
by a human body.

**Live app:** https://palayax.github.io/Sonar/

Runs entirely in the browser — no install, no server, no audio ever leaves the machine.

## Use cases

- Detecting physical presence of virtual-conference attendees.
- Opening a maintenance / IT-administration window while the user is away from the workstation.
- Triggering automation on presence/absence transitions (webhook + browser notification built in).

## Requirements

- Windows 10+ (or any OS) with a Chromium browser (Chrome, Edge…).
- Built-in or wired speakers **and** microphone. ⚠️ Bluetooth headsets won't work —
  they resample to 16 kHz and cannot carry ultrasonic frequencies. Wired headphones
  also defeat the sonar (the tone never reaches the room).
- HTTPS or `localhost` (a `getUserMedia` requirement). GitHub Pages is HTTPS.

## How it works

```
speakers ──19 kHz sine──▶ room ──echo──▶ microphone ──FFT──▶ features ──▶ probability
                            │
                     person moving/breathing
                     ⇒ Doppler sidebands + carrier amplitude modulation
```

1. **Emit** — a Web Audio `OscillatorNode` plays a continuous sine at 18.5–21.5 kHz
   ("stealth mode": above the adult hearing range; a calibration sweep finds the
   frequency this hardware emits/receives best).
2. **Receive** — the microphone is opened with `echoCancellation`, `noiseSuppression`
   and `autoGainControl` **disabled** (browser DSP would eat the tone), and a 16384-point
   FFT (`AnalyserNode`) gives ~2.9 Hz resolution around the carrier.
3. **Detect motion** — a moving body reflects the tone with a Doppler shift
   (`Δf = 2·v/c·f`; at 19 kHz, 0.1 m/s ≈ 11 Hz). Six sideband bands (near/mid/far ×
   left/right of the carrier) are compared against an adaptive baseline; energy above
   it is a *motion event*.
4. **Presence probability** — motion events refresh a hold timer (a seated person
   shifts posture every few seconds-to-a-minute, so probability decays over the
   configurable *absence timeout*). Optionally fused with a trained ML model.
5. **Supervised learning** — click *"I'm present"* / *"Room is empty"* to record ~10 s
   of labeled feature windows. A logistic-regression model trains in-browser (<50 ms)
   and persists in `localStorage`. Feature weights are printed to the audit log so an
   LLM (or human) can inspect what the model learned.

## Usage

1. Open the app, click **▶ Start**, grant microphone permission.
2. Click **🌐 Calibrate** — it sweeps 17–21.5 kHz and picks the best carrier for your
   hardware (check the reported SNR: **>25 dB good, <15 dB weak**).
3. Watch the gauge: wave a hand → the spectrum flares and the waterfall shows sidebands.
4. Train it (optional but recommended): sit normally and click **I'm present** for one
   10 s session; then leave the room (or sit far away) after clicking **Room is empty**.
   Repeat 2–3 sessions each in varied conditions. ≥10 samples per class activates the model.
5. Automation: enable browser notifications and/or set a webhook URL — every
   PRESENT↔ABSENT transition POSTs
   `{"event":"presence.stateChange","from":…,"to":…,"probability":…,"ts":…}`.
   (The webhook target must allow CORS from this origin, e.g. a small local listener.)

## Troubleshooting (LLM-oriented)

The **Audit log** panel emits structured NDJSON with stable `event` names and
remediation `hint`s. To debug: reproduce the problem, click **Download NDJSON**
(or **Copy**), and paste the log into an LLM session together with the source files.
No secrets, PII, or raw audio are ever logged — only spectral summaries.

Key events: `sonar.audioContext`, `sonar.mic.granted/denied`, `calibration.result`
(full sweep table), `motion.detected`, `state.change`, `train.complete`
(model weights + accuracy), `js.uncaught`.

| Symptom | Likely cause / fix |
|---|---|
| Mic permission error | `sonar.mic.denied` hint; use the padlock icon, HTTPS/localhost only |
| Calibration SNR < 15 dB | Volume too low, speakers muted, Bluetooth device, or hardware can't do ultrasonics — try un-checking stealth mode to test lower frequencies |
| No motion response | `echoCancellation` still active (see `sonar.mic.granted`), or headphones plugged in |
| False ABSENT while sitting still | Increase absence timeout, lower motion sensitivity threshold, or train the model |
| Tone is faintly audible | Raise the carrier slider toward 20–21 kHz after calibrating |

## Ethics & privacy

- Processes audio **locally only**; nothing is recorded, stored, or uploaded.
- The gauge, the tab title and the emitted tone make operation observable; use it on
  your own workstation or with the informed consent of the people being sensed.
- Near-ultrasonic tones are inaudible to most adults but may be audible/annoying to
  children and pets. Keep the volume moderate.

## Development

Pure static ES modules — no build step, no dependencies.

```
index.html      layout
style.css       dark theme
js/logger.js    structured NDJSON audit logger
js/sonar.js     Web Audio engine: emitter, mic capture, FFT, calibration sweep
js/features.js  Doppler sideband bands, sliding feature window, motion scorer
js/model.js     logistic regression + localStorage persistence
js/detector.js  heuristic ⊕ model fusion, state machine with hysteresis
js/app.js       UI wiring, rendering (gauge/spectrum/waterfall), automation
```

Local dev: `python -m http.server 8080` and open http://localhost:8080.

Prior art this builds on: [DanielRapp/doppler](https://github.com/DanielRapp/doppler),
[GestureWave](https://github.com/nexuslrf/GestureWave),
[computer_Doppler_RADAR](https://github.com/joaocarvalhoopen/computer_Doppler_RADAR),
[Soundless-Sonar](https://github.com/10RootOrg/Soundless-Sonar).
