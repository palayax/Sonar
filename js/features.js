/**
 * Feature extraction — turns raw FFT spectra into a compact numeric feature
 * vector describing what the sonar "sees".
 *
 * Per frame (~10/s) we compute the energy of six Doppler sideband bands
 * relative to the carrier (dBc), plus the carrier level and the ambient
 * (audible-range) level. A sliding window (~2 s) aggregates mean/std of each,
 * which is what the ML model and the heuristic detector consume.
 *
 * Band layout (bin offsets from the carrier, ~2.93 Hz/bin @48 kHz):
 *   near: 4–12   (≈12–35 Hz  → slow motion, ~0.1–0.3 m/s)
 *   mid:  12–40  (≈35–117 Hz → normal body motion)
 *   far:  40–120 (≈117–350 Hz → fast motion, walking)
 * Each on both sides of the carrier (approaching vs. receding).
 */

export const BANDS = [
  { name: 'nearL', from: -12, to: -4 },
  { name: 'nearR', from: 4, to: 12 },
  { name: 'midL', from: -40, to: -12 },
  { name: 'midR', from: 12, to: 40 },
  { name: 'farL', from: -120, to: -40 },
  { name: 'farR', from: 40, to: 120 },
];

export const WINDOW_FRAMES = 20; // ~2 s at 10 fps

/** dB → linear power */
const lin = (db) => Math.pow(10, db / 10);
/** linear power → dB */
const db = (p) => 10 * Math.log10(Math.max(p, 1e-15));

/**
 * One frame of band measurements.
 * @param spectrum Float32Array of dBFS values
 * @param carrierBin index of the carrier
 * @param binHz Hz per bin
 * @param ambientToBin upper bin for the "audible ambient" band (~4 kHz)
 */
export function extractFrame(spectrum, carrierBin, binHz, ambientToBin) {
  // Carrier peak (search ±2 bins for grid mismatch).
  let carrierDb = -Infinity;
  for (let i = carrierBin - 2; i <= carrierBin + 2; i++) {
    if (spectrum[i] !== undefined) carrierDb = Math.max(carrierDb, spectrum[i]);
  }

  const bands = {};
  for (const b of BANDS) {
    let sum = 0;
    let n = 0;
    for (let off = b.from; off < b.to; off++) {
      const v = spectrum[carrierBin + off];
      if (v !== undefined && v > -160) { sum += lin(v); n++; }
    }
    const bandDb = n ? db(sum / n) : -140;
    bands[b.name] = bandDb - carrierDb; // dBc: relative to carrier
  }

  // Ambient audible energy (speech, typing, chair noise) 300 Hz – ~4 kHz.
  const fromBin = Math.max(1, Math.round(300 / binHz));
  let aSum = 0;
  let aN = 0;
  for (let i = fromBin; i < ambientToBin; i += 4) { aSum += lin(spectrum[i]); aN++; }
  const ambientDb = aN ? db(aSum / aN) : -140;

  return { carrierDb, bands, ambientDb };
}

export const FEATURE_NAMES = [
  ...BANDS.map((b) => `mean_${b.name}`),
  ...BANDS.map((b) => `std_${b.name}`),
  'std_carrier',
  'mean_ambient',
  'std_ambient',
  'motion_rate',
];

/**
 * Sliding window aggregator: push frames, read out the current feature
 * vector (FEATURE_NAMES order) once at least half a window has accumulated.
 */
export class FeatureWindow {
  constructor(size = WINDOW_FRAMES) {
    this.size = size;
    this.frames = [];
    this.motionFlags = [];
  }

  push(frame, motionDetected) {
    this.frames.push(frame);
    this.motionFlags.push(motionDetected ? 1 : 0);
    if (this.frames.length > this.size) { this.frames.shift(); this.motionFlags.shift(); }
  }

  get ready() { return this.frames.length >= this.size / 2; }

  vector() {
    if (!this.ready) return null;
    const v = [];
    for (const b of BANDS) v.push(mean(this.frames.map((f) => f.bands[b.name])));
    for (const b of BANDS) v.push(std(this.frames.map((f) => f.bands[b.name])));
    v.push(std(this.frames.map((f) => f.carrierDb)));
    v.push(mean(this.frames.map((f) => f.ambientDb)));
    v.push(std(this.frames.map((f) => f.ambientDb)));
    v.push(mean(this.motionFlags));
    return v;
  }
}

/**
 * Adaptive per-band baseline + motion score.
 * The stationary spectrum around a fixed carrier (leakage skirt, room hum) is
 * constant; we track it with an asymmetric EMA (falls fast, rises slowly so a
 * lingering person doesn't get absorbed into the baseline). Motion score =
 * how far the loudest band currently sits above its baseline, in dB.
 */
export class MotionScorer {
  constructor() {
    this.baseline = {}; // band name → dBc baseline
  }

  score(frame) {
    let maxExcess = 0;
    let loudestBand = null;
    for (const b of BANDS) {
      const v = frame.bands[b.name];
      let base = this.baseline[b.name];
      if (base === undefined) base = v;
      const excess = v - base;
      if (excess > maxExcess) { maxExcess = excess; loudestBand = b.name; }
      // Asymmetric EMA update.
      const alpha = v < base ? 0.05 : 0.003;
      this.baseline[b.name] = base + alpha * (v - base);
    }
    return { scoreDb: maxExcess, band: loudestBand };
  }

  reset() { this.baseline = {}; }
}

export function mean(a) { return a.length ? a.reduce((s, x) => s + x, 0) / a.length : 0; }
export function std(a) {
  if (a.length < 2) return 0;
  const m = mean(a);
  return Math.sqrt(a.reduce((s, x) => s + (x - m) ** 2, 0) / (a.length - 1));
}
