/**
 * PresenceDetector — fuses the motion heuristic with the trained ML model
 * into a single presence probability, and runs the PRESENT/ABSENT state
 * machine with hysteresis.
 *
 * Heuristic: any motion event refreshes a "presence hold" timer. A seated
 * person is never perfectly still for minutes (posture shifts, reaching for
 * the mouse), so probability decays from 0.95 toward 0.05 over the
 * configurable absence timeout since the last detected motion.
 *
 * Fusion: once the model is trained, final = 0.65·model + 0.35·heuristic.
 * The heuristic keeps contributing because it encodes temporal logic
 * (time-since-motion) that the per-window model cannot see.
 */

import { logger } from './logger.js';

export const STATES = { UNKNOWN: 'unknown', PRESENT: 'present', ABSENT: 'absent' };

const ENTER_PRESENT = 0.7; // hysteresis thresholds
const ENTER_ABSENT = 0.3;

export class PresenceDetector {
  constructor(model) {
    this.model = model;
    this.state = STATES.UNKNOWN;
    this.lastMotionAt = null;
    this.startedAt = null;
    this.absenceTimeoutMs = 45000;
    this.sensitivityDb = 6;
    this.probability = null;
    this.modelProb = null;
    this.heuristicProb = null;
    this.onStateChange = null; // (newState, oldState, probability) => void
  }

  start() {
    this.startedAt = Date.now();
    this.lastMotionAt = null;
    this.state = STATES.UNKNOWN;
    this.probability = null;
  }

  stop() {
    this.state = STATES.UNKNOWN;
    this.probability = null;
  }

  /**
   * Called every frame.
   * @param motionScoreDb output of MotionScorer
   * @param motionBand loudest band name (for logging)
   * @param featureVector current window vector or null if not ready
   * @returns {{probability, state, motion}}
   */
  update(motionScoreDb, motionBand, featureVector) {
    const now = Date.now();
    const motion = motionScoreDb >= this.sensitivityDb;
    if (motion) {
      // Log sparsely: first motion after >3 s of quiet, not every frame.
      if (!this.lastMotionAt || now - this.lastMotionAt > 3000) {
        logger.debug('motion.detected', { scoreDb: +motionScoreDb.toFixed(1), band: motionBand });
      }
      this.lastMotionAt = now;
    }

    // --- Heuristic probability from time since last motion ---
    const ref = this.lastMotionAt ?? this.startedAt;
    const elapsed = (now - ref) / this.absenceTimeoutMs;
    if (this.lastMotionAt === null) {
      // No motion seen yet since start: drift down from neutral.
      this.heuristicProb = Math.max(0.05, 0.5 - 0.45 * Math.min(elapsed, 1));
    } else {
      this.heuristicProb = Math.max(0.05, 0.95 - 0.9 * Math.min(elapsed, 1) ** 2);
    }

    // --- Model probability (when trained and window ready) ---
    this.modelProb = featureVector ? this.model.predict(featureVector) : null;

    this.probability = this.modelProb !== null
      ? 0.65 * this.modelProb + 0.35 * this.heuristicProb
      : this.heuristicProb;

    // --- State machine with hysteresis ---
    const old = this.state;
    if (this.probability >= ENTER_PRESENT) this.state = STATES.PRESENT;
    else if (this.probability <= ENTER_ABSENT) this.state = STATES.ABSENT;
    if (this.state !== old) {
      logger.info('state.change', {
        from: old,
        to: this.state,
        probability: +this.probability.toFixed(3),
        modelProb: this.modelProb === null ? null : +this.modelProb.toFixed(3),
        heuristicProb: +this.heuristicProb.toFixed(3),
        secondsSinceMotion: this.lastMotionAt ? +((now - this.lastMotionAt) / 1000).toFixed(1) : null,
      });
      if (this.onStateChange) this.onStateChange(this.state, old, this.probability);
    }

    return { probability: this.probability, state: this.state, motion };
  }
}
