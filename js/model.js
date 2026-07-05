/**
 * PresenceModel — tiny logistic-regression classifier trained in the browser
 * on user-labeled feature windows (supervised learning mode).
 *
 * Deliberately not a neural net: with ~16 features and a few hundred samples,
 * logistic regression trains in milliseconds, cannot silently overfit into
 * nonsense, and its weights are human/LLM-inspectable in the logs.
 *
 * Samples and weights persist in localStorage so training survives reloads.
 */

import { logger } from './logger.js';
import { FEATURE_NAMES } from './features.js';

const STORAGE_KEY = 'sonarPresence.model.v1';
const MAX_SAMPLES_PER_CLASS = 400;
const MIN_SAMPLES_PER_CLASS = 10;

export class PresenceModel {
  constructor() {
    this.samples = []; // { x: number[], y: 0|1 }
    this.weights = null; // number[] (bias last)
    this.mean = null; // feature standardization
    this.stdv = null;
    this.trainAccuracy = null;
    this._load();
  }

  get presentCount() { return this.samples.filter((s) => s.y === 1).length; }
  get absentCount() { return this.samples.filter((s) => s.y === 0).length; }
  get trained() {
    return this.weights !== null &&
      this.presentCount >= MIN_SAMPLES_PER_CLASS &&
      this.absentCount >= MIN_SAMPLES_PER_CLASS;
  }

  addSample(x, y, source = 'manual') {
    this.samples.push({ x: [...x], y });
    // Cap per class, dropping oldest, so the model tracks current conditions.
    for (const cls of [0, 1]) {
      const idxs = this.samples.map((s, i) => (s.y === cls ? i : -1)).filter((i) => i >= 0);
      if (idxs.length > MAX_SAMPLES_PER_CLASS) this.samples.splice(idxs[0], 1);
    }
    logger.debug('train.sample', { y, source, present: this.presentCount, absent: this.absentCount });
  }

  /** Full-batch gradient descent — the dataset is tiny, this takes <50 ms. */
  train() {
    if (this.presentCount < MIN_SAMPLES_PER_CLASS || this.absentCount < MIN_SAMPLES_PER_CLASS) {
      logger.info('train.skipped', {
        present: this.presentCount,
        absent: this.absentCount,
        needed: MIN_SAMPLES_PER_CLASS,
      }, `Need at least ${MIN_SAMPLES_PER_CLASS} samples of EACH class before training.`);
      return false;
    }

    const dim = this.samples[0].x.length;
    // Standardize features (z-score) — required for stable gradient descent.
    this.mean = new Array(dim).fill(0);
    this.stdv = new Array(dim).fill(0);
    for (const s of this.samples) for (let j = 0; j < dim; j++) this.mean[j] += s.x[j];
    for (let j = 0; j < dim; j++) this.mean[j] /= this.samples.length;
    for (const s of this.samples) for (let j = 0; j < dim; j++) this.stdv[j] += (s.x[j] - this.mean[j]) ** 2;
    for (let j = 0; j < dim; j++) this.stdv[j] = Math.sqrt(this.stdv[j] / this.samples.length) || 1;

    const X = this.samples.map((s) => s.x.map((v, j) => (v - this.mean[j]) / this.stdv[j]));
    const Y = this.samples.map((s) => s.y);
    const n = X.length;
    let w = new Array(dim + 1).fill(0); // last = bias
    const lr = 0.3;
    const l2 = 0.01;

    for (let epoch = 0; epoch < 300; epoch++) {
      const grad = new Array(dim + 1).fill(0);
      for (let i = 0; i < n; i++) {
        let z = w[dim];
        for (let j = 0; j < dim; j++) z += w[j] * X[i][j];
        const err = sigmoid(z) - Y[i];
        for (let j = 0; j < dim; j++) grad[j] += err * X[i][j];
        grad[dim] += err;
      }
      for (let j = 0; j < dim; j++) w[j] -= lr * (grad[j] / n + l2 * w[j]);
      w[dim] -= lr * (grad[dim] / n);
    }
    this.weights = w;

    let correct = 0;
    for (let i = 0; i < n; i++) if ((this._raw(X[i]) > 0.5 ? 1 : 0) === Y[i]) correct++;
    this.trainAccuracy = correct / n;

    const namedWeights = {};
    FEATURE_NAMES.forEach((name, j) => { namedWeights[name] = +w[j].toFixed(3); });
    logger.info('train.complete', {
      samples: n,
      present: this.presentCount,
      absent: this.absentCount,
      accuracy: +this.trainAccuracy.toFixed(3),
      weights: namedWeights,
      bias: +w[dim].toFixed(3),
    }, this.trainAccuracy < 0.8
      ? 'Training accuracy under 80% — the two classes look alike to the sonar. Collect ' +
        'samples in more distinct conditions (real absence vs. sitting at the keyboard).'
      : undefined);
    this._save();
    return true;
  }

  /** P(present) for a raw (unstandardized) feature vector, or null if untrained. */
  predict(x) {
    if (!this.trained) return null;
    const z = x.map((v, j) => (v - this.mean[j]) / this.stdv[j]);
    return this._raw(z);
  }

  _raw(zx) {
    const dim = zx.length;
    let z = this.weights[dim];
    for (let j = 0; j < dim; j++) z += this.weights[j] * zx[j];
    return sigmoid(z);
  }

  reset() {
    this.samples = [];
    this.weights = this.mean = this.stdv = this.trainAccuracy = null;
    localStorage.removeItem(STORAGE_KEY);
    logger.info('model.reset', {});
  }

  _save() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify({
        samples: this.samples,
        weights: this.weights,
        mean: this.mean,
        stdv: this.stdv,
        trainAccuracy: this.trainAccuracy,
      }));
    } catch (e) {
      logger.warn('model.saveFailed', { message: e.message },
        'localStorage write failed (quota or private browsing). Model will not survive reload.');
    }
  }

  _load() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return;
      const d = JSON.parse(raw);
      // Discard stored data from an older feature layout.
      if (d.samples?.length && d.samples[0].x.length !== FEATURE_NAMES.length) {
        logger.warn('model.versionMismatch', {
          storedDim: d.samples[0].x.length,
          expectedDim: FEATURE_NAMES.length,
        }, 'Stored model has a different feature layout (app was updated) — starting fresh.');
        localStorage.removeItem(STORAGE_KEY);
        return;
      }
      this.samples = d.samples ?? [];
      this.weights = d.weights ?? null;
      this.mean = d.mean ?? null;
      this.stdv = d.stdv ?? null;
      this.trainAccuracy = d.trainAccuracy ?? null;
      logger.info('model.loaded', {
        present: this.presentCount,
        absent: this.absentCount,
        trained: this.trained,
        accuracy: this.trainAccuracy,
      });
    } catch (e) {
      logger.warn('model.loadFailed', { message: e.message }, 'Corrupt stored model — starting fresh.');
      localStorage.removeItem(STORAGE_KEY);
    }
  }
}

function sigmoid(z) { return 1 / (1 + Math.exp(-z)); }
