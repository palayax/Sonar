/**
 * SonarEngine — emits a continuous (near-)ultrasonic sine tone through the
 * speakers and analyses the microphone signal around the carrier frequency.
 *
 * Physics: a person moving in front of the computer reflects the tone with a
 * Doppler shift (f_shift = 2 * v / c * f_carrier — at 19 kHz, 0.1 m/s of body
 * motion is ~11 Hz). Even without resolvable Doppler, a body changes the
 * multipath pattern between speaker and mic, which modulates the received
 * carrier amplitude. Both effects are extracted downstream in features.js.
 */

import { logger } from './logger.js';

export const FFT_SIZE = 16384; // @48 kHz → 2.93 Hz/bin, one FFT spans 0.34 s

export class SonarEngine {
  constructor() {
    this.ctx = null;
    this.osc = null;
    this.gain = null;
    this.analyser = null;
    this.stream = null;
    this.running = false;
    this.frequency = 19000;
    this.volume = 0.8;
    this.spectrum = null; // Float32Array of dB values, reused
  }

  get sampleRate() { return this.ctx ? this.ctx.sampleRate : 0; }
  get binHz() { return this.ctx ? this.ctx.sampleRate / FFT_SIZE : 0; }
  get carrierBin() { return Math.round(this.frequency / this.binHz); }
  get nyquist() { return this.ctx ? this.ctx.sampleRate / 2 : 0; }

  async start(frequency, volume) {
    if (this.running) return;
    this.frequency = frequency;
    this.volume = volume;

    this.ctx = new AudioContext({ latencyHint: 'playback' });
    await this.ctx.resume();
    logger.info('sonar.audioContext', {
      sampleRate: this.ctx.sampleRate,
      state: this.ctx.state,
      baseLatency: this.ctx.baseLatency,
    });

    if (this.ctx.sampleRate < 44100) {
      logger.warn('sonar.lowSampleRate', { sampleRate: this.ctx.sampleRate },
        'Sample rate below 44.1 kHz cannot represent ultrasonic carriers. ' +
        'Check Windows sound settings → device properties → set 48000 Hz.');
    }

    // --- Microphone: raw signal, no browser DSP (it would filter the carrier) ---
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
          channelCount: 1,
        },
      });
    } catch (err) {
      logger.error('sonar.mic.denied', { name: err.name, message: err.message },
        'Microphone access failed. If NotAllowedError: user must grant mic permission ' +
        '(padlock icon in the address bar). If NotFoundError: no mic device present. ' +
        'The page must be served over HTTPS or localhost.');
      await this._teardown();
      throw err;
    }

    const track = this.stream.getAudioTracks()[0];
    const settings = track.getSettings ? track.getSettings() : {};
    logger.info('sonar.mic.granted', {
      label: track.label,
      echoCancellation: settings.echoCancellation,
      noiseSuppression: settings.noiseSuppression,
      autoGainControl: settings.autoGainControl,
      sampleRate: settings.sampleRate,
    }, settings.echoCancellation === true
      ? 'echoCancellation is still ON — the browser may suppress the sonar tone. Detection quality will be poor.'
      : undefined);

    if (/bluetooth|hands-?free|headset/i.test(track.label)) {
      logger.warn('sonar.mic.bluetooth', { label: track.label },
        'Bluetooth audio devices often resample to 16 kHz and cannot carry ultrasonic ' +
        'frequencies. Use the built-in mic and speakers instead.');
    }

    const micSource = this.ctx.createMediaStreamSource(this.stream);
    this.analyser = this.ctx.createAnalyser();
    this.analyser.fftSize = FFT_SIZE;
    this.analyser.smoothingTimeConstant = 0; // we do our own temporal smoothing
    micSource.connect(this.analyser);
    this.spectrum = new Float32Array(this.analyser.frequencyBinCount);

    // --- Emitter: sine oscillator → gain → speakers ---
    this.osc = this.ctx.createOscillator();
    this.osc.type = 'sine';
    this.osc.frequency.value = this.frequency;
    this.gain = this.ctx.createGain();
    this.gain.gain.value = 0;
    this.osc.connect(this.gain);
    this.gain.connect(this.ctx.destination);
    this.osc.start();
    // Ramp up to avoid an audible click at tone start.
    this.gain.gain.linearRampToValueAtTime(this.volume, this.ctx.currentTime + 0.5);

    this.running = true;
    logger.info('sonar.started', {
      frequency: this.frequency,
      volume: this.volume,
      binHz: +this.binHz.toFixed(3),
      carrierBin: this.carrierBin,
    });
  }

  setFrequency(hz) {
    this.frequency = hz;
    if (this.osc) this.osc.frequency.setTargetAtTime(hz, this.ctx.currentTime, 0.05);
    logger.debug('sonar.frequency', { hz });
  }

  setVolume(v) {
    this.volume = v;
    if (this.gain) this.gain.gain.setTargetAtTime(v, this.ctx.currentTime, 0.05);
    logger.debug('sonar.volume', { v });
  }

  /** Latest spectrum in dBFS. Returns null when not running. */
  getSpectrum() {
    if (!this.running || !this.analyser) return null;
    this.analyser.getFloatFrequencyData(this.spectrum);
    return this.spectrum;
  }

  /**
   * Received carrier SNR in dB: carrier peak vs. the median level of bins
   * 150–250 bins away (~440–730 Hz off-carrier), which motion never reaches.
   */
  measureSNR(spectrum = this.getSpectrum()) {
    if (!spectrum) return null;
    const c = this.carrierBin;
    // Search ±2 bins for the true peak (oscillator vs. FFT grid mismatch).
    let peak = -Infinity;
    for (let i = c - 2; i <= c + 2; i++) peak = Math.max(peak, spectrum[i] ?? -Infinity);
    const noise = [];
    for (let off = 150; off <= 250; off += 10) {
      if (spectrum[c - off] !== undefined) noise.push(spectrum[c - off]);
      if (spectrum[c + off] !== undefined) noise.push(spectrum[c + off]);
    }
    noise.sort((a, b) => a - b);
    const floor = noise[Math.floor(noise.length / 2)] ?? -120;
    return { peakDb: peak, floorDb: floor, snrDb: peak - floor };
  }

  /**
   * Frequency sweep: finds the carrier with the best received SNR on this
   * hardware. Higher frequencies get a small bonus (better stealth).
   */
  async calibrate(fromHz = 17000, toHz = 21500, stepHz = 250, stealthFloor = 18500) {
    if (!this.running) throw new Error('engine not running');
    const results = [];
    const maxHz = Math.min(toHz, this.nyquist - 1500);
    const original = this.frequency;
    logger.info('calibration.start', { fromHz, toHz: maxHz, stepHz });

    for (let f = fromHz; f <= maxHz; f += stepHz) {
      this.setFrequency(f);
      await sleep(300); // let the tone + FFT window settle
      let snr = 0;
      for (let k = 0; k < 3; k++) {
        const m = this.measureSNR();
        snr += m ? m.snrDb : 0;
        await sleep(80);
      }
      snr /= 3;
      results.push({ hz: f, snrDb: +snr.toFixed(1) });
    }

    // Score: SNR + up to 6 dB bonus for stealthier (higher) frequencies.
    const span = maxHz - fromHz || 1;
    let best = results[0];
    let bestScore = -Infinity;
    for (const r of results) {
      const score = r.snrDb + 6 * ((r.hz - fromHz) / span);
      if (score > bestScore) { bestScore = score; best = r; }
    }
    const chosen = Math.max(best.hz, 0);
    this.setFrequency(chosen);
    logger.info('calibration.result', { chosen, snrDb: best.snrDb, sweep: results },
      best.snrDb < 15
        ? 'Best SNR is under 15 dB — this hardware barely hears its own tone. Raise the ' +
          'volume, move the laptop lid, or accept reduced range. SNR > 25 dB is good.'
        : undefined);
    if (chosen < stealthFloor) {
      logger.warn('calibration.audibleRange', { chosen, stealthFloor },
        'Best carrier is below the stealth floor and may be audible to some people.');
    }
    return { chosen, results, previous: original };
  }

  /** Short audible beep so the user can confirm the output device works. */
  async beep() {
    const ctx = this.ctx ?? new AudioContext();
    await ctx.resume();
    const o = ctx.createOscillator();
    const g = ctx.createGain();
    o.frequency.value = 880;
    g.gain.value = 0.15;
    o.connect(g); g.connect(ctx.destination);
    o.start();
    o.stop(ctx.currentTime + 0.35);
    logger.info('sonar.beepTest', {});
    if (!this.ctx) o.onended = () => ctx.close();
  }

  async stop() {
    if (!this.running) return;
    await this._teardown();
    logger.info('sonar.stopped', {});
  }

  async _teardown() {
    this.running = false;
    try { this.gain?.gain.linearRampToValueAtTime(0, this.ctx.currentTime + 0.2); } catch { /* noop */ }
    try { this.osc?.stop(this.ctx.currentTime + 0.25); } catch { /* noop */ }
    this.stream?.getTracks().forEach((t) => t.stop());
    if (this.ctx && this.ctx.state !== 'closed') {
      await sleep(300);
      await this.ctx.close();
    }
    this.ctx = this.osc = this.gain = this.analyser = this.stream = null;
  }
}

function sleep(ms) { return new Promise((r) => setTimeout(r, ms)); }
