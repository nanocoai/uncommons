// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Causal 80 ms (12.5 Hz) Full-Duplex Turn-Taking, Barge-In & Turn-Length Calibration Controller
// =============================================================================================
// Runs identically in the browser AudioWorklet host (bench.ts) and the offline eval harness
// (run-eval.ts). Consumes strictly one mono 80 ms PCM row at a time with zero lookahead.

export type DuplexState = "IDLE" | "LISTENING" | "SPEAKING" | "YIELD";

export type DuplexEvent =
  | "IDLE"
  | "USER_ONSET"
  | "LISTENING"
  | "TURN_START"
  | "SPEAKING"
  | "BACKCHANNEL"
  | "WIND_DOWN"
  | "YIELD"
  | "TURN_END";

export interface RowAcousticFeatures {
  rmsDb: number;
  peakSubframeDb: number;
  activeSubframes: number;
  lowPower: number;
  midPower: number;
  highPower: number;
  midRatio: number;
  centroidHz: number;
}

export interface DuplexControllerOptions {
  /** Audio sample rate in Hz (e.g. 16000, 24000, 48000). */
  sampleRate: number;
  /** Frame step duration in ms (default 80 ms = 12.5 Hz Familiar-1/Moshi grid). */
  rowMs?: number;
  /** Minimum absolute VAD floor in dBFS (default -45). */
  minVadDb?: number;
  /** Minimum SNR above adaptive noise floor to count as active speech (default 12 dB). */
  snrMarginDb?: number;
  /** Silence hangover (ms) before speech has resumed after a pause (default 960 ms). */
  hesitationHangoverMs?: number;
  /** Silence hangover (ms) after speech has resumed following a pause (default 720 ms). */
  eotHangoverMs?: number;
  /** Cumulative barge-in evidence threshold to yield the floor (default 3.6). */
  yieldThreshold?: number;
  /** Hard ceiling in ms, rounded down to whole rows. Must fit at least one row; 0 (default) disables the cap. */
  maxTurnMs?: number;
  /** After this fraction of maxTurnMs, emit WIND_DOWN on the first non-overlap speaking row (default 0.75). */
  softLimitFraction?: number;
}

export interface DuplexStepResult {
  row: number;
  state: DuplexState;
  event: DuplexEvent;
  shouldSpeak: boolean;
  flushPlayback: boolean;
  windingDown: boolean;
  features: RowAcousticFeatures;
  bargeEvidence: number;
  speakingMs: number;
  userSpeechDb: number;
  noiseFloorDb: number;
}

function nextPow2(n: number): number {
  let p = 1;
  while (p < n) p <<= 1;
  return p;
}

/** In-place radix-2 Cooley-Tukey FFT (lengths 256..1024). */
function fftInPlace(re: Float64Array, im: Float64Array): void {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let t = re[i]!;
      re[i] = re[j]!;
      re[j] = t;
      t = im[i]!;
      im[i] = im[j]!;
      im[j] = t;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wr = Math.cos(ang);
    const wi = Math.sin(ang);
    const half = len >> 1;
    for (let i = 0; i < n; i += len) {
      let cr = 1;
      let ci = 0;
      for (let k = 0; k < half; k++) {
        const a = i + k;
        const b = a + half;
        const tr = re[b]! * cr - im[b]! * ci;
        const ti = re[b]! * ci + im[b]! * cr;
        re[b] = re[a]! - tr;
        im[b] = im[a]! - ti;
        re[a] = re[a]! + tr;
        im[a] = im[a]! + ti;
        const nr = cr * wr - ci * wi;
        ci = cr * wi + ci * wr;
        cr = nr;
      }
    }
  }
}

const fftScratchCache = new Map<number, { re: Float64Array; im: Float64Array; hann: Float64Array }>();

function getFftScratch(fftN: number): { re: Float64Array; im: Float64Array; hann: Float64Array } {
  let entry = fftScratchCache.get(fftN);
  if (!entry) {
    const hann = new Float64Array(fftN);
    for (let i = 0; i < fftN; i++) {
      hann[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / fftN);
    }
    entry = { re: new Float64Array(fftN), im: new Float64Array(fftN), hann };
    fftScratchCache.set(fftN, entry);
  }
  return entry;
}

export function extractRowFeatures(
  pcm: Float32Array,
  sampleRate: number,
  vadThresholdDb = -45,
): RowAcousticFeatures {
  const n = pcm.length;
  if (n === 0) {
    return {
      rmsDb: -120,
      peakSubframeDb: -120,
      activeSubframes: 0,
      lowPower: 0,
      midPower: 0,
      highPower: 0,
      midRatio: 0,
      centroidHz: 0,
    };
  }

  let totalSq = 0;
  for (let i = 0; i < n; i++) {
    const v = pcm[i]!;
    totalSq += v * v;
  }
  const rmsDb = 10 * Math.log10(totalSq / n + 1e-12);

  // 20 ms sub-frames (4 per 80 ms row) capture syllable onset/offset without blurring across 80 ms.
  const subLen = Math.max(1, Math.round(sampleRate * 0.02));
  let peakSubframeDb = -120;
  let activeSubframes = 0;
  for (let off = 0; off < n; off += subLen) {
    const end = Math.min(n, off + subLen);
    let sq = 0;
    for (let i = off; i < end; i++) {
      const v = pcm[i]!;
      sq += v * v;
    }
    const db = 10 * Math.log10(sq / (end - off) + 1e-12);
    if (db > peakSubframeDb) peakSubframeDb = db;
    if (db > vadThresholdDb) activeSubframes++;
  }

  // Short-window FFT across up to 4 windows in the 80 ms frame (~47-63 Hz bin resolution at 16-48 kHz).
  const targetWin = Math.max(256, Math.min(1024, nextPow2(Math.round(sampleRate * 0.016))));
  const fftN = Math.min(targetWin, Math.max(64, nextPow2(Math.min(n, 1024))));
  const { re, im, hann } = getFftScratch(fftN);

  const hop = Math.max(1, Math.floor((Math.max(n, fftN) - fftN) / 3) || fftN);
  const binHz = sampleRate / fftN;
  const maxBin = fftN >> 1;
  let lowPower = 0;
  let midPower = 0;
  let highPower = 0;
  let weightedFreq = 0;
  let totalSpecPower = 0;

  let wins = 0;
  for (let s = 0; wins < 4 && (wins === 0 || s + fftN <= n); s += hop, wins++) {
    re.fill(0);
    im.fill(0);
    const lim = Math.min(fftN, n - s);
    for (let i = 0; i < lim; i++) re[i] = pcm[s + i]! * hann[i]!;
    fftInPlace(re, im);
    for (let k = 1; k <= maxBin; k++) {
      const f = k * binHz;
      if (f < 100 || f > 7000) continue;
      const p = re[k]! * re[k]! + im[k]! * im[k]!;
      totalSpecPower += p;
      weightedFreq += f * p;
      if (f < 450) lowPower += p;
      else if (f < 3400) midPower += p;
      else highPower += p;
    }
    if (n <= fftN) break;
  }

  const midRatio = (midPower + highPower) / (lowPower + midPower + highPower + 1e-12);
  const centroidHz = totalSpecPower > 1e-12 ? weightedFreq / totalSpecPower : 0;

  return {
    rmsDb,
    peakSubframeDb,
    activeSubframes,
    lowPower,
    midPower,
    highPower,
    midRatio,
    centroidHz,
  };
}

export class DuplexController {
  readonly sampleRate: number;
  readonly rowMs: number;
  private readonly minVadDb: number;
  private readonly snrMarginDb: number;
  private readonly hesitationHangoverRows: number;
  private readonly eotHangoverRows: number;
  private readonly yieldThreshold: number;
  private readonly hardTurnLimitRows: number;
  private readonly softTurnLimitRows: number;

  private state: DuplexState = "IDLE";
  private rowIndex = 0;

  // Adaptive online acoustic statistics (causal, per-speaker).
  private noiseFloorDb = -55;
  private userSpeechDb = -20;
  private userMidRatio = 0.65;
  private userCentroidHz = 900;
  private hasUserProfile = false;

  // Turn-taking & pause state.
  private activeSpeechSubframes = 0;
  private silenceRows = 0;
  private resumedAfterPause = false;

  // Speaking, barge-in & turn-length cap state.
  private speakingRows = 0;
  private bargeEvidence = 0;
  private windDownEmitted = false;

  constructor(opts: DuplexControllerOptions) {
    if (!Number.isFinite(opts.sampleRate) || opts.sampleRate < 8000 || opts.sampleRate > 96000) {
      throw new RangeError(`sampleRate (${opts.sampleRate}) must be in [8000, 96000]`);
    }
    this.sampleRate = opts.sampleRate;
    this.rowMs = opts.rowMs ?? 80;
    if (!Number.isFinite(this.rowMs) || this.rowMs < 10 || this.rowMs > 250) {
      throw new RangeError(`rowMs (${this.rowMs}) must be in [10, 250]`);
    }
    this.minVadDb = opts.minVadDb ?? -45;
    this.snrMarginDb = opts.snrMarginDb ?? 12;
    this.hesitationHangoverRows = Math.max(1, Math.round((opts.hesitationHangoverMs ?? 960) / this.rowMs));
    this.eotHangoverRows = Math.max(1, Math.round((opts.eotHangoverMs ?? 720) / this.rowMs));
    this.yieldThreshold = opts.yieldThreshold ?? 3.6;

    const maxTurnMs = opts.maxTurnMs ?? 0;
    if (!Number.isFinite(maxTurnMs) || (maxTurnMs !== 0 && maxTurnMs < this.rowMs)) {
      throw new RangeError(`maxTurnMs (${maxTurnMs}) must be 0 or at least one row (${this.rowMs} ms)`);
    }
    this.hardTurnLimitRows = Math.floor(maxTurnMs / this.rowMs);
    const softFrac = Math.min(0.95, Math.max(0.25, opts.softLimitFraction ?? 0.75));
    this.softTurnLimitRows = this.hardTurnLimitRows > 0 ? Math.max(1, Math.floor(this.hardTurnLimitRows * softFrac)) : 0;
  }

  get currentState(): DuplexState {
    return this.state;
  }

  reset(): void {
    this.state = "IDLE";
    this.rowIndex = 0;
    this.noiseFloorDb = -55;
    this.userSpeechDb = -20;
    this.userMidRatio = 0.65;
    this.userCentroidHz = 900;
    this.hasUserProfile = false;
    this.activeSpeechSubframes = 0;
    this.silenceRows = 0;
    this.resumedAfterPause = false;
    this.speakingRows = 0;
    this.bargeEvidence = 0;
    this.windDownEmitted = false;
  }

  /** Notify the controller that the speech backend finished its reply naturally. */
  finishSystemTurn(): void {
    if (this.state === "SPEAKING") {
      this.state = "IDLE";
      this.speakingRows = 0;
      this.bargeEvidence = 0;
      this.windDownEmitted = false;
    }
  }

  private updateSpeakerProfile(f: RowAcousticFeatures): void {
    // Only adapt on solidly voiced rows (at least 2 active 20 ms sub-frames) so onset edges don't skew baseline.
    if (f.activeSubframes < 2) return;
    if (!this.hasUserProfile) {
      this.userSpeechDb = Math.max(-35, Math.min(-3, f.rmsDb));
      this.userMidRatio = f.midRatio;
      this.userCentroidHz = f.centroidHz;
      this.hasUserProfile = true;
    } else {
      const alpha = 0.2;
      const clampedDb = Math.max(-35, Math.min(-3, f.rmsDb));
      this.userSpeechDb = (1 - alpha) * this.userSpeechDb + alpha * clampedDb;
      this.userMidRatio = (1 - alpha) * this.userMidRatio + alpha * f.midRatio;
      this.userCentroidHz = (1 - alpha) * this.userCentroidHz + alpha * f.centroidHz;
    }
  }

  private updateNoiseFloor(f: RowAcousticFeatures): void {
    const db = Math.max(-80, Math.min(-38, f.rmsDb));
    if (db < this.noiseFloorDb) {
      this.noiseFloorDb = 0.7 * this.noiseFloorDb + 0.3 * db;
    } else if (db < this.noiseFloorDb + 6) {
      this.noiseFloorDb = 0.92 * this.noiseFloorDb + 0.08 * db;
    }
  }

  /** Advance the causal duplex state machine by one mono 80 ms PCM row. */
  step(pcm: Float32Array): DuplexStepResult {
    const row = this.rowIndex++;
    const vadDb = Math.max(this.noiseFloorDb + this.snrMarginDb, this.minVadDb);
    const features = extractRowFeatures(pcm, this.sampleRate, vadDb);
    const isActive = features.activeSubframes >= 1 && features.peakSubframeDb > vadDb;

    let event: DuplexEvent = "IDLE";
    let flushPlayback = false;
    let windingDown = false;

    if (this.state === "IDLE") {
      if (isActive) {
        this.state = "LISTENING";
        this.activeSpeechSubframes = features.activeSubframes;
        this.silenceRows = 0;
        this.resumedAfterPause = false;
        this.updateSpeakerProfile(features);
        event = "USER_ONSET";
      } else {
        this.updateNoiseFloor(features);
        event = "IDLE";
      }
    } else if (this.state === "LISTENING" || this.state === "YIELD") {
      const waitingEvent = this.state;
      if (isActive) {
        if (this.silenceRows >= 3) this.resumedAfterPause = true;
        this.silenceRows = 0;
        this.activeSpeechSubframes += features.activeSubframes;
        this.updateSpeakerProfile(features);
        event = waitingEvent;
      } else {
        this.silenceRows++;
        this.updateNoiseFloor(features);
        // A long first clause can still lead into a hesitation. Shorten the wait only after observed resumption.
        const requiredSilence = this.resumedAfterPause ? this.eotHangoverRows : this.hesitationHangoverRows;
        if (this.silenceRows < requiredSilence) {
          event = waitingEvent;
        } else if (waitingEvent === "LISTENING" && this.activeSpeechSubframes < 3) {
          // A transient spanning at most two 20 ms subframes isn't a turn.
          this.state = "IDLE";
        } else {
          this.state = "SPEAKING";
          this.speakingRows = 0;
          this.bargeEvidence = 0;
          this.windDownEmitted = false;
          event = "TURN_START";
        }
      }
    } else {
      this.speakingRows++;
      if (this.hardTurnLimitRows > 0 && this.speakingRows >= this.hardTurnLimitRows) {
        // Turn-length hard ceiling: cleanly end the reply instead of running away.
        this.state = "IDLE";
        this.bargeEvidence = 0;
        this.windDownEmitted = false;
        flushPlayback = true;
        event = "TURN_END";
      } else {
        windingDown = this.softTurnLimitRows > 0 && this.speakingRows >= this.softTurnLimitRows;

        const overlapFloor = Math.max(vadDb, this.userSpeechDb - 18);
        const overlapActive = features.activeSubframes >= 1 && features.peakSubframeDb > overlapFloor;

        if (overlapActive) {
          // Three causal cues distinguish barge-in from backchannel:
          // (1) relative loudness vs this speaker's own voice baseline,
          // (2) spectral mid/high-to-low balance + centroid (nasal "mm-hm" sits lower than full speech),
          // (3) sustained multi-row persistence (backchannels end within 220-450 ms; interruptions persist).
          const relDb = features.peakSubframeDb - this.userSpeechDb;
          const relMid = features.midRatio / Math.max(this.userMidRatio, 0.15);
          const isQuiet = relDb < -4.0;
          const isNasal =
            relMid < 0.76 ||
            (this.userCentroidHz > 400 && features.centroidHz < Math.min(720, this.userCentroidHz * 0.74));

          let delta: number;
          if (!isQuiet && !isNasal) {
            delta = 1.0; // full-voice broadband speech -> yields in ~4 rows (320 ms)
          } else if (isQuiet && isNasal) {
            delta = 0.35; // quiet nasal murmur -> needs ~10 rows (800 ms) to yield
          } else {
            delta = 0.45; // quiet OR nasal (e.g. -6 dB or 0 dB nasal backchannel) -> needs ~8 rows (640 ms)
          }
          this.bargeEvidence += delta;

          if (this.bargeEvidence >= this.yieldThreshold) {
            this.state = "YIELD";
            this.activeSpeechSubframes = 0;
            this.silenceRows = 0;
            this.resumedAfterPause = false;
            flushPlayback = true;
            event = "YIELD";
          } else {
            event = "BACKCHANNEL";
          }
        } else {
          this.bargeEvidence = Math.max(0, this.bargeEvidence - 0.8);
          event = windingDown && !this.windDownEmitted ? "WIND_DOWN" : "SPEAKING";
          if (event === "WIND_DOWN") this.windDownEmitted = true;
        }
      }
    }

    return {
      row,
      state: this.state,
      event,
      shouldSpeak: this.state === "SPEAKING",
      flushPlayback,
      windingDown,
      features,
      bargeEvidence: this.bargeEvidence,
      speakingMs: this.state === "SPEAKING" ? this.speakingRows * this.rowMs : 0,
      userSpeechDb: this.userSpeechDb,
      noiseFloorDb: this.noiseFloorDb,
    };
  }
}
