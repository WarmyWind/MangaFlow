/**
 * TactileSoundEngine — Project 2100 Pure WebAudio Procedural Sensory Soundscape.
 *
 * ZERO audio files. ZERO network requests. ZERO console warnings on autoplay-locked pages.
 * Synthesizes ultra-subtle frosted-glass & crystalline studio haptics at default 0.14 gain.
 */

const STORAGE_KEY = 'mangaflow_sound_enabled';
const DEFAULT_MASTER_GAIN = 0.14;

type SoundPrefListener = (enabled: boolean) => void;

let cachedEnabled: boolean | null = null;
let masterGainLevel: number = DEFAULT_MASTER_GAIN;
let audioCtx: AudioContext | null = null;
let pinkNoiseBuffer: AudioBuffer | null = null;
let lastTickAtMs = 0;
let gestureHookAttached = false;

const prefListeners = new Set<SoundPrefListener>();

function getAudioContextCtor(): typeof AudioContext | null {
  if (typeof window === 'undefined') return null;
  if (typeof AudioContext !== 'undefined') return AudioContext;
  const win = window as Window & { webkitAudioContext?: typeof AudioContext };
  return win.webkitAudioContext ?? null;
}

function readStoredPreference(): boolean {
  if (typeof window === 'undefined') return true;
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (raw === null) return true;
    return raw !== 'false' && raw !== '0';
  } catch {
    return true;
  }
}

function ensureGestureUnlockHook(): void {
  if (gestureHookAttached || typeof window === 'undefined') return;
  gestureHookAttached = true;

  const unlock = () => {
    if (audioCtx && audioCtx.state === 'suspended') {
      void audioCtx.resume().catch(() => {
        // Ignore browser autoplay block silently
      });
    }
    if (audioCtx && audioCtx.state === 'running') {
      window.removeEventListener('pointerdown', unlock, true);
      window.removeEventListener('keydown', unlock, true);
    }
  };

  window.addEventListener('pointerdown', unlock, { capture: true, passive: true });
  window.addEventListener('keydown', unlock, { capture: true, passive: true });
}

function withReadyAudioContext(fn: (ctx: AudioContext) => void): void {
  if (!isSoundEnabled()) return;
  const Ctor = getAudioContextCtor();
  if (!Ctor) return;

  ensureGestureUnlockHook();

  if (!audioCtx || audioCtx.state === 'closed') {
    try {
      audioCtx = new Ctor();
      pinkNoiseBuffer = null;
    } catch {
      return;
    }
  }

  const activeCtx = audioCtx;
  if (activeCtx.state === 'running') {
    fn(activeCtx);
    return;
  }

  if (activeCtx.state === 'suspended') {
    const requestedAt = typeof performance !== 'undefined' ? performance.now() : Date.now();
    void activeCtx
      .resume()
      .then(() => {
        const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
        // Only play if unlocked promptly within the current user gesture (<120ms); discard stale blocks
        if (now - requestedAt < 120 && activeCtx.state === 'running' && isSoundEnabled()) {
          fn(activeCtx);
        }
      })
      .catch(() => {
        // Silently ignore autoplay restriction
      });
  }
}

/**
 * Generates and caches a 0.35s stereo Paul Kellet pink-noise AudioBuffer.
 */
function getPinkNoiseBuffer(ctx: AudioContext): AudioBuffer {
  if (pinkNoiseBuffer && pinkNoiseBuffer.sampleRate === ctx.sampleRate) {
    return pinkNoiseBuffer;
  }
  const durationSec = 0.36;
  const length = Math.max(1, Math.floor(ctx.sampleRate * durationSec));
  const buffer = ctx.createBuffer(2, length, ctx.sampleRate);

  for (let ch = 0; ch < 2; ch += 1) {
    const data = buffer.getChannelData(ch);
    let b0 = 0;
    let b1 = 0;
    let b2 = 0;
    let b3 = 0;
    let b4 = 0;
    let b5 = 0;
    let b6 = 0;

    for (let i = 0; i < length; i += 1) {
      const white = Math.random() * 2 - 1;
      b0 = 0.99886 * b0 + white * 0.0555179;
      b1 = 0.99332 * b1 + white * 0.0750759;
      b2 = 0.96900 * b2 + white * 0.1538520;
      b3 = 0.86650 * b3 + white * 0.3104856;
      b4 = 0.55000 * b4 + white * 0.5329522;
      b5 = -0.7616 * b5 - white * 0.0168980;
      const pink = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362) * 0.11;
      b6 = white * 0.115926;
      data[i] = Math.max(-1, Math.min(1, pink));
    }
  }

  pinkNoiseBuffer = buffer;
  return buffer;
}

function safeDisconnect(nodes: AudioNode[]): void {
  for (const node of nodes) {
    try {
      node.disconnect();
    } catch {
      // Ignore already-disconnected nodes
    }
  }
}

/**
 * Returns whether 2100 tactile UI audio is currently enabled (persisted in localStorage).
 */
export function isSoundEnabled(): boolean {
  if (cachedEnabled === null) {
    cachedEnabled = readStoredPreference();
  }
  return cachedEnabled;
}

/**
 * Enables or disables 2100 tactile UI audio and persists preference in localStorage.
 */
export function setSoundEnabled(enabled: boolean): void {
  const next = Boolean(enabled);
  cachedEnabled = next;
  if (typeof window !== 'undefined') {
    try {
      window.localStorage.setItem(STORAGE_KEY, next ? 'true' : 'false');
    } catch {
      // Ignore storage quota / privacy mode errors
    }
  }
  if (!next && audioCtx && audioCtx.state === 'running') {
    void audioCtx.suspend().catch(() => {});
  }
  for (const listener of prefListeners) {
    try {
      listener(next);
    } catch {
      // Isolate listener failures
    }
  }
}

/**
 * Subscribes to sound enabled/disabled preference changes. Returns an unsubscribe cleanup fn.
 */
export function onSoundEnabledChange(listener: SoundPrefListener): () => void {
  prefListeners.add(listener);
  return () => {
    prefListeners.delete(listener);
  };
}

/**
 * Adjusts subtle master gain (clamped safely to [0, 0.35], default 0.14).
 */
export function setSoundMasterGain(gain: number): void {
  if (!Number.isFinite(gain)) return;
  masterGainLevel = Math.max(0, Math.min(0.35, gain));
}

export function getSoundMasterGain(): number {
  return masterGainLevel;
}

/**
 * Crisp 18ms high-Q frosted-glass tactile impulse for button clicks, pills & LiquidTabs glides.
 */
export function playGlassTick(pitchMultiplier = 1): void {
  const nowPerf = typeof performance !== 'undefined' ? performance.now() : Date.now();
  if (nowPerf - lastTickAtMs < 22) return;
  lastTickAtMs = nowPerf;

  withReadyAudioContext((ctx) => {
    try {
    const now = ctx.currentTime;
    const pitch = Math.max(0.65, Math.min(1.6, pitchMultiplier));
    const gainScale = masterGainLevel;

    const master = ctx.createGain();
    master.gain.setValueAtTime(gainScale, now);
    master.connect(ctx.destination);

    // Layer 1: High-Q resonant glass ping (18ms)
    const osc = ctx.createOscillator();
    const oscFilter = ctx.createBiquadFilter();
    const oscGain = ctx.createGain();

    osc.type = 'sine';
    osc.frequency.setValueAtTime(2560 * pitch, now);
    osc.frequency.exponentialRampToValueAtTime(1880 * pitch, now + 0.018);

    oscFilter.type = 'bandpass';
    oscFilter.frequency.setValueAtTime(2400 * pitch, now);
    oscFilter.Q.setValueAtTime(5.5, now);

    oscGain.gain.setValueAtTime(0.0001, now);
    oscGain.gain.linearRampToValueAtTime(0.85, now + 0.0018);
    oscGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.019);

    osc.connect(oscFilter);
    oscFilter.connect(oscGain);
    oscGain.connect(master);

    // Layer 2: Micro crystalline harmonic click (12ms overtone)
    const overtone = ctx.createOscillator();
    const overtoneGain = ctx.createGain();
    overtone.type = 'triangle';
    overtone.frequency.setValueAtTime(5180 * pitch, now);
    overtone.frequency.exponentialRampToValueAtTime(3820 * pitch, now + 0.012);

    overtoneGain.gain.setValueAtTime(0.0001, now);
    overtoneGain.gain.linearRampToValueAtTime(0.24, now + 0.001);
    overtoneGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.013);

    overtone.connect(overtoneGain);
    overtoneGain.connect(master);

    osc.start(now);
    overtone.start(now);
    osc.stop(now + 0.024);
    overtone.stop(now + 0.018);

    osc.onended = () => {
      safeDisconnect([osc, oscFilter, oscGain, overtone, overtoneGain, master]);
    };
    } catch {
      // Graceful silent no-op
    }
  });
}

/**
 * Airy filtered pink-noise spatial whoosh for manga page flips & filmstrip glides.
 */
export function playPageSwoosh(direction: 'next' | 'prev' = 'next'): void {
  withReadyAudioContext((ctx) => {
    try {
    const now = ctx.currentTime;
    const duration = 0.19;
    const isNext = direction === 'next';

    const master = ctx.createGain();
    master.gain.setValueAtTime(masterGainLevel * 0.95, now);
    master.connect(ctx.destination);

    // Filtered pink noise airflow
    const noise = ctx.createBufferSource();
    noise.buffer = getPinkNoiseBuffer(ctx);

    const filter = ctx.createBiquadFilter();
    filter.type = 'bandpass';
    filter.Q.setValueAtTime(1.35, now);
    filter.frequency.setValueAtTime(isNext ? 480 : 1580, now);
    filter.frequency.exponentialRampToValueAtTime(isNext ? 1920 : 560, now + 0.085);
    filter.frequency.exponentialRampToValueAtTime(isNext ? 760 : 940, now + duration);

    const env = ctx.createGain();
    env.gain.setValueAtTime(0.0001, now);
    env.gain.linearRampToValueAtTime(0.95, now + 0.036);
    env.gain.exponentialRampToValueAtTime(0.0001, now + duration);

    const nodesToCleanup: AudioNode[] = [noise, filter, env, master];

    if (typeof ctx.createStereoPanner === 'function') {
      const panner = ctx.createStereoPanner();
      panner.pan.setValueAtTime(isNext ? -0.26 : 0.26, now);
      panner.pan.linearRampToValueAtTime(isNext ? 0.26 : -0.26, now + duration);
      noise.connect(filter);
      filter.connect(env);
      env.connect(panner);
      panner.connect(master);
      nodesToCleanup.push(panner);
    } else {
      noise.connect(filter);
      filter.connect(env);
      env.connect(master);
    }

    // Whispered glass air shimmer
    const shimmer = ctx.createOscillator();
    const shimmerGain = ctx.createGain();
    shimmer.type = 'sine';
    shimmer.frequency.setValueAtTime(isNext ? 1120 : 980, now + 0.015);
    shimmer.frequency.exponentialRampToValueAtTime(isNext ? 1480 : 820, now + 0.13);

    shimmerGain.gain.setValueAtTime(0.0001, now + 0.015);
    shimmerGain.gain.linearRampToValueAtTime(0.11, now + 0.045);
    shimmerGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.14);

    shimmer.connect(shimmerGain);
    shimmerGain.connect(master);
    nodesToCleanup.push(shimmer, shimmerGain);

    noise.start(now, 0, duration + 0.02);
    shimmer.start(now + 0.015);
    shimmer.stop(now + 0.16);

    noise.onended = () => {
      safeDisconnect(nodesToCleanup);
    };
    } catch {
      // Graceful silent no-op
    }
  });
}

/**
 * Delicate crystalline harmonic chord when toggling a Living Panel or opening Ctrl+K Command Deck.
 */
export function playLivingChime(): void {
  withReadyAudioContext((ctx) => {
    try {
    const now = ctx.currentTime;
    const master = ctx.createGain();
    master.gain.setValueAtTime(masterGainLevel * 0.88, now);

    const lp = ctx.createBiquadFilter();
    lp.type = 'lowpass';
    lp.frequency.setValueAtTime(5400, now);
    lp.Q.setValueAtTime(0.7, now);

    lp.connect(master);
    master.connect(ctx.destination);

    // Delicate C6 - G6 - D7 crystal add9 bloom
    const notes: { freq: number; delay: number; amp: number; decay: number }[] = [
      { freq: 1046.5, delay: 0.0, amp: 0.42, decay: 0.34 },
      { freq: 1567.98, delay: 0.026, amp: 0.32, decay: 0.38 },
      { freq: 2349.32, delay: 0.056, amp: 0.2, decay: 0.42 },
    ];

    const nodesToCleanup: AudioNode[] = [lp, master];
    let lastOsc: OscillatorNode | null = null;

    for (const note of notes) {
      const start = now + note.delay;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();

      osc.type = 'sine';
      osc.frequency.setValueAtTime(note.freq, start);

      gain.gain.setValueAtTime(0.0001, start);
      gain.gain.linearRampToValueAtTime(note.amp, start + 0.008);
      gain.gain.exponentialRampToValueAtTime(0.0001, start + note.decay);

      osc.connect(gain);
      gain.connect(lp);

      // Subtle crystal bell partial
      const partial = ctx.createOscillator();
      const partialGain = ctx.createGain();
      partial.type = 'sine';
      partial.frequency.setValueAtTime(note.freq * 2.003, start);

      partialGain.gain.setValueAtTime(0.0001, start);
      partialGain.gain.linearRampToValueAtTime(note.amp * 0.14, start + 0.004);
      partialGain.gain.exponentialRampToValueAtTime(0.0001, start + note.decay * 0.45);

      partial.connect(partialGain);
      partialGain.connect(lp);

      osc.start(start);
      partial.start(start);
      osc.stop(start + note.decay + 0.03);
      partial.stop(start + note.decay * 0.5 + 0.02);

      nodesToCleanup.push(osc, gain, partial, partialGain);
      lastOsc = osc;
    }

    if (lastOsc) {
      lastOsc.onended = () => {
        safeDisconnect(nodesToCleanup);
      };
    }
    } catch {
      // Graceful silent no-op
    }
  });
}

/**
 * Warm ascending fifth harmonic aura chime on export completion & studio milestones.
 */
export function playSuccessAura(): void {
  withReadyAudioContext((ctx) => {
    try {
    const now = ctx.currentTime;
    const master = ctx.createGain();
    master.gain.setValueAtTime(masterGainLevel * 0.96, now);

    const warmth = ctx.createBiquadFilter();
    warmth.type = 'lowpass';
    warmth.frequency.setValueAtTime(4200, now);
    warmth.frequency.exponentialRampToValueAtTime(2400, now + 0.82);

    warmth.connect(master);
    master.connect(ctx.destination);

    const nodesToCleanup: AudioNode[] = [warmth, master];

    // Warm sub foundation (D4)
    const pad = ctx.createOscillator();
    const padGain = ctx.createGain();
    pad.type = 'triangle';
    pad.frequency.setValueAtTime(293.66, now);

    padGain.gain.setValueAtTime(0.0001, now);
    padGain.gain.linearRampToValueAtTime(0.22, now + 0.06);
    padGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.78);

    pad.connect(padGain);
    padGain.connect(warmth);
    pad.start(now);
    pad.stop(now + 0.82);
    nodesToCleanup.push(pad, padGain);

    // Ascending luminous fifths + major ninth bloom: D5 -> A5 -> E6 -> F#6
    const chimeNotes: { freq: number; delay: number; amp: number; decay: number }[] = [
      { freq: 587.33, delay: 0.0, amp: 0.36, decay: 0.46 },
      { freq: 880.0, delay: 0.068, amp: 0.34, decay: 0.52 },
      { freq: 1318.51, delay: 0.142, amp: 0.26, decay: 0.58 },
      { freq: 1479.98, delay: 0.215, amp: 0.22, decay: 0.62 },
    ];

    let lastOsc: OscillatorNode | null = null;
    for (const n of chimeNotes) {
      const start = now + n.delay;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();

      osc.type = 'sine';
      osc.frequency.setValueAtTime(n.freq, start);

      gain.gain.setValueAtTime(0.0001, start);
      gain.gain.linearRampToValueAtTime(n.amp, start + 0.012);
      gain.gain.exponentialRampToValueAtTime(0.0001, start + n.decay);

      osc.connect(gain);
      gain.connect(warmth);
      osc.start(start);
      osc.stop(start + n.decay + 0.04);

      nodesToCleanup.push(osc, gain);
      lastOsc = osc;
    }

    if (lastOsc) {
      lastOsc.onended = () => {
        safeDisconnect(nodesToCleanup);
      };
    }
    } catch {
      // Graceful silent no-op
    }
  });
}

/**
 * Cleanly closes the underlying AudioContext (optional teardown helper).
 */
export function disposeSoundEngine(): void {
  if (audioCtx && audioCtx.state !== 'closed') {
    void audioCtx.close().catch(() => {});
  }
  audioCtx = null;
  pinkNoiseBuffer = null;
}

export const TactileSoundEngine = {
  isSoundEnabled,
  setSoundEnabled,
  onSoundEnabledChange,
  setMasterGain: setSoundMasterGain,
  getMasterGain: getSoundMasterGain,
  playGlassTick,
  playPageSwoosh,
  playLivingChime,
  playSuccessAura,
  dispose: disposeSoundEngine,
} as const;
