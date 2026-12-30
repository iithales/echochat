// Configurable voice barge-in gate for half-duplex / AEC-backed playback.
// Prevents speaker-to-microphone acoustic echo loops from falsely interrupting TTS.

export interface BargeInConfig {
  enabled: boolean;
  /** Minimum RMS level of microphone signal to consider as speech. */
  minMicRms: number;
  /** Required ratio of mic RMS over playback reference RMS when AEC is not hardware-backed. */
  minEchoRatio: number;
  /** Number of consecutive frames passing the gate before triggering interruption. */
  confirmFrames: number;
  /** Cooldown after playback starts (ms) to ignore initial speaker transient. */
  startGraceMs: number;
  /** Whether hardware or software AEC is active on the capture stream. */
  aecActive: boolean;
}

export const DEFAULT_BARGE_IN_CONFIG: BargeInConfig = {
  enabled: false,
  minMicRms: 0.035,
  minEchoRatio: 1.8,
  confirmFrames: 3,
  startGraceMs: 250,
  aecActive: false,
};

export interface BargeInState {
  consecutiveHits: number;
  playbackStartedAtMs: number;
}

export function createBargeInState(playbackStartedAtMs: number): BargeInState {
  return {
    consecutiveHits: 0,
    playbackStartedAtMs,
  };
}

export interface BargeInSample {
  nowMs: number;
  micRms: number;
  referenceRms: number;
  vadSpeech: boolean;
}

export function evaluateBargeIn(
  config: BargeInConfig,
  state: BargeInState,
  sample: BargeInSample,
): { shouldInterrupt: boolean; nextState: BargeInState } {
  if (!config.enabled) {
    return {
      shouldInterrupt: false,
      nextState: { ...state, consecutiveHits: 0 },
    };
  }

  if (sample.nowMs - state.playbackStartedAtMs < config.startGraceMs) {
    return {
      shouldInterrupt: false,
      nextState: { ...state, consecutiveHits: 0 },
    };
  }

  const meetsEnergy = sample.micRms >= config.minMicRms;
  const referenceFloor = Math.max(sample.referenceRms, 1e-4);
  const passesEchoGate = config.aecActive || sample.micRms >= referenceFloor * config.minEchoRatio;

  if (sample.vadSpeech && meetsEnergy && passesEchoGate) {
    const hits = state.consecutiveHits + 1;
    const shouldInterrupt = hits >= Math.max(1, config.confirmFrames);
    return {
      shouldInterrupt,
      nextState: { ...state, consecutiveHits: shouldInterrupt ? 0 : hits },
    };
  }

  return {
    shouldInterrupt: false,
    nextState: { ...state, consecutiveHits: 0 },
  };
}
