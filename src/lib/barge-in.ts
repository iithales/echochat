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

export interface BargeInLevel {
  monitorId: number;
  micRms: number;
  referenceRms: number;
}

type Invoke = <T>(command: string, args?: Record<string, unknown>) => Promise<T>;
type LevelChannel = { onmessage: (level: BargeInLevel) => void };

/**
 * Coordinates the optional native RMS monitor with evaluateBargeIn() during active
 * voice-call playback, guaranteeing at-most-once interruption and clean teardown.
 */
export class BargeInMonitor {
  private invoke: Invoke;
  private createChannel: () => LevelChannel;
  private onInterrupt: () => void;
  private now: () => number;
  private config: BargeInConfig;
  private state: BargeInState | undefined;
  private channel: LevelChannel | undefined;
  private monitorId: number | undefined;
  private opening: Promise<number> | undefined;
  private active = false;
  private triggered = false;
  private stoppedIds = new Set<number>();

  constructor(
    invoke: Invoke,
    createChannel: () => LevelChannel,
    onInterrupt: () => void,
    config: BargeInConfig = DEFAULT_BARGE_IN_CONFIG,
    now: () => number = () => Date.now(),
  ) {
    this.invoke = invoke;
    this.createChannel = createChannel;
    this.onInterrupt = onInterrupt;
    this.config = config;
    this.now = now;
  }

  private async stopMonitorId(id: number) {
    if (this.stoppedIds.has(id)) return;
    this.stoppedIds.add(id);
    if (this.stoppedIds.size > 16) {
      const oldest = this.stoppedIds.values().next().value;
      if (oldest !== undefined) this.stoppedIds.delete(oldest);
    }
    await this.invoke("stop_barge_in_monitor", { monitorId: id }).catch(() => {});
  }

  async start(config: BargeInConfig = this.config) {
    this.config = config;
    if (!config.enabled || this.active) return;
    this.active = true;
    this.triggered = false;
    this.state = createBargeInState(this.now());
    const channel = this.createChannel();
    this.channel = channel;
    channel.onmessage = level => {
      if (!this.active || this.triggered || !this.state) return;
      if (this.monitorId !== undefined && level.monitorId !== this.monitorId) return;
      const evaluation = evaluateBargeIn(this.config, this.state, {
        nowMs: this.now(),
        micRms: level.micRms,
        referenceRms: level.referenceRms,
        vadSpeech: level.micRms >= this.config.minMicRms,
      });
      this.state = evaluation.nextState;
      if (evaluation.shouldInterrupt) {
        this.triggered = true;
        void this.stop();
        this.onInterrupt();
      }
    };
    const opening = this.invoke<number>("start_barge_in_monitor", { onLevel: channel });
    this.opening = opening;
    try {
      const id = await opening;
      if (!this.active) {
        await this.stopMonitorId(id);
        return;
      }
      this.monitorId = id;
    } catch {
      // Exclusive audio hardware or missing mic must not break normal playback.
      this.active = false;
      if (this.channel) {
        this.channel.onmessage = () => {};
        this.channel = undefined;
      }
    } finally {
      if (this.opening === opening) this.opening = undefined;
    }
  }

  async stop() {
    this.active = false;
    this.state = undefined;
    if (this.channel) {
      this.channel.onmessage = () => {};
      this.channel = undefined;
    }
    const id = this.monitorId;
    const opening = this.opening;
    this.monitorId = undefined;
    const pendingId = id ?? await opening?.catch(() => undefined);
    if (pendingId !== undefined) {
      await this.stopMonitorId(pendingId);
    }
  }
}
