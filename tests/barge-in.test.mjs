import assert from "node:assert/strict";
import test from "node:test";
import {
  BargeInMonitor,
  DEFAULT_BARGE_IN_CONFIG,
  createBargeInState,
  evaluateBargeIn,
} from "../src/lib/barge-in.ts";

test("disabled barge-in never interrupts playback", () => {
  const state = createBargeInState(0);
  const res = evaluateBargeIn(DEFAULT_BARGE_IN_CONFIG, state, {
    nowMs: 1000,
    micRms: 0.5,
    referenceRms: 0.01,
    vadSpeech: true,
  });
  assert.equal(res.shouldInterrupt, false);
  assert.equal(res.nextState.consecutiveHits, 0);
});

test("ignores acoustic echo during grace period and when below echo ratio", () => {
  const config = { ...DEFAULT_BARGE_IN_CONFIG, enabled: true, confirmFrames: 2 };
  let state = createBargeInState(100);

  // Grace period
  let res = evaluateBargeIn(config, state, {
    nowMs: 200,
    micRms: 0.2,
    referenceRms: 0.02,
    vadSpeech: true,
  });
  assert.equal(res.shouldInterrupt, false);
  state = res.nextState;

  // Echo too loud relative to mic
  res = evaluateBargeIn(config, state, {
    nowMs: 500,
    micRms: 0.05,
    referenceRms: 0.05,
    vadSpeech: true,
  });
  assert.equal(res.shouldInterrupt, false);
  assert.equal(res.nextState.consecutiveHits, 0);
});

test("triggers interruption after consecutive confirmed speech frames", () => {
  const config = { ...DEFAULT_BARGE_IN_CONFIG, enabled: true, confirmFrames: 2 };
  let state = createBargeInState(0);

  let res = evaluateBargeIn(config, state, {
    nowMs: 500,
    micRms: 0.12,
    referenceRms: 0.03,
    vadSpeech: true,
  });
  assert.equal(res.shouldInterrupt, false);
  assert.equal(res.nextState.consecutiveHits, 1);
  state = res.nextState;

  res = evaluateBargeIn(config, state, {
    nowMs: 550,
    micRms: 0.14,
    referenceRms: 0.03,
    vadSpeech: true,
  });
  assert.equal(res.shouldInterrupt, true);
  assert.equal(res.nextState.consecutiveHits, 0);
});

test("allows lower echo ratio when hardware or software AEC is active", () => {
  const config = {
    ...DEFAULT_BARGE_IN_CONFIG,
    enabled: true,
    aecActive: true,
    confirmFrames: 1,
  };
  const state = createBargeInState(0);
  const res = evaluateBargeIn(config, state, {
    nowMs: 500,
    micRms: 0.05,
    referenceRms: 0.1,
    vadSpeech: true,
  });
  assert.equal(res.shouldInterrupt, true);
});

test("BargeInMonitor does nothing when disabled by default", async () => {
  const calls = [];
  const monitor = new BargeInMonitor(
    async cmd => { calls.push(cmd); return 1; },
    () => ({ onmessage() {} }),
    () => assert.fail("disabled monitor must not interrupt"),
  );
  await monitor.start();
  assert.deepEqual(calls, []);
});

test("BargeInMonitor interrupts once after confirmed speech and stops native monitor", async () => {
  const calls = [];
  let channel;
  let nowMs = 0;
  let interrupts = 0;
  const monitor = new BargeInMonitor(
    async (cmd, args) => {
      calls.push({ cmd, args });
      if (cmd === "start_barge_in_monitor") {
        channel = args.onLevel;
        return 7;
      }
    },
    () => ({ onmessage() {} }),
    () => { interrupts++; },
    { ...DEFAULT_BARGE_IN_CONFIG, enabled: true, confirmFrames: 2, startGraceMs: 200 },
    () => nowMs,
  );
  await monitor.start();
  nowMs = 100;
  channel.onmessage({ monitorId: 7, micRms: 0.2, referenceRms: 0.02 });
  nowMs = 300;
  channel.onmessage({ monitorId: 7, micRms: 0.15, referenceRms: 0.03 });
  assert.equal(interrupts, 0);
  nowMs = 340;
  channel.onmessage({ monitorId: 7, micRms: 0.16, referenceRms: 0.03 });
  assert.equal(interrupts, 1);
  // Extra late frames cannot double-trigger.
  nowMs = 380;
  channel.onmessage({ monitorId: 7, micRms: 0.2, referenceRms: 0.01 });
  assert.equal(interrupts, 1);
  await monitor.stop();
  const stops = calls.filter(c => c.cmd === "stop_barge_in_monitor" && c.args.monitorId === 7);
  assert.equal(stops.length, 1);
});

test("BargeInMonitor releases late-opened monitor when stopped during startup", async () => {
  let resolveOpen;
  const calls = [];
  const monitor = new BargeInMonitor(
    async (cmd, args) => {
      calls.push({ cmd, args });
      if (cmd === "start_barge_in_monitor") return new Promise(r => { resolveOpen = r; });
    },
    () => ({ onmessage() {} }),
    () => assert.fail("stopped monitor must not interrupt"),
    { ...DEFAULT_BARGE_IN_CONFIG, enabled: true },
  );
  const starting = monitor.start();
  const stopping = monitor.stop();
  resolveOpen(15);
  await Promise.all([starting, stopping]);
  const stops = calls.filter(c => c.cmd === "stop_barge_in_monitor" && c.args.monitorId === 15);
  assert.equal(stops.length, 1);
});
