import assert from "node:assert/strict";
import test from "node:test";
import {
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
