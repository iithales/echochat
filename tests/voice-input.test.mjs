import assert from 'node:assert/strict';
import test from 'node:test';
import { VoiceInput } from '../src/lib/voice-input.ts';

function deferred() {
    let resolve, reject;
    const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
    return { promise, resolve, reject };
}
const flush = () => new Promise(resolve => setImmediate(resolve));
async function advance(t, ms) { t.mock.timers.tick(ms); await flush(); }
function harness(t, { invoke = async () => undefined, reply = async () => {}, events = false } = {}) {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const calls = [], states = [], texts = [], errors = [], utterances = [];
    let nextId = 0, text = '';
    const voice = new VoiceInput(async (command, args) => {
        calls.push({ command, args });
        const result = await invoke(command, args);
        if (result !== undefined) return result;
        if (command === 'start_recording') return ++nextId;
        if (command === 'recording_status') {
            const finished = utterances.length > 0;
            if (finished) text = utterances.shift();
            return { finished, speaking: false };
        }
        if (command === 'transcribe_wav') return text;
    }, state => states.push(state), async text => { texts.push(text); await reply(text); }, error => errors.push(error),
        events ? () => ({ onmessage: () => {} }) : undefined);
    t.after(() => voice.cancel());
    return { voice, calls, states, texts, errors, utterances };
}

test('one call automatically sends multiple utterances, waiting for playback before reopening', async t => {
    const playback = deferred();
    const h = harness(t, { reply: async () => playback.promise });
    await h.voice.start();
    h.utterances.push('你好');
    await advance(t, 200);
    assert.deepEqual(h.texts, ['你好']);
    assert.equal(h.states.at(-1).phase, 'replying');
    await advance(t, 5000);
    assert.equal(h.calls.filter(c => c.command === 'start_recording').length, 1);
    playback.resolve(); await flush(); await advance(t, 250);
    assert.equal(h.states.at(-1).phase, 'recording');
    h.utterances.push('继续聊');
    await advance(t, 200);
    assert.deepEqual(h.texts, ['你好', '继续聊']);
    assert.equal(h.calls.filter(c => c.command === 'transcribe_wav').length, 2);
    assert.deepEqual(h.errors, []);
});

test('selected pause duration is retained for every turn of a call', async t => {
    const h = harness(t);
    await h.voice.start(1200);
    h.utterances.push('你好'); await advance(t, 200); await advance(t, 250);
    assert.deepEqual(h.calls.filter(c => c.command === 'start_recording').map(c => c.args.silenceMs), [1200, 1200]);
    await h.voice.cancel(); await h.voice.start(600);
    assert.equal(h.calls.filter(c => c.command === 'start_recording').at(-1).args.silenceMs, 600);
    await h.voice.cancel(); await h.voice.start();
    assert.equal(h.calls.filter(c => c.command === 'start_recording').at(-1).args.silenceMs, 800);
});

test('long silence stays in the call and never sends an empty question', async t => {
    const h = harness(t);
    await h.voice.start();
    await advance(t, 70_000);
    assert.deepEqual(h.texts, []);
    assert.equal(h.states.at(-1).phase, 'recording');
    h.utterances.push('');
    await advance(t, 200); await advance(t, 400);
    assert.deepEqual(h.texts, []);
    assert.equal(h.states.at(-1).phase, 'recording');
    assert.deepEqual(h.errors, []);
});

test('hang-up during recognition discards late text without reopening the microphone', async t => {
    const pending = deferred();
    const h = harness(t, { invoke: async cmd => cmd === 'transcribe_wav' ? pending.promise : undefined });
    await h.voice.start(); h.utterances.push('不应该发送');
    await advance(t, 200);
    assert.equal(h.states.at(-1).phase, 'transcribing');
    await h.voice.cancel();
    pending.resolve('不应该发送'); await flush(); await advance(t, 1000);
    assert.deepEqual(h.texts, []);
    assert.equal(h.states.at(-1).phase, 'idle');
    assert.equal(h.calls.filter(c => c.command === 'start_recording').length, 1);
});

test('hang-up while playback is pending prevents automatic resume', async t => {
    const pending = deferred();
    const h = harness(t, { reply: async () => pending.promise });
    await h.voice.start(); h.utterances.push('问题'); await advance(t, 200);
    await h.voice.cancel(); pending.resolve(); await flush(); await advance(t, 1000);
    assert.equal(h.states.at(-1).phase, 'idle');
    assert.equal(h.calls.filter(c => c.command === 'start_recording').length, 1);
});

test('unmount during microphone opening releases the late capture without UI updates', async t => {
    const pending = deferred();
    const h = harness(t, { invoke: async cmd => cmd === 'start_recording' ? pending.promise : undefined });
    const start = h.voice.start(); h.voice.dispose(); pending.resolve(73);
    await start; await flush();
    assert.ok(h.calls.some(c => c.command === 'cancel_recording' && c.args.recordingId === 73));
    assert.deepEqual(h.texts, []);
    assert.equal(h.states.length, 1);
});

test('slow status calls never overlap and a late endpoint after hang-up is ignored', async t => {
    const pending = deferred();
    const h = harness(t, { invoke: async cmd => cmd === 'recording_status' ? pending.promise : undefined });
    await h.voice.start(); await advance(t, 200); await advance(t, 5000);
    assert.equal(h.calls.filter(c => c.command === 'recording_status').length, 1);
    await h.voice.cancel(); pending.resolve({ finished: true, speaking: true }); await flush();
    assert.ok(!h.calls.some(c => c.command === 'transcribe_wav'));
});

test('device or reply failures end the call without retry loops', async t => {
    const h = harness(t, { invoke: async cmd => { if (cmd === 'start_recording') throw new Error('没有麦克风'); } });
    await h.voice.start();
    assert.match(h.errors[0], /没有麦克风/);
    assert.equal(h.states.at(-1).phase, 'idle');
    await advance(t, 5000);
    assert.equal(h.calls.length, 1);
});

test('failed answer stops the automatic call loop', async t => {
    const h = harness(t, { reply: async () => { throw new Error('回答未保存'); } });
    await h.voice.start(); h.utterances.push('问题'); await advance(t, 200);
    assert.match(h.errors[0], /回答未保存/);
    assert.equal(h.states.at(-1).phase, 'idle');
    await advance(t, 5000);
    assert.equal(h.calls.filter(c => c.command === 'start_recording').length, 1);
});

test('native endpoint sends immediately, once, before the heartbeat deadline', async t => {
    const h = harness(t, { events: true, invoke: async cmd => cmd === 'transcribe_wav' ? '主动通知' : undefined });
    await h.voice.start();
    const channel = h.calls[0].args.onEvent;
    const receive = channel.onmessage;
    receive({ event: 'status', recordingId: 1, finished: false, speaking: true });
    assert.equal(h.states.at(-1).speaking, true);
    receive({ event: 'status', recordingId: 1, finished: true, speaking: false });
    receive({ event: 'status', recordingId: 1, finished: true, speaking: false });
    await flush();
    assert.deepEqual(h.texts, ['主动通知']);
    assert.equal(h.calls.filter(c => c.command === 'recording_status').length, 0);
    assert.equal(h.calls.filter(c => c.command === 'transcribe_wav').length, 1);
    await advance(t, 400);
    receive({ event: 'error', recordingId: 1, message: '上一轮的迟到错误' });
    assert.equal(h.states.at(-1).phase, 'recording');
    assert.deepEqual(h.errors, []);
});

test('native endpoint arriving before start returns is buffered until the ID is known', async t => {
    const pending = deferred();
    const h = harness(t, { events: true, invoke: async (cmd, args) => {
        if (cmd === 'start_recording') {
            args.onEvent.onmessage({ event: 'status', recordingId: 71, finished: true, speaking: false });
            return pending.promise;
        }
        if (cmd === 'transcribe_wav') return '早到的事件';
    } });
    const starting = h.voice.start(); await flush();
    assert.deepEqual(h.texts, []);
    pending.resolve(71); await starting; await flush();
    assert.deepEqual(h.texts, ['早到的事件']);
});

test('heartbeat renews the lease and its late failure cannot cancel the next utterance', async t => {
    const pending = deferred();
    const h = harness(t, { events: true, invoke: async cmd => {
        if (cmd === 'recording_status') return pending.promise;
        if (cmd === 'transcribe_wav') return '第一轮';
    } });
    await h.voice.start();
    await advance(t, 1999);
    assert.equal(h.calls.filter(c => c.command === 'recording_status').length, 0);
    await advance(t, 1);
    assert.equal(h.calls.filter(c => c.command === 'recording_status').length, 1);
    h.calls[0].args.onEvent.onmessage({ event: 'status', recordingId: 1, finished: true, speaking: false });
    await flush(); await advance(t, 400);
    assert.equal(h.states.at(-1).phase, 'recording');
    pending.reject(new Error('旧录音已取出')); await flush();
    assert.deepEqual(h.errors, []);
    assert.equal(h.states.at(-1).phase, 'recording');
});

test('native errors release the microphone and events after hang-up cannot send', async t => {
    const h = harness(t, { events: true });
    await h.voice.start();
    const receive = h.calls[0].args.onEvent.onmessage;
    receive({ event: 'error', recordingId: 1, message: '麦克风已断开' });
    await flush();
    assert.match(h.errors[0], /麦克风已断开/);
    assert.ok(h.calls.some(c => c.command === 'cancel_recording' && c.args.recordingId === 1));
    receive({ event: 'status', recordingId: 1, finished: true, speaking: false });
    await flush(); await advance(t, 5000);
    assert.deepEqual(h.texts, []);
    assert.equal(h.states.at(-1).phase, 'idle');
});

test('heartbeat recovers a missed endpoint notification without duplicate transcription', async t => {
    const h = harness(t, { events: true });
    await h.voice.start();
    h.utterances.push('补查完成的录音');
    await advance(t, 2000);
    assert.deepEqual(h.texts, ['补查完成的录音']);
    assert.equal(h.calls.filter(c => c.command === 'transcribe_wav').length, 1);
});

test('a successful stale heartbeat cannot finish a newer capture', async t => {
    const pending = deferred();
    const h = harness(t, { events: true, invoke: async cmd => {
        if (cmd === 'recording_status') return pending.promise;
        if (cmd === 'transcribe_wav') return '第一轮';
    } });
    await h.voice.start(); await advance(t, 2000);
    h.calls[0].args.onEvent.onmessage({ event: 'status', recordingId: 1, finished: true, speaking: false });
    await flush(); await advance(t, 400);
    pending.resolve({ finished: true, speaking: false }); await flush();
    assert.equal(h.calls.filter(c => c.command === 'transcribe_wav').length, 1);
    assert.equal(h.states.at(-1).phase, 'recording');
    assert.deepEqual(h.errors, []);
});

test('cancelling while opening issues cancel_recording exactly once', async t => {
    const opening = deferred();
    const h = harness(t, { invoke: async cmd => cmd === 'start_recording' ? opening.promise : undefined });
    const starting = h.voice.start();
    const cancelling = h.voice.cancel();
    opening.resolve(42);
    await Promise.all([starting, cancelling]);
    const cancels = h.calls.filter(c => c.command === 'cancel_recording' && c.args.recordingId === 42);
    assert.equal(cancels.length, 1);
});

test('multiple early native events arriving before start resolves are replayed in order', async t => {
    const opening = deferred();
    let capturedChannel;
    const h = harness(t, {
        events: true,
        invoke: async (cmd, args) => {
            if (cmd === 'start_recording') { capturedChannel = args.onEvent; return opening.promise; }
            if (cmd === 'transcribe_wav') return '早到的语音';
        },
    });
    const starting = h.voice.start();
    capturedChannel.onmessage({ event: 'status', recordingId: 7, finished: false, speaking: true });
    capturedChannel.onmessage({ event: 'status', recordingId: 7, finished: true, speaking: false });
    opening.resolve(7);
    await starting;
    await flush();
    assert.ok(h.states.some(s => s.phase === 'recording' && s.speaking === true));
    assert.deepEqual(h.texts, ['早到的语音']);
});
