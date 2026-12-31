import assert from "node:assert/strict";
import test from "node:test";
import { SpeechStream } from "../src/lib/speech-stream.ts";

const delay = ms => new Promise(resolve => setTimeout(resolve, ms));

test("Qwen streams coalesced chunks before finish and stopping discards unsent text", async () => {
    const calls = [];
    const invoke = async (command, args) => {
        calls.push({ command, args });
        if (command === "start_speech") return 19;
    };
    const speech = new SpeechStream(invoke, error => assert.fail(String(error)), "qwen");
    for (const text of "你好，世界🙂。") speech.push(text);
    await delay(40);
    assert.deepEqual(calls.map(c => c.command), ["start_speech", "append_speech"]);
    assert.equal(calls[1].args.text, "你好，世界🙂。");
    await speech.finish();
    assert.deepEqual(calls.map(c => c.command), ["start_speech", "append_speech", "finish_speech"]);
    const stopped = new SpeechStream(invoke, error => assert.fail(String(error)), "qwen");
    stopped.push("不要朗读"); await stopped.stop(); await stopped.finish();
    assert.equal(calls.filter(c => c.command === "append_speech").length, 1);
});

test("selected voice engine is bound to the session at startup", async () => {
    const calls = [];
    const speech = new SpeechStream(async (command, args) => {
        calls.push({ command, args });
        if (command === "start_speech") return 11;
    }, error => assert.fail(String(error)), "kokoro");
    await speech.stop();
    assert.deepEqual(calls[0], { command: "start_speech", args: { engine: "kokoro" } });
});
function deferred() {
    let resolve, reject;
    const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
    return { promise, resolve, reject };
}

test("speech stages arrive before startup resolves; stopped sessions cannot update the next reply", async () => {
    const ready = deferred();
    const stages = [];
    const channel = { onmessage() {} };
    const speech = new SpeechStream(async (command, args) => {
        if (command === "start_speech_with_events") {
            assert.equal(args.engine, "qwen");
            args.onEvent.onmessage("loading");
            return ready.promise;
        }
    }, error => assert.fail(String(error)), "qwen", { channel, onStage: stage => stages.push(stage) });
    assert.deepEqual(stages, ["loading"]);
    const stopping = speech.stop();
    channel.onmessage("synthesizing");
    ready.resolve(12);
    await stopping;
    const nextChannel = { onmessage() {} };
    const next = new SpeechStream(async () => 13, error => assert.fail(String(error)), "qwen",
        { channel: nextChannel, onStage: stage => stages.push(stage) });
    nextChannel.onmessage("synthesizing");
    channel.onmessage("playing");
    assert.deepEqual(stages, ["loading", "synthesizing"]);
    await next.stop();
});

test("playback stages remain live during finish and close after success or failure", async () => {
    for (const failed of [false, true]) {
        const gate = deferred();
        const channel = { onmessage() {} };
        const stages = [];
        const speech = new SpeechStream(async command => {
            if (command === "start_speech_with_events") return 14;
            if (command === "finish_speech") {
                await gate.promise;
                if (failed) throw new Error("播放失败");
            }
        }, error => assert.fail(String(error)), "qwen", { channel, onStage: stage => stages.push(stage) });
        speech.push("你好。");
        const finishing = speech.finish();
        channel.onmessage("synthesizing");
        await delay(0);
        channel.onmessage("playing");
        gate.resolve();
        if (failed) await assert.rejects(finishing, /播放失败/);
        else await finishing;
        channel.onmessage("loading");
        assert.deepEqual(stages, ["synthesizing", "playing"]);
        await speech.stop();
    }
});

test("sends text before EOF, keeps order, and finishes only after queued sends", async () => {
    const calls = [];
    const appendGate = deferred();
    const speech = new SpeechStream(async (command, args) => {
        calls.push({ command, args });
        if (command === "start_speech") return 7;
        if (command === "append_speech") await appendGate.promise;
    }, error => assert.fail(String(error)));
    speech.push("第一句。");
    await delay(40);
    assert.equal(calls[1].command, "append_speech");
    assert.equal(calls[1].args.text, "第一句。");
    // 第一次发送暂未完成时，仍能继续接收并显示后面的文字。
    speech.push("第二句");
    speech.push("和结尾🙂");
    const timing = { firstTextMs: 80, textCompleteMs: 300, generationMs: 220 };
    const finishing = speech.finish(timing);
    await delay(0);
    assert.equal(calls.some(c => c.command === "finish_speech"), false);
    appendGate.resolve();
    await finishing;
    assert.deepEqual(calls.map(c => c.command), ["start_speech", "append_speech", "append_speech", "finish_speech"]);
    assert.deepEqual(calls.at(-1).args.timing, timing);
    assert.equal(calls.filter(c => c.command === "append_speech").map(c => c.args.text).join(""), "第一句。第二句和结尾🙂");
    assert.ok(calls.slice(1).every(c => c.args.sessionId === 7));
});

test("stop during startup reclaims the session and never sends pending text", async () => {
    const ready = deferred();
    const calls = [];
    const speech = new SpeechStream(async (command, args) => {
        calls.push({ command, args });
        if (command === "start_speech") return ready.promise;
    }, error => assert.fail(String(error)));
    speech.push("不应该被朗读");
    const stopping = speech.stop();
    ready.resolve(8);
    await stopping;
    await speech.stop();
    await speech.finish();
    assert.deepEqual(calls, [
        { command: "start_speech", args: undefined },
        { command: "stop_speech", args: { sessionId: 8 } },
    ]);
});

test("queue errors surface immediately and prevent further text delivery", async () => {
    const errors = [];
    const calls = [];
    const speech = new SpeechStream(async command => {
        calls.push(command);
        if (command === "start_speech") return 9;
        if (command === "append_speech") throw new Error("模型失败");
    }, error => errors.push(error));
    speech.push("第一句。");
    await delay(40);
    assert.equal(errors.length, 1);
    speech.push("后续文字");
    await assert.rejects(speech.finish(), /模型失败/);
    await speech.stop();
    assert.deepEqual(calls, ["start_speech", "append_speech", "stop_speech"]);
});

test("startup failures are observed even before any text arrives", async () => {
    const errors = [];
    const speech = new SpeechStream(async () => { throw new Error("启动失败"); }, error => errors.push(error));
    await delay(0);
    assert.equal(errors.length, 1);
    await assert.rejects(speech.finish(), /启动失败/);
    await speech.stop();
});

test("stop interrupts a finish that is waiting for playback", async () => {
    const played = deferred();
    const calls = [];
    const speech = new SpeechStream(async command => {
        calls.push(command);
        if (command === "start_speech") return 10;
        if (command === "finish_speech") await played.promise;
        if (command === "stop_speech") played.resolve();
    }, error => assert.fail(String(error)));
    speech.push("待播放文字");
    const finishing = speech.finish();
    await delay(0);
    assert.ok(calls.includes("finish_speech"));
    await speech.stop();
    await finishing;
    assert.equal(calls.at(-1), "stop_speech");
});

test("finish after stop ignores rejected startup and detaches channel listener", async () => {
    const ready = deferred();
    const stages = [];
    const channel = { onmessage() {} };
    const speech = new SpeechStream(async command => {
        if (command === "start_speech_with_events") return ready.promise;
    }, () => assert.fail("stopped session must not surface startup failure"), "qwen", {
        channel,
        onStage: stage => stages.push(stage),
    });
    const stopping = speech.stop();
    ready.reject(new Error("startup boom"));
    await stopping;
    await speech.finish();
    channel.onmessage("playing");
    assert.deepEqual(stages, []);
});

test("forwards optional language locale to start_speech_with_events", async () => {
    const calls = [];
    const channel = { onmessage() {} };
    const speech = new SpeechStream(
        async (command, args) => {
            calls.push({ command, args });
            if (command === "start_speech_with_events") return 21;
        },
        error => assert.fail(String(error)),
        "qwen",
        { channel, onStage: () => {} },
        "en",
    );
    await speech.stop();
    assert.equal(calls[0].command, "start_speech_with_events");
    assert.equal(calls[0].args.engine, "qwen");
    assert.equal(calls[0].args.lang, "en");
});
