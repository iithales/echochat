import assert from "node:assert/strict";
import test from "node:test";
import { readOllamaReply } from "../src/lib/ollama-stream.ts";

test("reports Ollama timings in milliseconds without exposing reasoning", async () => {
    const parts = [];
    const data = { message: { thinking: "hidden", content: "你好" }, done: true,
        load_duration: 25_000_000, prompt_eval_duration: 100_000_000, eval_duration: 300_000_000,
        prompt_eval_count: 80, eval_count: 12 };
    const result = await readOllamaReply(stream(new TextEncoder().encode(JSON.stringify(data))), t => parts.push(t));
    assert.deepEqual(result, { truncated: false, timing: {
        modelLoadMs: 25, promptMs: 100, generationMs: 300, inputTokens: 80, outputTokens: 12,
    } });
    assert.deepEqual(parts, ["你好"]);
});

function stream(bytes, size = 1) {
    let offset = 0;
    return new ReadableStream({
        pull(controller) {
            if (offset === bytes.length) return controller.close();
            const end = Math.min(offset + size, bytes.length);
            controller.enqueue(bytes.slice(offset, end));
            offset = end;
        },
    });
}

test("preserves Chinese UTF-8 across network boundaries and handles a final line without newline", async () => {
    const bytes = new TextEncoder().encode(
        '{"message":{"content":"你好"},"done":false}\n' +
        '{"message":{"content":"，世界。"},"done":true}',
    );
    const parts = [];
    await readOllamaReply(stream(bytes), text => parts.push(text));
    assert.deepEqual(parts, ["你好", "，世界。"]);
});

test("delivers partial text before the reply completes", async () => {
    let controller;
    const body = new ReadableStream({ start(value) { controller = value; } });
    const parts = [];
    const reading = readOllamaReply(body, text => parts.push(text));
    controller.enqueue(new TextEncoder().encode('{"message":{"content":"第一句"}}\n'));
    await new Promise(resolve => setImmediate(resolve));
    assert.deepEqual(parts, ["第一句"]);
    controller.enqueue(new TextEncoder().encode('{"done":true}\n'));
    await reading;
});

test("propagates stream errors and rejects truncated replies", async () => {
    const encode = text => new TextEncoder().encode(text);
    await assert.rejects(readOllamaReply(stream(encode('{"error":"model failed"}\n')), () => {}), /model failed/);
    await assert.rejects(readOllamaReply(stream(encode('{"message":{"content":"部分回复"}}\n')), () => {}), /连接中断/);
});

test("propagates cancellation without treating partial output as a complete answer", async () => {
    const body = new ReadableStream({
        start(controller) { controller.error(new DOMException("Cancelled", "AbortError")); },
    });
    await assert.rejects(readOllamaReply(body, () => {}), { name: "AbortError" });
});

async function answerFrom(parts) {
    const lines = parts.map(content => JSON.stringify({ message: { content } }));
    lines.push(JSON.stringify({ done: true }));
    const output = [];
    await readOllamaReply(stream(new TextEncoder().encode(lines.join("\n"))), text => output.push(text));
    return output.join("");
}

test("filters reasoning before delivery even when tags arrive one character at a time", async () => {
    const text = "<think>这里是内部草稿🙂</think>你好。<analysis>再检查一下</analysis>这是回答。";
    assert.equal(await answerFrom([...text]), "你好。这是回答。");
    // 覆盖每个可能的模型增量边界，不能假设标签在单个 content 内。
    for (let i = 0; i <= text.length; i++) {
        assert.equal(await answerFrom([text.slice(0, i), text.slice(i)]), "你好。这是回答。");
    }
});

test("ignores separate reasoning fields and hides unfinished reasoning", async () => {
    const bytes = new TextEncoder().encode(
        JSON.stringify({ message: { thinking: "草稿", reasoning_content: "分析", content: "答案" } }) + "\n" +
        JSON.stringify({ done: true }),
    );
    const output = [];
    await readOllamaReply(stream(bytes), text => output.push(text));
    assert.deepEqual(output, ["答案"]);
    assert.equal(await answerFrom(["公开回答。<think>未闭合的思考"]), "公开回答。");
    assert.equal(await answerFrom(["<THINK>外层<think>内层</think>仍在思考</THINK>答案"]), "答案");
    assert.equal(await answerFrom(["答案<thi"]), "答案");
});

test("preserves ordinary markup, comparisons and Unicode", async () => {
    const text = "1 < 2，<b>你好🙂</b>，比较符号 <";
    assert.equal(await answerFrom([...text]), text);
});

test("never forwards hidden text while waiting for the closing tag", async () => {
    let controller;
    const body = new ReadableStream({ start(value) { controller = value; } });
    const output = [];
    const reading = readOllamaReply(body, text => output.push(text));
    const send = content => controller.enqueue(new TextEncoder().encode(JSON.stringify({ message: { content } }) + "\n"));
    send("<thi");
    send("nk>需要隐藏的内容");
    await new Promise(resolve => setImmediate(resolve));
    assert.deepEqual(output, []);
    send("</think>直接回答。");
    await new Promise(resolve => setImmediate(resolve));
    assert.deepEqual(output, ["直接回答。"]);
    controller.enqueue(new TextEncoder().encode('{"done":true}\n'));
    await reading;
});

test("reports length-limited replies so they are not remembered as complete answers", async () => {
    const result = await readOllamaReply(stream(new TextEncoder().encode(
        '{"message":{"content":"未完整的回答"},"done":true,"done_reason":"length"}\n'
    )), () => {});
    assert.equal(result.truncated, true);
});

test("reports malformed NDJSON lines with a clear transport error", async () => {
    await assert.rejects(
        readOllamaReply(stream(new TextEncoder().encode("{not-valid-json\n")), () => {}),
        /无法解析/,
    );
});
