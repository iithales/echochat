import assert from "node:assert/strict";
import test from "node:test";
import { chatRequest, warmChat } from "../src/lib/chat-request.ts";

test("warm-up loads the same model without generating an answer or sending user text", async () => {
    let sent;
    const controller = new AbortController();
    await warmChat(controller.signal, async (url, options) => {
        assert.equal(url, "/ollama/api/chat");
        assert.equal(options.signal, controller.signal);
        sent = JSON.parse(options.body);
        return new Response(JSON.stringify({ done: true, done_reason: "load" }));
    });
    assert.deepEqual(sent.messages, []);
    assert.equal(sent.stream, false);
    assert.equal(sent.model, chatRequest("问题").model);
    assert.equal(sent.keep_alive, chatRequest("问题").keep_alive);
    assert.equal(sent.think, false);
    assert.equal(chatRequest("问题").think, false);
    assert.deepEqual(sent.options, chatRequest("问题").options);
    assert.equal(chatRequest("问题").messages.at(-1).content, "问题");
});

test("warm-up propagates service failures and cancellation", async () => {
    const signal = new AbortController().signal;
    await assert.rejects(warmChat(signal, async () => new Response("", { status: 503 })), /503/);
    await assert.rejects(warmChat(signal, async () => new Response('{"error":"model missing"}')), /model missing/);
    await assert.rejects(warmChat(signal, async () => { throw new DOMException("stopped", "AbortError"); }), { name: "AbortError" });
});
