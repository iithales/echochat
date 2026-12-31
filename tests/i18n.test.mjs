import assert from "node:assert/strict";
import test from "node:test";
import { MESSAGES, formatTimestamp, resolveLocale } from "../src/lib/i18n.ts";
import { chatRequest } from "../src/lib/chat-request.ts";
import { speechPlan, LONG_REPLY_NOTICE_EN, TRUNCATED_REPLY_NOTICE_EN } from "../src/lib/reply-policy.ts";

test("zh and en message dictionaries define identical keys", () => {
    assert.deepEqual(Object.keys(MESSAGES.zh).sort(), Object.keys(MESSAGES.en).sort());
    assert.deepEqual(
        Object.keys(MESSAGES.zh.turnStatus).sort(),
        Object.keys(MESSAGES.en.turnStatus).sort(),
    );
});

test("resolveLocale defaults to zh and accepts en", () => {
    assert.equal(resolveLocale("en"), "en");
    assert.equal(resolveLocale("zh"), "zh");
    assert.equal(resolveLocale(null), "zh");
    assert.equal(resolveLocale("fr"), "zh");
    assert.ok(formatTimestamp(Date.UTC(2026, 0, 15, 9, 30), "en").length > 0);
});

test("English locale switches system prompts and speech notices cleanly", () => {
    const voice = chatRequest("Hello", [], "voice", "en");
    assert.match(voice.messages[0].content, /English voice assistant/);
    const text = chatRequest("Explain", [], "text", "en");
    assert.match(text.messages[0].content, /helpful local assistant/);

    assert.equal(speechPlan("a".repeat(2000), "voice", false, "en").text, LONG_REPLY_NOTICE_EN);
    assert.equal(speechPlan("partial", "voice", true, "en").text, TRUNCATED_REPLY_NOTICE_EN);
});
