import assert from "node:assert/strict";
import test from "node:test";
import { ChatMemory, RECENT_TURN_LIMIT, retentionSeconds } from "../src/lib/chat-memory.ts";
import { chatRequest, CHAT_INPUT_BUDGET, CHAT_SYSTEM, messageCost } from "../src/lib/chat-request.ts";

const turn = (id, overrides = {}) => ({ id, sessionId: 1, question: `问题${id}`, answer: `回答${id}`, createdAt: 1000, status: "complete", ...overrides });
const snapshot = (turns, overrides = {}) => ({ sessionId: 1, retentionSeconds: 180, turns, sessions: [], hasOlder: false, ...overrides });

test("memory contains only current session, recent records and complete nonexpired turns", () => {
    const memory = new ChatMemory();
    memory.replace(snapshot([
        turn(1, { createdAt: 0 }),
        turn(2, { sessionId: 2 }),
        turn(3, { status: "pending" }),
        turn(4, { status: "failed" }),
        turn(5, { status: "interrupted" }),
        turn(6, { status: "truncated" }),
        turn(7),
    ]), 180000);
    assert.deepEqual(memory.completed(180000).map(t => t.id), [7]);
    assert.deepEqual(memory.completed(181000), []);
    memory.replace(snapshot([turn(8, { sessionId: 2 })], { sessionId: 2 }), 1000);
    assert.deepEqual(memory.completed(1000).map(t => t.id), [8]);
    memory.replace(snapshot(Array.from({ length: 1000 }, (_, i) => turn(i))), 1000);
    assert.equal(memory.turns.length, RECENT_TURN_LIMIT);
    assert.equal(memory.turns[0].id, 950);
});

test("request carries complete question/answer pairs in chronological order", () => {
    const request = chatRequest("那我叫什么？", [{ question: "我叫小明", answer: "记住了。" }]);
    assert.deepEqual(request.messages, [
        { role: "system", content: CHAT_SYSTEM },
        { role: "user", content: "我叫小明" },
        { role: "assistant", content: "记住了。" },
        { role: "user", content: "那我叫什么？" },
    ]);
    assert.deepEqual(chatRequest().options, request.options);
    assert.deepEqual(chatRequest("新会话").messages.map(m => m.role), ["system", "user"]);
});

test("asking what I just said includes the preceding user turn and the current question exactly once", () => {
    const memory = new ChatMemory();
    const currentQuestion = "我刚才说什么了？";
    memory.replace(snapshot([turn(1, {
        question: "你在干什么呢",
        answer: "我现在在处理用户的问题，正在回答关于我当前的任务。",
    })]), 2000);
    const request = chatRequest(currentQuestion, memory.completed(2000));
    assert.deepEqual(request.messages.slice(1), [
        { role: "user", content: "你在干什么呢" },
        { role: "assistant", content: "我现在在处理用户的问题，正在回答关于我当前的任务。" },
        { role: "user", content: currentQuestion },
    ]);
    assert.equal(request.messages.filter(m => m.content === currentQuestion).length, 1);
    assert.ok(request.messages.reduce((n, m) => n + messageCost(m.content), 0) <= CHAT_INPUT_BUDGET);
    // A new conversation or expired history must not invent a preceding user turn.
    memory.replace(snapshot([], { sessionId: 2 }), 2000);
    assert.deepEqual(chatRequest(currentQuestion, memory.completed(2000)).messages.slice(1), [
        { role: "user", content: currentQuestion },
    ]);
});

test("context budgeting keeps a recent suffix of whole pairs and preserves the new question", () => {
    const history = Array.from({ length: 100 }, (_, i) => ({ question: `问题${i}🙂`, answer: "回答中文🙂".repeat(15) }));
    const request = chatRequest("最新问题", history);
    assert.ok(request.messages.length < history.length * 2 + 2);
    assert.ok(request.messages.length > 2);
    assert.ok(request.messages.reduce((n, m) => n + messageCost(m.content), 0) <= CHAT_INPUT_BUDGET);
    assert.equal(request.messages.at(-1).content, "最新问题");
    assert.deepEqual(request.messages.slice(-3, -1), [
        { role: "user", content: history.at(-1).question },
        { role: "assistant", content: history.at(-1).answer },
    ]);
    assert.equal((request.messages.length - 2) % 2, 0);
    const huge = { question: "完整问题", answer: "长".repeat(5000) };
    assert.equal(chatRequest("继续", [history[0], huge]).messages.length, 2);
    assert.equal(huge.answer.length, 5000);
    assert.throws(() => chatRequest("超长问题".repeat(5000)), /缩短/);
});

test("several Chinese conversation turns retain the user's earlier correction", () => {
    const history = [
        { question: "我周五去杭州。", answer: "你计划周五去杭州。" },
        { question: "改一下，是周六去苏州，不去杭州。", answer: "行程改为周六去苏州。" },
        ...Array.from({ length: 5 }, (_, i) => ({
            question: `第${i + 1}个准备事项，出门前需要注意什么？`,
            answer: "出发前确认天气和车票，带好证件与充电器。".repeat(10),
        })),
    ];
    const request = chatRequest("我最终哪天去哪里？", history);
    assert.deepEqual(request.messages.slice(1, -1), history.flatMap(turn => [
        { role: "user", content: turn.question },
        { role: "assistant", content: turn.answer },
    ]));
    assert.ok(request.messages.reduce((n, m) => n + messageCost(m.content), 0) <= CHAT_INPUT_BUDGET);
});

test("rolling durations support presets and combined days/hours/minutes and reject invalid input", () => {
    assert.equal(retentionSeconds(3, 0, 0), 259200);
    assert.equal(retentionSeconds(0, 3, 0), 10800);
    assert.equal(retentionSeconds(0, 0, 3), 180);
    assert.equal(retentionSeconds(3, 3, 3), 270180);
    for (const values of [[0, 0, 0], [-1, 1, 1], [NaN, 1, 1], [undefined, 0, 3], [0, 0, 1.5], [3651, 0, 0], [Infinity, 0, 0]]) {
        assert.throws(() => retentionSeconds(...values));
    }
});
