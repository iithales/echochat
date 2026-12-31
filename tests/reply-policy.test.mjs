import test from 'node:test';
import assert from 'node:assert/strict';
import { createSpeechBudget, speechPlan, MAX_SPEECH_BYTES, LONG_REPLY_NOTICE, TRUNCATED_REPLY_NOTICE } from '../src/lib/reply-policy.ts';
import { chatRequest } from '../src/lib/chat-request.ts';

test('speech boundaries count UTF-8 bytes and preserve the complete original answer', () => {
    assert.equal(speechPlan('中'.repeat(600), 'voice').text, '中'.repeat(600));
    const answer = '中'.repeat(600) + '🙂';
    const plan = speechPlan(answer, 'voice');
    assert.equal(plan.text, LONG_REPLY_NOTICE);
    assert.match(plan.notice, /完整文字已保留/);
    assert.equal(answer.length, 602);
    assert.equal(speechPlan('a'.repeat(MAX_SPEECH_BYTES), 'voice').text.length, MAX_SPEECH_BYTES);
    assert.equal(speechPlan('🙂'.repeat(451), 'voice').text, LONG_REPLY_NOTICE);
});

test('text mode never requests speech, truncated voice replies speak a clear notice', () => {
    assert.equal(speechPlan('长'.repeat(3000), 'text').text, '');
    assert.equal(speechPlan('尚未说完的回答', 'voice', true).text, TRUNCATED_REPLY_NOTICE);
    assert.equal(speechPlan('你好。', 'voice').text, '你好。');
});

test('reply modes change output budget and instructions while preserving user question and history', () => {
    const history = [{ question: '之前的问题', answer: '之前的回答' }];
    const voice = chatRequest('请详细说明', history, 'voice');
    const text = chatRequest('请详细说明', history, 'text');
    assert.equal(voice.options.num_predict, 384);
    assert.equal(text.options.num_predict, 2048);
    assert.equal(voice.options.num_ctx, text.options.num_ctx);
    assert.deepEqual(voice.messages.slice(1), text.messages.slice(1));
    assert.match(voice.messages[0].content, /120个汉字/);
    assert.doesNotMatch(text.messages[0].content, /120个汉字/);
});

test('createSpeechBudget streams chunks up to MAX_SPEECH_BYTES and stops cleanly on overflow', () => {
    const budget = createSpeechBudget(10);
    assert.equal(budget.take('你好'), '你好');
    assert.equal(budget.used, 6);
    assert.equal(budget.overflowed, false);
    assert.equal(budget.take('世界'), '');
    assert.equal(budget.overflowed, true);
    assert.equal(budget.take('a'), '');
});
