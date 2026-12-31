import assert from 'node:assert/strict';
import test from 'node:test';
import { nativeChatBody } from '../src/lib/chat-transport.ts';
import { readOllamaReply } from '../src/lib/ollama-stream.ts';

const flush = () => new Promise(resolve => setImmediate(resolve));
function setup(start = async () => 42) {
    const channel = { onmessage() {} }, controller = new AbortController(), calls = [];
    const body = nativeChatBody({ model: 'qwen3:1.7b' }, controller.signal, async (cmd, args) => {
        calls.push({ cmd, args });
        if (cmd === 'start_chat') return start();
    }, channel);
    return { channel, controller, calls, body };
}

test('native transport preserves UTF-8 split across IPC chunks and timing metadata', async () => {
    const h = setup(); let text = '';
    const result = readOllamaReply(h.body, value => text += value);
    const bytes = new TextEncoder().encode('{"message":{"content":"你好"}}\n{"done":true,"eval_count":2}\n');
    for (const byte of bytes) h.channel.onmessage({ event: 'chunk', data: [byte] });
    h.channel.onmessage({ event: 'end' });
    assert.equal((await result).timing.outputTokens, 2);
    assert.equal(text, '你好');
});

test('abort before request ID arrives cancels the late native request and ignores late chunks', async () => {
    let release;
    const h = setup(() => new Promise(resolve => release = resolve));
    const result = readOllamaReply(h.body, () => assert.fail('late text'));
    const rejected = assert.rejects(result, { name: 'AbortError' });
    h.controller.abort();
    h.channel.onmessage({ event: 'chunk', data: [65] });
    release(81);
    await rejected; await flush();
    assert.ok(h.calls.some(c => c.cmd === 'cancel_chat' && c.args.requestId === 81));
});

test('native failures and premature EOF reject instead of leaving the reply pending', async () => {
    const h = setup();
    const rejected = assert.rejects(readOllamaReply(h.body, () => {}), /本机 Ollama/);
    h.channel.onmessage({ event: 'error', data: '无法连接本机 Ollama' });
    await rejected;
    const eof = setup();
    const incomplete = assert.rejects(readOllamaReply(eof.body, () => {}), /连接中断/);
    eof.channel.onmessage({ event: 'end' });
    await incomplete;
    const failed = setup(async () => { throw '启动失败'; });
    await assert.rejects(readOllamaReply(failed.body, () => {}), /启动失败/);
});

test('already aborted requests never start native work', async () => {
    const controller = new AbortController(); controller.abort();
    const body = nativeChatBody({}, controller.signal, () => assert.fail('unexpected invoke'), { onmessage() {} });
    await assert.rejects(readOllamaReply(body, () => {}), { name: 'AbortError' });
});

test('native transport accepts UTF-8 text IPC events directly', async () => {
    const h = setup(); let text = '';
    const result = readOllamaReply(h.body, value => text += value);
    h.channel.onmessage({ event: 'text', data: '{"message":{"content":"流畅"}}\n' });
    h.channel.onmessage({ event: 'text', data: '{"done":true,"eval_count":5}\n' });
    h.channel.onmessage({ event: 'end' });
    assert.equal((await result).timing.outputTokens, 5);
    assert.equal(text, '流畅');
});
