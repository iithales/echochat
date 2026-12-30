// Optional browser regression test: all Tauri, Ollama and speech calls are mocked.
const { chromium } = await import(process.env.PLAYWRIGHT_MODULE || 'playwright');
import assert from 'node:assert/strict';
const browser = await chromium.launch({ headless: true, executablePath: process.env.CHROMIUM_EXECUTABLE_PATH });
const page = await browser.newPage({ viewport: { width: 1000, height: 740 } });
const errors = [];
page.on('pageerror', error => errors.push(error.message));
const requests = [];
const warmups = [];
await page.exposeFunction('__recordChatRequest', request => { requests.push(request); });
await page.addInitScript(() => {
    let state = JSON.parse(localStorage.getItem('chat-test') || 'null') || {
        sessions: [{ id: 1, title: '一小时前的问题', createdAt: Date.now() - 3600000, updatedAt: Date.now() - 30000 }],
        sessionId: 1, retentionSeconds: 259200, nextSession: 2, nextTurn: 3,
        turns: [
            { id: 1, sessionId: 1, question: '一小时前的问题', answer: '旧回答', status: 'complete', createdAt: Date.now() - 3600000 },
            { id: 2, sessionId: 1, question: '我叫小明', answer: '记住了。', status: 'complete', createdAt: Date.now() - 30000 },
        ],
    };
    let releaseSpeech;
    const recordings = new Map();
    window.__test = { holdChat: false, failSpeechStart: false, speechStops: 0, holdSpeech: false, failSave: false, truncated: false, failedStream: false,
        speechPreloads: 0, speechStarts: 0, spoken: [], replyText: null, voiceQueue: [], voiceText: '', microphoneFailure: false, holdTranscription: false, recordingId: 0 };
    const persist = () => localStorage.setItem('chat-test', JSON.stringify(state));
    const prune = () => {
        const cutoff = Date.now() - state.retentionSeconds * 1000;
        state.turns = state.turns.filter(t => t.createdAt > cutoff);
        state.sessions = state.sessions.filter(s => s.updatedAt > cutoff || state.turns.some(t => t.sessionId === s.id));
        for (const s of state.sessions) s.title = state.turns.find(t => t.sessionId === s.id)?.question.slice(0, 32) || '新对话';
    };
    const snapshot = () => { prune(); persist(); return structuredClone({ ...state, turns: state.turns.filter(t => t.sessionId === state.sessionId).slice(-50), hasOlder: false }); };
    window.__TAURI_INTERNALS__ = {
        transformCallback: () => 1,
        invoke: async (cmd, args = {}) => {
            switch (cmd) {
                case 'start_chat': {
                    window.__releaseChat = undefined;
                    await window.__recordChatRequest(args.request);
                    const sendChunk = chunk => args.onEvent.onmessage({ event: 'chunk', data:
                        [...new TextEncoder().encode(JSON.stringify(chunk) + '\n')] });
                    sendChunk({ message: { content: window.__test.replyText ?? '你叫小明。' } });
                    if (window.__test.holdChat) await new Promise(resolve => { window.__releaseChat = resolve; });
                    if (!window.__test.failedStream) sendChunk({ done: true, done_reason: window.__test.truncated ? 'length' : 'stop' });
                    args.onEvent.onmessage({ event: 'end' });
                    return 1;
                }
                case 'cancel_chat': return;
                case 'chat_snapshot': return snapshot();
                case 'chat_new_session': {
                    const now = Date.now();
                    const id = state.nextSession++;
                    state.sessions.unshift({ id, title: '新对话', createdAt: now, updatedAt: now });
                    state.sessionId = id;
                    return snapshot();
                }
                case 'chat_select_session': state.sessionId = args.sessionId; return snapshot();
                case 'chat_set_retention': state.retentionSeconds = args.seconds; return snapshot();
                case 'chat_older_turns': return { turns: [], hasOlder: false };
                case 'chat_begin_turn': {
                    const turn = { id: state.nextTurn++, sessionId: args.sessionId, question: args.question, answer: '', status: 'pending', createdAt: Date.now() };
                    state.turns.push(turn);
                    state.sessions.find(s => s.id === args.sessionId).updatedAt = turn.createdAt;
                    persist(); return structuredClone(turn);
                }
                case 'chat_finish_turn': {
                    if (window.__test.failSave) { window.__test.failSave = false; throw '模拟磁盘写入失败'; }
                    const turn = state.turns.find(t => t.id === args.turnId);
                    if (!turn) return false;
                    turn.answer = args.answer; turn.status = args.status; persist(); return true;
                }
                case 'prepare_speech': window.__test.speechPreloads++; throw new Error('Startup must not preload speech');
                case 'start_recording': {
                    if (window.__test.microphoneFailure) throw '没有可用的默认麦克风';
                    const id = ++window.__test.recordingId;
                    const recording = { finished: false, timer: undefined };
                    recording.timer = setInterval(() => {
                        if (!window.__test.voiceQueue.length) return;
                        window.__test.voiceText = window.__test.voiceQueue.shift();
                        recording.finished = true;
                        clearInterval(recording.timer);
                        args.onEvent.onmessage({ event: 'status', recordingId: id, finished: true, speaking: false });
                    }, 40);
                    recordings.set(id, recording);
                    return id;
                }
                case 'recording_status': {
                    return { finished: recordings.get(args.recordingId)?.finished ?? false, speaking: false };
                }
                case 'transcribe_wav':
                    if (window.__test.holdTranscription) await new Promise(resolve => { window.__releaseTranscription = resolve; });
                    return window.__test.voiceText;
                case 'cancel_recording':
                    clearInterval(recordings.get(args.recordingId)?.timer);
                    recordings.delete(args.recordingId);
                    return;
                case 'start_speech_with_events':
                    if (window.__test.failSpeechStart) throw '模拟语音模型加载失败';
                    window.__speechEvents = args.onEvent;
                    args.onEvent.onmessage('loading');
                    window.__test.speechStarts++;
                    return 1;
                case 'start_speech': window.__test.speechStarts++; return 1;
                case 'append_speech': window.__test.spoken.push(args.text); return;
                case 'finish_speech': if (window.__test.holdSpeech) await new Promise(resolve => { releaseSpeech = resolve; }); return;
                case 'stop_speech': window.__test.speechStops++; releaseSpeech?.(); return;
                default: throw new Error(`Unexpected command ${cmd}`);
            }
        }
    };
});
await page.route('**/ollama/api/chat', async route => {
    const request = route.request().postDataJSON();
    if (!request.stream) { warmups.push(request); return route.fulfill({ json: { done: true } }); }
    requests.push(request);
    const flags = await page.evaluate(() => window.__test);
    const chunks = [{ message: { content: '你叫小明。' } }];
    if (!flags.failedStream) chunks.push({ done: true, done_reason: flags.truncated ? 'length' : 'stop' });
    await route.fulfill({ contentType: 'application/x-ndjson', body: chunks.map(c => JSON.stringify(c)).join('\n') + '\n' });
});
const input = page.getByRole('textbox', { name: '输入你的问题' });
const send = page.getByRole('button', { name: '发送', exact: true });
const newChat = page.getByRole('button', { name: '＋ 新对话' });
async function idle() { await page.waitForFunction(() => {
    const input = document.querySelector('textarea');
    return input !== null && !input.disabled;
}); }
async function ask(text) { await input.fill(text); await send.click(); await idle(); }
try {
    await page.goto(process.env.CHAT_UI_URL || 'http://127.0.0.1:1430'); await idle();
    const pause = page.getByRole('combobox', { name: '说完后等待' });
    assert.equal(await pause.inputValue(), '1200');
    await pause.selectOption('800');
    await page.reload(); await idle();
    assert.equal(await pause.inputValue(), '800');
    await page.waitForTimeout(250);
    assert.equal(warmups.length, 0, 'startup must not preload the chat model');
    assert.equal(requests.length, 0);
    assert.equal(await page.evaluate(() => window.__test.speechPreloads), 0);
    await ask('那我叫什么？');
    assert.deepEqual(requests.at(-1).messages.slice(-3).map(m => m.content), ['我叫小明', '记住了。', '那我叫什么？']);
    await page.reload(); await idle();
    assert.equal(await page.getByText('那我叫什么？', { exact: true }).count(), 1);
    await newChat.click(); await idle();
    assert.equal(await page.getByText('那我叫什么？', { exact: true }).count(), 0);
    await ask('新会话的问题');
    assert.equal(requests.at(-1).messages.length, 2);
    await page.getByRole('navigation').getByRole('button').filter({ hasText: '一小时前的问题' }).click(); await idle();
    assert.equal(await page.getByText('那我叫什么？', { exact: true }).count(), 1);
    await page.getByRole('button', { name: '记录保留设置' }).click();
    await page.getByRole('button', { name: '3 分钟', exact: true }).click();
    await page.getByRole('button', { name: '保存并清理过期记录' }).click(); await idle();
    assert.equal(await page.getByText('一小时前的问题', { exact: true }).count(), 0);
    let state = await page.evaluate(() => JSON.parse(localStorage.getItem('chat-test')));
    assert.equal(state.retentionSeconds, 180);
    assert.ok(state.sessions.some(s => s.title === '我叫小明'));
    await page.reload(); await idle();
    await page.getByRole('button', { name: '记录保留设置' }).click();
    assert.deepEqual(await page.locator('input[type=number]').evaluateAll(nodes => nodes.map(n => n.value)), ['0', '0', '3']);
    await page.getByRole('button', { name: '记录保留设置' }).click();
    await page.evaluate(() => { window.__test.holdSpeech = true; });
    await input.fill('测试停止朗读'); await send.click();
    await page.getByText('正在加载语音模型…', { exact: true }).waitFor();
    await page.evaluate(() => window.__speechEvents.onmessage('synthesizing'));
    await page.getByText('正在生成语音…', { exact: true }).waitFor();
    await page.evaluate(() => window.__speechEvents.onmessage('playing'));
    await page.getByText('正在朗读…', { exact: true }).waitFor();
    state = await page.evaluate(() => JSON.parse(localStorage.getItem('chat-test')));
    assert.equal(state.turns.at(-1).status, 'complete');
    await page.getByRole('button', { name: '停止回答和朗读' }).click(); await idle();
    await page.evaluate(() => { window.__test.holdSpeech = false; window.__test.failSave = true; });
    await input.fill('测试保存失败'); await send.click();
    const retry = page.getByRole('button', { name: '重试保存回答' });
    await retry.waitFor();
    await page.waitForFunction(() => Array.from(document.querySelectorAll('button')).some(b => b.textContent === '重试保存回答' && !b.disabled));
    assert.ok(await newChat.isDisabled());
    await retry.click(); await idle();
    state = await page.evaluate(() => JSON.parse(localStorage.getItem('chat-test')));
    assert.equal(state.turns.at(-1).status, 'complete');
    await page.evaluate(() => { window.__test.failedStream = true; });
    await ask('会失败的问题');
    state = await page.evaluate(() => JSON.parse(localStorage.getItem('chat-test')));
    assert.equal(state.turns.at(-1).status, 'failed');
    assert.equal(state.turns.at(-1).answer, '你叫小明。');
    await page.evaluate(() => { window.__test.failedStream = false; window.__test.truncated = true; });
    await ask('会截断的问题');
    assert.ok(!requests.at(-1).messages.some(m => m.content === '会失败的问题'));
    state = await page.evaluate(() => JSON.parse(localStorage.getItem('chat-test')));
    assert.equal(state.turns.at(-1).status, 'truncated');
    await page.evaluate(() => { window.__test.truncated = false; });
    await ask('继续聊');
    assert.ok(!requests.at(-1).messages.some(m => m.content === '会截断的问题'));

    // Loading begins while text is streaming; no speech text is sent until saved.
    const beforeEarly = await page.evaluate(() => ({ starts: window.__test.speechStarts, spoken: window.__test.spoken.length }));
    await page.evaluate(() => { window.__test.holdChat = true; });
    await input.fill('测试提前准备语音'); await send.click();
    await page.waitForFunction(starts => window.__test.speechStarts > starts, beforeEarly.starts);
    assert.equal(await page.evaluate(() => window.__test.spoken.length), beforeEarly.spoken);
    await page.evaluate(() => window.__releaseChat()); await idle();
    assert.equal(await page.evaluate(() => window.__test.spoken.length), beforeEarly.spoken + 1);
    // A loading failure does not abort the text stream or lose the full answer.
    await page.evaluate(() => { window.__test.holdChat = false; window.__test.failSpeechStart = true; });
    await ask('测试模型准备失败');
    state = await page.evaluate(() => JSON.parse(localStorage.getItem('chat-test')));
    assert.equal(state.turns.at(-1).status, 'complete');
    assert.equal(state.turns.at(-1).answer, '你叫小明。');
    await page.evaluate(() => { window.__test.failSpeechStart = false; window.__test.holdChat = true; });
    const stops = await page.evaluate(() => window.__test.speechStops);
    await input.fill('测试准备时停止'); await send.click();
    await page.waitForFunction(() => typeof window.__releaseChat === 'function');
    await page.getByRole('button', { name: '停止回答和朗读' }).click();
    await page.evaluate(() => window.__releaseChat()); await idle();
    assert.ok(await page.evaluate(() => window.__test.speechStops) > stops);
    await page.evaluate(() => { window.__test.holdChat = false; });

    // Long replies retain their full text and speak only an explicit notice.
    await page.evaluate(() => { window.__test.replyText = '长'.repeat(601); });
    await ask('测试长回答');
    state = await page.evaluate(() => JSON.parse(localStorage.getItem('chat-test')));
    assert.equal(state.turns.at(-1).answer, '长'.repeat(601));
    assert.equal(state.turns.at(-1).status, 'complete');
    assert.equal(await page.evaluate(() => window.__test.spoken.at(-1)), '回答较长，完整内容已显示在屏幕上。');
    assert.match(await page.locator('.notice').innerText(), /完整文字已保留/);
    const replyMode = page.getByRole('combobox', { name: '文字提问回复方式' });
    await replyMode.selectOption('text');
    const starts = await page.evaluate(() => window.__test.speechStarts);
    await ask('详细解释');
    assert.equal(requests.at(-1).options.num_predict, 2048);
    assert.equal(await page.evaluate(() => window.__test.speechStarts), starts);
    await page.reload(); await idle();
    assert.equal(await replyMode.inputValue(), 'text');
    await page.evaluate(() => { window.__test.replyText = null; });

    const microphone = page.getByRole('button', { name: '开始通话', exact: true });
    const hangup = page.getByRole('button', { name: '结束通话', exact: true });
    async function listening() { await page.getByText('通话中 · 请直接说话', { exact: true }).waitFor(); }
    async function say(text) {
        await page.evaluate(text => { window.__test.voiceQueue.push(text); }, text);
        await page.getByText(text, { exact: true }).first().waitFor();
        await listening();
    }
    await input.fill('保留我的文字草稿');
    const beforeCall = requests.length;
    await microphone.click(); await listening();
    assert.ok(await newChat.isDisabled());
    assert.ok(await input.isDisabled());
    assert.equal(await page.getByRole('button', { name: '说完发送' }).count(), 0);
    await page.waitForTimeout(400);
    assert.equal(requests.length, beforeCall);
    await say('这是语音提问');
    assert.equal(requests.at(-1).messages.at(-1).content, '这是语音提问');
    assert.equal(requests.at(-1).options.num_predict, 384, 'calls stay in voice mode even when typed replies are text-only');
    assert.equal(await page.evaluate(() => window.__test.spoken.at(-1)), '你叫小明。');
    await say('继续语音聊天');
    assert.deepEqual(requests.at(-1).messages.slice(-3).map(m => m.content), ['这是语音提问', '你叫小明。', '继续语音聊天']);
    assert.equal(await input.inputValue(), '保留我的文字草稿');
    state = await page.evaluate(() => JSON.parse(localStorage.getItem('chat-test')));
    assert.equal(state.turns.at(-1).status, 'complete');

    // No capture is opened until the preceding reply has actually stopped playing.
    await page.evaluate(() => { window.__test.holdSpeech = true; window.__test.voiceQueue.push('播放期间挂断'); });
    await page.getByText('正在加载语音模型…', { exact: true }).waitFor();
    await page.evaluate(() => window.__speechEvents.onmessage('synthesizing'));
    await page.getByText('正在生成语音…', { exact: true }).waitFor();
    await page.evaluate(() => window.__speechEvents.onmessage('playing'));
    await page.getByText('正在朗读…', { exact: true }).waitFor();
    const captures = await page.evaluate(() => window.__test.recordingId);
    await page.waitForTimeout(500);
    assert.equal(await page.evaluate(() => window.__test.recordingId), captures);
    await hangup.click(); await idle();
    await page.waitForTimeout(600);
    assert.equal(await page.evaluate(() => window.__test.recordingId), captures);
    await page.evaluate(() => { window.__test.holdSpeech = false; });
    assert.equal(await input.inputValue(), '保留我的文字草稿');
    await input.fill('');

    const beforeCancel = requests.length;
    await page.evaluate(() => { window.__test.holdTranscription = true; window.__test.voiceQueue.push('不应该发送'); });
    await microphone.click();
    await page.getByText('正在识别你说的话…', { exact: true }).waitFor();
    await hangup.click(); await idle();
    await page.evaluate(() => { window.__releaseTranscription(); window.__test.holdTranscription = false; });
    await page.waitForTimeout(600);
    assert.equal(requests.length, beforeCancel);

    // Empty ASR text resumes listening without a user message or error.
    await page.evaluate(() => { window.__test.voiceQueue.push(''); });
    await microphone.click();
    const initialCaptures = await page.evaluate(() => window.__test.recordingId);
    await page.waitForFunction(id => window.__test.recordingId > id, initialCaptures);
    await listening();
    assert.equal(requests.length, beforeCancel);
    assert.equal(await page.getByRole('alert').count(), 0);
    await hangup.click(); await idle();

    await page.evaluate(() => { window.__test.microphoneFailure = true; });
    await microphone.click(); await idle();
    assert.match(await page.getByRole('alert').innerText(), /没有可用的默认麦克风/);
    await page.evaluate(() => { window.__test.microphoneFailure = false; });
    await microphone.click(); await listening();
    await say('再次语音提问');
    await hangup.click(); await idle();
    await page.screenshot({ path: '/tmp/echochat-chat-memory.png', fullPage: true });
    await page.setViewportSize({ width: 800, height: 600 });
    await page.getByRole('button', { name: '记录保留设置' }).click();
    await page.screenshot({ path: '/tmp/echochat-chat-settings.png', fullPage: true });
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);
    assert.deepEqual(errors, []);
    console.log('PASS: history, retention, playback, save recovery, hands-free multi-turn calls, automatic resume, no capture during playback, hang-up, silent/empty audio, draft preservation, missing microphone, recovery and 800×600 layout. All model/audio calls mocked.');
} finally { await browser.close(); }
