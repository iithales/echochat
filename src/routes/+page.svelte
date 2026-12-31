<script lang="ts">
import { Channel, invoke } from "@tauri-apps/api/core";
import { onMount, tick } from "svelte";
import { chatRequest } from "$lib/chat-request";
import { ChatMemory, retentionSeconds, type ChatSnapshot, type ChatTurn, type TurnPage, type TurnStatus } from "$lib/chat-memory";
import { readOllamaReply } from "$lib/ollama-stream";
import { nativeChatBody, type ChatEvent } from "$lib/chat-transport";
import { SpeechStream, type SpeechStage } from "$lib/speech-stream";
import { VoiceInput, type VoiceState, type RecordingEvent } from "$lib/voice-input";
import { createSpeechBudget, speechPlan, TRUNCATED_REPLY_NOTICE, type ReplyMode } from "$lib/reply-policy";

const memory = new ChatMemory();
let snapshot = $state<ChatSnapshot | null>(null);
let older = $state<ChatTurn[]>([]);
let hasOlder = $state(false);
let databaseBusy = $state(true);
let content = $state("");
let answer = $state("");
let liveQuestion = $state("");
let liveTurnId = $state<number | null>(null);
let unsaved = $state<{ turnId: number; answer: string; status: TurnStatus } | null>(null);
let phase = $state<"idle" | "thinking" | "speaking" | "stopping">("idle");
let speechStage = $state<SpeechStage | "preparing">("preparing");
const speechStatus = $derived(speechStage === "loading" ? "正在加载语音模型…" : speechStage === "synthesizing" ? "正在生成语音…" : speechStage === "playing" ? "正在朗读…" : "正在准备语音…");
let errorMessage = $state("");
let notice = $state("");
let replyController: AbortController | undefined;
let activeSpeech: SpeechStream | undefined;
let stopRequested = false;
let days = $state(3);
let hours = $state(0);
let minutes = $state(0);
let settingsOpen = $state(false);
let silenceMs = $state(800);
let replyMode = $state<ReplyMode>("voice");
let settingsInitialized = false;
let lastRefreshAt = 0;
let disposed = false;
let backgroundSyncing = false;
let messagesElement: HTMLDivElement;
let followMessages = $state(true);
let voiceState = $state<VoiceState>({ phase: "idle", speaking: false });
const voiceInput = new VoiceInput(invoke, state => { voiceState = state; }, async text => {
	await recognize(text);
	if (errorMessage || unsaved) throw new Error(errorMessage || "回答尚未保存");
}, message => { errorMessage = message; }, () => new Channel<RecordingEvent>());
const inCall = $derived(voiceState.phase !== "idle");
const locked = $derived(databaseBusy || phase !== "idle" || unsaved !== null || voiceState.phase !== "idle");
const visibleTurns = $derived([...older, ...(snapshot?.turns ?? [])].filter(turn => turn.id !== liveTurnId));

$effect(() => {
	// Scroll only while the reader is already following the newest answer.
	void visibleTurns.length; void answer; void liveQuestion;
	if (followMessages) void tick().then(() => { if (messagesElement) messagesElement.scrollTop = messagesElement.scrollHeight; });
});

function applySnapshot(next: ChatSnapshot, resetOlder = false) {
	const changed = snapshot?.sessionId !== next.sessionId;
	memory.replace(next);
	const cutoff = Date.now() - next.retentionSeconds * 1000;
	const firstId = next.turns[0]?.id ?? Infinity;
	older = changed || resetOlder ? [] : older.filter(turn => turn.createdAt > cutoff && turn.id < firstId);
	snapshot = { ...next, turns: [...memory.turns] };
	if (changed || resetOlder || older.length === 0) hasOlder = next.hasOlder;
	if (!settingsInitialized) {
		days = Math.floor(next.retentionSeconds / 86400);
		hours = Math.floor(next.retentionSeconds % 86400 / 3600);
		minutes = Math.floor(next.retentionSeconds % 3600 / 60);
		settingsInitialized = true;
	}
}

async function refresh() {
	applySnapshot(await invoke<ChatSnapshot>("chat_snapshot"));
	lastRefreshAt = Date.now();
}

async function databaseAction(action: () => Promise<void>) {
	if (locked) return;
	databaseBusy = true;
	errorMessage = "";
	try { await action(); }
	catch (error) { errorMessage = String(error); }
	finally { databaseBusy = false; }
}

async function newSession() {
	await databaseAction(async () => {
		applySnapshot(await invoke<ChatSnapshot>("chat_new_session"), true);
		followMessages = true;
		content = ""; answer = ""; liveQuestion = ""; liveTurnId = null; notice = "";
	});
}

async function selectSession(sessionId: number) {
	await databaseAction(async () => {
		applySnapshot(await invoke<ChatSnapshot>("chat_select_session", { sessionId }), true);
		followMessages = true;
		content = ""; answer = ""; liveQuestion = ""; liveTurnId = null; notice = "";
	});
}

async function loadOlder() {
	await databaseAction(async () => {
		const beforeId = older[0]?.id ?? snapshot?.turns[0]?.id;
		if (!beforeId || !snapshot) return;
		followMessages = false;
		const previousHeight = messagesElement?.scrollHeight ?? 0;
		const previousTop = messagesElement?.scrollTop ?? 0;
		const page = await invoke<TurnPage>("chat_older_turns", { sessionId: snapshot.sessionId, beforeId });
		older = [...page.turns, ...older];
		hasOlder = page.hasOlder;
		await tick();
		if (messagesElement) messagesElement.scrollTop = previousTop + messagesElement.scrollHeight - previousHeight;
	});
}

async function saveRetention() {
	await databaseAction(async () => {
		const seconds = retentionSeconds(days, hours, minutes);
		applySnapshot(await invoke<ChatSnapshot>("chat_set_retention", { seconds }), true);
		notice = "保留时长已保存，过期记录已清理。";
		settingsOpen = false;
	});
}

onMount(() => {
    disposed = false;
    try {
        const saved = Number(localStorage.getItem("echochat.silenceMs"));
        silenceMs = saved === 600 || saved === 800 || saved === 1200 ? saved : 800;
    } catch {}
    try { replyMode = localStorage.getItem("echochat.replyMode") === "text" ? "text" : "voice"; } catch {}
	void refresh().catch(error => { if (!disposed) errorMessage = `加载聊天记录失败：${String(error)}`; })
		.finally(() => { if (!disposed) databaseBusy = false; });
	// Load models only on demand. Loading both at mount can exhaust RAM
	// before the user has even started a conversation.
	// Run periodic retention sync in the background without flipping databaseBusy,
	// so typing and IME composition in <textarea> are never interrupted or blurred.
	const cleanup = setInterval(() => {
		if (disposed) return;
		memory.prune();
		if (snapshot) {
			const cutoff = Date.now() - snapshot.retentionSeconds * 1000;
			const nextTurns = snapshot.turns.filter(turn => turn.createdAt > cutoff);
			snapshot = { ...snapshot, turns: nextTurns,
				sessions: snapshot.sessions.filter(session => session.id === snapshot!.sessionId || session.updatedAt > cutoff) };
			older = older.filter(turn => turn.createdAt > cutoff);
		}
		if (!locked && !backgroundSyncing) {
			backgroundSyncing = true;
			void refresh().catch(error => { if (!disposed) errorMessage = `刷新聊天记录失败：${String(error)}`; })
				.finally(() => { backgroundSyncing = false; });
		}
	}, 15000);
	return () => {
		disposed = true;
		stopRequested = true;
		clearInterval(cleanup);
		replyController?.abort();
		void activeSpeech?.stop().catch(() => {});
		voiceInput.dispose();
	};
});

async function saveAnswer() {
	if (!unsaved) return;
	const saved = await invoke<boolean>("chat_finish_turn", unsaved);
	unsaved = null;
	if (!saved) notice = "这轮问答已超过保留时长，未重新写入历史。";
}

async function retrySave() {
	if (!unsaved || phase !== "idle" || databaseBusy) return;
	databaseBusy = true; errorMessage = "";
	try { await saveAnswer(); await refresh(); liveTurnId = null; answer = ""; liveQuestion = ""; }
	catch (error) { errorMessage = `保存失败：${String(error)}`; }
	finally { databaseBusy = false; }
}

async function recognize(voiceQuestion?: string) {
	// Read the current voice state directly: recognition may just have completed
	// in this same event turn, before Svelte updates derived UI state.
	if (databaseBusy || phase !== "idle" || unsaved || (!voiceQuestion && voiceState.phase !== "idle") || !snapshot) return;
	const question = (voiceQuestion ?? content).trim();
	if (!question) return;
	followMessages = true;
	phase = "thinking"; errorMessage = ""; notice = ""; answer = "";
	liveQuestion = question; liveTurnId = null; stopRequested = false;
	const controller = new AbortController();
	replyController = controller;
	let speech: SpeechStream | undefined;
    function startSpeech() {
        if (speech || stopRequested) return;
        speechStage = "preparing";
        // A speech preparation error must not abort or lose the text reply.
        // finish() surfaces it after the complete text has been saved.
        speech = new SpeechStream(invoke, () => {}, "qwen", {
            channel: new Channel<SpeechStage>(),
            onStage: stage => { if (!stopRequested) speechStage = stage; },
        });
        activeSpeech = speech;
    }
	let turn: ChatTurn | undefined;
	let finalRecordPrepared = false;
	let firstText = true;
	let firstTextMs: number | undefined;
	try {
		// Refresh if the cached snapshot may be stale (e.g., after sleep/idle),
		// otherwise proceed straight to LLM inference for minimal voice latency.
		if (Date.now() - lastRefreshAt > 5000) {
			await refresh();
		} else {
			memory.prune();
		}
		if (stopRequested) return;
		const history = memory.completed();
        // Calls always answer aloud; the selector controls typed questions.
        const mode: ReplyMode = voiceQuestion !== undefined ? "voice" : replyMode;
        const request = chatRequest(question, history, mode);
		const includedTurns = (request.messages.length - 2) / 2;
		if (includedTurns < history.length) {
			notice = `本次仅参考最近 ${includedTurns} 轮完整问答，更早内容超出上下文容量；需要时请补充相关信息。`;
		}
		turn = await invoke<ChatTurn>("chat_begin_turn", { sessionId: memory.sessionId, question });
		liveTurnId = turn.id;
		if (!voiceQuestion) content = "";
		if (stopRequested) return;
		const chatStartedAt = performance.now();
		const speechBudget = createSpeechBudget();
		const result = await askai(request, controller.signal, text => {
			if (controller.signal.aborted) return;
			answer += text;
			if (firstText && answer.trim()) {
				firstTextMs = performance.now() - chatStartedAt;
				firstText = false;
				if (mode === "voice") startSpeech();
			}
			if (mode === "voice" && speech) {
				const allowed = speechBudget.take(text);
				if (allowed) speech.push(allowed);
			}
		});
		const timing = { ...result.timing, firstTextMs, textCompleteMs: performance.now() - chatStartedAt };
		if (stopRequested) return;
		if (!answer.trim()) throw new Error(result.truncated
			? "已达到生成长度上限，尚未生成有效回答；请缩小问题范围后重试"
			: "没有收到文字回答");
		// Commit the complete text before waiting on playback: stopping playback
		// or a TTS error must not lose a successfully generated answer.
		unsaved = { turnId: turn.id, answer, status: result.truncated ? "truncated" : "complete" };
		finalRecordPrepared = true;
		await saveAnswer().catch(error => { errorMessage = `回答未保存，请重试保存：${String(error)}`; });
		if (result.truncated) notice = "回答达到生成长度上限，已标记为未完整，不用于后续上下文。";
		if (stopRequested) return;
		if (mode === "voice") {
			if (speechBudget.overflowed) {
				notice = [notice, "回答超出单次朗读长度，完整文字已保留，余下内容请查看屏幕。"].filter(Boolean).join(" ");
			}
			if (speech) {
				phase = "speaking";
				if (result.truncated && speechBudget.used === 0) {
					speech.push(TRUNCATED_REPLY_NOTICE);
				}
				await speech.finish(timing);
			} else {
				const plan = speechPlan(answer, mode, result.truncated);
				if (plan.notice) notice = [notice, plan.notice].filter(Boolean).join(" ");
				if (plan.text) {
					phase = "speaking";
					startSpeech();
					speech!.push(plan.text);
					await speech!.finish(timing);
				}
			}
		}
	} catch (error) {
		if (!stopRequested && !disposed) {
			const reason = error ?? speech?.error;
			errorMessage = `请求失败：${reason instanceof Error ? reason.message : String(reason)}`;
		}
	} finally {
		controller.abort();
		if (turn && !finalRecordPrepared) {
			unsaved = { turnId: turn.id, answer, status: stopRequested ? "interrupted" : "failed" };
			await saveAnswer().catch(error => {
				if (!disposed) errorMessage = [errorMessage, `保存失败，请重试保存：${String(error)}`].filter(Boolean).join(" ");
			});
		}
		await speech?.stop().catch(error => {
			if (!disposed && !errorMessage) errorMessage = `语音结束失败：${String(error)}`;
		});
		activeSpeech = undefined; replyController = undefined;
		if (!disposed) {
			try {
				await refresh();
				if (!unsaved) { liveTurnId = null; liveQuestion = ""; answer = ""; }
			} catch (error) {
				errorMessage = [errorMessage, `刷新记录失败：${String(error)}`].filter(Boolean).join(" ");
			}
			phase = "idle";
		}
	}
}

async function startVoice() {
	if (locked || !snapshot) return;
	errorMessage = ""; notice = ""; settingsOpen = false;
	// Warm the local TTS worker in the background once the user explicitly
	// starts a voice call, avoiding first-turn cold-start wait.
	void invoke("prepare_speech", { engine: "qwen" }).catch(() => {});
	await voiceInput.start(silenceMs);
}

function saveVoicePreference() {
    try { localStorage.setItem("echochat.silenceMs", String(silenceMs)); } catch {}
}

function saveReplyPreference() {
    try { localStorage.setItem("echochat.replyMode", replyMode); } catch {}
}

async function endCall() {
	await Promise.all([voiceInput.cancel(), stop()]);
}

async function stop() {
	if (phase === "idle" || phase === "stopping") return;
	stopRequested = true; phase = "stopping";
	replyController?.abort();
	try { await activeSpeech?.stop(); }
	catch (error) { errorMessage = `停止失败：${String(error)}`; }
}

async function askai(request: ReturnType<typeof chatRequest>, signal: AbortSignal, onText: (text: string) => void) {
    return readOllamaReply(nativeChatBody(request, signal, invoke, new Channel<ChatEvent>()), onText);
}

function statusText(status: TurnStatus) {
	return { pending: "未完成", complete: "", interrupted: "已中断", failed: "生成失败", truncated: "达到长度上限，未完整" }[status];
}
function dateLabel(time: number) { return new Date(time).toLocaleString("zh-CN", { hour12: false }); }
</script>

<main class="chat-app">
	<aside class="sidebar">
		<header><h1>EchoChat</h1><span>本地语音对话</span></header>
		<button class="primary" onclick={newSession} disabled={locked || !snapshot}>＋ 新对话</button>
		<nav aria-label="历史会话">
			{#each snapshot?.sessions ?? [] as session (session.id)}
				<button class:active={session.id === snapshot?.sessionId} disabled={locked} onclick={() => selectSession(session.id)}>
					<span class="session-title">{session.title}</span><small>{dateLabel(session.updatedAt)}</small>
				</button>
			{/each}
		</nav>
		<button onclick={() => settingsOpen = !settingsOpen} disabled={locked}>记录保留设置</button>
	</aside>
	<section class="conversation" aria-label="当前对话">
		<div class="conversation-heading"><h2>{snapshot?.sessions.find(s => s.id === snapshot?.sessionId)?.title ?? (snapshot ? "新对话" : "加载聊天记录…")}</h2><span>历史会自动用于后续提问</span></div>
		{#if settingsOpen}
			<form class="settings" onsubmit={event => { event.preventDefault(); void saveRetention(); }}>
				<strong>滚动保留最近</strong>
				<div class="duration">
					<label><input type="number" min="0" max="3650" step="1" bind:value={days} required disabled={locked} />天</label>
					<label><input type="number" min="0" step="1" bind:value={hours} required disabled={locked} />小时</label>
					<label><input type="number" min="0" step="1" bind:value={minutes} required disabled={locked} />分钟</label>
				</div>
				<div class="presets">
					<button type="button" disabled={locked} onclick={() => { days = 3; hours = 0; minutes = 0; }}>3 天</button>
					<button type="button" disabled={locked} onclick={() => { days = 0; hours = 3; minutes = 0; }}>3 小时</button>
					<button type="button" disabled={locked} onclick={() => { days = 0; hours = 0; minutes = 3; }}>3 分钟</button>
				</div>
				<p>按每轮提问时间清理所有会话。保存后立即删除超时记录，之后每 30 秒清理一次；删除后无法恢复。</p>
				<button type="submit" disabled={locked}>保存并清理过期记录</button>
			</form>
		{/if}
		<div class="messages" aria-label="聊天记录" bind:this={messagesElement} onscroll={() => { followMessages = messagesElement.scrollHeight - messagesElement.scrollTop - messagesElement.clientHeight < 80; }}>
			{#if hasOlder}<button class="load-older" onclick={loadOlder} disabled={locked}>加载更早记录</button>{/if}
			{#each visibleTurns as turn (turn.id)}
				<article>
					<div class="question"><small>你 · {dateLabel(turn.createdAt)}</small><p>{turn.question}</p></div>
					<div class="answer"><small>EchoChat {statusText(turn.status) ? `· ${statusText(turn.status)}` : ""}</small><p>{turn.answer || "尚未收到回答"}</p></div>
				</article>
			{/each}
			{#if liveQuestion}
				<article>
					<div class="question"><small>你</small><p>{liveQuestion}</p></div>
					<div class="answer"><small>EchoChat{unsaved ? " · 待保存" : ""}</small><p>{answer || "正在生成回答…"}</p></div>
				</article>
			{:else if visibleTurns.length === 0}
				<div class="empty"><h2>开始一段新对话</h2><p>聊天记录保存在本机，重启后可以继续。</p></div>
			{/if}
		</div>
        <footer>
            <label class="voice-preference">文字提问回复方式
                <select aria-label="文字提问回复方式" bind:value={replyMode} onchange={saveReplyPreference} disabled={locked}>
                    <option value="voice">简短语音</option>
                    <option value="text">详细文字 · 不朗读</option>
                </select>
                <span>通话中始终使用简短语音</span>
            </label>
            <label class="voice-preference">说完后等待
                <select aria-label="说完后等待" bind:value={silenceMs} onchange={saveVoicePreference} disabled={locked}>
                    <option value={600}>0.6 秒 · 极速响应</option>
                    <option value={800}>0.8 秒 · 快速响应（推荐）</option>
                    <option value={1200}>1.2 秒 · 允许更长停顿</option>
                </select>
            </label>
			{#if errorMessage}<p class="error" role="alert">{errorMessage}</p>{/if}
			{#if notice}<p class="notice" role="status">{notice}</p>{/if}
			{#if unsaved}<button onclick={retrySave} disabled={databaseBusy || phase !== "idle"}>重试保存回答</button>{/if}
			{#if !snapshot && !databaseBusy}<button onclick={() => databaseAction(refresh)}>重试加载记录</button>{/if}
			<form onsubmit={event => { event.preventDefault(); void recognize(); }}>
				<textarea bind:value={content} aria-label="输入你的问题" placeholder="输入你的问题，继续当前对话…" rows="3" disabled={locked}></textarea>
				<div class="controls">
					<p role="status">{voiceState.phase === "cancelling" ? "正在结束通话…" : voiceState.phase === "starting" ? "正在接通麦克风…" : voiceState.phase === "recording" ? (voiceState.speaking ? "正在听你说 · 说完停顿后自动发送" : "通话中 · 请直接说话") : voiceState.phase === "transcribing" ? "正在识别你说的话…" : phase === "thinking" ? "正在生成回答…" : phase === "speaking" ? speechStatus : phase === "stopping" ? "正在停止…" : inCall ? "通话中 · 即将继续聆听" : databaseBusy ? "正在同步聊天记录…" : "开启通话后可直接说话，停顿后自动发送"}</p>
					{#if inCall}
						<button class="hang-up" type="button" onclick={endCall} disabled={voiceState.phase === "cancelling"}>结束通话</button>
					{:else}
						<button type="button" onclick={startVoice} disabled={locked || !snapshot}>开始通话</button>
					{/if}
					{#if phase !== "idle"}<button type="button" onclick={stop} disabled={phase === "stopping"}>停止回答和朗读</button>{/if}
					<button class="primary" type="submit" disabled={locked || !snapshot || !content.trim()}>发送</button>
				</div>
			</form>
		</footer>
	</section>
</main>

<style>
.chat-app { display: flex; height: 100vh; color: #253029; background: #fafbf9; }
.sidebar { display: flex; flex-direction: column; gap: 14px; width: 220px; flex-shrink: 0; padding: 20px 14px; background: #eef1ed; border-right: 1px solid #dce2da; }
header h1 { font-size: 23px; font-weight: 650; }
header span, .conversation-heading span, small { color: #69766b; font-size: 12px; }
nav { flex: 1; min-height: 0; overflow-y: auto; }
nav button { width: 100%; text-align: left; margin-bottom: 6px; border-color: transparent; background: transparent; }
nav button.active { background: #fff; border-color: #cfdbd0; }
nav small, .session-title { display: block; }
.session-title { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
button { cursor: pointer; border: 1px solid #ccd6cc; background: #fff; border-radius: 8px; padding: 9px 12px; color: inherit; }
button:disabled { cursor: default; opacity: .5; }
button.hang-up { color: #a5352c; border-color: #dca9a5; }
button.primary { background: #315d43; border-color: #315d43; color: white; }
.conversation { flex: 1; min-width: 0; display: flex; flex-direction: column; }
.conversation-heading { padding: 16px 24px; border-bottom: 1px solid #e2e7df; }
.conversation-heading h2 { font-size: 17px; overflow: hidden; white-space: nowrap; text-overflow: ellipsis; }
.messages { flex: 1; min-height: 0; overflow-y: auto; padding: 20px 24px; }
article { margin: 0 auto 24px; max-width: 850px; }
.question, .answer { padding: 12px 16px; border-radius: 10px; }
.question { background: #eaf0e7; margin: 0 0 8px 24px; }
.answer { background: #fff; border: 1px solid #e6eae3; margin-right: 24px; }
p { white-space: pre-wrap; overflow-wrap: anywhere; }
.question p, .answer p, textarea { user-select: text; -webkit-user-select: text; }
.empty { text-align: center; color: #69766b; padding-top: 40px; }
.empty h2 { font-size: 21px; margin-bottom: 8px; }
footer { border-top: 1px solid #e2e7df; padding: 14px 24px; }
textarea { width: 100%; resize: vertical; max-height: 180px; min-height: 60px; border: 1px solid #ccd6cc; border-radius: 10px; padding: 12px; background: #fff; line-height: 1.5; }
.controls { display: flex; align-items: center; gap: 8px; margin-top: 8px; }
.voice-preference { display: flex; align-items: center; gap: 8px; margin-bottom: 8px; font-size: 12px; color: #69766b; }
.voice-preference select { padding: 5px; border: 1px solid #ccd6cc; border-radius: 6px; background: #fff; color: #253029; }
.controls p { flex: 1; color: #69766b; font-size: 12px; }
.error { color: #a5352c; font-size: 13px; margin-bottom: 8px; }
.notice { color: #406545; font-size: 13px; margin-bottom: 8px; }
.settings { margin: 12px 24px; padding: 14px; border: 1px solid #ccd6cc; border-radius: 10px; background: #f1f5ee; max-height: 50vh; overflow-y: auto; }
.settings p { font-size: 12px; color: #69766b; margin: 10px 0; }
.duration, .presets { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
.duration label { display: flex; align-items: center; gap: 4px; }
.duration input { width: 66px; padding: 6px; border: 1px solid #ccd6cc; border-radius: 6px; }
.load-older { display: block; margin: 0 auto 16px; }
@media (max-width: 640px) {
	.sidebar { width: 150px; padding: 16px 8px; }
	.conversation-heading, .messages, footer { padding: 12px; }
	.question { margin-left: 0; } .answer { margin-right: 0; }
	.settings { margin: 8px; }
	.controls { flex-wrap: wrap; } .controls p { flex-basis: 100%; }
}
</style>
