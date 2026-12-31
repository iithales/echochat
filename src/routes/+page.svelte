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
import { renderMarkdown } from "$lib/markdown";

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
let sidebarOpen = $state(true);
let silenceMs = $state(800);
let replyMode = $state<ReplyMode>("voice");
let settingsInitialized = false;
let lastRefreshAt = 0;
let disposed = false;
let backgroundSyncing = false;
let messagesElement = $state<HTMLDivElement | undefined>(undefined);
let followMessages = $state(true);
let scrollFrame: number | undefined;
let voiceState = $state<VoiceState>({ phase: "idle", speaking: false });
const voiceInput = new VoiceInput(invoke, state => { voiceState = state; }, async text => {
	await recognize(text);
	if (errorMessage || unsaved) throw new Error(errorMessage || "回答尚未保存");
}, message => { errorMessage = message; }, () => new Channel<RecordingEvent>());
const inCall = $derived(voiceState.phase !== "idle");
const locked = $derived(databaseBusy || phase !== "idle" || unsaved !== null || voiceState.phase !== "idle");
const visibleTurns = $derived([...older, ...(snapshot?.turns ?? [])].filter(turn => turn.id !== liveTurnId));
const activeTitle = $derived(snapshot?.sessions.find(s => s.id === snapshot?.sessionId)?.title ?? (snapshot ? "新对话" : "加载中…"));
const statusLabel = $derived(
	voiceState.phase === "cancelling" ? "正在结束通话…" :
	voiceState.phase === "starting" ? "正在接通麦克风…" :
	voiceState.phase === "recording" ? (voiceState.speaking ? "正在聆听…" : "通话中 · 请直接说话") :
	voiceState.phase === "transcribing" ? "正在识别…" :
	phase === "thinking" ? "正在思考…" :
	phase === "speaking" ? speechStatus :
	phase === "stopping" ? "正在停止…" :
	inCall ? "通话中 · 准备继续聆听" :
	databaseBusy ? "正在同步…" :
	"Enter 发送 · Shift+Enter 换行"
);
const isLiveActive = $derived(inCall || phase !== "idle");

$effect(() => {
	// Batch scroll updates to animation frames while following the latest message.
	void visibleTurns.length; void answer; void liveQuestion;
	if (!followMessages) return;
	if (scrollFrame !== undefined) cancelAnimationFrame(scrollFrame);
	scrollFrame = requestAnimationFrame(() => {
		scrollFrame = undefined;
		void tick().then(() => { if (messagesElement) messagesElement.scrollTop = messagesElement.scrollHeight; });
	});
});

function syncRetentionInputs(seconds: number) {
	days = Math.floor(seconds / 86400);
	hours = Math.floor(seconds % 86400 / 3600);
	minutes = Math.floor(seconds % 3600 / 60);
}

function toggleSettings() {
	if (!settingsOpen && snapshot) syncRetentionInputs(snapshot.retentionSeconds);
	settingsOpen = !settingsOpen;
}

function setReplyMode(mode: ReplyMode) {
	if (locked || replyMode === mode) return;
	replyMode = mode;
	saveReplyPreference();
}

function handleComposerKeydown(event: KeyboardEvent) {
	if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
		event.preventDefault();
		if (!locked && snapshot && content.trim()) void recognize();
	}
}

function applySnapshot(next: ChatSnapshot, resetOlder = false) {
	const changed = snapshot?.sessionId !== next.sessionId;
	memory.replace(next);
	const cutoff = Date.now() - next.retentionSeconds * 1000;
	const firstId = next.turns[0]?.id ?? Infinity;
	older = changed || resetOlder ? [] : older.filter(turn => turn.createdAt > cutoff && turn.id < firstId);
	snapshot = { ...next, turns: [...memory.turns] };
	if (changed || resetOlder || older.length === 0) hasOlder = next.hasOlder;
	if (!settingsInitialized) {
		syncRetentionInputs(next.retentionSeconds);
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
		if (scrollFrame !== undefined) cancelAnimationFrame(scrollFrame);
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
	return { pending: "未完成", complete: "", interrupted: "已中断", failed: "生成失败", truncated: "已达长度上限" }[status];
}
function dateLabel(time: number) { return new Date(time).toLocaleString("zh-CN", { month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", hour12: false }); }
</script>

<svelte:window onkeydown={event => { if (event.key === "Escape" && settingsOpen) settingsOpen = false; }} />

<main class="chat-app" class:sidebar-collapsed={!sidebarOpen}>
	{#if sidebarOpen}
		<aside class="sidebar">
			<div class="brand">
				<span class="brand-dot" aria-hidden="true"></span>
				<h1>EchoChat</h1>
			</div>
			<button class="new-chat" onclick={newSession} disabled={locked || !snapshot}>＋ 新对话</button>
			<nav aria-label="历史会话">
				{#each snapshot?.sessions ?? [] as session (session.id)}
					<button
						class="session-item"
						class:active={session.id === snapshot?.sessionId}
						aria-current={session.id === snapshot?.sessionId ? "page" : undefined}
						disabled={locked}
						onclick={() => selectSession(session.id)}
					>
						<span class="session-title">{session.title}</span>
						<small>{dateLabel(session.updatedAt)}</small>
					</button>
				{/each}
			</nav>
			<button
				class="sidebar-footer-btn"
				aria-expanded={settingsOpen}
				aria-controls="settings-panel"
				onclick={toggleSettings}
				disabled={locked}
			>设置与记录保留</button>
		</aside>
	{/if}

	<section class="conversation" aria-label="当前对话">
		<header class="topbar">
			<div class="topbar-left">
				<button
					class="icon-btn"
					type="button"
					aria-label={sidebarOpen ? "收起侧边栏" : "展开侧边栏"}
					onclick={() => sidebarOpen = !sidebarOpen}
				>
					<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
						<rect x="3" y="4" width="18" height="16" rx="2" /><line x1="9" y1="4" x2="9" y2="20" />
					</svg>
				</button>
				<h2 class="topbar-title">{activeTitle}</h2>
			</div>
			<div class="topbar-right">
				<div class="mode-switch" role="group" aria-label="回复模式">
					<button type="button" class:selected={replyMode === "voice"} disabled={locked} onclick={() => setReplyMode("voice")}>语音</button>
					<button type="button" class:selected={replyMode === "text"} disabled={locked} onclick={() => setReplyMode("text")}>文字</button>
				</div>
				<button
					class="icon-btn"
					class:active={settingsOpen}
					type="button"
					aria-label="记录保留设置"
					aria-expanded={settingsOpen}
					aria-controls="settings-panel"
					disabled={locked}
					onclick={toggleSettings}
				>
					<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
						<circle cx="12" cy="12" r="3" />
						<path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9c.26.6.85 1 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z" />
					</svg>
				</button>
			</div>
		</header>

		{#if settingsOpen}
			<div id="settings-panel" class="settings-panel">
				<div class="settings-grid">
					<label class="field">
						<span>文字提问回复方式</span>
						<select aria-label="文字提问回复方式" bind:value={replyMode} onchange={saveReplyPreference} disabled={locked}>
							<option value="voice">简短语音</option>
							<option value="text">详细文字 · 不朗读</option>
						</select>
					</label>
					<label class="field">
						<span>说完后停顿等待</span>
						<select aria-label="说完后等待" bind:value={silenceMs} onchange={saveVoicePreference} disabled={locked}>
							<option value={600}>0.6 秒 · 极速响应</option>
							<option value={800}>0.8 秒 · 快速响应（推荐）</option>
							<option value={1200}>1.2 秒 · 允许更长停顿</option>
						</select>
					</label>
				</div>

				<form class="retention-form" onsubmit={event => { event.preventDefault(); void saveRetention(); }}>
					<div class="retention-header">
						<strong>记录滚动保留</strong>
						<div class="presets">
							<button type="button" disabled={locked} onclick={() => { days = 3; hours = 0; minutes = 0; }}>3 天</button>
							<button type="button" disabled={locked} onclick={() => { days = 0; hours = 3; minutes = 0; }}>3 小时</button>
							<button type="button" disabled={locked} onclick={() => { days = 0; hours = 0; minutes = 3; }}>3 分钟</button>
						</div>
					</div>
					<div class="duration">
						<label><input type="number" min="0" max="3650" step="1" bind:value={days} required disabled={locked} /><span>天</span></label>
						<label><input type="number" min="0" max="23" step="1" bind:value={hours} required disabled={locked} /><span>小时</span></label>
						<label><input type="number" min="0" max="59" step="1" bind:value={minutes} required disabled={locked} /><span>分钟</span></label>
						<button class="btn-save" type="submit" disabled={locked}>保存并清理</button>
					</div>
					<p class="settings-hint">按提问时间清理所有会话，过期后自动删除且无法恢复。</p>
				</form>
			</div>
		{/if}

		<div
			class="messages"
			role="log"
			aria-label="聊天记录"
			bind:this={messagesElement}
			onscroll={() => { if (messagesElement) followMessages = messagesElement.scrollHeight - messagesElement.scrollTop - messagesElement.clientHeight < 80; }}
		>
			<div class="messages-inner">
				{#if hasOlder}
					<button class="load-older" onclick={loadOlder} disabled={locked}>加载更早记录</button>
				{/if}
				{#each visibleTurns as turn (turn.id)}
					<article class="turn">
						<div class="bubble user">
							<p>{turn.question}</p>
							<small>{dateLabel(turn.createdAt)}</small>
						</div>
						<div class="bubble assistant">
							<div class="meta">
								<span>EchoChat</span>
								{#if statusText(turn.status)}<span class="badge">{statusText(turn.status)}</span>{/if}
							</div>
							{#if turn.answer}
								<!-- eslint-disable-next-line svelte/no-at-html-tags -->
								<div class="markdown">{@html renderMarkdown(turn.answer)}</div>
							{:else}
								<p>尚未收到回答</p>
							{/if}
						</div>
					</article>
				{/each}
				{#if liveQuestion}
					<article class="turn">
						<div class="bubble user">
							<p>{liveQuestion}</p>
						</div>
						<div class="bubble assistant live">
							<div class="meta">
								<span>EchoChat</span>
								{#if unsaved}<span class="badge">待保存</span>{/if}
							</div>
							{#if answer}
								<!-- eslint-disable-next-line svelte/no-at-html-tags -->
								<div class="markdown">{@html renderMarkdown(answer)}</div>
							{:else}
								<p>正在思考…</p>
							{/if}
						</div>
					</article>
				{:else if visibleTurns.length === 0}
					<div class="empty">
						<div class="empty-icon" aria-hidden="true">
							<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">
								<path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z" />
								<path d="M19 10v2a7 7 0 0 1-14 0v-2" />
								<line x1="12" y1="19" x2="12" y2="22" />
							</svg>
						</div>
						<h3>随时开始本地语音对话</h3>
						<p>完全离线运行，说完停顿自动回复并流式朗读。</p>
						{#if !inCall}
							<button class="btn-call empty-cta" type="button" onclick={startVoice} disabled={locked || !snapshot}>开始语音通话</button>
						{/if}
					</div>
				{/if}
			</div>
		</div>

		<footer class="composer-wrap">
			<div class="composer-inner">
				{#if errorMessage}
					<div class="banner error" role="alert">
						<span>{errorMessage}</span>
						<button type="button" class="banner-close" aria-label="关闭提示" onclick={() => errorMessage = ""}>×</button>
					</div>
				{/if}
				{#if notice}
					<div class="banner notice" role="status">
						<span>{notice}</span>
						<button type="button" class="banner-close" aria-label="关闭通知" onclick={() => notice = ""}>×</button>
					</div>
				{/if}
				{#if unsaved || (!snapshot && !databaseBusy)}
					<div class="recovery-actions">
						{#if unsaved}<button type="button" onclick={retrySave} disabled={databaseBusy || phase !== "idle"}>重试保存回答</button>{/if}
						{#if !snapshot && !databaseBusy}<button type="button" onclick={() => databaseAction(refresh)}>重试加载记录</button>{/if}
					</div>
				{/if}

				<form class="composer" class:in-call={inCall} onsubmit={event => { event.preventDefault(); void recognize(); }}>
					<textarea
						bind:value={content}
						aria-label="输入你的问题"
						placeholder={inCall ? "通话中，直接说话即可…" : "输入问题，或点击右侧开始语音通话…"}
						rows="2"
						disabled={locked}
						onkeydown={handleComposerKeydown}
					></textarea>
					<div class="composer-bar">
						<p class="status" role="status">
							{#if isLiveActive}
								<span class="pulse" class:speaking={voiceState.speaking || phase === "speaking"} aria-hidden="true"></span>
							{/if}
							<span>{statusLabel}</span>
						</p>
						<div class="actions">
							{#if phase !== "idle"}
								<button class="btn-ghost" type="button" onclick={stop} disabled={phase === "stopping"}>停止</button>
							{/if}
							{#if inCall}
								<button class="btn-danger" type="button" onclick={endCall} disabled={voiceState.phase === "cancelling"}>结束通话</button>
							{:else}
								<button class="btn-call" type="button" onclick={startVoice} disabled={locked || !snapshot}>开始通话</button>
							{/if}
							<button class="btn-send" type="submit" disabled={locked || !snapshot || !content.trim()}>发送</button>
						</div>
					</div>
				</form>
			</div>
		</footer>
	</section>
</main>

<style>
.chat-app {
	display: flex;
	height: 100vh;
	background: var(--bg-canvas);
	color: var(--text-primary);
}

.sidebar {
	display: flex;
	flex-direction: column;
	gap: 12px;
	width: 232px;
	flex-shrink: 0;
	padding: 16px 12px;
	background: var(--bg-sidebar);
	border-right: 1px solid var(--border);
}

.brand {
	display: flex;
	align-items: center;
	gap: 8px;
	padding: 2px 6px;
}

.brand-dot {
	width: 9px;
	height: 9px;
	border-radius: 50%;
	background: var(--accent);
}

.brand h1 {
	font-size: 16px;
	font-weight: 650;
	letter-spacing: -0.01em;
}

.new-chat {
	width: 100%;
	padding: 9px 12px;
	border: 1px solid var(--border-strong);
	border-radius: 10px;
	background: var(--bg-surface);
	font-weight: 500;
	cursor: pointer;
	box-shadow: var(--shadow-sm);
	transition: background 0.15s, border-color 0.15s;
}

.new-chat:hover:not(:disabled) {
	border-color: var(--accent);
	color: var(--accent);
}

nav {
	flex: 1;
	min-height: 0;
	overflow-y: auto;
	display: flex;
	flex-direction: column;
	gap: 4px;
}

.session-item {
	width: 100%;
	text-align: left;
	padding: 8px 10px;
	border: 1px solid transparent;
	border-radius: 9px;
	background: transparent;
	cursor: pointer;
	transition: background 0.15s;
}

.session-item:hover:not(:disabled) {
	background: rgba(255, 255, 255, 0.55);
}

.session-item.active {
	background: var(--bg-surface);
	border-color: var(--border);
	box-shadow: var(--shadow-sm);
}

.session-title {
	display: block;
	font-size: 13px;
	font-weight: 500;
	overflow: hidden;
	text-overflow: ellipsis;
	white-space: nowrap;
}

.session-item small {
	display: block;
	margin-top: 2px;
	font-size: 11px;
	color: var(--text-muted);
}

.sidebar-footer-btn {
	width: 100%;
	padding: 8px 10px;
	border: 1px solid transparent;
	border-radius: 9px;
	background: transparent;
	color: var(--text-muted);
	font-size: 13px;
	text-align: left;
	cursor: pointer;
	transition: background 0.15s, color 0.15s;
}

.sidebar-footer-btn:hover:not(:disabled) {
	background: rgba(255, 255, 255, 0.65);
	color: var(--text-primary);
}

.conversation {
	flex: 1;
	min-width: 0;
	display: flex;
	flex-direction: column;
}

.topbar {
	height: 52px;
	flex-shrink: 0;
	display: flex;
	align-items: center;
	justify-content: space-between;
	gap: 12px;
	padding: 0 18px;
	border-bottom: 1px solid var(--border);
	background: rgba(247, 248, 247, 0.9);
	backdrop-filter: blur(8px);
}

.topbar-left,
.topbar-right {
	display: flex;
	align-items: center;
	gap: 10px;
	min-width: 0;
}

.topbar-title {
	font-size: 14px;
	font-weight: 600;
	overflow: hidden;
	text-overflow: ellipsis;
	white-space: nowrap;
}

.icon-btn {
	display: inline-flex;
	align-items: center;
	justify-content: center;
	width: 32px;
	height: 32px;
	border: 1px solid transparent;
	border-radius: 8px;
	background: transparent;
	color: var(--text-muted);
	cursor: pointer;
	transition: background 0.15s, color 0.15s;
}

.icon-btn:hover:not(:disabled),
.icon-btn.active {
	background: var(--bg-surface);
	border-color: var(--border);
	color: var(--text-primary);
}

.mode-switch {
	display: inline-flex;
	padding: 2px;
	border: 1px solid var(--border);
	border-radius: 9px;
	background: var(--bg-subtle);
}

.mode-switch button {
	border: none;
	border-radius: 7px;
	padding: 4px 10px;
	font-size: 12px;
	font-weight: 500;
	background: transparent;
	color: var(--text-muted);
	cursor: pointer;
	transition: background 0.15s, color 0.15s;
}

.mode-switch button.selected {
	background: var(--bg-surface);
	color: var(--text-primary);
	box-shadow: var(--shadow-sm);
}

.settings-panel {
	margin: 12px auto 0;
	width: calc(100% - 36px);
	max-width: 720px;
	padding: 16px;
	border: 1px solid var(--border);
	border-radius: 14px;
	background: var(--bg-surface);
	box-shadow: var(--shadow-md);
	display: flex;
	flex-direction: column;
	gap: 14px;
}

.settings-grid {
	display: grid;
	grid-template-columns: repeat(2, minmax(0, 1fr));
	gap: 12px;
}

.field {
	display: flex;
	flex-direction: column;
	gap: 6px;
	font-size: 12px;
	color: var(--text-muted);
}

.field select {
	padding: 7px 10px;
	border: 1px solid var(--border-strong);
	border-radius: 8px;
	background: var(--bg-canvas);
	color: var(--text-primary);
	font-size: 13px;
}

.retention-form {
	border-top: 1px solid var(--border);
	padding-top: 12px;
}

.retention-header {
	display: flex;
	align-items: center;
	justify-content: space-between;
	gap: 8px;
	margin-bottom: 10px;
}

.retention-header strong {
	font-size: 13px;
	font-weight: 600;
}

.presets {
	display: flex;
	gap: 6px;
}

.presets button {
	padding: 4px 9px;
	border: 1px solid var(--border);
	border-radius: 999px;
	background: var(--bg-subtle);
	font-size: 12px;
	color: var(--text-muted);
	cursor: pointer;
}

.presets button:hover:not(:disabled) {
	border-color: var(--accent);
	color: var(--accent);
}

.duration {
	display: flex;
	flex-wrap: wrap;
	align-items: center;
	gap: 10px;
}

.duration label {
	display: inline-flex;
	align-items: center;
	gap: 4px;
	font-size: 13px;
	color: var(--text-muted);
}

.duration input {
	width: 64px;
	padding: 6px 8px;
	border: 1px solid var(--border-strong);
	border-radius: 8px;
	background: var(--bg-canvas);
	color: var(--text-primary);
}

.btn-save {
	margin-left: auto;
	padding: 6px 14px;
	border: none;
	border-radius: 8px;
	background: var(--accent);
	color: #fff;
	font-size: 13px;
	font-weight: 500;
	cursor: pointer;
}

.btn-save:hover:not(:disabled) {
	background: var(--accent-hover);
}

.settings-hint {
	margin-top: 8px;
	font-size: 12px;
	color: var(--text-muted);
}

.messages {
	flex: 1;
	min-height: 0;
	overflow-y: auto;
	padding: 24px 20px 16px;
}

.messages-inner {
	max-width: 720px;
	margin: 0 auto;
	display: flex;
	flex-direction: column;
	gap: 20px;
}

.load-older {
	align-self: center;
	padding: 6px 14px;
	border: 1px solid var(--border);
	border-radius: 999px;
	background: var(--bg-surface);
	color: var(--text-muted);
	font-size: 12px;
	cursor: pointer;
}

.turn {
	display: flex;
	flex-direction: column;
	gap: 10px;
}

.bubble p {
	white-space: pre-wrap;
	overflow-wrap: anywhere;
	font-size: 15px;
	line-height: 1.65;
}

.markdown {
	font-size: 15px;
	line-height: 1.65;
	overflow-wrap: anywhere;
}

.markdown :global(p) {
	margin: 0 0 8px;
}

.markdown :global(p:last-child),
.markdown :global(ul:last-child),
.markdown :global(ol:last-child),
.markdown :global(pre:last-child),
.markdown :global(blockquote:last-child) {
	margin-bottom: 0;
}

.markdown :global(h3),
.markdown :global(h4) {
	font-weight: 650;
	margin: 10px 0 6px;
	line-height: 1.35;
}

.markdown :global(h3) { font-size: 16px; }
.markdown :global(h4) { font-size: 15px; }

.markdown :global(ul),
.markdown :global(ol) {
	margin: 0 0 8px;
	padding-left: 20px;
}

.markdown :global(li) {
	margin: 3px 0;
}

.markdown :global(blockquote) {
	margin: 8px 0;
	padding: 6px 12px;
	border-left: 3px solid var(--accent);
	background: var(--bg-subtle);
	border-radius: 0 8px 8px 0;
	color: var(--text-muted);
}

.markdown :global(code) {
	font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
	font-size: 13px;
	padding: 1px 5px;
	border-radius: 5px;
	background: var(--bg-subtle);
}

.markdown :global(pre) {
	margin: 8px 0;
	padding: 10px 12px;
	border-radius: 10px;
	background: #1d2420;
	color: #eef3ef;
	overflow-x: auto;
}

.markdown :global(pre code) {
	padding: 0;
	background: transparent;
	color: inherit;
}

.markdown :global(a) {
	color: var(--accent);
	text-decoration: underline;
}

.bubble.user {
	align-self: flex-end;
	max-width: 82%;
	padding: 10px 15px;
	border-radius: 16px 16px 4px 16px;
	background: var(--bg-user);
}

.bubble.user small {
	display: block;
	margin-top: 4px;
	text-align: right;
	font-size: 11px;
	color: var(--text-muted);
}

.bubble.assistant {
	align-self: flex-start;
	width: 100%;
	padding: 12px 16px;
	border-radius: 14px;
	background: var(--bg-surface);
	border: 1px solid var(--border);
	box-shadow: var(--shadow-sm);
}

.bubble.assistant.live {
	border-color: var(--border-strong);
}

.meta {
	display: flex;
	align-items: center;
	gap: 8px;
	margin-bottom: 4px;
	font-size: 12px;
	font-weight: 600;
	color: var(--text-muted);
}

.badge {
	padding: 1px 7px;
	border-radius: 999px;
	background: var(--bg-subtle);
	font-size: 11px;
	font-weight: 500;
}

.empty {
	margin: auto;
	padding: 64px 16px 32px;
	text-align: center;
	display: flex;
	flex-direction: column;
	align-items: center;
	gap: 10px;
}

.empty-icon {
	width: 54px;
	height: 54px;
	border-radius: 16px;
	background: var(--accent-soft);
	color: var(--accent);
	display: flex;
	align-items: center;
	justify-content: center;
	margin-bottom: 4px;
}

.empty h3 {
	font-size: 19px;
	font-weight: 650;
	letter-spacing: -0.01em;
}

.empty p {
	font-size: 13px;
	color: var(--text-muted);
}

.empty-cta {
	margin-top: 8px;
	padding: 10px 20px;
}

.composer-wrap {
	flex-shrink: 0;
	padding: 8px 20px 18px;
}

.composer-inner {
	max-width: 720px;
	margin: 0 auto;
	display: flex;
	flex-direction: column;
	gap: 8px;
}

.banner {
	display: flex;
	align-items: center;
	justify-content: space-between;
	gap: 10px;
	padding: 8px 12px;
	border-radius: 10px;
	font-size: 13px;
}

.banner.error {
	background: var(--danger-bg);
	border: 1px solid var(--danger-border);
	color: var(--danger);
}

.banner.notice {
	background: var(--accent-soft);
	border: 1px solid #cce3d8;
	color: var(--accent-hover);
}

.banner-close {
	border: none;
	background: transparent;
	color: inherit;
	font-size: 16px;
	line-height: 1;
	padding: 0 4px;
	cursor: pointer;
	opacity: 0.75;
}

.banner-close:hover {
	opacity: 1;
}

.recovery-actions {
	display: flex;
	gap: 8px;
}

.recovery-actions button {
	padding: 6px 12px;
	border: 1px solid var(--border-strong);
	border-radius: 8px;
	background: var(--bg-surface);
	font-size: 12px;
	cursor: pointer;
}

.composer {
	border: 1px solid var(--border-strong);
	border-radius: 16px;
	background: var(--bg-surface);
	box-shadow: var(--shadow-md);
	padding: 10px 12px 10px 14px;
	transition: border-color 0.15s, box-shadow 0.15s;
}

.composer:focus-within {
	border-color: var(--accent);
	box-shadow: 0 0 0 3px rgba(31, 111, 80, 0.1), var(--shadow-md);
}

.composer.in-call {
	border-color: var(--accent);
}

textarea {
	width: 100%;
	border: none;
	outline: none;
	resize: none;
	min-height: 44px;
	max-height: 160px;
	background: transparent;
	font-size: 14px;
	line-height: 1.55;
}

textarea::placeholder {
	color: var(--text-muted);
}

.composer-bar {
	display: flex;
	align-items: center;
	justify-content: space-between;
	gap: 10px;
	margin-top: 6px;
	padding-top: 6px;
	border-top: 1px solid var(--bg-subtle);
}

.status {
	display: inline-flex;
	align-items: center;
	gap: 7px;
	min-width: 0;
	font-size: 12px;
	color: var(--text-muted);
}

.pulse {
	width: 8px;
	height: 8px;
	border-radius: 50%;
	background: var(--accent);
	flex-shrink: 0;
	animation: pulse 1.4s ease-in-out infinite;
}

.pulse.speaking {
	background: #d97706;
}

@keyframes pulse {
	0%, 100% { transform: scale(1); opacity: 1; }
	50% { transform: scale(1.35); opacity: 0.45; }
}

.actions {
	display: flex;
	align-items: center;
	gap: 6px;
	flex-shrink: 0;
}

.btn-call,
.btn-danger,
.btn-send,
.btn-ghost {
	padding: 7px 14px;
	border-radius: 999px;
	font-size: 13px;
	font-weight: 500;
	cursor: pointer;
	transition: background 0.15s, border-color 0.15s, opacity 0.15s;
}

.btn-call {
	border: 1px solid #bfdacc;
	background: var(--accent-soft);
	color: var(--accent-hover);
}

.btn-call:hover:not(:disabled) {
	background: #d7ebdf;
}

.btn-danger {
	border: 1px solid var(--danger-border);
	background: var(--danger-bg);
	color: var(--danger);
}

.btn-danger:hover:not(:disabled) {
	background: #fae2e0;
}

.btn-ghost {
	border: 1px solid var(--border-strong);
	background: var(--bg-surface);
	color: var(--text-primary);
}

.btn-ghost:hover:not(:disabled) {
	background: var(--bg-subtle);
}

.btn-send {
	border: none;
	background: var(--accent);
	color: #fff;
}

.btn-send:hover:not(:disabled) {
	background: var(--accent-hover);
}

button:disabled {
	cursor: default;
	opacity: 0.48;
}

@media (max-width: 680px) {
	.sidebar {
		width: 176px;
		padding: 12px 8px;
	}
	.settings-grid {
		grid-template-columns: 1fr;
	}
	.messages,
	.composer-wrap {
		padding-left: 12px;
		padding-right: 12px;
	}
	.bubble.user {
		max-width: 92%;
	}
	.composer-bar {
		flex-wrap: wrap;
	}
}
</style>
