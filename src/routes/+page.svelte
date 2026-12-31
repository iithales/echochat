<script lang="ts">
import { Channel, invoke } from "@tauri-apps/api/core";
import { onMount, tick } from "svelte";
import { chatRequest } from "$lib/chat-request";
import { ChatMemory, retentionSeconds, type ChatSnapshot, type ChatTurn, type TurnPage, type TurnStatus } from "$lib/chat-memory";
import { readOllamaReply } from "$lib/ollama-stream";
import { nativeChatBody, type ChatEvent } from "$lib/chat-transport";
import { SpeechStream, type SpeechStage } from "$lib/speech-stream";
import { VoiceInput, type VoiceState, type RecordingEvent } from "$lib/voice-input";
import { createSpeechBudget, speechPlan, TRUNCATED_REPLY_NOTICE, TRUNCATED_REPLY_NOTICE_EN, type ReplyMode } from "$lib/reply-policy";
import { renderMarkdown } from "$lib/markdown";
import { formatTimestamp, MESSAGES, resolveLocale, type Locale } from "$lib/i18n";
import { BargeInMonitor, DEFAULT_BARGE_IN_CONFIG, type BargeInLevel } from "$lib/barge-in";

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
let locale = $state<Locale>("zh");
const t = $derived(MESSAGES[locale]);
const speechStatus = $derived(
	speechStage === "loading" ? t.speechLoading :
	speechStage === "synthesizing" ? t.speechSynthesizing :
	speechStage === "playing" ? t.speechPlaying :
	t.speechPreparing
);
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
let bargeInEnabled = $state(false);
let settingsInitialized = false;
let lastRefreshAt = 0;
let disposed = false;
let backgroundSyncing = false;
let messagesElement = $state<HTMLDivElement | undefined>(undefined);
let followMessages = $state(true);
let scrollFrame: number | undefined;
let voiceState = $state<VoiceState>({ phase: "idle", speaking: false });
const bargeInMonitor = new BargeInMonitor(
	invoke,
	() => new Channel<BargeInLevel>(),
	() => { void stop(); },
);
const voiceInput = new VoiceInput(invoke, state => { voiceState = state; }, async text => {
	await recognize(text);
	if (errorMessage || unsaved) throw new Error(errorMessage || t.unsavedReplyError);
}, message => { errorMessage = message; }, () => new Channel<RecordingEvent>());
const inCall = $derived(voiceState.phase !== "idle");
const locked = $derived(databaseBusy || phase !== "idle" || unsaved !== null || voiceState.phase !== "idle");
const visibleTurns = $derived([...older, ...(snapshot?.turns ?? [])].filter(turn => turn.id !== liveTurnId));
const activeTitle = $derived(snapshot?.sessions.find(s => s.id === snapshot?.sessionId)?.title ?? (snapshot ? t.newChatTitle : t.loading));
const statusLabel = $derived(
	voiceState.phase === "cancelling" ? t.statusCancelling :
	voiceState.phase === "starting" ? t.statusStarting :
	voiceState.phase === "recording" ? (voiceState.speaking ? t.statusListening : t.statusCallReady) :
	voiceState.phase === "transcribing" ? t.statusTranscribing :
	phase === "thinking" ? t.statusThinking :
	phase === "speaking" ? speechStatus :
	phase === "stopping" ? t.statusStopping :
	inCall ? t.statusCallResume :
	databaseBusy ? t.statusSyncing :
	t.statusHint
);
const isLiveActive = $derived(inCall || phase !== "idle");

$effect(() => {
	if (typeof document !== "undefined") {
		document.documentElement.lang = locale === "en" ? "en" : "zh-CN";
	}
});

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

function setLocale(next: Locale) {
	if (locale === next) return;
	locale = next;
	try { localStorage.setItem("echochat.locale", locale); } catch {}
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
		notice = t.retentionSaved;
		settingsOpen = false;
	});
}

onMount(() => {
    disposed = false;
    try { locale = resolveLocale(localStorage.getItem("echochat.locale")); } catch {}
    try {
        const saved = Number(localStorage.getItem("echochat.silenceMs"));
        silenceMs = saved === 600 || saved === 800 || saved === 1200 ? saved : 800;
    } catch {}
    try { replyMode = localStorage.getItem("echochat.replyMode") === "text" ? "text" : "voice"; } catch {}
    try { bargeInEnabled = localStorage.getItem("echochat.bargeIn") === "1"; } catch {}
	void refresh().catch(error => { if (!disposed) errorMessage = `${t.loadHistoryFailed}${String(error)}`; })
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
			void refresh().catch(error => { if (!disposed) errorMessage = `${t.refreshFailed}${String(error)}`; })
				.finally(() => { backgroundSyncing = false; });
		}
	}, 15000);
	return () => {
		disposed = true;
		stopRequested = true;
		clearInterval(cleanup);
		if (scrollFrame !== undefined) cancelAnimationFrame(scrollFrame);
		replyController?.abort();
		void bargeInMonitor.stop();
		void activeSpeech?.stop().catch(() => {});
		voiceInput.dispose();
	};
});

async function saveAnswer() {
	if (!unsaved) return;
	const saved = await invoke<boolean>("chat_finish_turn", unsaved);
	unsaved = null;
	if (!saved) notice = t.expiredNoWrite;
}

async function retrySave() {
	if (!unsaved || phase !== "idle" || databaseBusy) return;
	databaseBusy = true; errorMessage = "";
	try { await saveAnswer(); await refresh(); liveTurnId = null; answer = ""; liveQuestion = ""; }
	catch (error) { errorMessage = `${t.saveFailedPrefix}${String(error)}`; }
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
            onStage: stage => {
                if (stopRequested) return;
                speechStage = stage;
                if (stage === "playing" && inCall && bargeInEnabled) {
                    void bargeInMonitor.start({ ...DEFAULT_BARGE_IN_CONFIG, enabled: true });
                }
            },
        }, locale);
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
        const request = chatRequest(question, history, mode, locale);
		const includedTurns = (request.messages.length - 2) / 2;
		if (includedTurns < history.length) {
			notice = t.contextTrimmed(includedTurns);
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
		if (!answer.trim()) throw new Error(result.truncated ? t.emptyTruncatedError : t.emptyReplyError);
		// Commit the complete text before waiting on playback: stopping playback
		// or a TTS error must not lose a successfully generated answer.
		unsaved = { turnId: turn.id, answer, status: result.truncated ? "truncated" : "complete" };
		finalRecordPrepared = true;
		await saveAnswer().catch(error => { errorMessage = `${t.saveUnsavedPrefix}${String(error)}`; });
		if (result.truncated) notice = t.truncatedNotice;
		if (stopRequested) return;
		if (mode === "voice") {
			if (speechBudget.overflowed) {
				notice = [notice, t.speechOverflowNotice].filter(Boolean).join(" ");
			}
			if (speech) {
				phase = "speaking";
				if (result.truncated && speechBudget.used === 0) {
					speech.push(locale === "en" ? TRUNCATED_REPLY_NOTICE_EN : TRUNCATED_REPLY_NOTICE);
				}
				await speech.finish(timing);
			} else {
				const plan = speechPlan(answer, mode, result.truncated, locale);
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
			errorMessage = `${t.requestFailed}${reason instanceof Error ? reason.message : String(reason)}`;
		}
	} finally {
		controller.abort();
		if (turn && !finalRecordPrepared) {
			unsaved = { turnId: turn.id, answer, status: stopRequested ? "interrupted" : "failed" };
			await saveAnswer().catch(error => {
				if (!disposed) errorMessage = [errorMessage, `${t.saveFailedPrefix}${String(error)}`].filter(Boolean).join(" ");
			});
		}
		await bargeInMonitor.stop();
		await speech?.stop().catch(error => {
			if (!disposed && !errorMessage) errorMessage = `${t.speechFinishFailed}${String(error)}`;
		});
		activeSpeech = undefined; replyController = undefined;
		if (!disposed) {
			try {
				await refresh();
				if (!unsaved) { liveTurnId = null; liveQuestion = ""; answer = ""; }
			} catch (error) {
				errorMessage = [errorMessage, `${t.refreshFailed}${String(error)}`].filter(Boolean).join(" ");
			}
			phase = "idle";
		}
	}
}

async function startVoice() {
	if (locked || !snapshot) return;
	errorMessage = ""; notice = ""; settingsOpen = false;
	// Warm both Ollama and the local TTS worker in the background once the user
	// explicitly starts a voice call, avoiding first-turn cold-start latency.
	void invoke("warm_chat", { request: chatRequest(undefined, [], "voice", locale) }).catch(() => {});
	void invoke("prepare_speech", { engine: "qwen" }).catch(() => {});
	await voiceInput.start(silenceMs);
}

function saveVoicePreference() {
    try { localStorage.setItem("echochat.silenceMs", String(silenceMs)); } catch {}
}

function saveReplyPreference() {
    try { localStorage.setItem("echochat.replyMode", replyMode); } catch {}
}

function saveBargeInPreference() {
    try { localStorage.setItem("echochat.bargeIn", bargeInEnabled ? "1" : "0"); } catch {}
    if (!bargeInEnabled) void bargeInMonitor.stop();
}

async function endCall() {
	await Promise.all([bargeInMonitor.stop(), voiceInput.cancel(), stop()]);
}

async function stop() {
	if (phase === "idle" || phase === "stopping") return;
	stopRequested = true; phase = "stopping";
	replyController?.abort();
	void bargeInMonitor.stop();
	try { await activeSpeech?.stop(); }
	catch (error) { errorMessage = `${t.stopFailed}${String(error)}`; }
}

async function askai(request: ReturnType<typeof chatRequest>, signal: AbortSignal, onText: (text: string) => void) {
    return readOllamaReply(nativeChatBody(request, signal, invoke, new Channel<ChatEvent>()), onText);
}

function statusText(status: TurnStatus) {
	return t.turnStatus[status];
}
function dateLabel(time: number) { return formatTimestamp(time, locale); }
</script>

<svelte:window onkeydown={event => { if (event.key === "Escape" && settingsOpen) settingsOpen = false; }} />

<main class="chat-app" class:sidebar-collapsed={!sidebarOpen}>
	{#if sidebarOpen}
		<aside class="sidebar">
			<div class="brand">
				<span class="brand-dot" aria-hidden="true"></span>
				<h1>EchoChat</h1>
			</div>
			<button class="new-chat" onclick={newSession} disabled={locked || !snapshot}>{t.newChat}</button>
			<nav aria-label={t.historyNav}>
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
			>{t.settingsBtn}</button>
		</aside>
	{/if}

	<section class="conversation" aria-label={t.currentConversation}>
		<header class="topbar">
			<div class="topbar-left">
				<button
					class="icon-btn"
					type="button"
					aria-label={sidebarOpen ? t.collapseSidebar : t.expandSidebar}
					onclick={() => sidebarOpen = !sidebarOpen}
				>
					<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
						<rect x="3" y="4" width="18" height="16" rx="2" /><line x1="9" y1="4" x2="9" y2="20" />
					</svg>
				</button>
				<h2 class="topbar-title">{activeTitle}</h2>
			</div>
			<div class="topbar-right">
				<div class="mode-switch" role="group" aria-label={t.replyModeGroup}>
					<button type="button" class:selected={replyMode === "voice"} disabled={locked} onclick={() => setReplyMode("voice")}>{t.modeVoiceShort}</button>
					<button type="button" class:selected={replyMode === "text"} disabled={locked} onclick={() => setReplyMode("text")}>{t.modeTextShort}</button>
				</div>
				<div class="mode-switch" role="group" aria-label={t.languageLabel}>
					<button type="button" class:selected={locale === "zh"} onclick={() => setLocale("zh")}>中</button>
					<button type="button" class:selected={locale === "en"} onclick={() => setLocale("en")}>EN</button>
				</div>
				<button
					class="icon-btn"
					class:active={settingsOpen}
					type="button"
					aria-label={t.settingsAria}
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
						<span>{t.replyModeLabel}</span>
						<select aria-label={t.replyModeLabel} bind:value={replyMode} onchange={saveReplyPreference} disabled={locked}>
							<option value="voice">{t.replyModeVoice}</option>
							<option value="text">{t.replyModeText}</option>
						</select>
					</label>
					<label class="field">
						<span>{t.pauseWaitLabel}</span>
						<select aria-label={t.pauseWaitAria} bind:value={silenceMs} onchange={saveVoicePreference} disabled={locked}>
							<option value={600}>{t.pause600}</option>
							<option value={800}>{t.pause800}</option>
							<option value={1200}>{t.pause1200}</option>
						</select>
					</label>
				</div>

				<label class="toggle-field">
					<input type="checkbox" bind:checked={bargeInEnabled} onchange={saveBargeInPreference} disabled={locked} />
					<span>
						<strong>{t.bargeInLabel}</strong>
						<small>{t.bargeInHint}</small>
					</span>
				</label>

				<form class="retention-form" onsubmit={event => { event.preventDefault(); void saveRetention(); }}>
					<div class="retention-header">
						<strong>{t.retentionHeading}</strong>
						<div class="presets">
							<button type="button" disabled={locked} onclick={() => { days = 3; hours = 0; minutes = 0; }}>{t.preset3d}</button>
							<button type="button" disabled={locked} onclick={() => { days = 0; hours = 3; minutes = 0; }}>{t.preset3h}</button>
							<button type="button" disabled={locked} onclick={() => { days = 0; hours = 0; minutes = 3; }}>{t.preset3m}</button>
						</div>
					</div>
					<div class="duration">
						<label><input type="number" min="0" max="3650" step="1" bind:value={days} required disabled={locked} /><span>{t.unitDays}</span></label>
						<label><input type="number" min="0" max="23" step="1" bind:value={hours} required disabled={locked} /><span>{t.unitHours}</span></label>
						<label><input type="number" min="0" max="59" step="1" bind:value={minutes} required disabled={locked} /><span>{t.unitMinutes}</span></label>
						<button class="btn-save" type="submit" disabled={locked}>{t.saveAndClean}</button>
					</div>
					<p class="settings-hint">{t.retentionHint}</p>
				</form>
			</div>
		{/if}

		<div
			class="messages"
			role="log"
			aria-label={t.chatLogAria}
			bind:this={messagesElement}
			onscroll={() => { if (messagesElement) followMessages = messagesElement.scrollHeight - messagesElement.scrollTop - messagesElement.clientHeight < 80; }}
		>
			<div class="messages-inner">
				{#if hasOlder}
					<button class="load-older" onclick={loadOlder} disabled={locked}>{t.loadOlder}</button>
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
								<p>{t.noAnswerYet}</p>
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
								{#if unsaved}<span class="badge">{t.pendingSave}</span>{/if}
							</div>
							{#if answer}
								<!-- eslint-disable-next-line svelte/no-at-html-tags -->
								<div class="markdown">{@html renderMarkdown(answer)}</div>
							{:else}
								<p>{t.thinking}</p>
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
						<h3>{t.emptyTitle}</h3>
						<p>{t.emptyDesc}</p>
						{#if !inCall}
							<button class="btn-call empty-cta" type="button" onclick={startVoice} disabled={locked || !snapshot}>{t.startVoiceCallCta}</button>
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
						<button type="button" class="banner-close" aria-label={t.closeError} onclick={() => errorMessage = ""}>×</button>
					</div>
				{/if}
				{#if notice}
					<div class="banner notice" role="status">
						<span>{notice}</span>
						<button type="button" class="banner-close" aria-label={t.closeNotice} onclick={() => notice = ""}>×</button>
					</div>
				{/if}
				{#if unsaved || (!snapshot && !databaseBusy)}
					<div class="recovery-actions">
						{#if unsaved}<button type="button" onclick={retrySave} disabled={databaseBusy || phase !== "idle"}>{t.retrySave}</button>{/if}
						{#if !snapshot && !databaseBusy}<button type="button" onclick={() => databaseAction(refresh)}>{t.retryLoad}</button>{/if}
					</div>
				{/if}

				<form class="composer" class:in-call={inCall} onsubmit={event => { event.preventDefault(); void recognize(); }}>
					<textarea
						bind:value={content}
						aria-label={t.inputAria}
						placeholder={inCall ? t.placeholderCall : t.placeholderIdle}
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
								<button class="btn-ghost" type="button" onclick={stop} disabled={phase === "stopping"}>{t.stopBtn}</button>
							{/if}
							{#if inCall}
								<button class="btn-danger" type="button" onclick={endCall} disabled={voiceState.phase === "cancelling"}>{t.endCallBtn}</button>
							{:else}
								<button class="btn-call" type="button" onclick={startVoice} disabled={locked || !snapshot}>{t.startCallBtn}</button>
							{/if}
							<button class="btn-send" type="submit" disabled={locked || !snapshot || !content.trim()}>{t.sendBtn}</button>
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

.toggle-field {
	display: flex;
	align-items: flex-start;
	gap: 10px;
	padding-top: 10px;
	border-top: 1px solid var(--border);
	cursor: pointer;
}

.toggle-field input {
	margin-top: 2px;
	accent-color: var(--accent);
}

.toggle-field span {
	display: flex;
	flex-direction: column;
	gap: 2px;
}

.toggle-field strong {
	font-size: 13px;
	font-weight: 600;
}

.toggle-field small {
	font-size: 12px;
	color: var(--text-muted);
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
