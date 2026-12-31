import type { ReplyTiming } from "./ollama-stream";
export type ChatTiming = ReplyTiming & { firstTextMs?: number; textCompleteMs: number };

type Invoke = <T>(command: string, args?: Record<string, unknown>) => Promise<T>;
export type SpeechStage = "loading" | "synthesizing" | "playing";
type SpeechEvents = {
    channel: { onmessage: (stage: SpeechStage) => void };
    onStage: (stage: SpeechStage) => void;
};

// 收文字和发送队列独立运行；仅合并很短时间内的增量，不等合成或播放。
export class SpeechStream {
    private invoke: Invoke;
    private onError: (error: unknown) => void;
    private started: Promise<number>;
    private sending: Promise<void> = Promise.resolve();
    private pending = "";
    private timer: ReturnType<typeof setTimeout> | undefined;
    private stopped = false;
    private ended = false;
    private stopping: Promise<void> | undefined;
    private eventsClosed = false;
    private channel: SpeechEvents["channel"] | undefined;
    error: unknown;

    constructor(
        invoke: Invoke,
        onError: (error: unknown) => void,
        engine?: "kokoro" | "qwen",
        events?: SpeechEvents,
        lang?: "zh" | "en",
    ) {
        this.invoke = invoke;
        this.onError = onError;
        if (events) {
            this.channel = events.channel;
            // Each session owns its channel, including events arriving before startup resolves.
            events.channel.onmessage = stage => {
                if (!this.stopped && !this.eventsClosed) events.onStage(stage);
            };
        }
        const startArgs = {
            ...(engine ? { engine } : {}),
            ...(lang ? { lang } : {}),
        };
        this.started = events
            ? invoke<number>("start_speech_with_events", { engine, ...(lang ? { lang } : {}), onEvent: events.channel })
            : invoke<number>("start_speech", Object.keys(startArgs).length ? startArgs : undefined);
        // 立即处理启动失败，即使 AI 暂时还没输出文字也不会丢失异常。
        void this.started.catch(error => this.fail(error));
    }

    push(text: string) {
        if (this.stopped || this.ended || this.error !== undefined) return;
        this.pending += text;
        if (this.timer === undefined) {
            this.timer = setTimeout(() => this.flush(), 25);
        }
    }

    private fail(error: unknown) {
        if (this.stopped || this.error !== undefined) return;
        this.eventsClosed = true;
        this.error = error;
        this.onError(error);
    }

    private flush() {
        clearTimeout(this.timer);
        this.timer = undefined;
        const text = this.pending;
        this.pending = "";
        if (!text || this.stopped) return;
        this.sending = this.sending.then(async () => {
            if (this.stopped || this.error !== undefined) return;
            const sessionId = await this.started;
            if (this.stopped) return;
            await this.invoke<void>("append_speech", { sessionId, text });
        }).catch(error => this.fail(error));
    }

    private detachChannel() {
        this.eventsClosed = true;
        if (this.channel) {
            this.channel.onmessage = () => {};
            this.channel = undefined;
        }
    }

    async finish(timing?: ChatTiming) {
        try {
            if (this.stopped) return;
            this.ended = true;
            this.flush();
            await this.sending;
            if (this.stopped) return;
            if (this.error !== undefined) throw this.error;
            const sessionId = await this.started;
            if (this.stopped) return;
            await this.invoke<void>("finish_speech", timing ? { sessionId, timing } : { sessionId });
        } finally {
            this.detachChannel();
        }
    }

    stop(): Promise<void> {
        if (this.stopping) return this.stopping;
        this.stopped = true;
        this.detachChannel();
        clearTimeout(this.timer);
        this.timer = undefined;
        this.pending = "";
        this.stopping = (async () => {
            // 即使用户在 start_speech 返回前点击停止，也要回收这个会话。
            const sessionId = await this.started.catch(() => undefined);
            try {
                if (sessionId !== undefined) await this.invoke<void>("stop_speech", { sessionId });
            } finally {
                await this.sending;
            }
        })();
        return this.stopping;
    }
}
