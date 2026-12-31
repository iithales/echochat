export type VoiceState = {
    phase: "idle" | "starting" | "recording" | "transcribing" | "replying" | "cancelling";
    speaking: boolean;
};
type Invoke = <T>(command: string, args?: Record<string, unknown>) => Promise<T>;
type RecordingStatus = { finished: boolean; speaking: boolean };
export type RecordingEvent = ({ event: "status"; recordingId: number } & RecordingStatus)
    | { event: "error"; recordingId: number; message: string };
type EventChannel = { onmessage: (event: RecordingEvent) => void };

/** One call repeatedly listens, detects an utterance, and waits for its reply. */
export class VoiceInput {
    private generation = 0;
    private id: number | undefined;
    private timer: ReturnType<typeof setTimeout> | undefined;
    private opening: Promise<number> | undefined;
    private state: VoiceState = { phase: "idle", speaking: false };
    private disposed = false;
    private silenceMs = 800;
    private channel: EventChannel | undefined;
    private cancelledIds = new Set<number>();
    private createChannel: (() => EventChannel) | undefined;
    private invoke: Invoke;
    private onState: (state: VoiceState) => void;
    private onText: (text: string) => Promise<void>;
    private onError: (message: string) => void;

    constructor(invoke: Invoke, onState: (state: VoiceState) => void,
        onText: (text: string) => Promise<void>, onError: (message: string) => void,
        createChannel?: () => EventChannel) {
        this.invoke = invoke; this.onState = onState; this.onText = onText; this.onError = onError;
        this.createChannel = createChannel;
    }

    private current(generation: number) { return !this.disposed && generation === this.generation; }
    private update(phase: VoiceState["phase"], speaking = false) {
        this.state = { phase, speaking };
        if (!this.disposed) this.onState(this.state);
    }
    private clearTimer() { clearTimeout(this.timer); this.timer = undefined; }
    private detachChannel() {
        if (this.channel) this.channel.onmessage = () => {};
        this.channel = undefined;
    }
    private get pollDelay() { return this.createChannel ? 2000 : 200; }
    private schedule(generation: number, callback: () => Promise<void>, delay = 200) {
        this.clearTimer();
        this.timer = setTimeout(() => {
            this.timer = undefined;
            if (this.current(generation)) void callback();
        }, delay);
    }

    async start(silenceMs = 800) {
        if (this.disposed || this.state.phase !== "idle") return;
        this.silenceMs = silenceMs === 600 || silenceMs === 800 || silenceMs === 1200 ? silenceMs : 800;
        await this.listen(++this.generation);
    }

    private async cancelRecordingId(id: number) {
        if (this.cancelledIds.has(id)) return;
        this.cancelledIds.add(id);
        if (this.cancelledIds.size > 32) {
            const oldest = this.cancelledIds.values().next().value;
            if (oldest !== undefined) this.cancelledIds.delete(oldest);
        }
        await this.invoke("cancel_recording", { recordingId: id });
    }

    private async listen(generation: number) {
        if (!this.current(generation)) return;
        this.update("starting");
        const channel = this.createChannel?.();
        this.channel = channel;
        // Native events can arrive before the command returns its capture ID.
        const pending: RecordingEvent[] = [];
        let openedId: number | undefined;
        if (channel) channel.onmessage = event => {
            if (!this.current(generation)) return;
            if (openedId === undefined) pending.push(event);
            else if (event.recordingId === openedId && this.id === openedId && this.state.phase === "recording") {
                if (event.event === "error") void this.fail(generation, event.message);
                else void this.acceptStatus(generation, openedId, event);
            }
        };
        const opening = this.invoke<number>("start_recording", {
            silenceMs: this.silenceMs, ...(channel ? { onEvent: channel } : {}),
        });
        this.opening = opening;
        try {
            const id = await opening;
            if (!this.current(generation)) {
                await this.cancelRecordingId(id);
                return;
            }
            this.id = id;
            openedId = id;
            this.update("recording");
            this.schedule(generation, () => this.poll(generation, id), this.pollDelay);
            for (const event of pending) {
                if (!this.current(generation) || this.id !== id || this.state.phase !== "recording") break;
                channel?.onmessage(event);
            }
        } catch (error) {
            await this.fail(generation, error);
        } finally {
            if (this.opening === opening) this.opening = undefined;
        }
    }

    private async poll(generation: number, id: number) {
        try {
            const status = await this.invoke<RecordingStatus>("recording_status", { recordingId: id });
            if (!this.current(generation) || this.id !== id || this.state.phase !== "recording") return;
            await this.acceptStatus(generation, id, status);
            if (this.current(generation) && this.id === id && this.state.phase === "recording") {
                // Schedule after completion, so a slow IPC call never overlaps another poll.
                this.schedule(generation, () => this.poll(generation, id), this.pollDelay);
            }
        } catch (error) {
            // An endpoint event may have consumed this capture while its heartbeat was in flight.
            if (this.id === id && this.state.phase === "recording") await this.fail(generation, error);
        }
    }

    private async acceptStatus(generation: number, id: number, status: RecordingStatus) {
        if (!this.current(generation) || this.id !== id || this.state.phase !== "recording") return;
        if (!status.finished) { this.update("recording", status.speaking); return; }
        // Claim the endpoint synchronously so duplicate events / heartbeats cannot send twice.
        this.clearTimer();
        this.detachChannel();
        try {
            this.update("transcribing");
            const text = (await this.invoke<string>("transcribe_wav", { recordingId: id })).trim();
            if (!this.current(generation)) return;
            this.id = undefined;
            this.update("replying");
            // Empty recognition stays in the call without creating an empty chat turn.
            if (text) await this.onText(text);
            if (!this.current(generation)) return;
            // Allow the speaker's acoustic tail to settle before reopening the microphone.
            this.schedule(generation, () => this.listen(generation), 250);
        } catch (error) {
            await this.fail(generation, error);
        }
    }

    private async fail(generation: number, error: unknown) {
        if (!this.current(generation)) return;
        const message = `通话已暂停：${String(error)}`;
        await this.cancel();
        if (!this.disposed) this.onError(message);
    }

    async cancel() {
        const generation = ++this.generation;
        this.clearTimer();
        this.detachChannel();
        const id = this.id;
        const opening = this.opening;
        this.id = undefined;
        this.update("cancelling");
        try {
            // If hang-up races opening, wait for that capture and release it too.
            const pendingId = id ?? await opening?.catch(() => undefined);
            if (pendingId !== undefined) await this.cancelRecordingId(pendingId);
        } catch (error) {
            if (this.current(generation)) this.onError(`结束通话失败：${String(error)}`);
        } finally {
            if (generation === this.generation) this.update("idle");
        }
    }

    dispose() { this.disposed = true; void this.cancel(); }
}
