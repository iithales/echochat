type Invoke = <T>(command: string, args?: Record<string, unknown>) => Promise<T>;
export type ChatEvent =
    | { event: "text"; data: string }
    | { event: "chunk"; data: number[] }
    | { event: "error"; data: string }
    | { event: "end" };
type EventChannel = { onmessage: (event: ChatEvent) => void };
const encoder = new TextEncoder();

/** Preserve byte boundaries for the existing NDJSON/UTF-8 streaming parser. */
export function nativeChatBody(request: unknown, signal: AbortSignal, invoke: Invoke, channel: EventChannel) {
    let id: number | undefined;
    let closed = false;
    let controller: ReadableStreamDefaultController<Uint8Array>;
    const cancelNative = () => id === undefined ? Promise.resolve() : invoke("cancel_chat", { requestId: id }).then(() => {});
    const detach = () => { closed = true; signal.removeEventListener("abort", abort); channel.onmessage = () => {}; };
    const abort = () => {
        if (closed) return;
        detach();
        controller.error(new DOMException("回答已停止", "AbortError"));
        void cancelNative().catch(() => {});
    };
    return new ReadableStream<Uint8Array>({
        start(sink) {
            controller = sink;
            if (signal.aborted) { abort(); return; }
            signal.addEventListener("abort", abort, { once: true });
            channel.onmessage = event => {
                if (closed) return;
                if (event.event === "text") sink.enqueue(encoder.encode(event.data));
                else if (event.event === "chunk") sink.enqueue(new Uint8Array(event.data));
                else {
                    detach();
                    if (event.event === "error") sink.error(new Error(event.data));
                    else sink.close();
                }
            };
            void invoke<number>("start_chat", { request, onEvent: channel }).then(requestId => {
                id = requestId;
                // Cancellation may arrive before start_chat returns its ID.
                if (closed) return cancelNative();
            }).catch(error => {
                if (!closed) { detach(); sink.error(new Error(String(error))); }
            });
        },
        async cancel() { detach(); await cancelNative().catch(() => {}); },
    });
}
