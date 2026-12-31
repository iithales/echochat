export type ReplyMode = "voice" | "text";
export const MAX_SPEECH_BYTES = 1800;
export const LONG_REPLY_NOTICE = "回答较长，完整内容已显示在屏幕上。";
export const TRUNCATED_REPLY_NOTICE = "回答达到长度上限，已生成的文字显示在屏幕上，请缩小问题范围后重试。";

const encoder = new TextEncoder();

export function utf8ByteLength(text: string): number {
    return encoder.encode(text).length;
}

/** Tracks streamed UTF-8 bytes so incremental TTS never exceeds the worker context cap. */
export function createSpeechBudget(maxBytes = MAX_SPEECH_BYTES) {
    let used = 0;
    let overflowed = false;
    return {
        get used() { return used; },
        get overflowed() { return overflowed; },
        take(chunk: string): string {
            if (overflowed || !chunk) return "";
            const bytes = utf8ByteLength(chunk);
            if (used + bytes > maxBytes) {
                overflowed = true;
                return "";
            }
            used += bytes;
            return chunk;
        },
    };
}

/** Preserve the answer; choose a safe, complete text for one acoustic sequence. */
export function speechPlan(answer: string, mode: ReplyMode, truncated = false) {
    if (mode === "text") return { text: "", notice: "" };
    if (truncated) return { text: TRUNCATED_REPLY_NOTICE, notice: "回答达到长度上限，未朗读不完整内容；可切换详细文字后重试。" };
    if (utf8ByteLength(answer) > MAX_SPEECH_BYTES) {
        return { text: LONG_REPLY_NOTICE, notice: "回答超出单次朗读长度，完整文字已保留，本次仅朗读提示。" };
    }
    return { text: answer, notice: "" };
}
