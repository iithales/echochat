import type { Locale } from "./i18n";

export type ReplyMode = "voice" | "text";
export const MAX_SPEECH_BYTES = 1800;
export const LONG_REPLY_NOTICE = "回答较长，完整内容已显示在屏幕上。";
export const TRUNCATED_REPLY_NOTICE = "回答达到长度上限，已生成的文字显示在屏幕上，请缩小问题范围后重试。";
export const LONG_REPLY_NOTICE_EN = "The reply is long. The full answer is shown on screen.";
export const TRUNCATED_REPLY_NOTICE_EN = "The reply reached the length limit. Partial text is shown on screen; please narrow your question and retry.";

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
export function speechPlan(answer: string, mode: ReplyMode, truncated = false, locale: Locale = "zh") {
    if (mode === "text") return { text: "", notice: "" };
    if (truncated) {
        return locale === "en"
            ? { text: TRUNCATED_REPLY_NOTICE_EN, notice: "Reply reached the length limit and was not spoken; switch to detailed text to retry." }
            : { text: TRUNCATED_REPLY_NOTICE, notice: "回答达到长度上限，未朗读不完整内容；可切换详细文字后重试。" };
    }
    if (utf8ByteLength(answer) > MAX_SPEECH_BYTES) {
        return locale === "en"
            ? { text: LONG_REPLY_NOTICE_EN, notice: "Reply exceeded the spoken length limit; full text is preserved on screen." }
            : { text: LONG_REPLY_NOTICE, notice: "回答超出单次朗读长度，完整文字已保留，本次仅朗读提示。" };
    }
    return { text: answer, notice: "" };
}
