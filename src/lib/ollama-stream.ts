// 有些模型把思考标签放进 content，且标签也可能被拆到多个增量中。
// 必须在显示和朗读共用的入口过滤，不能等全文结束后再做正则替换。
class AnswerText {
    private pending = "";
    private depth = 0;
    private readonly tags = ["<think>", "</think>", "<analysis>", "</analysis>"];

    push(text: string): string {
        if (this.depth === 0 && !this.pending && !text.includes("<")) return text;
        let answer = "";
        for (const character of text) {
            this.pending += character;
            while (this.pending) {
                const lower = this.pending.toLowerCase();
                if (this.tags.includes(lower)) {
                    this.depth = lower.startsWith("</") ? Math.max(0, this.depth - 1) : this.depth + 1;
                    this.pending = "";
                    break;
                }
                if (this.tags.some(tag => tag.startsWith(lower))) break;
                if (this.depth === 0) answer += this.pending[0];
                this.pending = this.pending.slice(1);
            }
        }
        return answer;
    }

    // 未闭合的思考块和截断的控制标签都不放行。
    finish(): string {
        const tail = this.depth === 0 && this.pending === "<" ? "<" : "";
        this.pending = "";
        return tail;
    }
}

export type ReplyTiming = {
    modelLoadMs?: number;
    promptMs?: number;
    generationMs?: number;
    inputTokens?: number;
    outputTokens?: number;
};

// Ollama 的响应按行发送 JSON；网络分块可能截断一行或一个中文字节序列。
export async function readOllamaReply(
    body: ReadableStream<Uint8Array>,
    onText: (text: string) => void,
): Promise<{ truncated: boolean; timing?: ReplyTiming }> {
    const reader = body.getReader();
    const decoder = new TextDecoder();
    let pending = "";
    let finished = false;
    let truncated = false;
    let timing: ReplyTiming | undefined;
    const answer = new AnswerText();

    function consume(line: string) {
        if (!line.trim()) return;
        let data: {
            error?: unknown;
            message?: { content?: unknown };
            done?: boolean;
            done_reason?: unknown;
            [key: string]: unknown;
        };
        try {
            data = JSON.parse(line);
        } catch {
            throw new Error("AI 返回了无法解析的数据，请重试");
        }
        if (data.error) throw new Error(String(data.error));
        // thinking/reasoning 等独立字段不进入回答，也不进入 TTS。
        if (typeof data.message?.content === "string") {
            const text = answer.push(data.message.content);
            if (text) onText(text);
        }
        if (data.done === true) {
            finished = true;
            truncated = data.done_reason === "length";
            const fields = {
                load_duration: ["modelLoadMs", 1e6], prompt_eval_duration: ["promptMs", 1e6],
                eval_duration: ["generationMs", 1e6], prompt_eval_count: ["inputTokens", 1],
                eval_count: ["outputTokens", 1],
            } as const;
            for (const [source, [target, divisor]] of Object.entries(fields)) {
                const value = data[source];
                if (typeof value === "number" && Number.isFinite(value) && value >= 0) {
                    if (divisor === 1 && (!Number.isInteger(value) || value > 0xffffffff)) continue;
                    timing ??= {};
                    timing[target] = value / divisor;
                }
            }
        }
    }

    try {
        while (!finished) {
            const { value, done } = await reader.read();
            pending += done ? decoder.decode() : decoder.decode(value, { stream: true });
            let newline: number;
            while (!finished && (newline = pending.indexOf("\n")) >= 0) {
                consume(pending.slice(0, newline));
                pending = pending.slice(newline + 1);
            }
            if (done) {
                if (!finished && pending.trim()) consume(pending);
                if (!finished) throw new Error("AI 回复连接中断，请重试");
                break;
            }
        }
        const tail = answer.finish();
        if (tail) onText(tail);
        return timing ? { truncated, timing } : { truncated };
    } finally {
        await reader.cancel().catch(() => {});
        reader.releaseLock();
    }
}
