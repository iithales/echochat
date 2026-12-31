// Keep warm-up and real requests on the same model configuration so Ollama
// can reuse the loaded runner rather than resizing its context at first send.
export const CHAT_MODEL = "qwen3:1.7b";
export const CHAT_KEEP_ALIVE = "5m";
import type { Locale } from "./i18n";
import type { ReplyMode } from "./reply-policy";
const MEMORY_SYSTEM = [
    "依据所提供的历史回答，用户的最新更正优先，不把助手此前的猜测当成事实。信息不足就说明，不编造；指代不清就简短询问。",
    "最后一条user消息是当前问题。问‘我刚才说什么’时引用它之前最近的user消息；问‘你刚才说什么’时引用最近的assistant消息。没有对应历史就说明看不到。",
].join("\n");
const MEMORY_SYSTEM_EN = [
    "Use the provided conversation history. Prioritize the user's latest corrections over earlier assistant guesses. If information is missing, say so honestly instead of fabricating; ask briefly if a reference is ambiguous.",
    "The last user message is the current question. Refer to the preceding user or assistant message when asked what was just said.",
].join("\n");
export const CHAT_SYSTEM = "你是中文语音对话助手。回答先给结论，用两三句自然完整的话，总长尽量不超过120个汉字，不寒暄、不用Markdown列表。需要长篇解释时先简述重点，提示可切换详细文字查看。最终回答只包含给用户的答复。\n" + MEMORY_SYSTEM;
const TEXT_SYSTEM = "你是中文对话助手。先给结论，再根据问题需要详细解释，可使用清晰的段落和列表。最终回答只包含给用户的答复。\n" + MEMORY_SYSTEM;
const CHAT_SYSTEM_EN = "You are a local English voice assistant. Lead with the answer in 2-3 natural, concise sentences (around 50-70 words max), without small talk or Markdown lists. For deep explanations, summarize key points and mention switching to detailed text mode. Output only the final reply.\n" + MEMORY_SYSTEM_EN;
const TEXT_SYSTEM_EN = "You are a helpful local assistant. Lead with the answer, then provide clear details using paragraphs, lists, or code blocks when helpful. Output only the final reply.\n" + MEMORY_SYSTEM_EN;

// Conservatively estimate input size from UTF-8 bytes; reserve
// extra space for its chat template and the generated answer. No tokenizer or
// additional model call is required. Keep complete user/assistant pairs.
export const CHAT_CONTEXT_TOKENS = 8192;
// Keep an output bound for long answers without reserving time for reasoning.
export const CHAT_OUTPUT_TOKENS = 2048;
export const VOICE_OUTPUT_TOKENS = 384;
export const CHAT_INPUT_BUDGET = CHAT_CONTEXT_TOKENS - CHAT_OUTPUT_TOKENS - 256;
const encoder = new TextEncoder();
export const messageCost = (content: string) => encoder.encode(content).length + 16;
type HistoryTurn = { question: string; answer: string };

export function chatRequest(
    content?: string,
    history: readonly HistoryTurn[] = [],
    mode: ReplyMode = "voice",
    locale: Locale = "zh",
) {
    const messages: { role: string; content: string }[] = [];
    const system = locale === "en"
        ? (mode === "text" ? TEXT_SYSTEM_EN : CHAT_SYSTEM_EN)
        : (mode === "text" ? TEXT_SYSTEM : CHAT_SYSTEM);
    if (content !== undefined) {
        let remaining = CHAT_INPUT_BUDGET - messageCost(system) - messageCost(content);
        if (remaining < 0) {
            throw new Error(locale === "en"
                ? "This question exceeds the model context window; please shorten it before sending."
                : "本次问题超出模型上下文容量，请缩短后发送；不会静默截断问题");
        }
        const recent: typeof messages = [];
        for (let i = history.length - 1; i >= 0; i--) {
            const turn = history[i];
            const cost = messageCost(turn.question) + messageCost(turn.answer);
            if (cost > remaining) break;
            remaining -= cost;
            recent.unshift({ role: "user", content: turn.question }, { role: "assistant", content: turn.answer });
        }
        messages.push({ role: "system", content: system }, ...recent, { role: "user", content });
    }
    return {
        model: CHAT_MODEL,
        keep_alive: CHAT_KEEP_ALIVE,
        think: false,
        stream: content !== undefined,
        options: {
            num_ctx: CHAT_CONTEXT_TOKENS, num_predict: mode === "text" ? CHAT_OUTPUT_TOKENS : VOICE_OUTPUT_TOKENS,
            // Qwen3's non-thinking sampling settings.
            temperature: 0.7, top_p: 0.8, top_k: 20, min_p: 0,
        },
        messages,
    };
}

export async function warmChat(signal: AbortSignal, request: typeof fetch = fetch) {
    const response = await request("/ollama/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(chatRequest()),
        signal,
    });
    if (!response.ok) throw new Error(`聊天模型准备失败：HTTP ${response.status}`);
    const result = await response.json();
    if (result.error) throw new Error(String(result.error));
}
