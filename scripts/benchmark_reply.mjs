// The same request and text filter as the UI; used by the live voice diagnostic.
import { chatRequest } from "../src/lib/chat-request.ts";
import { readOllamaReply } from "../src/lib/ollama-stream.ts";

const request = chatRequest(process.env.ECHOCHAT_BENCH_WARM ? undefined : (process.env.ECHOCHAT_BENCH_QUESTION || "请用三句话介绍怎样养成早睡的习惯。"));
if (process.env.ECHOCHAT_BENCH_PROFILE === "before") {
    request.think = true;
    Object.assign(request.options, { temperature: 0.6, top_p: 0.95, top_k: 20, min_p: 0 });
}
if (process.env.ECHOCHAT_BENCH_PROFILE) request.options.seed = 42;
const response = await fetch("http://127.0.0.1:11434/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
    signal: AbortSignal.timeout(120000),
});
if (!response.ok || !response.body) throw new Error(`Ollama HTTP ${response.status}`);
if (process.env.ECHOCHAT_BENCH_WARM) {
    const result = await response.json();
    if (result.error) throw new Error(result.error);
} else {
    const result = await readOllamaReply(response.body, text => console.log(JSON.stringify({ text })));
    if (result.truncated) throw new Error("benchmark response was truncated");
    console.log(JSON.stringify({ done: true, timing: result.timing }));
}
