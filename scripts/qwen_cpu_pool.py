"""Idempotent persistent CPU pool patch for the pinned GGML revision."""
from pathlib import Path


def patch_cpu_pool(path: Path):
    source = path.read_text()
    if "// EchoChat: retain CPU pools across the small autoregressive graphs." in source:
        return
    replacements = [
        ("    ggml_threadpool_t   threadpool;", """    ggml_threadpool_t   threadpool;
    // EchoChat: retain CPU pools across the small autoregressive graphs.
    // Keep every requested size alive until backend teardown, so existing
    // graph plans never hold a freed pool when the thread count changes.
    std::vector<std::pair<int, ggml_threadpool_t>> owned_threadpools;"""),
        ("static const char * ggml_backend_cpu_get_name", """static ggml_threadpool_t echochat_cpu_pool(ggml_backend_cpu_context * ctx) {
    if (ctx->threadpool) {
        return ctx->threadpool; // caller-owned pools retain their ownership
    }
    for (auto entry : ctx->owned_threadpools) {
        if (entry.first == ctx->n_threads) {
            return entry.second;
        }
    }
    auto params = ggml_threadpool_params_default(ctx->n_threads);
    // Brief polling between adjacent graphs, then sleep while idle. Avoid
    // aggressive spinning alongside Ollama on the same CPU.
    params.poll = 10;
    params.paused = true;
    auto pool = ggml_threadpool_new(&params);
    if (pool) ctx->owned_threadpools.push_back({ctx->n_threads, pool});
    return pool;
}

static const char * ggml_backend_cpu_get_name"""),
        ("    delete[] cpu_ctx->work_data;\n    delete cpu_ctx;", """    for (auto entry : cpu_ctx->owned_threadpools) {
        ggml_threadpool_free(entry.second);
    }
    delete[] cpu_ctx->work_data;
    delete cpu_ctx;"""),
    ]
    for before, after in replacements:
        if source.count(before) != 1:
            raise SystemExit(f"Unexpected GGML source around: {before}")
        source = source.replace(before, after)
    call = "ggml_graph_plan(cgraph, cpu_ctx->n_threads, cpu_ctx->threadpool)"
    if source.count(call) != 2:
        raise SystemExit("Unexpected GGML graph planning sites")
    source = source.replace(call, "ggml_graph_plan(cgraph, cpu_ctx->n_threads, echochat_cpu_pool(cpu_ctx))")
    if "#include <vector>" not in source:
        source = "#include <vector>\n" + source
    path.write_text(source)

