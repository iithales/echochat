"""Reuse CPU execution plans for the pinned codec's immutable streaming graphs."""
from pathlib import Path


def patch_codec_plans(source_dir: Path):
    replacements = {
        "pipeline-codec.h": [
            (
                "    ggml_gallocr_t        galloc = nullptr;",
                """    ggml_gallocr_t        galloc = nullptr;
    // EchoChat: reuse the CPU plan while this fixed graph remains alive.
    ggml_backend_graph_plan_t cpu_plan = nullptr;""",
            ),
        ],
        "pipeline-codec.cpp": [
            (
                "    sg->gf    = gf;",
                """    // Each (chunk width, lane count) graph keeps its tensor addresses
    // and shapes for its entire lifetime. Only inputs/state change per chunk.
    // Plan once on CPU instead of scanning all graph nodes on every replay.
    // Keep the normal compute path for GPU backends and allocation failure.
    if (!pc->bp.has_gpu) {
        sg->cpu_plan = ggml_backend_graph_plan_create(pc->backend, gf);
    }
    sg->gf    = gf;""",
            ),
            (
                "    enum ggml_status st = ggml_backend_graph_compute(pc->backend, sg->gf);",
                """    enum ggml_status st = sg->cpu_plan
        ? ggml_backend_graph_plan_compute(pc->backend, sg->cpu_plan)
        : ggml_backend_graph_compute(pc->backend, sg->gf);""",
            ),
            (
                "        auto graph_release = [](CodecStreamGraph & sg) {",
                """        auto graph_release = [pc](CodecStreamGraph & sg) {
            // Release before the graph tensors and backend thread pool.
            if (sg.cpu_plan) {
                ggml_backend_graph_plan_free(pc->backend, sg.cpu_plan);
            }""",
            ),
        ],
    }
    updated = {}
    for name, edits in replacements.items():
        path = source_dir / name
        source = path.read_text()
        for before, after in edits:
            if after in source:
                continue
            if source.count(before) != 1:
                raise SystemExit(f"Unexpected {name} around: {before}")
            source = source.replace(before, after)
        updated[path] = source
    for path, source in updated.items():
        if path.read_text() != source:
            path.write_text(source)
