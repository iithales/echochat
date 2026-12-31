// Persistent, offline Qwen worker. JSON headers followed by float32 PCM.
#include "qwen.h"
#include "yyjson.h"
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#else
#include <unistd.h>
#endif
#ifdef __linux__
#include <chrono>
#endif

struct RuntimeLog {
    std::mutex mutex;
    FILE *file = nullptr;
    RuntimeLog() {
        const char *path = ".local-tts/qwen-runtime.log";
        file = std::fopen(path, "a+");
        if (file) {
            std::fseek(file, 0, SEEK_END);
            if (std::ftell(file) > 2 * 1024 * 1024) {
                std::fclose(file);
                std::rename(path, ".local-tts/qwen-runtime.previous.log");
                file = std::fopen(path, "a");
            }
        }
    }
    ~RuntimeLog() {
        qt_log_set(nullptr, nullptr);
        if (file) std::fclose(file);
    }
};

static void log_runtime(qt_log_level, const char *message, void *user) {
    auto &log = *static_cast<RuntimeLog *>(user);
    std::lock_guard<std::mutex> lock(log.mutex);
    std::fprintf(stderr, "%s\n", message);
    // Persist only existing stage timings and backend load information, not
    // user text. Ordinary use supplies diagnostics; no extra inference runs.
    if (log.file && (std::strncmp(message, "[Perf]", 6) == 0 ||
                     std::strncmp(message, "[Load]", 6) == 0)) {
        std::fprintf(log.file, "%lld %s\n", static_cast<long long>(std::time(nullptr)), message);
        std::fflush(log.file);
    }
}

// The input thread remains responsive while qt_synthesize runs. Cancellation
// is acknowledged only after synthesis and all its PCM callbacks have ended.
struct RequestState {
    std::mutex mutex;
    std::condition_variable changed;
    std::atomic<bool> cancelled{false};
    uint64_t id = 0;
    std::string text;
    std::string lang = "Chinese";
    bool stopping = false;
};

struct AudioState {
    RequestState *request;
    size_t emitted_samples = 0;
};

static std::mutex output_mutex;
static FILE *proto_out = nullptr;

static bool is_cancelled(void *user) {
    return static_cast<RequestState *>(user)->cancelled.load();
}

static void emit_done() {
    std::lock_guard<std::mutex> lock(output_mutex);
    std::fputs("{\"done\":true}\n", proto_out);
    std::fflush(proto_out);
}

static bool emit_audio(const float *samples, int count, void *user) {
    auto &audio = *static_cast<AudioState *>(user);
    if (audio.request->cancelled.load()) return false;
    if (count <= 0) return true;
    audio.emitted_samples += static_cast<size_t>(count);
    std::lock_guard<std::mutex> lock(output_mutex);
    std::fprintf(proto_out, "{\"samples\":%d,\"sample_rate\":24000}\n", count);
    return std::fwrite(samples, sizeof(float), count, proto_out) == static_cast<size_t>(count)
        && std::fflush(proto_out) == 0;
}

static void emit_ready(const std::string &device) {
    std::lock_guard<std::mutex> lock(output_mutex);
    yyjson_mut_doc *doc = yyjson_mut_doc_new(nullptr);
    yyjson_mut_val *root = yyjson_mut_obj(doc);
    yyjson_mut_doc_set_root(doc, root);
    yyjson_mut_obj_add_bool(doc, root, "ready", true);
    yyjson_mut_obj_add_uint(doc, root, "protocol", 2);
    yyjson_mut_obj_add_str(doc, root, "device", device.c_str());
    char *json = yyjson_mut_write(doc, 0, nullptr);
    if (json) {
        std::fputs(json, proto_out);
        std::fputc('\n', proto_out);
        std::free(json);
    }
    std::fflush(proto_out);
    yyjson_mut_doc_free(doc);
}

static void error(const char *message) {
    const char *safe_message = (message && *message) ? message : "unknown error";
    std::lock_guard<std::mutex> lock(output_mutex);
    yyjson_mut_doc *doc = yyjson_mut_doc_new(nullptr);
    yyjson_mut_val *root = yyjson_mut_obj(doc);
    yyjson_mut_doc_set_root(doc, root);
    yyjson_mut_obj_add_str(doc, root, "error", safe_message);
    char *json = yyjson_mut_write(doc, 0, nullptr);
    if (json) {
        std::fputs(json, proto_out);
        std::fputc('\n', proto_out);
        std::free(json);
    }
    std::fflush(proto_out);
    yyjson_mut_doc_free(doc);
}

int main(int argc, char **argv) {
    if (argc < 3 || argc > 4) { std::fprintf(stderr, "usage: worker MODEL_DIR SPEAKER [DEVICE]\n"); return 2; }
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);
    proto_out = stdout;
#else
    // Isolate binary/JSON protocol output from stray stdout prints in native backends.
    int proto_fd = dup(STDOUT_FILENO);
    if (proto_fd >= 0) {
        dup2(STDERR_FILENO, STDOUT_FILENO);
        proto_out = fdopen(proto_fd, "wb");
    }
    if (!proto_out) proto_out = stdout;
#endif
#ifdef __linux__
    const auto parent = getppid();
    // PR_SET_PDEATHSIG follows the spawning Linux thread, which can be a
    // temporary runtime thread. Watch the application process instead.
    std::thread([parent] {
        while (getppid() == parent) {
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
        }
        _exit(0);
    }).detach();
#endif
    const std::string dir = argv[1];
    const std::string talker = dir + "/qwen-talker-1.7b-customvoice-Q8_0.gguf";
    const std::string codec = dir + "/qwen-tokenizer-12hz-Q8_0.gguf";
    const char *env_device = std::getenv("ECHOCHAT_QWEN_DEVICE");
    std::string requested_device = (argc >= 4 && argv[3][0] != '\0')
        ? argv[3]
        : (env_device && env_device[0] != '\0' ? env_device : "CPU");
    RuntimeLog log;
    if (log.file) {
        std::fprintf(log.file, "\n[Session] %lld model=%s speaker=%s device=%s cpu_pool=persistent codec_plan=cached protocol=2\n",
                     static_cast<long long>(std::time(nullptr)), talker.c_str(), argv[2], requested_device.c_str());
        std::fflush(log.file);
    }
    qt_log_set(log_runtime, &log);
    qt_init_params init;
    qt_init_default_params(&init);
    init.talker_path = talker.c_str();
    init.codec_path = codec.c_str();
    init.device = requested_device.c_str();
    qt_context *ctx = qt_init(&init);
    if (!ctx && requested_device != "CPU") {
        std::string gpu_err = qt_last_error() ? qt_last_error() : "unknown error";
        std::fprintf(stderr, "[Load] device=%s failed (%s); falling back to CPU\n",
                     requested_device.c_str(), gpu_err.c_str());
        {
            std::lock_guard<std::mutex> lock(log.mutex);
            if (log.file) {
                std::fprintf(log.file, "%lld [Load] device=%s failed (%s); fallback=CPU\n",
                             static_cast<long long>(std::time(nullptr)), requested_device.c_str(), gpu_err.c_str());
                std::fflush(log.file);
            }
        }
        requested_device = "CPU";
        init.device = "CPU";
        ctx = qt_init(&init);
    }
    if (!ctx) { error(qt_last_error()); return 1; }
    emit_ready(requested_device);
    RequestState request;
    std::thread synthesizer([&] {
        while (true) {
            std::unique_lock<std::mutex> lock(request.mutex);
            request.changed.wait(lock, [&] { return request.stopping || request.id != 0; });
            if (request.stopping) break;
            std::string text = std::move(request.text);
            std::string lang = std::move(request.lang);
            lock.unlock();

            qt_tts_params params;
            qt_tts_default_params(&params);
            params.text = text.c_str();
            params.lang = lang.c_str();
            params.speaker = argv[2];
            params.instruct = (lang == "English")
                ? "Speak in a calm, steady tone with consistent pitch and natural pace."
                : "语气平稳，音高和语速保持一致。";
            params.seed = 42;
            params.temperature = 0.7f;
            params.subtalker_temperature = 0.7f;
            params.max_new_tokens = 2048;
            AudioState output{&request};
            params.on_chunk = emit_audio;
            params.on_chunk_user_data = &output;
            params.cancel = is_cancelled;
            params.cancel_user_data = &request;
            qt_audio audio = {};
            const qt_status status = request.cancelled.load()
                ? QT_STATUS_CANCELLED : qt_synthesize(ctx, &params, &audio);
            if (status == QT_STATUS_OK && output.emitted_samples >= static_cast<size_t>(params.max_new_tokens) * 1920) {
                error("语音达到单次生成时长上限，未能完整朗读，请缩短回答。");
            } else if (status == QT_STATUS_OK || status == QT_STATUS_CANCELLED) {
                emit_done();
            } else {
                error(qt_last_error());
            }
            qt_audio_free(&audio);
            lock.lock();
            request.id = 0;
            request.changed.notify_all();
        }
    });
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.size() > 16384) { error("Text request too large"); break; }
        yyjson_doc *doc = yyjson_read(line.data(), line.size(), 0);
        yyjson_val *root = doc ? yyjson_doc_get_root(doc) : nullptr;
        yyjson_val *cancel = root ? yyjson_obj_get(root, "cancel") : nullptr;
        if (yyjson_is_uint(cancel) && yyjson_get_uint(cancel) != 0) {
            const uint64_t id = yyjson_get_uint(cancel);
            std::unique_lock<std::mutex> lock(request.mutex);
            if (request.id == id) {
                request.cancelled.store(true);
                request.changed.wait(lock, [&] { return request.id != id; });
            }
            // This also acknowledges a cancel that raced with normal completion.
            // No old PCM can follow this barrier, even when done arrived first.
            lock.unlock();
            {
                std::lock_guard<std::mutex> output_lock(output_mutex);
                std::fprintf(proto_out, "{\"cancelled\":%llu}\n", static_cast<unsigned long long>(id));
                std::fflush(proto_out);
            }
            yyjson_doc_free(doc);
            continue;
        }
        const char *text = root ? yyjson_get_str(yyjson_obj_get(root, "text")) : nullptr;
        if (!text || !*text) { error("Missing text"); if (doc) yyjson_doc_free(doc); continue; }
        yyjson_val *id_value = yyjson_obj_get(root, "id");
        if (!yyjson_is_uint(id_value) || yyjson_get_uint(id_value) == 0) {
            error("Missing request id; rebuild the EchoChat application");
            yyjson_doc_free(doc);
            continue;
        }
        // Bound text plus generation within the 4096-position KV cache. UTF-8
        // byte length conservatively bounds this tokenizer's text token count;
        // leave room for the fixed style / speaker prefix and 2048 audio frames.
        if (std::strlen(text) > 1800) {
            error("回复超过单次连续朗读的长度限制，请缩短回答；完整文字仍保留在页面上。");
            yyjson_doc_free(doc);
            continue;
        }
        const char *raw_lang = yyjson_get_str(yyjson_obj_get(root, "lang"));
        const char *req_lang = (raw_lang && std::strcmp(raw_lang, "English") == 0)
            ? "English"
            : "Chinese";
        {
            std::unique_lock<std::mutex> lock(request.mutex);
            // done may have reached the parent just before the compute thread
            // clears id; wait for that cleanup instead of rejecting the reply.
            request.changed.wait(lock, [&] { return request.id == 0; });
            request.text = text;
            request.lang = req_lang;
            request.id = yyjson_get_uint(id_value);
            request.cancelled.store(false);
            request.changed.notify_all();
        }
        yyjson_doc_free(doc);
    }
    {
        std::lock_guard<std::mutex> lock(request.mutex);
        request.stopping = true;
        request.cancelled.store(true);
        request.changed.notify_all();
    }
    synthesizer.join();
    qt_free(ctx);
}
