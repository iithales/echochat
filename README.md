# EchoChat

完全本地语音聊天：Ollama 的 `qwen3:1.7b` 生成回答，语音配置为 [Qwen3-TTS-12Hz-1.7B-CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice)（Serena）。聊天模型和语音模型是两个独立模型。语音界面固定使用 Qwen，不再读取此前保存的替代音色选择。

点击「开始通话」后直接说话，本地 Silero VAD 自动检测人声，收音期间逐块识别，默认停顿约 1.2 秒后完成收尾并发送给 Qwen。输入框上方可选 0.8 秒「快速响应」，设置会在本机保存；快速模式更容易把句中停顿判断为说完。回答朗读完成后等待 0.4 秒，再自动恢复聆听，整个过程中无需逐句点击开始或发送。「结束通话」会取消当前收音、识别、回答和朗读；迟到的结果不会再次发送或重开麦克风。输入框已有草稿会保留，不混入语音问题。

通话采用轮流收听和朗读，AI 回答期间暂停麦克风，避免回声再次触发问答。目前不支持在朗读时直接用声音插话；可以点击「停止回答和朗读」，随后自动恢复聆听。长时间静音不会触发空问题或结束通话；空识别结果会继续听，设备、模型或聊天保存错误则暂停通话并显示原因。

`start_recording` 打开麦克风并启动独立后台循环，目标每 40 ms 逐块做人声检测和流式识别；状态变化和说话结束通过 Tauri Channel 主动通知界面，检测到结束后关闭麦克风。`recording_status(recordingId)` 每 2 秒续期并读取状态快照，不再触发或等待解码；同时作为漏掉结束通知时的补查。`transcribe_wav(recordingId)` 只完成尾部解码并取出结果，`cancel_recording` 取消。静音时仅保留最近 1 秒的起始缓冲，检测到人声后才创建本轮识别流并补入缓冲，避免漏掉开头；每轮独立识别流，模型跨轮复用。解码与模型加载不持有录音管理锁，挂断可以及时释放麦克风。录音仅保存在内存，每段连续说话最多约 58 秒，等待说话的时间不计入此上限。原始音频队列最多缓存 3 秒；界面失联时后端会在约 10 秒内释放麦克风。语音识别使用本地 sherpa-onnx 中英双语 Zipformer，首次加载后复用。

识别模型默认目录为 `~/models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/`，可以通过 `ECHOCHAT_ASR_MODEL` 指定目录，需包含 `encoder-epoch-99-avg-1.int8.onnx`、`decoder-epoch-99-avg-1.onnx`、`joiner-epoch-99-avg-1.int8.onnx` 和 `tokens.txt`。人声检测使用 `~/models/silero_vad.onnx`（可由 `ECHOCHAT_VAD_MODEL` 指定），准备命令为 `python3 scripts/download_vad.py`；本机已下载。麦克风选择与权限使用系统设置。更新后需要重启应用以加载新的 Rust 后端。

打开页面只加载聊天记录，不再自动预加载聊天和 Qwen 语音模型，避免启动时同时加载大模型耗尽内存。首次发送时加载聊天模型；需要朗读的回答在首个可见文字到达时创建语音会话并加载 Qwen，与余下文字生成重叠。此时聊天模型已完成加载和提示词处理，避免两个模型同时冷启动；首次朗读仍可能有加载等待。纯文字模式不准备语音。聊天模型在最后一次请求后保留 5 分钟；Qwen 默认空闲约 30 分钟后释放，后台每 30 秒检查一次。可用 `ECHOCHAT_TTS_IDLE_SECONDS` 设置 60–86400 秒，未设置或无效时使用 1800 秒。Linux 可用内存低于 3 GiB 时，空闲达到 60 秒即允许提前回收。收音、识别或朗读期间续期，不主动中断正在使用的语音模型；下次朗读按需重新加载。Linux 在启动语音运行器前按两个 Q8 权重文件大小加 2 GiB 运行余量、1 GiB 系统余量检查 MemAvailable，不把 swap 计入可用预算；不足时提示并保留回答文字，不启动运行器。这是保守估计，不能保证其他程序同时增长时仍有足够内存。默认回复使用两三句自然连贯的中文，不再强制极短首句。文字在界面上流式显示，Qwen 在模型准备期间不合成文字，等完整回答接收并尝试保存后才一次性传给 Rust 并只调用一次合成，避免每 25 毫秒发送文字增量的 IPC 开销；音频仍通过回调边生成边播放，不等待整段音频完成。这样避免同一回答被多个独立声学序列拼接，但会多等待文字生成结束。正常回答和正常打断之后均复用已加载模型。停止时通过原生取消回调结束当前合成，丢弃余下音频，收到对应请求的取消确认后才允许下一条合成，避免旧声音串入新回答。除空闲回收外，仅在进程异常或取消确认超过 3 秒时终止，下次实际朗读时重新加载；模型尚未加载完成时取消也会回收进程。

缓冲计算从首包音频之后估算持续合成速度，不将加载和首包等待重复计入缓冲。Rust 后端使用 `Mutex` 保护的内存状态保留最近的速度估计和根据卡顿调整的缓冲余量；只在正常合成并播放结束后更新，取消、失败及不足 0.4 秒的有效流式样本不用于学习。程序退出即清空，切换引擎、模型路径、音色、运行器或线程配置时重置，不存聊天内容或音频，不使用数据库或文件。

没有历史数据时，首播目标缓冲上限仍为 1.2 秒音频；有历史数据后，根据近期速度、卡顿记录和本条长度调整，目标上限为 3 秒音频。短回答生成结束即交付尾音，播放开始后不再扣住后续音频。这些是音频时长上限，不是实际开口时间承诺，交付还受音频块大小影响；慢机器可能多等一点再开口，以降低中途断音风险。每条回复固定使用 Serena（或显式配置的说话人）、随机种子和平稳语气指令，Talker 与 Subtalker 的 temperature 均为 0.7。保持一次声学生成可以消除人为分段重新起声，但不能保证模型自身不出现声音变化，也不能弥补持续的 CPU 吞吐不足。

播放设备首次打开后保留在进程内，每条回答使用独立播放队列，停止只清理当前队列。下一条开始前若检测到默认设备标识变化或输出流失效，会重新打开设备；播放中遇到设备断开等错误会结束当前任务并提示，避免等待一个已失效的播放队列。音频后端能够自行恢复的缓冲欠载、自动切换输出和实时调度警告不会直接中断回答。

单次连续朗读使用原生引擎的 4096 位置上下文，因此文字限制为 1800 个 UTF-8 字节（约 600 个纯汉字），音频生成上限为 2048 帧、约 164 秒。界面在创建朗读会话前检查字节长度，超限时完整回答照常保存并显示，只朗读“回答较长，完整内容已显示在屏幕上。”；Rust 和运行器也保留长度校验。达到聊天输出上限的回复不朗读残句，只播报重试提示，历史仍标为未完整。不会静默截断文字或自动恢复分段拼接。

聊天请求关闭思考模式（`think: false`），直接生成回答，减少通话中的静默等待。请求使用 `qwen3:1.7b`、8192 上下文；简短语音最多输出 384 token，详细文字最多 2048 token，使用 [Qwen3 文档](https://qwen.readthedocs.io/en/stable/getting_started/quickstart.html)中的非思考模式采样参数 `temperature=0.7`、`top_p=0.8`、`top_k=20`、`min_p=0`。显示和朗读仍只接收 `message.content`，忽略独立的思考字段，并过滤 `<think>` / `<analysis>` 块（包括跨增量标签和未闭合块）。输出达到上限时会保留文字并标记为不完整，不用于后续上下文。

终端现在会输出 `[reply:会话编号]` 的分阶段耗时：`firstTextMs` 为聊天请求到首个可见文字，`textCompleteMs` 为到文字接收完成；`modelLoadMs`、`promptMs`、`generationMs` 是 Ollama 返回的加载、上下文处理与生成耗时，`inputTokens` / `outputTokens` 是 token 数。`[asr:录音编号]` 单独记录尾部识别耗时、收音期间的累计解码耗时（首次加载也计入）与音频长度。这些日志不记录用户原文；`[speech:编号]` 分别记录模型准备完成、合成开始、首包音频和首次入队播放。首次播放同时记录距会话创建、距完整文字交付的时间；会话现在从首个文字开始，比较文字后的等待应看后一个指标。模型冷加载另记录实际加载耗时与运行器锁等待。

比较修改前后的聊天与语音延迟（真实本地推理，模拟播放队列，不实际出声）：

```sh
cargo test --manifest-path src-tauri/Cargo.toml --offline benchmark_qwen_reply_latency --lib -- --ignored --nocapture
```

测试对两个固定问题分别使用修改前的思考模式和当前配置，预热模型并固定随机种子，沿用生产环境完整回答合成与播放缓冲策略。结果及音频保存在 `artifacts/speech-performance/latency-2026-11-18/`。计时不含人声停顿检测、语音识别、数据库和声卡延迟；不同问题、历史长度、系统负载下会变化。

2026-11-18 本机两组实测（秒；首段可播放由生产缓冲策略模拟）：

| 问题 | 首个文字：修改前 → 后 | 完整文字：修改前 → 后 | 首段可播放：修改前 → 后 |
| --- | --- | --- | --- |
| 简单介绍自己 | 3.80 → 0.24 | 4.63 → 1.23 | 6.42 → 3.04 |
| 两三句作息建议 | 6.24 → 0.47 | 7.79 → 1.74 | 10.07 → 4.07 |

两种模式会生成不同文字和音频长度，这是完整配置的对比，不是固定音频的纯合成速度对比。当前仍用整条回答进行一次连续声学生成。较长回答的 CPU 合成仍可能慢于播放，实测模拟播放存在缓冲耗尽，不保证全程无停顿。另以相同文字比较 6、8、10 个线程，未发现降低线程数带来稳定收益，因此保持现有默认线程配置；原始数据见同目录 `threads.json`。


## 会话与记忆

聊天使用 SQLite＋当前会话内存缓存。实现参考 `node-vue3/src/service/db/` 的独立数据库服务、外键和版本迁移结构；EchoChat 是 Tauri 应用，因此由 Rust 的 `rusqlite` 管理 SQLite，而不是引入 Electron 的 Knex 运行环境。

- 左侧选择历史会话，或点击“新对话”。新对话使用独立上下文，旧会话仍保留；重启恢复上次选中的会话。
- 数据库保存在 Tauri 应用数据目录的 `echochat.sqlite3`。Linux 默认是 `~/.local/share/com.thales.tauri-app/echochat.sqlite3`，设置 `XDG_DATA_HOME` 时随之改变。WAL 的 `-wal`、`-shm` 文件由 SQLite 管理。
- 发送前保存用户问题，完整文字接收后保存回答，不等待语音播放结束。停止朗读不会丢失已经接收完整的文字。生成失败、中断或达到输出长度上限的记录会标记保存，不用于后续模型上下文。应用意外退出时，未完成的记录在下次启动标为“已中断”；尚未完成接收的流式文字不逐字落盘。
- 内存只缓存当前会话最近 50 轮；更早记录可分页查看。每次请求主动带上近期完整问答，按完整问答对从旧到新排列。请求使用 `num_ctx=8192`，语音/文字的 `num_predict` 分别为 384/2048；输入预算仍统一预留最多 2048 token 输出和 256 token 模板空间，并按 UTF-8 字节数加消息开销保守估算输入容量。这不是精确分词计数；容不下的旧问答不发送，并提示本次实际带入的轮数，数据库中的完整文字不截断。本次问题自身过长时提示缩短。系统提示要求以用户最新更正为准、缺少信息时不编造；这些约束不能替代模型能力或保证回答正确。
- “记录保留设置”默认最近 3 天，支持 3 天、3 小时、3 分钟快捷选择，以及天＋小时＋分钟的组合（最少 1 分钟，最多 3650 天）。设置保存在数据库。
- 清理按每轮**提问时间**计算，不因重启、查看或朗读而续期；到期时整轮问题和回答一起删除，所有会话都适用，同时更新会话标题并删除过期空会话。保存设置后立即清理，启动、记录读写和后台每 30 秒也会清理。应用关闭时不执行后台任务，下次启动补清理；界面每 15 秒刷新或移除过期记录。已经发往模型的请求不会因记录过期撤回，但迟到的回答不会重新写回过期记录。

缩短保留时长会删除超时记录，延长时长不会恢复已删除内容。这里的清理指应用可查询记录的删除，不承诺 SQLite 文件立即缩小或进行磁盘安全擦除。语音缓冲、速度估计仍只保存在内存，聊天记录不会改变模型权重。

数据库单元测试使用内存或临时数据库，不调用模型、不播放声音：

```sh
cargo test --manifest-path src-tauri/Cargo.toml --offline chat_store::tests --lib
node --experimental-strip-types --test tests/*.test.mjs
cargo test --manifest-path src-tauri/Cargo.toml --offline speech_input::tests --lib
```

`tests/chat-ui-smoke.mjs` 另覆盖会话切换、历史请求、保留设置、保存失败重试、停止朗读、免按键多轮通话、静音等待、自动恢复聆听、朗读期间暂停收音、挂断、空识别结果、草稿保留和麦克风错误恢复，所有数据库桥接、模型与语音调用均使用模拟数据。环境中已安装 Playwright 时，先运行 `pnpm build` 和 `pnpm preview --host 127.0.0.1 --port 1430`，再执行 `node tests/chat-ui-smoke.mjs`。可通过 `PLAYWRIGHT_MODULE` 指定已有 Playwright 模块路径，通过 `CHROMIUM_EXECUTABLE_PATH` 指定已有浏览器，通过 `CHAT_UI_URL` 指定预览地址。

本地识别模型与测试 WAV 的实际推理验证（不打开麦克风、不朗读）：

```sh
cargo test --manifest-path src-tauri/Cargo.toml --offline speech_input::tests::local_wav_recognition --lib -- --ignored --nocapture
cargo test --manifest-path src-tauri/Cargo.toml --offline speech_vad::tests --lib -- --ignored --nocapture
cargo test --manifest-path src-tauri/Cargo.toml --offline speech_input::tests::local_hands_free_recognition --lib -- --ignored --nocapture
```

## 流式识别与回复方式（2026-11-24）

文字提问新增两种回复方式，选择会在本机保存：“简短语音”要求两三句、尽量不超过 120 个汉字；“详细文字 · 不朗读”保留更高输出上限，不创建朗读会话、不打开播放设备。通话始终使用简短语音，避免选择文字模式后通话无声。提示词不能保证长度，因此仍按实际 UTF-8 字节数检查，超长时保留全文并播报明确提示。输出达到上限的回答不会作为完整历史使用。

真实本地 Zipformer + Silero VAD 录音回放中，流式识别与原实现的识别结果一致。预热模型、每块 200 毫秒音频、连续回放三次的中位数：检测到结束后剩余识别计算由约 206 ms 降到 24 ms，其中最终收尾约 12 ms。剩余计算包含检测到结束的那一块尚未完成的解码，不只计 `transcribe_wav`。数据：`artifacts/asr-performance/2026-11-24/streaming.json`。

这是把计算移到收音期间的结果，不代表总计算量同比下降。测试回放没有按真实时间等待，未计入麦克风、界面轮询、停顿检测、聊天和语音合成；仅覆盖当前录音样本，未进行真人麦克风或扬声器试听。另验证了长静音不创建识别流、起始缓冲有界、取消后重新识别无串音，以及解码忙时取消不等待解码锁。

```sh
cargo test --manifest-path src-tauri/Cargo.toml --offline streaming_asr_preserves_text_and_reduces_endpoint_work --lib -- --ignored --nocapture
cargo test --manifest-path src-tauri/Cargo.toml --offline cancellation_does_not_wait_for_the_decoder_lock --lib -- --ignored
```

## 后台收音通知与性能复测（2026-11-24）

收音处理从前端查询驱动改为独立后台循环：正常情况下按 40 ms 周期处理，有较慢解码时处理结束立即继续，不叠加前端原有的 200 ms 等待。只有状态变化才推送通知；前端查询降为每 2 秒一次的存活续期和状态补查。说完等待仍由用户选择 0.8 / 1.2 秒，朗读后仍保留 0.4 秒声学尾音等待。界面失联约 10 秒释放麦克风的机制保留。

通知按录音编号和当前通话校验：支持通知先于启动编号返回；重复结束通知只触发一次识别；挂断后的通知，以及上一轮迟到的成功/失败查询，不影响下一轮。解码不持有录音管理锁，心跳与取消无需等待解码完成。前后端须一起更新，`start_recording` 现在要求传入通知 Channel。

真实本地 Silero VAD + Zipformer 测试使用同一段 3 秒录音加静音，按每 20 ms 实时喂入，预热模型后交替比较旧的“解码完成后再等 200 ms”和当前后台循环，各三次。识别文字完全一致；从开始回放到结束检测的中位数为 **4422 → 4374 ms**，到完整识别文字为 **4438 → 4388 ms**，约减少 **50 ms**。这里只覆盖该录音和机器负载，不包含真实麦克风、WebView IPC、聊天生成与播放，也不代表整轮对话按相同比例提速。原始数据：`artifacts/asr-performance/2026-11-24/endpoint-events.json`。

```sh
cargo test --manifest-path src-tauri/Cargo.toml --offline capture_events_preserve_text_and_measure_endpoint_latency --lib -- --ignored --nocapture
cargo test --manifest-path src-tauri/Cargo.toml --offline cancellation_does_not_wait_for_the_decoder_lock --lib -- --ignored
```

本次还对当前 Qwen3-TTS 1.7B Q8 / Serena / 10 线程运行器进行三条固定文本、各两次的无声复测。重建前后的运行器 SHA-256 一致（`782cfba1c7a372fdc861702865b7b54e776b94b54a8d14a99218bed377168ef4`），说明已有线程池和解码缓存已在该二进制中；此次没有新增语音模型计算优化，不能宣称重建带来提速。合成/音频时长比为 **1.19～1.38**，不同日期的负载不同，不直接拿它与历史结果计算性能退化或改善。

用生产缓冲策略回放这些音频到达时序，每条回答开始时播放队列为空，速度学习跨回答保留。首次交付可播放音频为 **1.75～4.46 秒**（从合成请求起计，模型加载另计，不含聊天与声卡延迟）；六条中五条没有超过 20 ms 的模拟队列缺口，一条 14.32 秒的长回答出现两次缺口，合计约 **0.20 秒**。结果仍说明长回答可能卡顿，不能代替真人试听。原始合成数据和各阶段日志为 `artifacts/speech-performance/optimization-2026-11-24/current.json`、`current.threads-10.log`，播放回放为同目录 `playback.json`。

```sh
python3 scripts/benchmark_speech.py --threads 10 --repeat 2 --text '你好，今天有什么想聊的？' --text '我们可以先把问题说清楚，再一步一步找到合适的办法。' --text '今天可以先挑一件最重要的事情，留出一段不被打扰的时间认真完成。做完以后休息一下，再看看接下来需要处理什么，不用急着把所有事情都挤在一起。' --output artifacts/speech-performance/optimization-2026-11-24/current.json
# Cargo 测试的工作目录是 src-tauri，所以路径从该目录解析。
ECHOCHAT_SPEECH_TRACE=../artifacts/speech-performance/optimization-2026-11-24/current.json ECHOCHAT_SPEECH_REPLAY_OUTPUT=../artifacts/speech-performance/optimization-2026-11-24/playback.json cargo test --manifest-path src-tauri/Cargo.toml --offline replay_independent_replies --lib -- --ignored --nocapture
```

验证包括前后端单元测试、真实模型录音回放、忙碌解码时的取消、前端类型检查与生产构建，以及模拟音频/模型/数据库桥接的浏览器连续通话回归。本轮没有打开真人麦克风或播放声音。重启应用才能加载修改后的 Rust 后端。

## 短中文回答首播缓冲修正（2026-11-24）

此前时长估算把逗号、问号等标点也按每字 0.24 秒计算，首轮之后可能让短句多等待一块音频。现在对总长不超过 16 字符、只含常用汉字及最多两个普通逗号/句号/问号/感叹号的短句，按汉字数估算，保留原来的 0.4 秒停顿余量。

调整仅在已有正常完成的速度历史、首包之后已观察至少 0.4 秒音频、含安全系数的综合合成/播放时长比不超过 1.5，且卡顿缓冲余量已回到基础值时启用。首次回答、长文本、数字/英文/省略号等时长不确定的文字，以及最近有卡顿或生成偏慢时，继续使用原策略。已开始播放后仍连续交付 PCM，不改变模型、音色、音频内容、分块节奏、长度限制或缓冲上限。

对同一份 PCM 到达时序使用修改前后策略回放，可以隔离推理速度和音频内容差异。在此前“你好，今天有什么想聊的？”第二次出现的样本中，首次交付从 **2.529 秒降到 1.753 秒**，提前 **0.776 秒**；该条 2.08 秒音频的模拟播放没有断音。首轮和长回答时序保持不变。

验证覆盖此前 18 段时序，并新增 6 条不同文本各合成两次（短句、含数字的句子和长回答），合计 **30 段**：**1 段首播提前，29 段不变，无新增队列缺口**，PCM 采样数完全保留。新增 12 段没有首播收益，不把这项修正宣传成所有短句普遍加速；既有长回答的约 0.20 秒缺口也仍存在。首播计时从合成请求开始，不包括聊天、模型加载和真实声卡；没有进行扬声器试听。

结果保存在 `artifacts/speech-performance/optimization-2026-11-24/short-buffer/`：`before.json` / `after.json` 为原问题时序对比，`validation-trace.json` 为新增真实合成数据，`validation-comparison.json` / `thread-comparison.json` 为不同样本的策略对比，`summary.json` 为汇总。原问题、其他采样线程数和新增短句都已纳入普通 Rust 回归测试；另覆盖数字、英文、省略号、首次回答、慢速生成和近期卡顿时的策略保持。

```sh
cargo test --manifest-path src-tauri/Cargo.toml --offline speech_pacing --lib
# 路径相对于 Cargo 测试的 src-tauri 工作目录。
ECHOCHAT_SPEECH_TRACE=../artifacts/speech-performance/optimization-2026-11-24/short-buffer/validation-trace.json ECHOCHAT_SPEECH_REPLAY_OUTPUT=../artifacts/speech-performance/optimization-2026-11-24/short-buffer/validation-comparison.json cargo test --manifest-path src-tauri/Cargo.toml --offline compare_short_reply_buffering --lib -- --ignored --nocapture
```

本轮 Rust 单元测试 42 项通过。重新启动开发版应用（`pnpm tauri dev`）后加载修改后的后端；已有安装包需要重新构建。

## 本地连接与响应优化（2026-11-23）

聊天请求由 Rust 直接连接 `http://127.0.0.1:11434/api/chat`，通过 Tauri Channel 将原始响应字节流送回前端；正式聊天不再依赖 Vite 开发代理，开发和打包后共用同一路径。连接不使用系统代理、不跟随重定向；连接超时 3 秒、单次读取等待 90 秒、整次请求最多 5 分钟。停止回答会取消对应原生 HTTP 任务；启动尚未返回编号时的取消也会在编号到达后补发。原有 UTF-8、NDJSON、思考标签过滤和耗时统计继续使用。

语音默认保持 1.2 秒停顿，可选择 0.8 秒。真实本地 VAD 对同一段 3 秒录音截取加静音的测试中，终点检测由 4.28 秒提前到 3.86 秒，减少 0.42 秒；这不是完整对话响应耗时。原始完整录音含较长句中停顿，0.8 秒模式会提前分段，因此不将其设为默认。

本机 Qwen3-TTS 1.7B Q8 的无声合成测试按 10 → 6 → 10 线程顺序执行，每组两条固定文本、各重复两次；10 线程的合成/音频时长比约为 1.06～1.18，6 线程约为 1.12～1.24，因此保留默认 10 线程。线程切换不代表本轮代码改动前后的提速对比；这些样本仍慢于实时，不能保证长回答不卡顿。原始数据在 `artifacts/speech-performance/optimization-2026-11-23/threads.json`。复现命令：

```sh
python3 scripts/benchmark_speech.py --threads 10 6 10 --repeat 2 --text '你好，今天有什么想聊的？' --text '我们可以先把问题说清楚，再一步一步找到合适的办法。' --output artifacts/speech-performance/optimization-2026-11-23/threads.json
```

本轮验证包括前后端单元测试、本地 HTTP 模拟服务、真实 VAD 录音测试和浏览器界面回归。界面回归中的模型、声卡和数据库桥接为模拟，未打开麦克风或播放声音；没有实际安装发布包。运行器和模型的分发路径仍需按下文准备。

## 启动应用

本机已完成 Qwen3-TTS 1.7B 权重下载、GGUF 转换、Q8_0 量化和运行器重建。先启动本机 Ollama 并准备聊天模型，在项目根目录执行：

```sh
ollama pull qwen3:1.7b
pnpm tauri dev
```

已有应用需要重启以载入新的语音后端。推理不调用云端服务。

- 原始模型：`/home/thales/models/Qwen3-TTS-12Hz-1.7B-CustomVoice/`
- 运行时 Q8 模型：`/home/thales/models/Qwen3-TTS-1.7B-CustomVoice-GGUF/`
- 本地运行器：`.local-tts/qwentts.cpp/build/echochat-qwen-worker`
- 对比测试用 Kokoro 模型：`/home/thales/models/kokoro-multi-lang-v1_1/`

可用 `ECHOCHAT_TTS_MODEL` 指定 GGUF 目录，`ECHOCHAT_TTS_WORKER` 指定运行器，`ECHOCHAT_TTS_SPEAKER` 指定音色（默认 `serena`）。界面明确指定 Qwen；后端未指定引擎的调用也默认使用 Qwen，仅显式设置 `ECHOCHAT_TTS=kokoro` 时才改变后端默认值。

开发服务器忽略本地运行器源码、构建目录、Python 环境和测试产物，避免这些大目录进入前端文件监听。

重建 Qwen 运行器后，可通过 `ECHOCHAT_TTS_THREADS` 设置 1–64 个 CPU 推理线程；不设置时保留引擎默认值。此前升级为 1.7B 时保留 Q8_0 精度配置、默认线程数和 Serena 音色；2026-11-23 的线程测试见上文。

CPU 后端现在复用持久线程池和计算调度对象，使用 GGML 原生线程调度替代 OpenMP 路径，避免每个小计算图重复创建、释放调度对象。线程短暂轮询后休眠，减少空闲时对聊天模型的资源占用。线程数量、模型、音色和采样参数保持现有设置；未通过测速确认收益，也没有启用核显加速。

流式音频解码进一步按固定块形状复用 CPU 执行计划，避免每个音频块重新遍历计算图、准备执行计划；计划随计算图一起释放。保留原有 1、2、4、8 帧的音频交付节奏和计算内容，不通过加大块或加长播放缓冲提速。这只减少调度准备开销，不代表已经解决模型计算速度不足；该补丁提交时未运行推理、试听或性能测试。

正常朗读时，引擎已有的各阶段耗时会保存到 `.local-tts/qwen-runtime.log`，包括提示词处理、首帧、Talker、CodePredictor、音频解码和总实时率，不记录回答文本，也不触发额外推理。启动时大于 2 MB 的旧日志移到 `.local-tts/qwen-runtime.previous.log`。更新运行器后需重启应用，已加载的旧进程不会自动更换。

## 实测与验证

以下数字均为升级前的历史记录，其中 Qwen 测试使用 0.6B，不能代表当前 1.7B 配置的速度或听感。

Qwen 的播放策略根据本段已生成音频、耗时、上一段实时率和预计剩余长度决定何时开始交付；句中缓冲耗尽后增加下一段的安全余量。短句结束时会无条件送出尾音，避免一直等待缓冲阈值。PCM 直接转移给播放队列，避免整段音频再次复制。

历史对比测试 `live-fast-voice.json` / `live-fast-voice.wav` 和 `benchmark_live_chat_voice` 使用的是另一种音色 Kokoro，其中约 1.65 秒的首次音频交付时间不代表当前 Qwen 的性能。当前保留原音色，不采用该替代引擎。

2026-11-17 的三段真实音频到达时序回放中，旧策略首段等待约 3.30 秒，新策略约 2.32 秒。该指标从语音合成开始计算，不包括 Ollama 等待、模型加载或声卡延迟。测试也确认 CPU 合成通常仍慢于播放，Ollama 同时生成时会进一步拖慢；本次改善交付时机，不能保证任意长回答完全无等待。

`artifacts/speech-performance/` 保存原始分块时序、线程比较、聊天并发测试，以及相同 PCM 在两种播放策略下的试听文件 `whole-segment.wav` / `adaptive-stream.wav`。试听中的静音包含模拟的调度等待，不能代替声卡实测；详细数字见 `listening-comparison.json`。

31.2 秒长回答的最终验证：首段等待 3.28 → 2.31 秒，句间调度等待合计 8.64 → 6.87 秒，模拟播放未出现句中缺音频。单独的 54 秒音频并发时序回放仍存在较明显的句间等待，说明本机并发推理的吞吐限制没有被缓冲策略消除。

试听文件：`artifacts/qwen-local/serena-native-stream.wav`，计时：`artifacts/qwen-local/native-stream.json`。音色和在线 Demo 的具体模型配置可能不同，请以试听为准。

```sh
node --experimental-strip-types --test tests/*.test.mjs
cargo test --manifest-path src-tauri/Cargo.toml --lib
cargo test --manifest-path src-tauri/Cargo.toml benchmark_live_chat_voice -- --ignored --nocapture
cargo test --manifest-path src-tauri/Cargo.toml native_worker_streams_audio_and_recovers_after_cancel -- --ignored --nocapture
cargo test --manifest-path src-tauri/Cargo.toml generate_qwen_listening_comparison -- --ignored --nocapture
pnpm check
```

真实模型测试覆盖分块音频、取消和取消后的再次生成。

不播放声音的线程和并发测速（仅需 Python 标准库）：

```sh
python3 scripts/benchmark_speech.py --threads 6 10 --output /tmp/speech-threads.json
python3 scripts/benchmark_speech.py --threads 10 --repeat 3 --ollama --output /tmp/speech-concurrent.json
ECHOCHAT_SPEECH_TRACE=/tmp/speech-concurrent.json cargo test --manifest-path src-tauri/Cargo.toml replay_native_trace -- --ignored --nocapture
```

## 本轮状态提示与性能复核

2026-11-24 的进一步测速未采用新的推理补丁：Talker/CodePredictor 执行计划缓存的交错测试中，短文本平均 5.45 → 5.31 秒，长文本 15.99 → 16.05 秒，且各轮存在明显耗时漂移，不能确认稳定提速。固定全局 10 线程，仅降低 CodePredictor 的线程数也更慢；保留原运行器和默认线程配置。各候选的原始 PCM 哈希一致。原始报告、未启用的实验补丁及汇总见 `artifacts/speech-performance/compute-2026-11-24/`。

测速脚本现在记录运行器 SHA-256、每段 PCM SHA-256 和 Linux 峰值驻留内存，方便同时核对性能和输出一致性。可用 `python3 scripts/build_qwen_worker.py --output /tmp/echochat-qwen-candidate` 单独构建候选，避免测速前替换现用运行器。

界面按后端事件显示“正在准备语音”“正在加载语音模型”“正在生成语音”和“正在朗读”。已加载模型会跳过加载提示；朗读状态以首段音频进入播放队列为准，不代表已测得声卡实际发声时刻。每次朗读使用独立通知通道，停止、失败或结束后忽略迟到事件。此项改善等待提示，不代表合成提速。

可运行 `cargo test --manifest-path src-tauri/Cargo.toml --lib native_worker_reports_cold_and_warm_stages -- --ignored --nocapture` 检查真实模型的冷启动、复用和提前取消状态；不使用麦克风或播放声音。

## 重建本地运行器

运行器源码来自 https://github.com/ServeurpersoCom/qwentts.cpp ，固定提交 `76ec9de648cd093db5ea904b8257644d7b3b8e63`，包含递归子模块。源码放在 `.local-tts/qwentts.cpp`。

```sh
python3 scripts/build_qwen_worker.py
```

脚本对固定版本的 `backend.h` 应用线程配置补丁，通过 `scripts/qwen_cpu_pool.py` 为 GGML CPU 后端加入持久线程池，通过 `scripts/qwen_codec_plan.py` 为固定形状的解码计算图加入 CPU 执行计划缓存。构建使用 `GGML_OPENMP=OFF`、`GGML_NATIVE=ON`。依赖库输出到按补丁内容区分的 `build-echochat-*` 目录，运行器仍原子替换到原路径，避免覆盖运行中进程映射的动态库；已运行的进程需要重启才会使用新版。应用和运行器使用协议版本 2（请求编号、取消确认），必须同步更新；应用会明确拒绝旧协议运行器。

模型下载和转换脚本均已指定 1.7B。下载支持从保留的 `.part` 文件继续，并校验 SHA-256。转换脚本同时生成运行所需的 Q8_0 文件，完成后原子替换，避免加载未完成的文件。准备命令如下（不运行测试）：

```sh
python3 scripts/download_qwen_tts.py
.venv-qwen/bin/python scripts/prepare_qwen_gguf.py
python3 scripts/build_qwen_worker.py
```

不要将 `ECHOCHAT_TTS_MODEL` 指回旧的 0.6B 目录；本次配置不会自动回退到旧模型。

Python 环境 `.venv-qwen/` 和旧测速脚本 `scripts/qwen_tts_worker.py` 仅供对比，不参与默认聊天推理。当前运行器路径按 Linux 开发目录组织，分发安装包还需打包运行器和动态库。

## 2026-11-25：减少文字完成后的冷启动等待

用户日志第二轮的原生推理为 4.68 秒，外层合成调用为 12.36 秒，约 7.68 秒差值发生在推理之外；日志确认此前空闲 5 分钟释放了模型。此次调整模型保留时间并提前准备，没有修改音色、精度或播放缓冲阈值。提前加载失败不会中断文字生成，完整文字继续保存；停止回答会取消该语音会话的准备。

真实 Q8 模型复用测试用人工推进的回收检查时间模拟空闲 6 分钟，确认进程仍保留、下一次请求不发加载事件；实际首次加载 2.868 秒，准备完成后首包 PCM 为 0.597 秒。后一个数字不含播放缓冲，不能视为用户可听到声音的时间，也不能推断用户原来的 10 秒等待会固定降到这个值。记录在 `artifacts/speech-performance/startup-2026-11-25/reuse.log`。测试没有打开麦克风或播放声音。

验证命令：`cargo test --manifest-path src-tauri/Cargo.toml --lib prepared_worker_survives_six_minute_idle_without_reloading -- --ignored --nocapture`。浏览器回归另外覆盖首个文字后提前准备、文字结束前不发送合成内容、准备失败仍保存回答、准备期间停止，以及纯文字模式不启动语音。
