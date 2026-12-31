mod qwen_tts;
mod chat_transport;
mod chat_store;
mod recognition;
mod speech_input;
mod speech_vad;
mod speech_buffer;
mod speech_output;
mod speech_pacing;
mod speech_text;

use recognition::{
    append_speech, default_speech_engine, finish_speech, prepare_speech, start_speech, start_speech_with_events, stop_speech,
    synthesize_speech,
};
use chat_store::{chat_snapshot, chat_new_session, chat_select_session, chat_set_retention,
    chat_older_turns, chat_begin_turn, chat_finish_turn, ChatState, ChatStore};
use tauri::Manager;
use speech_input::{
    cancel_recording, recording_status, start_barge_in_monitor, start_recording,
    stop_barge_in_monitor, transcribe_wav,
};

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .setup(|app| {
            let directory = app.path().app_data_dir()?;
            std::fs::create_dir_all(&directory)?;
            let store = ChatStore::open(&directory.join("echochat.sqlite3"))
                .map_err(std::io::Error::other)?;
            let state = ChatState(std::sync::Arc::new(std::sync::Mutex::new(store)));
            chat_store::start_cleanup(&state);
            qwen_tts::start_idle_cleanup();
            app.manage(state);
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            chat_transport::start_chat,
            chat_transport::cancel_chat,
            chat_transport::warm_chat,
            chat_snapshot,
            chat_new_session,
            chat_select_session,
            chat_set_retention,
            chat_older_turns,
            chat_begin_turn,
            chat_finish_turn,
            start_recording,
            recording_status,
            cancel_recording,
            transcribe_wav,
            start_barge_in_monitor,
            stop_barge_in_monitor,
            default_speech_engine,
            prepare_speech,
            start_speech,
            start_speech_with_events,
            append_speech,
            finish_speech,
            synthesize_speech,
            stop_speech
        ])
        .build(tauri::generate_context!())
        .expect("error while building tauri application")
        .run(|_app, event| {
            if let tauri::RunEvent::Exit = event {
                speech_input::shutdown();
                qwen_tts::shutdown();
            }
        });
}
