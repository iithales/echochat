use rusqlite::{Connection, OptionalExtension, params};
use serde::Serialize;
use std::{
    path::Path,
    sync::{Arc, Mutex},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

const DEFAULT_RETENTION: i64 = 3 * 24 * 60 * 60;
const MAX_RETENTION: i64 = 3650 * 24 * 60 * 60;
const PAGE_SIZE: i64 = 50;
type Result<T> = std::result::Result<T, String>;

pub struct ChatState(pub Arc<Mutex<ChatStore>>);
pub struct ChatStore {
    connection: Connection,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Session {
    id: i64,
    title: String,
    created_at: i64,
    updated_at: i64,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Turn {
    id: i64,
    session_id: i64,
    question: String,
    answer: String,
    status: String,
    created_at: i64,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TurnPage {
    turns: Vec<Turn>,
    has_older: bool,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Snapshot {
    sessions: Vec<Session>,
    session_id: i64,
    turns: Vec<Turn>,
    has_older: bool,
    retention_seconds: i64,
}

fn db_error(error: impl std::fmt::Display) -> String {
    format!("聊天记录：{error}")
}
fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

impl ChatStore {
    pub fn open(path: &Path) -> Result<Self> {
        Self::initialize(Connection::open(path).map_err(db_error)?)
    }

    fn initialize(mut connection: Connection) -> Result<Self> {
        connection
            .busy_timeout(Duration::from_secs(5))
            .map_err(db_error)?;
        connection
            .execute_batch("PRAGMA foreign_keys = ON; PRAGMA journal_mode = WAL;")
            .map_err(db_error)?;
        let version: i64 = connection
            .pragma_query_value(None, "user_version", |r| r.get(0))
            .map_err(db_error)?;
        if version > 1 {
            return Err("聊天数据库版本较新，请使用新版应用打开".into());
        }
        if version == 0 {
            let tx = connection.transaction().map_err(db_error)?;
            tx.execute_batch("
                CREATE TABLE chat_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL DEFAULT '新对话',
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                );
                CREATE TABLE chat_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL CHECK(status IN ('pending','complete','interrupted','failed','truncated')),
                    created_at INTEGER NOT NULL
                );
                CREATE INDEX chat_turns_session ON chat_turns(session_id, id);
                CREATE INDEX chat_turns_expiry ON chat_turns(created_at);
                CREATE TABLE chat_settings (
                    id INTEGER PRIMARY KEY CHECK(id = 1),
                    retention_seconds INTEGER NOT NULL CHECK(retention_seconds BETWEEN 60 AND 315360000),
                    active_session_id INTEGER REFERENCES chat_sessions(id) ON DELETE SET NULL
                );
                PRAGMA user_version = 1;
            ").map_err(db_error)?;
            tx.execute(
                "INSERT INTO chat_settings(id, retention_seconds) VALUES(1, ?1)",
                [DEFAULT_RETENTION],
            )
            .map_err(db_error)?;
            tx.commit().map_err(db_error)?;
        }
        // A process exit cannot leave an unfinished reply eligible for model context.
        connection
            .execute(
                "UPDATE chat_turns SET status = 'interrupted' WHERE status = 'pending'",
                [],
            )
            .map_err(db_error)?;
        let mut store = Self { connection };
        store.prune(now_ms())?;
        Ok(store)
    }

    fn retention(&self) -> Result<i64> {
        self.connection
            .query_row(
                "SELECT retention_seconds FROM chat_settings WHERE id=1",
                [],
                |r| r.get(0),
            )
            .map_err(db_error)
    }

    fn prune(&mut self, now: i64) -> Result<()> {
        let cutoff = now.saturating_sub(self.retention()? * 1000);
        // Fast read-only check avoids opening a write transaction when nothing expired.
        let has_expired: bool = self
            .connection
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM chat_turns WHERE created_at <= ?1)
                 OR EXISTS(
                     SELECT 1 FROM chat_sessions WHERE updated_at <= ?1
                     AND NOT EXISTS (SELECT 1 FROM chat_turns WHERE session_id=chat_sessions.id)
                 )",
                [cutoff],
                |r| r.get(0),
            )
            .map_err(db_error)?;
        if !has_expired {
            return Ok(());
        }
        let tx = self.connection.transaction().map_err(db_error)?;
        let deleted_turns = tx
            .execute("DELETE FROM chat_turns WHERE created_at <= ?1", [cutoff])
            .map_err(db_error)?;
        // Drop expired empty sessions, including their old titles. Active selection
        // is cleared by the FK, and the next snapshot creates a fresh session.
        let deleted_sessions = tx
            .execute(
                "DELETE FROM chat_sessions WHERE updated_at <= ?1
            AND NOT EXISTS (SELECT 1 FROM chat_turns WHERE session_id=chat_sessions.id)",
                [cutoff],
            )
            .map_err(db_error)?;
        // A title must not retain an expired question from a still-active session.
        if deleted_turns > 0 || deleted_sessions > 0 {
            tx.execute(
                "UPDATE chat_sessions SET title = COALESCE(
            (SELECT substr(question, 1, 32) FROM chat_turns WHERE session_id=chat_sessions.id ORDER BY id LIMIT 1),
            '新对话')",
                [],
            )
            .map_err(db_error)?;
        }
        tx.commit().map_err(db_error)
    }

    fn active_id(&self) -> Result<Option<i64>> {
        self.connection
            .query_row(
                "SELECT active_session_id FROM chat_settings WHERE id=1",
                [],
                |r| r.get(0),
            )
            .map_err(db_error)
    }

    fn create_session(&mut self, now: i64) -> Result<i64> {
        let tx = self.connection.transaction().map_err(db_error)?;
        tx.execute(
            "INSERT INTO chat_sessions(created_at, updated_at) VALUES (?1, ?1)",
            [now],
        )
        .map_err(db_error)?;
        let id = tx.last_insert_rowid();
        tx.execute(
            "UPDATE chat_settings SET active_session_id=?1 WHERE id=1",
            [id],
        )
        .map_err(db_error)?;
        tx.commit().map_err(db_error)?;
        Ok(id)
    }

    fn page(&self, session_id: i64, before_id: Option<i64>) -> Result<TurnPage> {
        let mut query = self
            .connection
            .prepare(
                "SELECT id, session_id, question, answer, status, created_at
            FROM chat_turns WHERE session_id=?1 AND (?2 IS NULL OR id < ?2)
            ORDER BY id DESC LIMIT ?3",
            )
            .map_err(db_error)?;
        let mut turns = query
            .query_map(params![session_id, before_id, PAGE_SIZE + 1], |r| {
                Ok(Turn {
                    id: r.get(0)?,
                    session_id: r.get(1)?,
                    question: r.get(2)?,
                    answer: r.get(3)?,
                    status: r.get(4)?,
                    created_at: r.get(5)?,
                })
            })
            .map_err(db_error)?
            .collect::<rusqlite::Result<Vec<_>>>()
            .map_err(db_error)?;
        let has_older = turns.len() > PAGE_SIZE as usize;
        turns.truncate(PAGE_SIZE as usize);
        turns.reverse();
        Ok(TurnPage { turns, has_older })
    }

    fn snapshot(&mut self, now: i64) -> Result<Snapshot> {
        self.prune(now)?;
        self.snapshot_without_prune(now)
    }

    fn snapshot_without_prune(&mut self, now: i64) -> Result<Snapshot> {
        let session_id = match self.active_id()? {
            Some(id) => id,
            None => self.create_session(now)?,
        };
        let sessions = self
            .connection
            .prepare(
                "SELECT id, title, created_at, updated_at FROM chat_sessions
            ORDER BY updated_at DESC, id DESC",
            )
            .map_err(db_error)?
            .query_map([], |r| {
                Ok(Session {
                    id: r.get(0)?,
                    title: r.get(1)?,
                    created_at: r.get(2)?,
                    updated_at: r.get(3)?,
                })
            })
            .map_err(db_error)?
            .collect::<rusqlite::Result<Vec<_>>>()
            .map_err(db_error)?;
        let page = self.page(session_id, None)?;
        Ok(Snapshot {
            sessions,
            session_id,
            turns: page.turns,
            has_older: page.has_older,
            retention_seconds: self.retention()?,
        })
    }

    fn select(&mut self, session_id: i64, now: i64) -> Result<Snapshot> {
        self.prune(now)?;
        if !self
            .connection
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM chat_sessions WHERE id=?1)",
                [session_id],
                |r| r.get::<_, bool>(0),
            )
            .map_err(db_error)?
        {
            return Err("该会话已过期，请刷新会话列表".into());
        }
        self.connection
            .execute(
                "UPDATE chat_settings SET active_session_id=?1 WHERE id=1",
                [session_id],
            )
            .map_err(db_error)?;
        self.snapshot_without_prune(now)
    }

    fn set_retention(&mut self, seconds: i64, now: i64) -> Result<Snapshot> {
        if !(60..=MAX_RETENTION).contains(&seconds) {
            return Err("保留时长必须在 1 分钟到 3650 天之间".into());
        }
        self.connection
            .execute(
                "UPDATE chat_settings SET retention_seconds=?1 WHERE id=1",
                [seconds],
            )
            .map_err(db_error)?;
        self.snapshot(now)
    }

    fn begin(&mut self, session_id: i64, question: String, now: i64) -> Result<Turn> {
        self.prune(now)?;
        if question.trim().is_empty() {
            return Err("问题不能为空".into());
        }
        if self.active_id()? != Some(session_id) {
            return Err("当前会话已变更，请刷新后重试".into());
        }
        let tx = self.connection.transaction().map_err(db_error)?;
        let pending: bool = tx
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM chat_turns WHERE status='pending')",
                [],
                |r| r.get(0),
            )
            .map_err(db_error)?;
        if pending {
            return Err("请先结束当前回答".into());
        }
        tx.execute("INSERT INTO chat_turns(session_id,question,status,created_at) VALUES(?1,?2,'pending',?3)",
            params![session_id, question, now]).map_err(db_error)?;
        let id = tx.last_insert_rowid();
        tx.execute(
            "UPDATE chat_sessions SET updated_at=?1, title=(SELECT substr(question,1,32)
            FROM chat_turns WHERE session_id=?2 ORDER BY id LIMIT 1) WHERE id=?2",
            params![now, session_id],
        )
        .map_err(db_error)?;
        tx.commit().map_err(db_error)?;
        Ok(Turn {
            id,
            session_id,
            question,
            answer: String::new(),
            status: "pending".into(),
            created_at: now,
        })
    }

    fn finish(&mut self, turn_id: i64, answer: String, status: String, now: i64) -> Result<bool> {
        if !["complete", "interrupted", "failed", "truncated"].contains(&status.as_str()) {
            return Err("无效的回答状态".into());
        }
        if status == "complete" && answer.trim().is_empty() {
            return Err("完整回答不能为空".into());
        }
        self.prune(now)?;
        let previous: Option<(String, String)> = self
            .connection
            .query_row(
                "SELECT answer,status FROM chat_turns WHERE id=?1",
                [turn_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()
            .map_err(db_error)?;
        match previous {
            None => Ok(false), // Expiry must never resurrect a deleted turn.
            Some((old_answer, old_status)) if old_status != "pending" => {
                if old_answer == answer && old_status == status {
                    Ok(true)
                } else {
                    Err("该回答已经保存，不能覆盖".into())
                }
            }
            Some(_) => {
                self.connection
                    .execute(
                        "UPDATE chat_turns SET answer=?1,status=?2 WHERE id=?3",
                        params![answer, status, turn_id],
                    )
                    .map_err(db_error)?;
                Ok(true)
            }
        }
    }
}

pub fn start_cleanup(state: &ChatState) {
    let weak = Arc::downgrade(&state.0);
    std::thread::spawn(move || {
        loop {
            std::thread::sleep(Duration::from_secs(30));
            let Some(store) = weak.upgrade() else {
                break;
            };
            if let Ok(mut store) = store.lock() {
                if let Err(error) = store.prune(now_ms()) {
                    eprintln!("{error}");
                }
            }
        }
    });
}

async fn run_db<T: Send + 'static>(
    state: tauri::State<'_, ChatState>,
    operation: impl FnOnce(&mut ChatStore) -> Result<T> + Send + 'static,
) -> Result<T> {
    let shared = state.0.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let mut store = shared.lock().map_err(|_| "聊天数据库锁异常".to_string())?;
        operation(&mut store)
    })
    .await
    .map_err(db_error)?
}

#[tauri::command]
pub async fn chat_snapshot(state: tauri::State<'_, ChatState>) -> Result<Snapshot> {
    run_db(state, |s| s.snapshot(now_ms())).await
}
#[tauri::command]
pub async fn chat_new_session(state: tauri::State<'_, ChatState>) -> Result<Snapshot> {
    run_db(state, |s| {
        let now = now_ms();
        s.prune(now)?;
        s.create_session(now)?;
        s.snapshot_without_prune(now)
    })
    .await
}
#[tauri::command]
pub async fn chat_select_session(
    state: tauri::State<'_, ChatState>,
    session_id: i64,
) -> Result<Snapshot> {
    run_db(state, move |s| s.select(session_id, now_ms())).await
}
#[tauri::command]
pub async fn chat_set_retention(
    state: tauri::State<'_, ChatState>,
    seconds: i64,
) -> Result<Snapshot> {
    run_db(state, move |s| s.set_retention(seconds, now_ms())).await
}
#[tauri::command]
pub async fn chat_older_turns(
    state: tauri::State<'_, ChatState>,
    session_id: i64,
    before_id: i64,
) -> Result<TurnPage> {
    run_db(state, move |s| {
        s.prune(now_ms())?;
        s.page(session_id, Some(before_id))
    })
    .await
}
#[tauri::command]
pub async fn chat_begin_turn(
    state: tauri::State<'_, ChatState>,
    session_id: i64,
    question: String,
) -> Result<Turn> {
    run_db(state, move |s| s.begin(session_id, question, now_ms())).await
}
#[tauri::command]
pub async fn chat_finish_turn(
    state: tauri::State<'_, ChatState>,
    turn_id: i64,
    answer: String,
    status: String,
) -> Result<bool> {
    run_db(state, move |s| s.finish(turn_id, answer, status, now_ms())).await
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store() -> ChatStore {
        ChatStore::initialize(Connection::open_in_memory().unwrap()).unwrap()
    }
    fn complete(
        store: &mut ChatStore,
        session: i64,
        question: &str,
        answer: &str,
        now: i64,
    ) -> i64 {
        let turn = store.begin(session, question.into(), now).unwrap();
        assert!(
            store
                .finish(turn.id, answer.into(), "complete".into(), now)
                .unwrap()
        );
        turn.id
    }

    #[test]
    fn new_sessions_isolate_history_and_switching_restores_it() {
        let mut store = store();
        let first = store.snapshot(1000).unwrap();
        assert_eq!(first.retention_seconds, DEFAULT_RETENTION);
        complete(&mut store, first.session_id, "我叫小明", "记住了。", 1001);
        let second = store.create_session(1002).unwrap();
        let fresh = store.snapshot(1002).unwrap();
        assert_eq!(fresh.session_id, second);
        assert!(fresh.turns.is_empty());
        assert_eq!(fresh.sessions.len(), 2);
        let restored = store.select(first.session_id, 1003).unwrap();
        assert_eq!(restored.turns.len(), 1);
        assert_eq!(restored.turns[0].answer, "记住了。");
    }

    #[test]
    fn restart_restores_selection_settings_text_and_interrupts_pending_turns() {
        let path = std::env::temp_dir().join(format!(
            "echochat-db-test-{}-{}.sqlite3",
            std::process::id(),
            now_ms()
        ));
        let now = now_ms();
        let session_id;
        {
            let mut store = ChatStore::open(&path).unwrap();
            store.set_retention(3 * 3600, now).unwrap();
            session_id = store.snapshot(now).unwrap().session_id;
            complete(
                &mut store,
                session_id,
                "中文 ' ; DROP TABLE chat_turns;🙂",
                &"完整回答🙂".repeat(2000),
                now,
            );
            store.begin(session_id, "尚未完成".into(), now + 1).unwrap();
        }
        {
            let mut reopened = ChatStore::open(&path).unwrap();
            let snapshot = reopened.snapshot(now + 2).unwrap();
            assert_eq!(snapshot.session_id, session_id);
            assert_eq!(snapshot.retention_seconds, 3 * 3600);
            assert_eq!(snapshot.turns.len(), 2);
            assert_eq!(snapshot.turns[0].answer, "完整回答🙂".repeat(2000));
            assert_eq!(snapshot.turns[1].status, "interrupted");
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn rolling_expiry_uses_each_question_time_and_updates_old_titles() {
        let mut store = store();
        let session = store.snapshot(0).unwrap().session_id;
        complete(&mut store, session, "已经过期的私密标题", "旧回答", 1000);
        complete(&mut store, session, "仍然有效的新问题", "新回答", 120000);
        let snapshot = store.set_retention(180, 181000).unwrap();
        assert_eq!(snapshot.turns.len(), 1);
        assert_eq!(snapshot.turns[0].question, "仍然有效的新问题");
        assert_eq!(snapshot.sessions[0].title, "仍然有效的新问题");
        let expired = store.snapshot(300000).unwrap();
        assert!(expired.turns.is_empty());
        assert_ne!(expired.session_id, session);
        assert_eq!(expired.sessions.len(), 1);
        assert_eq!(expired.sessions[0].title, "新对话");
    }

    #[test]
    fn expiry_covers_inactive_sessions_and_does_not_resurrect_late_answers() {
        let mut store = store();
        let first = store.set_retention(60, 0).unwrap().session_id;
        let pending = store.begin(first, "旧问题".into(), 1).unwrap();
        store.create_session(50000).unwrap();
        store.prune(60001).unwrap();
        assert!(
            !store
                .finish(pending.id, "迟到的回答".into(), "complete".into(), 60002)
                .unwrap()
        );
        let snap = store.snapshot(60002).unwrap();
        assert_eq!(snap.sessions.len(), 1);
        assert!(store.select(first, 60002).is_err());
        assert!(snap.turns.is_empty());
    }

    #[test]
    fn paging_is_bounded_ordered_and_has_no_gaps() {
        let mut store = store();
        let session = store.snapshot(0).unwrap().session_id;
        for i in 0..123 {
            complete(&mut store, session, &format!("问题 {i}"), "答案", i);
        }
        let latest = store.snapshot(124).unwrap();
        assert_eq!(latest.turns.len(), 50);
        assert!(latest.has_older);
        assert_eq!(latest.turns[0].question, "问题 73");
        let middle = store.page(session, Some(latest.turns[0].id)).unwrap();
        assert_eq!(middle.turns.len(), 50);
        assert!(middle.has_older);
        let earliest = store.page(session, Some(middle.turns[0].id)).unwrap();
        assert_eq!(earliest.turns.len(), 23);
        assert!(!earliest.has_older);
        let ids: Vec<i64> = earliest
            .turns
            .iter()
            .chain(&middle.turns)
            .chain(&latest.turns)
            .map(|t| t.id)
            .collect();
        assert_eq!(ids, (1..=123).collect::<Vec<_>>());
    }

    #[test]
    fn validates_settings_and_finish_is_idempotent_without_overwriting_complete_text() {
        let mut store = store();
        let session = store.snapshot(0).unwrap().session_id;
        for seconds in [-1, 0, 59, MAX_RETENTION + 1, i64::MAX] {
            assert!(store.set_retention(seconds, 0).is_err());
        }
        for seconds in [180, 10800, 259200, 270180] {
            assert_eq!(
                store.set_retention(seconds, 0).unwrap().retention_seconds,
                seconds
            );
        }
        let turn = store.begin(session, "问题".into(), 0).unwrap();
        assert!(store.begin(session, "重复请求".into(), 0).is_err());
        assert!(
            store
                .finish(turn.id, "".into(), "complete".into(), 1)
                .is_err()
        );
        assert!(
            store
                .finish(turn.id, "答案".into(), "bogus".into(), 1)
                .is_err()
        );
        assert!(
            store
                .finish(turn.id, "完整答案".into(), "complete".into(), 1)
                .unwrap()
        );
        assert!(
            store
                .finish(turn.id, "完整答案".into(), "complete".into(), 2)
                .unwrap()
        );
        assert!(
            store
                .finish(turn.id, "部分答案".into(), "interrupted".into(), 2)
                .is_err()
        );
        assert_eq!(store.snapshot(3).unwrap().turns[0].answer, "完整答案");
    }

    #[test]
    fn failed_and_cancelled_turns_keep_partial_text_and_foreign_keys_are_enabled() {
        let mut store = store();
        let session = store.snapshot(0).unwrap().session_id;
        for status in ["failed", "interrupted", "truncated"] {
            let turn = store.begin(session, "问题".into(), 1).unwrap();
            store
                .finish(turn.id, "已收到的文字".into(), status.into(), 2)
                .unwrap();
        }
        assert!(
            store
                .snapshot(3)
                .unwrap()
                .turns
                .iter()
                .all(|t| t.answer == "已收到的文字")
        );
        store
            .connection
            .execute("DELETE FROM chat_sessions WHERE id=?1", [session])
            .unwrap();
        assert_eq!(
            store
                .connection
                .query_row("SELECT count(*) FROM chat_turns", [], |r| r
                    .get::<_, i64>(0))
                .unwrap(),
            0
        );
        assert_eq!(store.active_id().unwrap(), None);
    }
}
