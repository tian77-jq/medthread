"""会话状态与轮次存储（SQLite，与患者档案同库不同表）。

为什么落库
----------
用户要求"把用户的状态牢牢地记在代码库里"：状态不能只活在模型上下文里，
否则换一轮对话就丢、进程重启就丢、审计时查不到。因此：

- ``user_states``：每个 session 的最新心理/情绪状态（JSON），带轮次与时间；
- ``conversation_turns``：最近几轮问答（脱敏后的问题 + 回答摘要 + 意图 + 药名），
  用于多轮追问（"那布洛芬呢？"）和给模型有限的历史上下文。

隐私：这里只存已脱敏的问题文本与回答摘要，不存身份证/手机号原文；
表里不存任何患者档案字段。出错时由调用方决定是否降级，不阻断主流程。
"""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS user_states (
    session_id  TEXT PRIMARY KEY,
    state_json  TEXT NOT NULL,
    turns       INTEGER DEFAULT 0,
    updated_at  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS conversation_turns (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL,
    task_id     TEXT DEFAULT '',
    q           TEXT NOT NULL,
    a           TEXT NOT NULL,
    intent      TEXT DEFAULT '',
    drugs       TEXT DEFAULT '[]',
    created_at  REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_turns_session ON conversation_turns(session_id, id);

CREATE TABLE IF NOT EXISTS memory_items (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_key   TEXT NOT NULL,
    patient_id   TEXT DEFAULT '',
    kind         TEXT NOT NULL,
    value        TEXT NOT NULL,
    normalized   TEXT NOT NULL,
    source_text  TEXT DEFAULT '',
    status       TEXT DEFAULT 'active',
    created_at   REAL NOT NULL,
    updated_at   REAL NOT NULL,
    stopped_at   REAL DEFAULT 0,
    last_used_at REAL DEFAULT 0,
    use_count    INTEGER DEFAULT 0,
    UNIQUE(memory_key, kind, normalized)
);
CREATE INDEX IF NOT EXISTS idx_memory_key ON memory_items(memory_key, updated_at);

CREATE TABLE IF NOT EXISTS session_summaries (
    session_id    TEXT NOT NULL,
    task_id       TEXT NOT NULL DEFAULT '',
    summary       TEXT NOT NULL,
    last_turn_id  INTEGER DEFAULT 0,
    turns_covered INTEGER DEFAULT 0,
    updated_at    REAL NOT NULL,
    PRIMARY KEY (session_id, task_id)
);

CREATE TABLE IF NOT EXISTS patient_events (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    scope_key     TEXT NOT NULL,
    patient_id    TEXT DEFAULT '',
    event_date    TEXT NOT NULL,
    date_source   TEXT DEFAULT 'recorded',
    recorded_at   REAL NOT NULL,
    event_type    TEXT NOT NULL,
    source_type   TEXT DEFAULT 'chat',
    source_ref    TEXT DEFAULT '',
    title         TEXT DEFAULT '',
    content       TEXT NOT NULL,
    facts_json    TEXT DEFAULT '{}',
    created_at    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_scope_date
    ON patient_events(scope_key, event_date, recorded_at, id);

CREATE TABLE IF NOT EXISTS tasks (
    task_id      TEXT PRIMARY KEY,
    session_id   TEXT NOT NULL,
    patient_id   TEXT DEFAULT '',
    title        TEXT NOT NULL DEFAULT '',
    goal         TEXT NOT NULL DEFAULT '',
    task_type    TEXT NOT NULL DEFAULT 'general',
    status       TEXT NOT NULL DEFAULT 'active',
    step_count   INTEGER DEFAULT 0,
    created_at   REAL NOT NULL,
    updated_at   REAL NOT NULL,
    completed_at REAL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_tasks_session ON tasks(session_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS working_memory (
    session_id  TEXT NOT NULL,
    task_id     TEXT NOT NULL DEFAULT '',
    state_json  TEXT NOT NULL,
    version     INTEGER DEFAULT 1,
    updated_at  REAL NOT NULL,
    PRIMARY KEY (session_id, task_id)
);

CREATE TABLE IF NOT EXISTS task_checkpoints (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    checkpoint_id TEXT NOT NULL UNIQUE,
    task_id       TEXT NOT NULL,
    session_id    TEXT NOT NULL,
    turn_id       INTEGER,
    step          TEXT NOT NULL DEFAULT '',
    label         TEXT NOT NULL DEFAULT '',
    state_json    TEXT NOT NULL,
    created_at    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_checkpoint_task ON task_checkpoints(task_id, id DESC);
"""


class SessionStore:
    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        try:
            conn.executescript(_SCHEMA)
            self._migrate(conn)
            conn.commit()
        finally:
            conn.close()

    @staticmethod
    def _migrate(conn: sqlite3.Connection) -> None:
        """为既有数据库补列（v0.9→v1.0 无损升级）：只加列，不改旧数据。"""
        def cols(table: str) -> set[str]:
            try:
                return {str(r[1]) for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
            except sqlite3.Error:
                return set()
        wanted = {
            "conversation_turns": [("task_id", "TEXT DEFAULT ''")],
            "memory_items": [
                ("stopped_at", "REAL DEFAULT 0"),
                ("last_used_at", "REAL DEFAULT 0"),
                ("use_count", "INTEGER DEFAULT 0"),
            ],
        }
        for table, pairs in wanted.items():
            have = cols(table)
            for col, decl in pairs:
                if col not in have:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")

        def pk_cols(table: str) -> list[str]:
            try:
                info = conn.execute(f"PRAGMA table_info({table})").fetchall()
            except sqlite3.Error:
                return []
            return [str(r[1]) for r in sorted(info, key=lambda r: r[5]) if r[5]]

        # v1.0.0 热升级：工作记忆/会话摘要从「按 session」改为「按 session + task」，
        # 同一会话切换患者时工作记忆与摘要互不覆盖、互不泄露；旧数据迁移到 task_id（空串）作用域。
        if pk_cols("working_memory") == ["session_id"]:
            conn.execute("ALTER TABLE working_memory RENAME TO working_memory_legacy")
            conn.execute("""CREATE TABLE working_memory (
                session_id TEXT NOT NULL, task_id TEXT NOT NULL DEFAULT '',
                state_json TEXT NOT NULL, version INTEGER DEFAULT 1,
                updated_at REAL NOT NULL, PRIMARY KEY (session_id, task_id))""")
            conn.execute("""INSERT OR REPLACE INTO working_memory
                (session_id, task_id, state_json, version, updated_at)
                SELECT session_id, COALESCE(task_id,''), state_json, COALESCE(version,1), updated_at
                FROM working_memory_legacy""")
            conn.execute("DROP TABLE working_memory_legacy")
        if "task_id" not in cols("session_summaries"):
            conn.execute("ALTER TABLE session_summaries RENAME TO session_summaries_legacy")
            conn.execute("""CREATE TABLE session_summaries (
                session_id TEXT NOT NULL, task_id TEXT NOT NULL DEFAULT '',
                summary TEXT NOT NULL, last_turn_id INTEGER DEFAULT 0,
                turns_covered INTEGER DEFAULT 0, updated_at REAL NOT NULL,
                PRIMARY KEY (session_id, task_id))""")
            conn.execute("""INSERT OR REPLACE INTO session_summaries
                (session_id, task_id, summary, last_turn_id, turns_covered, updated_at)
                SELECT session_id, '', summary, COALESCE(last_turn_id,0), COALESCE(turns_covered,0), updated_at
                FROM session_summaries_legacy""")
            conn.execute("DROP TABLE session_summaries_legacy")

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    # ---------------- 状态 ----------------
    def get_state(self, session_id: str) -> dict | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT state_json FROM user_states WHERE session_id = ?", (session_id,)
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            return None
        try:
            return json.loads(row["state_json"])
        except json.JSONDecodeError:
            return None

    def save_state(self, session_id: str, state: dict) -> None:
        conn = self._connect()
        try:
            conn.execute(
                """INSERT INTO user_states (session_id, state_json, turns, updated_at)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT(session_id) DO UPDATE SET
                     state_json=excluded.state_json, turns=excluded.turns,
                     updated_at=excluded.updated_at""",
                (session_id, json.dumps(state, ensure_ascii=False),
                 int(state.get("turns") or 1), float(state.get("updated_at") or time.time())),
            )
            conn.commit()
        finally:
            conn.close()

    # ---------------- 轮次 ----------------
    def add_turn(self, session_id: str, question: str, answer: str,
                 intent: str = "", drugs: list[str] | None = None,
                 keep: int = 10, task_id: str = "") -> int:
        conn = self._connect()
        try:
            cur = conn.execute(
                "INSERT INTO conversation_turns (session_id, task_id, q, a, intent, drugs, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (session_id, (task_id or "")[:64], question[:500], answer[:800], intent,
                 json.dumps(drugs or [], ensure_ascii=False), time.time()),
            )
            turn_id = int(cur.lastrowid or 0)
            # 只保留最近 keep 轮，防止单会话无限膨胀
            conn.execute(
                "DELETE FROM conversation_turns WHERE session_id = ? AND id NOT IN "
                "(SELECT id FROM conversation_turns WHERE session_id = ? ORDER BY id DESC LIMIT ?)",
                (session_id, session_id, keep),
            )
            conn.commit()
        finally:
            conn.close()
        return turn_id

    def recent_turns(self, session_id: str, limit: int = 3, task_id: str | None = None) -> list[dict]:
        """最近轮次；传 task_id 时仅返回该任务的轮次（同一会话换患者时不串前情）。"""
        conn = self._connect()
        try:
            if task_id is not None:
                rows = conn.execute(
                    "SELECT q, a, intent, drugs FROM conversation_turns "
                    "WHERE session_id = ? AND task_id = ? ORDER BY id DESC LIMIT ?",
                    (session_id, (task_id or "")[:64], limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT q, a, intent, drugs FROM conversation_turns "
                    "WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                    (session_id, limit),
                ).fetchall()
        finally:
            conn.close()
        out = []
        for r in reversed(rows):
            try:
                drugs = json.loads(r["drugs"] or "[]")
            except json.JSONDecodeError:
                drugs = []
            out.append({"q": r["q"], "a": r["a"], "intent": r["intent"], "drugs": drugs})
        return out

    # ---------------- 长期记忆（按患者或匿名会话隔离） ----------------
    def memory_upsert(self, memory_key: str, kind: str, value: str, normalized: str,
                      *, patient_id: str = "", source_text: str = "",
                      status: str = "active") -> dict:
        """写入或刷新一条长期记忆；同 key/kind/normalized 不重复堆积。

        ``status`` 可为 active / stopped；重新启用同一药物时恢复 active。
        """
        now = time.time()
        status = "stopped" if status == "stopped" else "active"
        conn = self._connect()
        try:
            existing = conn.execute(
                "SELECT id, created_at, status FROM memory_items WHERE memory_key=? AND kind=? AND normalized=?",
                (memory_key, kind, normalized),
            ).fetchone()
            stopped_at = now if status == "stopped" else 0
            conn.execute(
                """INSERT INTO memory_items
                   (memory_key, patient_id, kind, value, normalized, source_text, status, created_at, updated_at, stopped_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(memory_key, kind, normalized) DO UPDATE SET
                     value=excluded.value, source_text=excluded.source_text,
                     status=excluded.status, stopped_at=excluded.stopped_at,
                     updated_at=excluded.updated_at""",
                (memory_key, patient_id, kind, value, normalized, source_text[:240], status, now, now, stopped_at),
            )
            # 停药时把同一作用域内仍在 active 的同一药物一并置为 stopped：
            # 兼容「aspirin」与「aspirin 100mg」、「阿司匹林」与「阿司匹林肠溶片」等不同写法，
            # 否则画像会把旧剂型/旧写法继续列为当前用药。
            if kind == "medication" and status == "stopped":
                n = str(normalized or "").strip().lower()
                if n:
                    rows = conn.execute(
                        "SELECT id, normalized FROM memory_items WHERE memory_key=? AND kind='medication' AND status='active'",
                        (memory_key,),
                    ).fetchall()
                    for r in rows:
                        rn = str(r["normalized"] or "").strip().lower()
                        if rn and (n in rn or rn in n):
                            conn.execute(
                                "UPDATE memory_items SET status='stopped', stopped_at=?, updated_at=? WHERE id=?",
                                (now, now, r["id"]),
                            )
            # 单个 key 最多保留 40 条记忆，避免无限增长
            conn.execute(
                "DELETE FROM memory_items WHERE memory_key=? AND id NOT IN "
                "(SELECT id FROM memory_items WHERE memory_key=? ORDER BY updated_at DESC, id DESC LIMIT 40)",
                (memory_key, memory_key),
            )
            conn.commit()
            row = conn.execute(
                "SELECT id, kind, value, source_text, created_at, updated_at, status, stopped_at, "
                "last_used_at, use_count FROM memory_items "
                "WHERE memory_key=? AND kind=? AND normalized=?",
                (memory_key, kind, normalized),
            ).fetchone()
        finally:
            conn.close()
        return {
            "id": row["id"], "kind": row["kind"], "value": row["value"],
            "source_text": row["source_text"], "created_at": row["created_at"],
            "updated_at": row["updated_at"], "status": row["status"],
            "stopped_at": row["stopped_at"], "last_used_at": row["last_used_at"],
            "use_count": row["use_count"],
            "is_new": existing is None,
            "previous_status": existing["status"] if existing is not None else None,
        }

    def memory_list(self, memory_key: str, limit: int = 30, *,
                    include_inactive: bool = False, kind: str | None = None) -> list[dict]:
        conn = self._connect()
        try:
            sql = ("SELECT id, patient_id, kind, value, source_text, created_at, updated_at, status, "
                   "stopped_at, last_used_at, use_count FROM memory_items WHERE memory_key=? ")
            args: list = [memory_key]
            if not include_inactive:
                sql += "AND status='active' "
            if kind:
                sql += "AND kind=? "
                args.append(kind)
            sql += "ORDER BY updated_at DESC, id DESC LIMIT ?"
            args.append(int(limit))
            rows = conn.execute(sql, args).fetchall()
        finally:
            conn.close()
        return [dict(r) for r in rows]

    def memory_mark_used(self, memory_ids: list[int] | None) -> int:
        """记录长期记忆被注入/使用的次数与最近时间（只更新计数，不改内容）。"""
        ids = [int(x) for x in (memory_ids or []) if str(x).isdigit()][:50]
        if not ids:
            return 0
        now = time.time()
        marks = ",".join("?" for _ in ids)
        conn = self._connect()
        try:
            cur = conn.execute(
                f"UPDATE memory_items SET last_used_at=?, use_count=COALESCE(use_count,0)+1 "
                f"WHERE id IN ({marks}) AND status='active'",
                [now, *ids],
            )
            conn.commit()
            return int(cur.rowcount or 0)
        finally:
            conn.close()

    def memory_delete(self, memory_key: str, item_id: int | None = None,
                      kind: str | None = None) -> int:
        conn = self._connect()
        try:
            if item_id is not None:
                cur = conn.execute(
                    "DELETE FROM memory_items WHERE memory_key=? AND id=?",
                    (memory_key, int(item_id)),
                )
            elif kind:
                cur = conn.execute(
                    "DELETE FROM memory_items WHERE memory_key=? AND kind=?",
                    (memory_key, kind),
                )
            else:
                cur = conn.execute("DELETE FROM memory_items WHERE memory_key=?", (memory_key,))
            conn.commit()
            return cur.rowcount
        finally:
            conn.close()

    def memory_clear(self, memory_key: str) -> int:
        return self.memory_delete(memory_key)

    # ---------------- 时间化事件（患者/会话隔离） ----------------
    def add_event(self, scope_key: str, *, patient_id: str, event_date: str,
                  event_type: str, content: str, title: str = "",
                  date_source: str = "recorded", source_type: str = "chat",
                  source_ref: str = "", facts: dict | None = None,
                  recorded_at: float | None = None) -> dict:
        """写入一条带发生日期的时间线事件；完全相同的事件幂等返回。"""
        import json as _json
        now = time.time()
        rec_at = float(recorded_at if recorded_at is not None else now)
        body = (content or "").strip()[:600]
        facts_json = _json.dumps(facts or {}, ensure_ascii=False)
        conn = self._connect()
        try:
            existing = conn.execute(
                "SELECT id, patient_id, event_date, date_source, recorded_at, event_type, "
                "source_type, source_ref, title, content, facts_json, created_at "
                "FROM patient_events WHERE scope_key=? AND event_date=? AND event_type=? "
                "AND content=? ORDER BY id DESC LIMIT 1",
                (scope_key, event_date, event_type, body),
            ).fetchone()
            if existing is not None:
                out = dict(existing)
                out["facts"] = _json.loads(out.pop("facts_json") or "{}")
                out["is_new"] = False
                return out
            cur = conn.execute(
                "INSERT INTO patient_events (scope_key, patient_id, event_date, date_source, "
                "recorded_at, event_type, source_type, source_ref, title, content, facts_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (scope_key, patient_id or "", event_date, date_source, rec_at,
                 event_type, source_type, source_ref[:120], (title or "")[:80], body,
                 facts_json, now),
            )
            # 单个作用域最多保留 200 条事件，避免无限增长
            conn.execute(
                "DELETE FROM patient_events WHERE scope_key=? AND id NOT IN "
                "(SELECT id FROM patient_events WHERE scope_key=? "
                "ORDER BY event_date DESC, recorded_at DESC, id DESC LIMIT 200)",
                (scope_key, scope_key),
            )
            conn.commit()
            row = conn.execute(
                "SELECT id, patient_id, event_date, date_source, recorded_at, event_type, "
                "source_type, source_ref, title, content, facts_json, created_at "
                "FROM patient_events WHERE id=?",
                (cur.lastrowid,),
            ).fetchone()
        finally:
            conn.close()
        out = dict(row)
        out["facts"] = _json.loads(out.pop("facts_json") or "{}")
        out["is_new"] = True
        return out

    def list_events(self, scope_key: str, limit: int = 200) -> list[dict]:
        """按发生日期升序返回时间线（同日按录入时间与 ID 稳定排序）。"""
        import json as _json
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT id, patient_id, event_date, date_source, recorded_at, event_type, "
                "source_type, source_ref, title, content, facts_json, created_at "
                "FROM patient_events WHERE scope_key=? "
                "ORDER BY event_date ASC, recorded_at ASC, id ASC LIMIT ?",
                (scope_key, int(limit)),
            ).fetchall()
        finally:
            conn.close()
        out: list[dict] = []
        for r in rows:
            item = dict(r)
            try:
                item["facts"] = _json.loads(item.pop("facts_json") or "{}")
            except _json.JSONDecodeError:
                item["facts"] = {}
            out.append(item)
        return out

    def delete_event(self, scope_key: str, event_id: int | None = None) -> int:
        """删除某作用域的事件；event_id 为空时清空该作用域全部事件。"""
        conn = self._connect()
        try:
            if event_id is None:
                cur = conn.execute("DELETE FROM patient_events WHERE scope_key=?", (scope_key,))
            else:
                cur = conn.execute(
                    "DELETE FROM patient_events WHERE scope_key=? AND id=?",
                    (scope_key, int(event_id)),
                )
            conn.commit()
            return cur.rowcount
        finally:
            conn.close()

    # ---------------- 任务 / 工作记忆 / 检查点（v1.0.0） ----------------
    @staticmethod
    def _task_row(row: sqlite3.Row | None) -> dict | None:
        if row is None:
            return None
        d = dict(row)
        return {
            "task_id": d["task_id"], "session_id": d["session_id"],
            "patient_id": d.get("patient_id") or "", "title": d.get("title") or "",
            "goal": d.get("goal") or "", "task_type": d.get("task_type") or "general",
            "status": d.get("status") or "active", "step_count": int(d.get("step_count") or 0),
            "created_at": d.get("created_at"), "updated_at": d.get("updated_at"),
            "completed_at": d.get("completed_at") or 0,
        }

    def task_create(self, session_id: str, *, title: str = "", goal: str = "",
                    task_type: str = "general", patient_id: str = "",
                    task_id: str | None = None) -> dict:
        now = time.time()
        tid = (task_id or ("task_" + uuid.uuid4().hex[:12])).strip()[:64]
        g = (goal or "").strip()[:400]
        t = (title or g[:36] or "新任务").strip()[:80]
        conn = self._connect()
        try:
            conn.execute(
                "INSERT INTO tasks (task_id, session_id, patient_id, title, goal, task_type, status, "
                "step_count, created_at, updated_at, completed_at) VALUES (?, ?, ?, ?, ?, ?, 'active', 0, ?, ?, 0)",
                (tid, session_id[:64], (patient_id or "")[:64], t, g, (task_type or "general")[:32], now, now),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM tasks WHERE task_id=?", (tid,)).fetchone()
        finally:
            conn.close()
        return self._task_row(row)  # type: ignore[return-value]

    def task_ensure_active(self, session_id: str, *, goal: str = "", patient_id: str = "",
                           task_type: str = "general") -> dict:
        """取当前会话最近一个未完成任务；没有则自动创建。"""
        conn = self._connect()
        pid = (patient_id or "").strip()[:64]
        try:
            row = conn.execute(
                "SELECT * FROM tasks WHERE session_id=? AND status IN ('active','waiting_user') "
                "AND COALESCE(patient_id,'')=? ORDER BY updated_at DESC, created_at DESC LIMIT 1",
                (session_id, pid),
            ).fetchone()
        finally:
            conn.close()
        if row is not None:
            return self._task_row(row)  # type: ignore[return-value]
        return self.task_create(session_id, goal=goal, patient_id=pid, task_type=task_type)

    def task_get(self, task_id: str) -> dict | None:
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM tasks WHERE task_id=?", (task_id,)).fetchone()
        finally:
            conn.close()
        return self._task_row(row)

    def task_list(self, session_id: str | None = None, limit: int = 20) -> list[dict]:
        conn = self._connect()
        try:
            if session_id:
                rows = conn.execute(
                    "SELECT * FROM tasks WHERE session_id=? ORDER BY updated_at DESC, created_at DESC LIMIT ?",
                    (session_id, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM tasks ORDER BY updated_at DESC, created_at DESC LIMIT ?", (int(limit),)
                ).fetchall()
        finally:
            conn.close()
        return [self._task_row(r) for r in rows]  # type: ignore[misc]

    def task_update(self, task_id: str, *, title: str | None = None, goal: str | None = None,
                    status: str | None = None, patient_id: str | None = None,
                    step_delta: int = 0, touch: bool = True) -> dict | None:
        sets: list[str] = []
        args: list = []
        if title is not None:
            sets.append("title=?"); args.append(title.strip()[:80])
        if goal is not None:
            sets.append("goal=?"); args.append(goal.strip()[:400])
        if patient_id is not None:
            sets.append("patient_id=?"); args.append(patient_id.strip()[:64])
        if status is not None:
            sets.append("status=?"); args.append(status[:24])
            if status in ("completed", "abandoned"):
                sets.append("completed_at=?"); args.append(time.time())
        if step_delta:
            sets.append("step_count=COALESCE(step_count,0)+?"); args.append(int(step_delta))
        if touch:
            sets.append("updated_at=?"); args.append(time.time())
        if not sets:
            return self.task_get(task_id)
        args.append(task_id)
        conn = self._connect()
        try:
            conn.execute(f"UPDATE tasks SET {', '.join(sets)} WHERE task_id=?", args)
            conn.commit()
            row = conn.execute("SELECT * FROM tasks WHERE task_id=?", (task_id,)).fetchone()
        finally:
            conn.close()
        return self._task_row(row)

    def working_memory_get(self, session_id: str, task_id: str | None = None) -> dict | None:
        """取工作记忆；传 task_id 时按 (session_id, task_id) 精确取，避免同会话跨患者串用。"""
        conn = self._connect()
        try:
            if task_id is not None:
                row = conn.execute(
                    "SELECT session_id, task_id, state_json, version, updated_at FROM working_memory "
                    "WHERE session_id=? AND task_id=?",
                    (session_id, (task_id or "")[:64]),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT session_id, task_id, state_json, version, updated_at FROM working_memory "
                    "WHERE session_id=? ORDER BY updated_at DESC LIMIT 1",
                    (session_id,),
                ).fetchone()
        finally:
            conn.close()
        if row is None:
            return None
        try:
            state = json.loads(row["state_json"])
        except json.JSONDecodeError:
            state = {}
        return {
            "session_id": row["session_id"], "task_id": row["task_id"] or "",
            "state": state, "version": int(row["version"] or 1),
            "updated_at": row["updated_at"],
        }

    def working_memory_save(self, session_id: str, task_id: str, state: dict) -> dict:
        now = time.time()
        conn = self._connect()
        tid = (task_id or "")[:64]
        try:
            prev = conn.execute(
                "SELECT version FROM working_memory WHERE session_id=? AND task_id=?", (session_id, tid)
            ).fetchone()
            version = int(prev["version"] or 0) + 1 if prev is not None else 1
            conn.execute(
                """INSERT INTO working_memory (session_id, task_id, state_json, version, updated_at)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(session_id, task_id) DO UPDATE SET
                     state_json=excluded.state_json,
                     version=excluded.version, updated_at=excluded.updated_at""",
                (session_id, tid, json.dumps(state, ensure_ascii=False), version, now),
            )
            conn.commit()
        finally:
            conn.close()
        return {"session_id": session_id, "task_id": tid, "state": state,
                "version": version, "updated_at": now}

    @staticmethod
    def _checkpoint_row(row: sqlite3.Row | None, *, include_state: bool = True) -> dict | None:
        if row is None:
            return None
        d = dict(row)
        state = {}
        if include_state:
            try:
                state = json.loads(d.get("state_json") or "{}")
            except json.JSONDecodeError:
                state = {}
        out = {
            "checkpoint_id": d["checkpoint_id"], "task_id": d["task_id"],
            "session_id": d["session_id"], "turn_id": d.get("turn_id"),
            "step": d.get("step") or "", "label": d.get("label") or "",
            "created_at": d.get("created_at"),
        }
        if include_state:
            out["state"] = state
        return out

    def checkpoint_add(self, task_id: str, session_id: str, *, step: str, label: str,
                       state: dict, turn_id: int | None = None, max_keep: int = 30) -> dict:
        now = time.time()
        cid = "cp_" + uuid.uuid4().hex[:12]
        conn = self._connect()
        try:
            conn.execute(
                "INSERT INTO task_checkpoints (checkpoint_id, task_id, session_id, turn_id, step, label, "
                "state_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (cid, task_id[:64], session_id[:64], int(turn_id or 0), step[:40], label[:80],
                 json.dumps(state, ensure_ascii=False), now),
            )
            conn.execute(
                "DELETE FROM task_checkpoints WHERE task_id=? AND id NOT IN "
                "(SELECT id FROM task_checkpoints WHERE task_id=? ORDER BY id DESC LIMIT ?)",
                (task_id, task_id, int(max_keep)),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM task_checkpoints WHERE checkpoint_id=?", (cid,)).fetchone()
        finally:
            conn.close()
        return self._checkpoint_row(row)  # type: ignore[return-value]

    def checkpoint_get(self, checkpoint_id: str) -> dict | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM task_checkpoints WHERE checkpoint_id=?", (checkpoint_id,)
            ).fetchone()
        finally:
            conn.close()
        return self._checkpoint_row(row)

    def checkpoint_latest(self, task_id: str) -> dict | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM task_checkpoints WHERE task_id=? ORDER BY id DESC LIMIT 1", (task_id,)
            ).fetchone()
        finally:
            conn.close()
        return self._checkpoint_row(row)

    def checkpoint_list(self, task_id: str, limit: int = 20, *,
                        include_state: bool = False) -> list[dict]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT checkpoint_id, task_id, session_id, turn_id, step, label, created_at, state_json "
                "FROM task_checkpoints WHERE task_id=? ORDER BY id DESC LIMIT ?",
                (task_id, int(limit)),
            ).fetchall()
        finally:
            conn.close()
        return [self._checkpoint_row(r, include_state=include_state) for r in rows]  # type: ignore[misc]

    # ---------------- 会话滚动摘要 ----------------
    def summary_get(self, session_id: str, task_id: str | None = None) -> dict | None:
        conn = self._connect()
        try:
            if task_id is not None:
                row = conn.execute(
                    "SELECT summary, last_turn_id, turns_covered, updated_at "
                    "FROM session_summaries WHERE session_id=? AND task_id=?",
                    (session_id, (task_id or "")[:64]),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT summary, last_turn_id, turns_covered, updated_at "
                    "FROM session_summaries WHERE session_id=? ORDER BY updated_at DESC LIMIT 1",
                    (session_id,),
                ).fetchone()
        finally:
            conn.close()
        return dict(row) if row else None

    def turns_after(self, session_id: str, after_id: int = 0, limit: int = 50,
                    task_id: str | None = None) -> list[dict]:
        conn = self._connect()
        try:
            if task_id is not None:
                rows = conn.execute(
                    "SELECT id, q, a, intent FROM conversation_turns "
                    "WHERE session_id=? AND task_id=? AND id>? ORDER BY id ASC LIMIT ?",
                    (session_id, (task_id or "")[:64], int(after_id), limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, q, a, intent FROM conversation_turns "
                    "WHERE session_id=? AND id>? ORDER BY id ASC LIMIT ?",
                    (session_id, int(after_id), limit),
                ).fetchall()
        finally:
            conn.close()
        return [dict(r) for r in rows]

    def summary_save(self, session_id: str, summary: str, last_turn_id: int,
                     turns_covered: int, task_id: str = "") -> None:
        tid = (task_id or "")[:64]
        conn = self._connect()
        try:
            conn.execute(
                """INSERT INTO session_summaries
                   (session_id, task_id, summary, last_turn_id, turns_covered, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?)
                   ON CONFLICT(session_id, task_id) DO UPDATE SET
                     summary=excluded.summary, last_turn_id=excluded.last_turn_id,
                     turns_covered=excluded.turns_covered, updated_at=excluded.updated_at""",
                (session_id, tid, summary[:1200], int(last_turn_id), int(turns_covered), time.time()),
            )
            conn.commit()
        finally:
            conn.close()