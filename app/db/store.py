"""患者档案 SQLite 存储（本地数据库，接口预留企业级切换）。

MVP 用 SQLite 单文件；接口抽象为 ``PatientStore``，后续可替换为医院
HIS/EMR 的 PostgreSQL/MySQL 实现，调用方不变。

安全基线：
- 参数化 SQL，杜绝注入
- 写操作走事务 + 显式 commit/rollback
- 连接按需开关，不在模块层持长连接
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from app.models.patient import PatientRecord

_SCHEMA = """
CREATE TABLE IF NOT EXISTS patients (
    patient_id   TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    phone        TEXT DEFAULT '',
    id_card      TEXT DEFAULT '',
    address      TEXT DEFAULT '',
    mrn          TEXT DEFAULT '',
    diagnosis    TEXT DEFAULT '',
    medications  TEXT DEFAULT '[]',
    care_notes   TEXT DEFAULT '',
    abnormal_events TEXT DEFAULT '[]',
    allergies    TEXT DEFAULT '[]'
);
"""


class StoreError(RuntimeError):
    """存储层错误（业务代码应捕获并转结构化错误，不裸抛给客户端）。"""


class PatientStore:
    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            return conn
        except sqlite3.Error as e:
            raise StoreError(f"无法连接数据库：{e}") from e

    def _ensure_schema(self) -> None:
        # 确保父目录存在
        parent = Path(self.db_path).parent
        parent.mkdir(parents=True, exist_ok=True)
        conn = self._connect()
        try:
            conn.executescript(_SCHEMA)
            conn.commit()
        finally:
            conn.close()

    def upsert(self, record: PatientRecord) -> None:
        d = record.to_dict()
        sql = """
        INSERT INTO patients (patient_id, name, phone, id_card, address, mrn,
            diagnosis, medications, care_notes, abnormal_events, allergies)
        VALUES (?,?,?,?,?,?,?,?,?,?,?)
        ON CONFLICT(patient_id) DO UPDATE SET
            name=excluded.name, phone=excluded.phone, id_card=excluded.id_card,
            address=excluded.address, mrn=excluded.mrn,
            diagnosis=excluded.diagnosis, medications=excluded.medications,
            care_notes=excluded.care_notes,
            abnormal_events=excluded.abnormal_events, allergies=excluded.allergies
        """
        conn = self._connect()
        try:
            conn.execute(sql, (
                d["patient_id"], d["name"], d["phone"], d["id_card"],
                d["address"], d["mrn"], d["diagnosis"],
                json.dumps(d["medications"], ensure_ascii=False),
                d["care_notes"],
                json.dumps(d["abnormal_events"], ensure_ascii=False),
                json.dumps(d["allergies"], ensure_ascii=False),
            ))
            conn.commit()
        except sqlite3.Error as e:
            conn.rollback()
            raise StoreError(f"写入失败：{e}") from e
        finally:
            conn.close()

    def get(self, patient_id: str) -> PatientRecord | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM patients WHERE patient_id = ?", (patient_id,)
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            return None
        return PatientRecord.from_dict({
            "patient_id": row["patient_id"],
            "name": row["name"],
            "phone": row["phone"],
            "id_card": row["id_card"],
            "address": row["address"],
            "mrn": row["mrn"],
            "diagnosis": row["diagnosis"],
            "medications": json.loads(row["medications"] or "[]"),
            "care_notes": row["care_notes"],
            "abnormal_events": json.loads(row["abnormal_events"] or "[]"),
            "allergies": json.loads(row["allergies"] or "[]"),
        })

    def list_ids(self) -> list[str]:
        conn = self._connect()
        try:
            rows = conn.execute("SELECT patient_id FROM patients ORDER BY patient_id").fetchall()
        finally:
            conn.close()
        return [r["patient_id"] for r in rows]
