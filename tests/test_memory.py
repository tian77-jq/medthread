"""记忆层测试：长期记忆抽取、按患者/会话隔离、滚动摘要与清除接口。"""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from app.core.rbac import Accessor, Role
from app.db.session_store import SessionStore
from app.db.store import PatientStore
from app.models.patient import PatientRecord
from app.services import agent as agent_mod
from app.services import llm
from app.services import memory


def _reply(answer: str = "已了解你的情况，下面给出通用健康建议，请以医生面诊为准。"):
    return llm.LLMReply(
        text=json.dumps({"intent": "general_knowledge", "answer": answer}, ensure_ascii=False),
        model="fake", latency_ms=5, usage={},
    )


def _online(monkeypatch):
    monkeypatch.delenv("MEDAGENT_LLM_OFF", raising=False)


@pytest.fixture()
def sessions(tmp_path):
    return SessionStore(str(tmp_path / "memory.db"))


@pytest.fixture()
def store(tmp_path):
    st = PatientStore(str(tmp_path / "memory_patients.db"))
    st.upsert(PatientRecord.from_dict({
        "patient_id": "P001", "name": "张伟", "phone": "13812345678",
        "id_card": "110101199001011234", "address": "北京市海淀区中关村大街1号",
        "mrn": "MRN001", "diagnosis": "高血压",
        "medications": ["阿司匹林"], "care_notes": "每日监测血压",
        "abnormal_events": [], "allergies": ["青霉素"],
    }))
    return st


# --------------------------------------------------------------------------
# 规则抽取
# --------------------------------------------------------------------------
def test_extract_common_self_statements():
    items = memory.extract_memories("我对青霉素过敏，正在吃阿司匹林，我有高血压，我今年35岁，我怀孕了")
    got = {(x["kind"], x["value"]) for x in items}
    assert ("allergy", "青霉素") in got
    assert ("medication", "阿司匹林") in got
    assert ("condition", "高血压") in got
    assert ("profile", "35岁") in got
    assert ("profile", "怀孕") in got


def test_extract_preference_goal_and_symptom():
    items = memory.extract_memories("我喜欢简短回答，我想戒烟，我最近总是头晕")
    got = {(x["kind"], x["value"]) for x in items}
    assert ("preference", "简短") in got
    assert ("goal", "戒烟") in got
    assert ("symptom", "头晕") in got


def test_extract_question_is_not_saved_as_memory():
    assert memory.extract_memories("阿司匹林怎么吃？") == []
    assert memory.extract_memories("我头晕怎么办") == []
    assert memory.extract_memories("What is the dose of aspirin?") == []


def test_extract_third_party_goes_to_family_history_only():
    items = memory.extract_memories("我爸有糖尿病")
    assert len(items) == 1
    assert items[0]["kind"] == "family_history"
    assert items[0]["value"] == "父亲：糖尿病"


def test_extract_negation_and_question_are_ignored():
    assert memory.extract_memories("我没有高血压") == []
    assert memory.extract_memories("我对青霉素不过敏") == []
    assert memory.extract_memories("我能吃阿司匹林吗") == []


def test_extract_english_self_statement():
    items = memory.extract_memories("I am allergic to penicillin. I have hypertension. I am 40 years old.")
    got = {(x["kind"], x["value"]) for x in items}
    assert ("allergy", "penicillin") in got
    assert ("condition", "hypertension") in got
    assert ("profile", "40岁") in got


def test_extract_multiple_medications_are_split():
    items = memory.extract_memories("我正在吃阿司匹林和华法林")
    meds = {x["value"] for x in items if x["kind"] == "medication"}
    assert meds == {"阿司匹林", "华法林"}


# --------------------------------------------------------------------------
# 存储：去重、更新、上限、按类删除
# --------------------------------------------------------------------------
def test_store_upsert_dedupes_and_updates(sessions):
    first = sessions.memory_upsert("session:s1", "allergy", "青霉素", "青霉素", source_text="我对青霉素过敏")
    assert first["is_new"] is True
    second = sessions.memory_upsert("session:s1", "allergy", "青霉素", "青霉素", source_text="再次说青霉素过敏")
    assert second["is_new"] is False
    assert second["id"] == first["id"]
    rows = sessions.memory_list("session:s1")
    assert len(rows) == 1
    assert "再次" in rows[0]["source_text"]


def test_store_limits_items_per_scope(sessions):
    for i in range(45):
        sessions.memory_upsert("session:limit", "other", f"条目{i}", f"条目{i}")
    rows = sessions.memory_list("session:limit", limit=100)
    assert len(rows) == 40


def test_store_delete_by_kind_and_all(sessions):
    sessions.memory_upsert("session:d", "allergy", "青霉素", "青霉素")
    sessions.memory_upsert("session:d", "condition", "高血压", "高血压")
    assert sessions.memory_delete("session:d", kind="allergy") == 1
    assert [x["kind"] for x in sessions.memory_list("session:d")] == ["condition"]
    assert sessions.memory_clear("session:d") == 1
    assert sessions.memory_list("session:d") == []


# --------------------------------------------------------------------------
# 编排层：记忆注入、跨会话隔离、患者作用域、滚动摘要
# --------------------------------------------------------------------------
def test_memory_is_saved_and_reused_in_same_session(store, sessions, monkeypatch):
    _online(monkeypatch)
    captured: list[list[dict]] = []

    def fake_chat(messages, **kwargs):
        captured.append(messages)
        return _reply()

    monkeypatch.setattr(llm, "chat", fake_chat)
    a = agent_mod.answer_question(
        "我对青霉素过敏，正在吃阿司匹林", accessor=Accessor(Role.DOCTOR),
        store=store, session_id="s-mem", session_store=sessions,
    )
    assert a.memory["saved"], "首轮应抽取并保存自述记忆"
    assert sessions.memory_list("session:s-mem")

    b = agent_mod.answer_question(
        "那我平时饮食要注意什么", accessor=Accessor(Role.DOCTOR),
        store=store, session_id="s-mem", session_store=sessions,
    )
    assert b.memory["long_term_used"] >= 2
    assert "long_term_memory" in b.tools_used
    sys_prompt = captured[-1][0]["content"]
    assert "青霉素" in sys_prompt and "阿司匹林" in sys_prompt
    user_payload = json.loads(captured[-1][1]["content"])
    assert any(x["value"] == "青霉素" for x in user_payload["long_term_memory"])


def test_memory_is_isolated_between_sessions(store, sessions, monkeypatch):
    _online(monkeypatch)
    monkeypatch.setattr(llm, "chat", lambda *a, **k: _reply())
    agent_mod.answer_question(
        "我对青霉素过敏", accessor=Accessor(Role.DOCTOR),
        store=store, session_id="s-a", session_store=sessions,
    )
    assert sessions.memory_list("session:s-a")
    assert sessions.memory_list("session:s-b") == []


def test_patient_scope_isolated_from_anonymous_session(store, sessions, monkeypatch):
    _online(monkeypatch)
    monkeypatch.setattr(llm, "chat", lambda *a, **k: _reply())
    agent_mod.answer_question(
        "我长期在吃降压药", accessor=Accessor(Role.DOCTOR, patient_id="P001"),
        store=store, patient_id="P001", session_id="s-p", session_store=sessions,
    )
    assert sessions.memory_list("patient:P001")
    assert sessions.memory_list("session:s-p") == []

    # 患者越权查别人的记忆：不读也不写任何患者记忆
    ans = agent_mod.answer_question(
        "我对花粉过敏", accessor=Accessor(Role.PATIENT, patient_id="P002"),
        store=store, patient_id="P001", session_id="s-p2", session_store=sessions,
    )
    assert ans.memory["saved"] == []
    assert all(x["value"] != "花粉" for x in sessions.memory_list("patient:P001"))


def test_summary_rolls_turns_beyond_recent_window(store, sessions, monkeypatch):
    _online(monkeypatch)
    captured: list[list[dict]] = []

    def fake_chat(messages, **kwargs):
        captured.append(messages)
        return _reply()

    monkeypatch.setattr(llm, "chat", fake_chat)
    questions = [
        "最近总是头晕乏力是怎么回事",
        "那平时饮食上要注意什么",
        "需要去医院检查哪些项目",
        "如果头晕加重应该挂什么科",
        "平时血压应该怎么监测",
        "我还可以做哪些运动",
    ]
    for q in questions:
        agent_mod.answer_question(
            q, accessor=Accessor(Role.DOCTOR), store=store,
            session_id="s-sum", session_store=sessions,
        )
    row = sessions.summary_get("s-sum")
    assert row is not None
    assert row["turns_covered"] >= 1
    assert "头晕" in row["summary"]

    # 第 7 轮：模型既有摘要，又有最近完整轮次
    agent_mod.answer_question(
        "我周末可以爬山吗", accessor=Accessor(Role.DOCTOR), store=store,
        session_id="s-sum", session_store=sessions,
    )
    sys_prompt = captured[-1][0]["content"]
    assert "较早轮次摘要" in sys_prompt
    assert "头晕" in sys_prompt
    payload = json.loads(captured[-1][1]["content"])
    assert payload["session_summary"]
    assert 1 <= len(payload["recent_turns"]) <= 4


# --------------------------------------------------------------------------
# API：查看 / 清除长期记忆（RBAC 与作用域）
# --------------------------------------------------------------------------
def test_memory_api_get_and_delete_with_rbac(tmp_path, monkeypatch):
    monkeypatch.setenv("MEDAGENT_API_TOKEN", "mem-token")
    import app.main as main_mod

    s = SessionStore(str(tmp_path / "api_mem.db"))
    st = PatientStore(str(tmp_path / "api_pat.db"))
    st.upsert(PatientRecord.from_dict({
        "patient_id": "P001", "name": "张伟", "phone": "13812345678",
        "id_card": "110101199001011234", "address": "北京市海淀区中关村大街1号",
        "mrn": "MRN001", "diagnosis": "高血压", "medications": ["阿司匹林"],
        "allergies": ["青霉素"],
    }))
    st.upsert(PatientRecord.from_dict({"patient_id": "P002", "name": "李华"}))
    monkeypatch.setattr(main_mod, "_sessions", s)
    monkeypatch.setattr(main_mod, "_store", st)
    monkeypatch.setattr(main_mod, "_API_TOKEN", "mem-token")

    s.memory_upsert("patient:P001", "allergy", "青霉素", "青霉素", patient_id="P001")
    s.memory_upsert("session:s-api", "preference", "简短", "简短")

    with TestClient(main_mod.app) as c:
        h_doc = {"Authorization": "Bearer mem-token", "X-Role": "doctor"}
        r = c.get("/api/v1/memory", params={"patient_id": "P001"}, headers=h_doc)
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["scope"] == "patient" and body["patient_id"] == "P001"
        assert [x["value"] for x in body["items"]] == ["青霉素"]

        # 患者只能看自己的记忆
        h_p1 = {"Authorization": "Bearer mem-token", "X-Role": "patient", "X-Patient-Id": "P001"}
        h_p2 = {"Authorization": "Bearer mem-token", "X-Role": "patient", "X-Patient-Id": "P002"}
        assert c.get("/api/v1/memory", params={"patient_id": "P001"}, headers=h_p1).status_code == 200
        assert c.get("/api/v1/memory", params={"patient_id": "P001"}, headers=h_p2).status_code == 403

        # 匿名会话记忆
        r = c.get("/api/v1/memory", params={"session_id": "s-api"}, headers=h_p1)
        assert r.status_code == 200 and r.json()["scope"] == "session"
        assert r.json()["total"] == 1

        # 清除患者记忆只影响该患者，不影响其他作用域
        r = c.delete("/api/v1/memory", params={"patient_id": "P001"}, headers=h_p1)
        assert r.status_code == 200 and r.json()["removed"] == 1
        assert s.memory_list("patient:P001") == []
        assert len(s.memory_list("session:s-api")) == 1