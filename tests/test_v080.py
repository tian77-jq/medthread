"""v0.8.0 新能力测试：时间化患者记忆、工具编排、端到端交付文档。"""
from __future__ import annotations

import json
from datetime import date

import pytest
from fastapi.testclient import TestClient

from app.core.privacy import DEFAULT_POLICY
from app.db.session_store import SessionStore
from app.db.store import PatientStore
from app.models.patient import PatientRecord
from app.services import agent as agent_mod
from app.services import documents, timeline, workflow

TOKEN = "v080-token"


def _seed_store(tmp_path) -> tuple[PatientStore, SessionStore]:
    st = PatientStore(str(tmp_path / "patients.db"))
    ss = SessionStore(str(tmp_path / "sessions.db"))
    st.upsert(PatientRecord.from_dict({
        "patient_id": "P080", "name": "陈明", "phone": "13812345678",
        "id_card": "110101199001011234", "address": "香港九龙旺角",
        "mrn": "MRN080", "diagnosis": "高血压",
        "medications": ["阿司匹林"], "care_notes": "每日监测血压",
        "abnormal_events": ["血压偏高一次"], "allergies": ["青霉素"],
    }))
    st.upsert(PatientRecord.from_dict({
        "patient_id": "P081", "name": "王芳", "phone": "13912345678", "mrn": "MRN081",
    }))
    return st, ss


def _h(role: str = "doctor", patient_id: str = "") -> dict:
    h = {"Authorization": f"Bearer {TOKEN}", "X-Role": role}
    if patient_id:
        h["X-Patient-Id"] = patient_id
    return h


def _reply(intent: str, answer: str):
    from app.services import llm
    return llm.LLMReply(
        text=json.dumps({"intent": intent, "answer": answer}, ensure_ascii=False),
        model="qwen-flash", latency_ms=10, usage={},
    )


# ---------------------------------------------------------------------------
# 1. 时间线：乱序录入仍按 event_date 排序，识别变化与冲突
# ---------------------------------------------------------------------------
def test_timeline_sorts_by_event_date_and_detects_changes_and_conflicts():
    events = [
        {"id": 2, "event_date": "2026-12-24", "recorded_at": 100.0, "event_type": "vitals",
         "title": "复查", "content": "2026-12-24复查：血压128/82，无头晕，停用阿司匹林",
         "facts": {"vitals": {"血压": {"systolic": 128, "diastolic": 82}},
                   "symptoms_resolved": ["头晕"],
                   "medications": {"started": [], "stopped": ["阿司匹林"]}}},
        {"id": 1, "event_date": "2026-12-10", "recorded_at": 200.0, "event_type": "vitals",
         "title": "初诊", "content": "2026-12-10 血压150/95，头晕，开始服用氨氯地平",
         "facts": {"vitals": {"血压": {"systolic": 150, "diastolic": 95}},
                   "symptoms": ["头晕"],
                   "medications": {"started": ["氨氯地平"], "stopped": []}}},
    ]
    record = {"diagnosis": "高血压", "medications": ["阿司匹林"], "allergies": ["青霉素"]}
    tl = timeline.build_timeline(events, record)
    assert [e["event_date"] for e in tl["events"]] == ["2026-12-10", "2026-12-24"]
    assert tl["latest_vitals"]["血压"]["systolic"] == 128
    assert tl["date_range"] == {"start": "2026-12-10", "end": "2026-12-24"}
    assert "128" in tl["latest_summary"] and "2026-12-24" in tl["latest_summary"]
    text = json.dumps(tl["changes"], ensure_ascii=False)
    assert "150/95" in text and "128/82" in text
    # 档案仍写阿司匹林，但时间线显示已停用 -> 明确冲突
    assert any("阿司匹林" in c for c in tl["conflicts"])
    assert tl["changes"]
    alerts = timeline.clinical_alerts(tl)
    assert alerts["alerts"] == []  # 最新 128/82 不属于紧急阈值


def test_timeline_flags_emergency_threshold_from_latest_vitals():
    events = [{"id": 1, "event_date": "2026-12-26", "recorded_at": 1.0, "event_type": "vitals",
               "title": "血压", "content": "血压185/125，伴胸痛",
               "facts": {"vitals": {"血压": {"systolic": 185, "diastolic": 125}},
                         "symptoms": ["胸痛"]}}]
    tl = timeline.build_timeline(events, {})
    tl["clinical_alerts"] = timeline.clinical_alerts(tl)
    assert tl["clinical_alerts"]["requires_emergency"] is True
    assert any("血压" in a["label"] for a in tl["clinical_alerts"]["alerts"])


def test_extract_event_ignores_pure_advice_but_keeps_dated_records():
    assert timeline.extract_event("阿司匹林和华法林能一起吃吗") is None
    assert timeline.extract_event("最近总是头晕乏力是怎么回事") is None
    ev = timeline.extract_event("2026年12月10日 血压150/95，头晕，开始服用氨氯地平",
                                reference_date=date(2026, 12, 26))
    assert ev is not None
    assert ev["event_date"] == "2026-12-10" and ev["date_source"] == "explicit"
    assert ev["facts"]["vitals"]["血压"]["systolic"] == 150
    # 相对日期
    ev2 = timeline.extract_event("昨天复查血压128/82，无头晕", reference_date=date(2026, 12, 26))
    assert ev2 is not None and ev2["event_date"] == "2026-12-25"
    assert ev2["date_source"] == "relative"


# ---------------------------------------------------------------------------
# 2. 存储：患者作用域隔离、幂等、删除
# ---------------------------------------------------------------------------
def test_events_store_idempotent_and_scope_isolated(tmp_path):
    ss = SessionStore(str(tmp_path / "events.db"))
    a = ss.add_event("patient:P080", patient_id="P080", event_date="2026-12-10",
                     event_type="vitals", content="血压150/95", title="血压",
                     facts={"vitals": {"血压": {"systolic": 150, "diastolic": 95}}})
    again = ss.add_event("patient:P080", patient_id="P080", event_date="2026-12-10",
                         event_type="vitals", content="血压150/95", title="血压",
                         facts={"vitals": {"血压": {"systolic": 150, "diastolic": 95}}})
    assert a["is_new"] is True and again["is_new"] is False
    ss.add_event("patient:P081", patient_id="P081", event_date="2026-12-11",
                 event_type="symptom", content="咳嗽", title="咳嗽")
    assert len(ss.list_events("patient:P080")) == 1
    assert len(ss.list_events("patient:P081")) == 1
    ev_id = ss.list_events("patient:P080")[0]["id"]
    # 用 P081 的作用域删 P080 的事件 ID 不会删到
    assert ss.delete_event("patient:P081", event_id=ev_id) == 0
    assert ss.delete_event("patient:P080", event_id=ev_id) == 1
    assert ss.list_events("patient:P080") == []


# ---------------------------------------------------------------------------
# 3. 工作流编排与交付文档识别
# ---------------------------------------------------------------------------
def test_workflow_orders_tools_and_traces_each_step(tmp_path):
    st, ss = _seed_store(tmp_path)
    ss.add_event("patient:P080", patient_id="P080", event_date="2026-12-24",
                 event_type="medication", content="停用阿司匹林，开始服用氯吡格雷",
                 title="调整用药",
                 facts={"medications": {"started": ["氯吡格雷"], "stopped": ["阿司匹林"]}})
    masked = DEFAULT_POLICY.mask_record(st.get("P080").to_dict())
    ctx = {"found": True, "patient_id": "P080"}
    wf = workflow.run("帮我给 P080 生成一份转诊信，顺便核对现在的用药",
                      session_store=ss, scope_key="patient:P080", patient_id="P080",
                      patient_ctx=ctx, masked_record=masked, red_flags=[],
                      memory_info={"saved": [], "events_saved": [], "extract_ms": 1.0})
    tools = [x["tool"] for x in wf.trace]
    assert tools == ["memory_extract", "timeline_retrieval", "risk_assessment",
                     "medication_check", "deliverable_match"]
    assert all(x["status"] == "ok" for x in wf.trace)
    assert wf.deliverable["doc_type"] == "referral_letter"
    assert wf.deliverable["formats"]["docx"].endswith("/documents/referral_letter?format=docx")
    assert "timeline_retrieval" in wf.tools_used and "deliverable_match" in wf.tools_used


def test_workflow_deliverable_requires_patient_when_not_selected(tmp_path):
    _st, ss = _seed_store(tmp_path)
    wf = workflow.run("帮我生成用药清单", session_store=ss, scope_key="session:anon",
                      patient_id=None, patient_ctx={}, masked_record={}, red_flags=[],
                      memory_info={"saved": [], "events_saved": []})
    assert wf.deliverable["doc_type"] == "medication_list"
    assert wf.deliverable["requires_patient"] is True


def test_documents_generate_all_types_with_dated_facts():
    events = [
        {"event_date": "2026-12-10", "recorded_at": 1.0, "event_type": "vitals",
         "title": "初诊", "content": "血压150/95，头晕，开始服用氨氯地平", "source_type": "chat",
         "facts": {"vitals": {"血压": {"systolic": 150, "diastolic": 95}},
                   "symptoms": ["头晕"],
                   "medications": {"started": ["氨氯地平"], "stopped": []}}},
        {"event_date": "2026-12-24", "recorded_at": 2.0, "event_type": "vitals",
         "title": "复查", "content": "血压128/82，无头晕，停用阿司匹林", "source_type": "document",
         "source_ref": "复诊记录.pdf",
         "facts": {"vitals": {"血压": {"systolic": 128, "diastolic": 82}},
                   "symptoms_resolved": ["头晕"],
                   "medications": {"started": [], "stopped": ["阿司匹林"]}}},
    ]
    rec = {"name": "陈*", "mrn": "MRN080", "diagnosis": "高血压",
           "medications": ["阿司匹林"], "allergies": ["青霉素"]}
    tl = timeline.build_timeline(events, rec)
    tl["clinical_alerts"] = timeline.clinical_alerts(tl)
    for doc_type in ("handoff_summary", "referral_letter", "medication_list", "followup_plan"):
        doc = documents.build_document("P080", rec, tl, doc_type, role="doctor")
        assert doc["doc_type"] == doc_type and doc["title"]
        assert "2026-12-10" in doc["markdown"] and "2026-12-24" in doc["markdown"]
        assert doc["docx_bytes"][:2] == b"PK"
        assert doc["html"].lstrip().startswith("<!DOCTYPE html>") or "<html" in doc["html"]
    referral = documents.build_document("P080", rec, tl, "referral_letter", role="doctor")
    assert "复诊记录.pdf" in referral["markdown"]
    assert "转诊" in referral["markdown"] or "转介" in referral["markdown"]


# ---------------------------------------------------------------------------
# 4. 对话主流程：事件落库、模型可看到时间线、工具轨迹、交付意图
# ---------------------------------------------------------------------------
def test_answer_question_records_events_and_passes_timeline_to_model(tmp_path, monkeypatch):
    st, ss = _seed_store(tmp_path)
    monkeypatch.delenv("MEDAGENT_LLM_OFF", raising=False)
    from app.services import llm
    seen = {}

    def fake_chat(messages, **kwargs):
        seen["system"] = messages[0]["content"]
        seen["payload"] = json.loads(messages[1]["content"])
        return _reply("patient_record",
                      "根据时间线，12月24日复查血压128/82，较12月10日的150/95下降，头晕已缓解；"
                      "档案仍列阿司匹林但记录显示已停用，请向医生核实。")

    monkeypatch.setattr(llm, "chat", fake_chat)
    accessor = agent_mod.Accessor(agent_mod.Role.DOCTOR)
    a1 = agent_mod.answer_question(
        "2026-12-10 血压150/95，头晕，开始服用氨氯地平", accessor=accessor,
        patient_id="P080", store=st, session_id="s080", session_store=ss)
    assert a1.timeline_used == 1
    a2 = agent_mod.answer_question(
        "2026-12-24复查：血压128/82，无头晕，停用阿司匹林，帮我生成转诊信", accessor=accessor,
        patient_id="P080", store=st, session_id="s080", session_store=ss)
    assert a2.timeline_used == 2
    assert a2.deliverable and a2.deliverable["doc_type"] == "referral_letter"
    assert a2.deliverable["formats"]["html"] == "/api/v1/patients/P080/documents/referral_letter?format=html"
    tool_names = [x["tool"] for x in a2.workflow_trace]
    assert tool_names[0] == "memory_extract"
    assert "timeline_retrieval" in tool_names and "risk_assessment" in tool_names
    assert "medication_check" in tool_names and "deliverable_match" in tool_names
    assert tool_names[-1] == "llm_synthesis"
    assert a2.workflow_trace[-1]["status"] == "ok"
    # 模型输入中必须包含按日期排序的时间线，而不是只靠模型记忆
    assert "event_date" in seen["system"] and "patient_timeline" in seen["payload"]
    tl = seen["payload"]["patient_timeline"]
    dates = [e["event_date"] for e in tl["events"]]
    assert dates == ["2026-12-10", "2026-12-24"]
    assert tl["latest_vitals"]["血压"]["value"].startswith("128/82")
    assert "阿司匹林" in " ".join(tl["conflicts"]) or any("阿司匹林" in c for c in tl["conflicts"])
    assert "deliverable" in seen["payload"]["workflow_tools"]
    assert len(a2.memory["events_saved"]) == 1
    assert a2.memory["events_saved"][0]["event_date"] == "2026-12-24"


def test_answer_question_does_not_store_pure_advice_question(tmp_path, monkeypatch):
    st, ss = _seed_store(tmp_path)
    monkeypatch.delenv("MEDAGENT_LLM_OFF", raising=False)
    from app.services import llm
    monkeypatch.setattr(llm, "chat", lambda messages, **kw: _reply(
        "medication", "阿司匹林与华法林合用出血风险增加，请先咨询医生或药师，不要自行合用。"))
    ans = agent_mod.answer_question(
        "阿司匹林和华法林能一起吃吗", accessor=agent_mod.Accessor(agent_mod.Role.DOCTOR),
        store=st, session_id="s-advice", session_store=ss)
    assert ans.timeline_used == 0
    assert ss.list_events("session:s-advice") == []


# ---------------------------------------------------------------------------
# 5. HTTP API：事件/时间线/文档/RBAC/工具目录
# ---------------------------------------------------------------------------
def test_api_events_timeline_documents_and_rbac(tmp_path, monkeypatch):
    import app.main as main_mod
    st, ss = _seed_store(tmp_path)
    monkeypatch.setattr(main_mod, "_store", st)
    monkeypatch.setattr(main_mod, "_sessions", ss)
    monkeypatch.setattr(main_mod, "_API_TOKEN", TOKEN)
    monkeypatch.setenv("MEDAGENT_API_TOKEN", TOKEN)

    with TestClient(main_mod.app) as c:
        # 工具目录需认证
        assert c.get("/api/v1/tools").status_code == 401
        tools = c.get("/api/v1/tools", headers=_h())
        assert tools.status_code == 200
        assert tools.json()["total"] == 6
        assert {x["name"] for x in tools.json()["tools"]} >= {
            "timeline_retrieval", "risk_assessment", "medication_check", "deliverable_match"}

        # 乱序录入：先录 12-24，再录 12-10；API 应按 event_date 排序
        r = c.post("/api/v1/patients/P080/events", headers=_h(), json={
            "text": "2026-12-24复查：血压128/82，无头晕，停用阿司匹林"})
        assert r.status_code == 200, r.text
        assert r.json()["event"]["event_date"] == "2026-12-24"
        r = c.post("/api/v1/patients/P080/events", headers=_h(), json={
            "text": "2026-12-10 血压150/95，头晕，开始服用氨氯地平"})
        assert r.status_code == 200, r.text
        assert r.json()["timeline_events"] == 2

        # 其他患者角色越权：403
        h_p81 = _h("patient", "P081")
        assert c.get("/api/v1/patients/P080/timeline", headers=h_p81).status_code == 403
        assert c.post("/api/v1/patients/P080/events", headers=h_p81,
                      json={"text": "2026-12-26 咳嗽"}).status_code == 403
        assert c.get("/api/v1/patients/P080/documents/referral_letter",
                     headers=h_p81).status_code == 403

        # 本人患者可读自己的时间线
        h_p80 = _h("patient", "P080")
        tl = c.get("/api/v1/patients/P080/timeline", headers=h_p80)
        assert tl.status_code == 200, tl.text
        body = tl.json()
        assert [e["event_date"] for e in body["events"]] == ["2026-12-10", "2026-12-24"]
        assert body["latest_vitals"]["血压"]["systolic"] == 128
        assert body["conflicts"]
        assert body["events"][0]["recorded_at"] > body["events"][1]["recorded_at"]  # 录入顺序与发生顺序相反
        assert "event_date" in body["note"]

        # 交付文档三种格式
        r = c.get("/api/v1/patients/P080/documents/referral_letter", params={"format": "docx"},
                  headers=h_p80)
        assert r.status_code == 200
        assert r.content[:2] == b"PK"
        assert "wordprocessingml" in r.headers["content-type"]
        r_html = c.get("/api/v1/patients/P080/documents/referral_letter", params={"format": "html"},
                       headers=_h())
        assert r_html.status_code == 200 and "2026-12-24" in r_html.text
        r_md = c.get("/api/v1/patients/P080/documents/followup_plan", params={"format": "md"},
                     headers=_h())
        assert r_md.status_code == 200 and "2026-12-10" in r_md.text
        assert c.get("/api/v1/patients/P080/documents/unknown_doc", headers=_h()).status_code == 404
        assert c.get("/api/v1/patients/P080/documents/referral_letter",
                     params={"format": "pdf"}, headers=_h()).status_code == 400

        # 删除事件
        ev_id = body["events"][0]["id"]
        assert c.delete(f"/api/v1/patients/P080/events/{ev_id}", headers=_h()).json()["removed"] == 1
        body2 = c.get("/api/v1/patients/P080/timeline", headers=_h()).json()
        assert body2["total"] == 1 and body2["events"][0]["event_date"] == "2026-12-24"


def test_api_chat_returns_workflow_trace_and_deliverable(tmp_path, monkeypatch):
    import app.main as main_mod
    from app.services import llm
    st, ss = _seed_store(tmp_path)
    monkeypatch.setattr(main_mod, "_store", st)
    monkeypatch.setattr(main_mod, "_sessions", ss)
    monkeypatch.setattr(main_mod, "_API_TOKEN", TOKEN)
    monkeypatch.setenv("MEDAGENT_API_TOKEN", TOKEN)
    monkeypatch.delenv("MEDAGENT_LLM_OFF", raising=False)
    monkeypatch.setattr(llm, "chat", lambda messages, **kw: _reply(
        "symptom", "已根据时间线整理，并准备好用药清单供预览和下载；请以医生核实为准。"))

    with TestClient(main_mod.app) as c:
        r = c.post("/api/v1/chat", headers=_h(), json={
            "question": "2026-12-24复查血压128/82，目前用氯吡格雷，帮我导出用药清单",
            "patient_id": "P080", "session_id": "api-s080"})
        assert r.status_code == 200, r.text
        data = r.json()
        assert data["composed_by"] == "model"
        assert data["timeline_used"] == 1
        assert data["deliverable"]["doc_type"] == "medication_list"
        names = [x["tool"] for x in data["workflow_trace"]]
        assert names[0] == "memory_extract" and names[-1] == "llm_synthesis"
        assert "deliverable_match" in names
        assert any(s["type"] == "patient_timeline" for s in data["sources"])
