"""v0.9.0 新能力测试：多日期事件分段、更多中英文/相对日期、过敏交叉核对、文档导入。"""
from __future__ import annotations

import json
from datetime import date

from fastapi.testclient import TestClient

from app.db.session_store import SessionStore
from app.db.store import PatientStore
from app.models.patient import PatientRecord
from app.services import timeline, workflow

TOKEN = "v090-token"


def _seed_store(tmp_path) -> tuple[PatientStore, SessionStore]:
    st = PatientStore(str(tmp_path / "patients.db"))
    ss = SessionStore(str(tmp_path / "sessions.db"))
    st.upsert(PatientRecord.from_dict({
        "patient_id": "P090", "name": "陈明", "phone": "13812345678", "mrn": "MRN090",
        "diagnosis": "高血压", "medications": ["阿司匹林"], "allergies": ["青霉素"],
    }))
    st.upsert(PatientRecord.from_dict({
        "patient_id": "P091", "name": "王芳", "phone": "13912345678", "mrn": "MRN091",
    }))
    return st, ss


def _h(role: str = "doctor") -> dict:
    return {"Authorization": f"Bearer {TOKEN}", "X-Role": role}


# ---------------------------------------------------------------------------
# 1. 日期解析覆盖
# ---------------------------------------------------------------------------
def test_date_parsing_chinese_numeral_english_and_weekday():
    ref = date(2026, 12, 26)  # 周六
    assert timeline.parse_event_date("十二月十日血压150/95", reference_date=ref)[0] == "2026-12-10"
    assert timeline.parse_event_date("十二月二十四日复查", reference_date=ref)[0] == "2026-12-24"
    assert timeline.parse_event_date("Dec 10, 2026 BP 150/95", reference_date=ref) == ("2026-12-10", "explicit")
    assert timeline.parse_event_date("10 December 2026 review", reference_date=ref) == ("2026-12-10", "explicit")
    assert timeline.parse_event_date("上周三头晕", reference_date=ref) == ("2026-12-16", "relative")
    assert timeline.parse_event_date("本周三复查", reference_date=ref) == ("2026-12-23", "relative")
    assert timeline.parse_event_date("本周五复查", reference_date=ref) == ("2026-12-25", "relative")
    assert timeline.parse_event_date("上上周一住院", reference_date=ref) == ("2026-12-07", "relative")
    assert timeline.parse_event_date("昨晚胸闷", reference_date=ref) == ("2026-12-25", "relative")
    assert timeline.parse_event_date("本月初开始吃药", reference_date=ref) == ("2026-12-01", "relative")
    assert timeline.parse_event_date("月底复查", reference_date=ref) == ("2026-12-31", "relative")
    assert timeline.parse_event_date("2026/12/10 血压", reference_date=ref) == ("2026-12-10", "explicit")
    # 明确日期不应被相对表达覆盖（“十二月十日”里含“十日”但不是“10天前”）
    assert timeline.has_explicit_date("十二月十日血压150/95") is True
    assert timeline.has_explicit_date("昨晚胸闷") is True
    assert timeline.has_explicit_date("我最近有点头晕") is False


# ---------------------------------------------------------------------------
# 2. 多日期文本拆分为多条事件，各按发生日期入库
# ---------------------------------------------------------------------------
def test_extract_events_splits_multiple_dates_into_separate_events():
    text = ("患者有高血压，2026-12-10 血压150/95，头晕，开始服用氨氯地平；"
            "2026-12-24 复查：血压128/82，无头晕，停用阿司匹林")
    evs = timeline.extract_events(text, reference_date=date(2026, 12, 26))
    assert [e["event_date"] for e in evs] == ["2026-12-10", "2026-12-24"]
    first, second = evs
    assert first["facts"]["vitals"]["血压"]["systolic"] == 150
    assert "头晕" in first["facts"]["symptoms"]
    assert first["facts"]["medications"]["started"] == ["氨氯地平"]
    assert first["facts"]["conditions"] == ["高血压"]  # 首个日期前的背景不能被截掉
    assert second["facts"]["vitals"]["血压"]["systolic"] == 128
    assert "头晕" in second["facts"]["symptoms_resolved"]
    assert second["facts"]["medications"]["stopped"] == ["阿司匹林"]


def test_extract_events_relative_dates_and_single_event_compat():
    ref = date(2026, 12, 26)
    evs = timeline.extract_events("上周三血压150/95，昨天复查血压128/72，无头晕", reference_date=ref)
    assert [e["event_date"] for e in evs] == ["2026-12-16", "2026-12-25"]
    assert evs[1]["date_source"] == "relative"
    # 单日期文本仍只产生一条
    single = timeline.extract_events("2026-12-24 血压128/82", reference_date=ref)
    assert len(single) == 1 and single[0]["event_date"] == "2026-12-24"
    # 纯咨询问句不落事件
    assert timeline.extract_events("阿司匹林和华法林能一起吃吗", reference_date=ref) == []


def test_extract_events_without_dates_uses_reference_date():
    evs = timeline.extract_events("今天血压160/100，开始服用氨氯地平", reference_date=date(2026, 12, 20))
    assert len(evs) == 1
    assert evs[0]["event_date"] == "2026-12-20"
    assert evs[0]["date_source"] == "relative"


# ---------------------------------------------------------------------------
# 3. 症状缓解不再凭空出现
# ---------------------------------------------------------------------------
def test_resolved_symptom_without_prior_record_does_not_create_fake_resolution():
    events = [{"id": 1, "event_date": "2026-12-24", "recorded_at": 1.0, "event_type": "vitals",
               "title": "复查", "content": "血压128/82，无头晕",
               "facts": {"vitals": {"血压": {"systolic": 128, "diastolic": 82}},
                         "symptoms_resolved": ["头晕"]}}]
    tl = timeline.build_timeline(events, {})
    assert tl["symptom_state"]["changes"] == []
    assert tl["symptom_state"]["active"] == []


# ---------------------------------------------------------------------------
# 4. 过敏与当前用药的交叉核对（药典禁忌字段为证据）
# ---------------------------------------------------------------------------
def test_allergy_cross_check_uses_drug_contraindications_not_only_name_match():
    res = workflow._medication_check(["阿莫西林", "氨氯地平"], ["青霉素"])
    assert any("阿莫西林" in a and "交叉过敏" in a for a in res["alerts"])
    assert not any("氨氯地平" in a for a in res["alerts"])
    assert any(m["allergy"] == "青霉素" and m["drug"] == "阿莫西林" for m in res["allergy_matches"])
    # 名称完全匹配仍保留原有提示
    res2 = workflow._medication_check(["阿司匹林"], ["阿司匹林"])
    assert any("名称匹配" in a for a in res2["alerts"]) 
    # 无关过敏不误报
    res3 = workflow._medication_check(["氨氯地平"], ["青霉素"])
    assert res3["alerts"] == []


def test_allergy_cross_check_wording_survives_trailing_word():
    res = workflow._medication_check(["阿莫西林"], ["青霉素过敏"])
    assert any("阿莫西林" in a for a in res["alerts"])


def test_question_mentioned_drugs_are_checked_against_current_meds_and_allergies():
    mentioned = workflow._mentioned_drugs_in_question("我现在吃华法林，医生开了阿莫西林，能一起吃吗？")
    assert "华法林" in mentioned and "阿莫西林" in mentioned
    res = workflow._medication_check(["华法林"], ["青霉素"], mentioned)
    assert any("华法林 + 阿莫西林" in a for a in res["alerts"])
    assert any(m["drug"] == "阿莫西林" and m["kind"] == "class_or_contraindication"
               for m in res["allergy_matches"])
    assert any(c.get("from_question") for c in res["checks"])
    # 即使患者当前没有用药，问句里“阿司匹林 + 华法林”也会核对出严重相互作用
    res2 = workflow._medication_check([], [], workflow._mentioned_drugs_in_question("阿司匹林和华法林能一起吃吗"))
    assert any("阿司匹林 + 华法林" in a and "严重" in a for a in res2["alerts"])


def test_agent_appends_code_guaranteed_conflict_notice_when_model_omits_it(tmp_path, monkeypatch):
    from app.services import agent as agent_mod, llm
    st, ss = _seed_store(tmp_path)

    def fake_chat(messages, **kw):
        return llm.LLMReply(
            text=json.dumps({"intent": "report", "answer": "好的，已记录你今天停用了阿司匹林，现在服用氨氯地平，请按医嘱继续观察。"}, ensure_ascii=False),
            model="qwen-flash", latency_ms=10, usage={})
    monkeypatch.delenv("MEDAGENT_LLM_OFF", raising=False)
    monkeypatch.setattr(llm, "chat", fake_chat)
    ans = agent_mod.answer_question("今天停了阿司匹林，现在只吃氨氯地平",
                                    accessor=agent_mod.Accessor(agent_mod.Role.DOCTOR),
                                    patient_id="P090", store=st, session_id="s-conflict", session_store=ss)
    assert "需核实" in ans.answer and "阿司匹林" in ans.answer
    assert any(s.get("type") == "record_conflict" for s in ans.sources)
    assert "conflict_check" in ans.tools_used


# ---------------------------------------------------------------------------
# 5. 文档/多日记录导入 API：日期各自归档、相对日期按文档日期、幂等、RBAC
# ---------------------------------------------------------------------------
def test_import_events_api_and_rbac(tmp_path, monkeypatch):
    import app.main as main_mod
    st, ss = _seed_store(tmp_path)
    monkeypatch.setattr(main_mod, "_store", st)
    monkeypatch.setattr(main_mod, "_sessions", ss)
    monkeypatch.setattr(main_mod, "_API_TOKEN", TOKEN)
    monkeypatch.setenv("MEDAGENT_API_TOKEN", TOKEN)
    with TestClient(main_mod.app) as c:
        r = c.post("/api/v1/patients/P090/events/import", headers=_h(), json={
            "text": "昨晚血压158/96。今天复查血压132/84，开始服用氨氯地平。",
            "document_date": "2026-12-20", "source_ref": "出院小结 2026-12-20",
        })
        assert r.status_code == 200, r.text
        data = r.json()
        assert data["imported"] == 2 and data["new"] == 2
        assert [e["event_date"] for e in data["events"]] == ["2026-12-19", "2026-12-20"]
        # 重复导入幂等
        r2 = c.post("/api/v1/patients/P090/events/import", headers=_h(), json={
            "text": "昨晚血压158/96。今天复查血压132/84，开始服用氨氯地平。",
            "document_date": "2026-12-20", "source_ref": "出院小结 2026-12-20",
        })
        assert r2.status_code == 200 and r2.json()["new"] == 0
        tl = c.get("/api/v1/patients/P090/timeline", headers=_h()).json()
        assert tl["total"] == 2
        assert all(e["source_type"] == "document" for e in tl["events"])
        assert any("氨氯地平" in e["title"] for e in tl["events"])
        # 文档日期缺省时，未注明日期的事件按 document_date 归档
        r3 = c.post("/api/v1/patients/P090/events/import", headers=_h(), json={
            "text": "血压140/90，无不适", "document_date": "2026-12-22", "source_ref": "复诊记录",
        })
        assert r3.status_code == 200, r3.text
        assert r3.json()["events"][0]["event_date"] == "2026-12-22"
        assert r3.json()["events"][0]["date_source"] == "document"
        # 非法日期 400
        r4 = c.post("/api/v1/patients/P090/events/import", headers=_h(), json={
            "text": "血压140/90", "document_date": "2026/13/40",
        })
        assert r4.status_code == 400
        # 未绑定该患者的角色不能导入
        h_other = {"Authorization": f"Bearer {TOKEN}", "X-Role": "patient", "X-Patient-Id": "P091"}
        r5 = c.post("/api/v1/patients/P090/events/import", headers=h_other, json={
            "text": "血压140/90", "document_date": "2026-12-22",
        })
        assert r5.status_code == 403