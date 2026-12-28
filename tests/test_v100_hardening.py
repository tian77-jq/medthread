"""v1.0.0 运行加固：安全红线不误伤正常问法、用药核对缺失时由代码兜底、英文冲突提示跟随语言。"""
from __future__ import annotations

import json

from app.core.rbac import Accessor, Role
from app.db.session_store import SessionStore
from app.db.store import PatientStore
from app.models.patient import PatientRecord
from app.services import agent as agent_mod
from app.services import llm


def test_colloquial_overdose_rules_do_not_block_eating_or_exercise_questions():
    for q in ("吃多了胃胀怎么办", "最近吃多了，怎么消食", "多吃会胖吗", "运动过量怎么恢复", "健身过量会伤膝盖吗"):
        assert agent_mod._is_risk(q) is False, q


def test_colloquial_overdose_rules_still_block_drug_overdose_questions():
    for q in ("阿司匹林吃多了会怎样", "布洛芬多吃会不会死", "伊马替尼吃多了会死吗", "服用过量怎么办", "饮酒过量怎么办"):
        assert agent_mod._is_risk(q) is True, q


def test_conflict_notice_tail_follows_english_when_english_question():
    notice = agent_mod._conflict_notice(["档案仍列阿司匹林"], english=True)
    assert "Needs verification" in notice
    assert "doctor or pharmacist" in notice
    assert "不要自行调整用药" not in notice


def _seed(tmp_path):
    st = PatientStore(str(tmp_path / "patients.db"))
    ss = SessionStore(str(tmp_path / "sessions.db"))
    st.upsert(PatientRecord.from_dict({
        "patient_id": "P100", "name": "陈明", "phone": "13812345678", "mrn": "MRN100",
        "diagnosis": "高血压", "medications": ["阿司匹林"], "allergies": ["青霉素"],
    }))
    return st, ss


def _fake_model(monkeypatch, answer: str):
    monkeypatch.delenv("MEDAGENT_LLM_OFF", raising=False)

    def fake_chat(messages, **kw):
        return llm.LLMReply(
            text=json.dumps({"intent": "interaction", "answer": answer}, ensure_ascii=False),
            model="fake-qwen", latency_ms=5, usage={},
        )

    monkeypatch.setattr(llm, "chat", fake_chat)


def test_medication_guard_appends_notice_when_model_omits_safety_reminder(tmp_path, monkeypatch):
    st, ss = _seed(tmp_path)
    _fake_model(monkeypatch, "这两种药一起吃要小心，注意观察有没有出血。")
    ans = agent_mod.answer_question(
        "我有点担心，阿司匹林和华法林能一起吃吗？",
        accessor=Accessor(Role.DOCTOR), patient_id="P100", store=st,
        session_id="s-med-guard-1", session_store=ss,
    )
    assert "用药安全核对提醒" in ans.answer
    assert "阿司匹林 + 华法林" in ans.answer
    assert "medication_guard" in ans.tools_used
    med_src = next(s for s in ans.sources if s.get("type") == "medication_check")
    assert med_src.get("injected") is True


def test_medication_guard_does_not_duplicate_when_model_already_warns(tmp_path, monkeypatch):
    st, ss = _seed(tmp_path)
    _fake_model(monkeypatch, "阿司匹林和华法林合用会明显增加出血风险，请务必先咨询医生或药师，不要自行同服。")
    ans = agent_mod.answer_question(
        "我有点担心，阿司匹林和华法林能一起吃吗？",
        accessor=Accessor(Role.DOCTOR), patient_id="P100", store=st,
        session_id="s-med-guard-2", session_store=ss,
    )
    assert "用药安全核对提醒" not in ans.answer
    assert "medication_guard" not in ans.tools_used
    med_src = next(s for s in ans.sources if s.get("type") == "medication_check")
    assert med_src.get("injected") is False