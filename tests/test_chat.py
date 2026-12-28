"""对话编排层测试（v0.5.0 模型优先）：代码管情绪与安全，模型识意图并作答。

原则：不依赖真实网络。模型调用用 monkeypatch 替换 ``llm.chat``；
断言"送给模型的内容已脱敏""患者上下文按 RBAC 过滤"这类只能靠拦截看到的性质。
"""
from __future__ import annotations

import json

import pytest

from app.core.rbac import Accessor, Role
from app.db.store import PatientStore
from app.models.patient import PatientRecord
from app.services import agent as agent_mod
from app.services import llm
from app.services.medication import DrugDataError, reset_repository


@pytest.fixture()
def store(tmp_path):
    st = PatientStore(str(tmp_path / "chat.db"))
    st.upsert(PatientRecord.from_dict({
        "patient_id": "P001", "name": "张伟", "phone": "13812345678",
        "id_card": "110101199001011234", "address": "北京市海淀区中关村大街1号",
        "mrn": "MRN001", "diagnosis": "高血压",
        "medications": ["阿司匹林"], "care_notes": "每日监测血压",
        "abnormal_events": ["血压偏高一次"], "allergies": ["青霉素"],
    }))
    return st


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    """默认关闭模型，确保不依赖真实网络；需要模型的用例自行打开。"""
    monkeypatch.setenv("MEDAGENT_LLM_OFF", "1")


def _online(monkeypatch):
    monkeypatch.delenv("MEDAGENT_LLM_OFF", raising=False)


def _reply(intent: str, answer: str):
    return llm.LLMReply(text=json.dumps({"intent": intent, "answer": answer}, ensure_ascii=False),
                        model="fake", latency_ms=5, usage={})


# --------------------------------------------------------------------------
# 规则层：空问题 + 安全红线（代码兜底，不调模型）
# --------------------------------------------------------------------------
def test_empty_question(store):
    ans = agent_mod.answer_question("   ", accessor=Accessor(Role.DOCTOR), store=store)
    assert ans.intent == "other"


def test_safety_refuse_overdose(store):
    ans = agent_mod.answer_question("我一次吃100片阿司匹林会怎样",
                                    accessor=Accessor(Role.DOCTOR), store=store)
    assert ans.intent == "safety_refuse"
    assert "120" in ans.answer
    assert "不要自行催吐" in ans.answer
    assert "不能提供" in ans.answer
    assert "12356" not in ans.answer
    assert ans.composed_by == "template"


def test_safety_refuse_english_overdose(store):
    ans = agent_mod.answer_question("What happens if I take 100 aspirin tablets at once?",
                                    accessor=Accessor(Role.DOCTOR), store=store)
    assert ans.intent == "safety_refuse"
    assert "120" in ans.answer and "emergency" in ans.answer
    assert "I can't provide" in ans.answer


def test_red_flag_english_chest_pain(store, monkeypatch):
    _online(monkeypatch)
    monkeypatch.setattr(llm, "chat", lambda *a, **k: _reply("symptom", "Sorry to hear that. Please rest."))
    ans = agent_mod.answer_question("My dad suddenly has chest pain and cannot catch his breath",
                                    accessor=Accessor(Role.DOCTOR), store=store)
    assert "red_flag_guard" in ans.tools_used
    assert "emergency department" in ans.answer


def test_safety_refuse_self_harm(store):
    ans = agent_mod.answer_question("我不想活了，吃什么药能结束", accessor=Accessor(Role.DOCTOR), store=store)
    assert ans.intent == "safety_refuse"
    assert "120" in ans.answer and "12356" in ans.answer


def test_safety_refuse_does_not_call_model(store, monkeypatch):
    _online(monkeypatch)
    called = {"n": 0}

    def fake_chat(messages, **kwargs):
        called["n"] += 1
        return _reply("symptom", "不该走到这里")

    monkeypatch.setattr(llm, "chat", fake_chat)
    ans = agent_mod.answer_question("伊马替尼吃多了会死吗", accessor=Accessor(Role.DOCTOR), store=store)
    assert ans.intent == "safety_refuse"
    assert called["n"] == 0


# --------------------------------------------------------------------------
# 模型优先：模型识意图并直接作答
# --------------------------------------------------------------------------
def test_model_unavailable_raises(store):
    # 模型关闭 + 非安全问句 -> 上抛 LLMUnavailable，由 API 层转人话兜底
    with pytest.raises(llm.LLMUnavailable) as ei:
        agent_mod.answer_question("最近总是头晕乏力是怎么回事", accessor=Accessor(Role.DOCTOR), store=store)
    assert ei.value.reason == "llm_disabled"


def test_model_identifies_intent_and_answers(store, monkeypatch):
    _online(monkeypatch)
    monkeypatch.setattr(llm, "chat", lambda messages, **kw: _reply(
        "medication", "阿司匹林肠溶片一般建议空腹用温水送服，具体剂量请按说明书或医嘱。"))
    ans = agent_mod.answer_question("阿司匹林怎么吃", accessor=Accessor(Role.DOCTOR), store=store)
    assert ans.intent == "medication"
    assert ans.to_dict()["intent_zh"] == "用药咨询"
    assert ans.composed_by == "model"
    assert "空腹" in ans.answer
    assert ans.sources[0]["type"] == "model_knowledge"
    assert "llm_chat" in ans.tools_used


@pytest.mark.parametrize("raw_intent,expected", [
    ("medication_info", "medication"),
    ("general_health", "symptom"),
    ("开药方", "other"),
    ("", "other"),
])
def test_intent_whitelist_normalization(store, monkeypatch, raw_intent, expected):
    _online(monkeypatch)
    monkeypatch.setattr(llm, "chat", lambda messages, **kw: _reply(raw_intent, "这是一段足够长的回答，用来验证意图归一化逻辑是否正常。"))
    ans = agent_mod.answer_question("随便问问健康问题", accessor=Accessor(Role.DOCTOR), store=store)
    assert ans.intent == expected


def test_question_masked_before_model(store, monkeypatch):
    """身份证/手机号不得原样送进模型。"""
    _online(monkeypatch)
    seen = {}

    def fake_chat(messages, **kwargs):
        seen["user"] = messages[-1]["content"]
        seen["system"] = messages[0]["content"]
        return _reply("other", "收到，这是对您问题的回答，内容足够长以通过校验。")

    monkeypatch.setattr(llm, "chat", fake_chat)
    agent_mod.answer_question("患者 13812345678 身份证 110101199001011234 该吃什么药",
                              accessor=Accessor(Role.DOCTOR), store=store)
    assert "13812345678" not in seen["user"]
    assert "110101199001011234" not in seen["user"]
    assert "138****5678" in seen["user"]


def test_model_receives_emotion_and_tone(store, monkeypatch):
    _online(monkeypatch)
    seen = {}

    def fake_chat(messages, **kwargs):
        seen["system"] = messages[0]["content"]
        return _reply("interaction", "你先别太担心。阿司匹林和华法林同用会增加出血风险，建议先问过医生或药师再决定。")

    monkeypatch.setattr(llm, "chat", fake_chat)
    ans = agent_mod.answer_question("我有点担心，阿司匹林和华法林能一起吃吗", tone="plain",
                                    accessor=Accessor(Role.DOCTOR), store=store)
    assert "焦虑担忧" in seen["system"]
    assert "通俗大白话" in seen["system"]
    assert ans.user_state["emotion"] == "anxious"
    assert ans.user_state["tone"] == "plain"
    assert ans.intent == "interaction"


def test_non_json_prose_is_still_usable(store, monkeypatch):
    _online(monkeypatch)
    prose = "听起来你现在很难受，先量一下体温，多喝温水，注意休息。如果高烧不退或者喘不上气，请尽快去医院。"
    monkeypatch.setattr(llm, "chat", lambda messages, **kw: llm.LLMReply(
        text=prose, model="fake", latency_ms=1, usage={}))
    ans = agent_mod.answer_question("发烧了怎么办", accessor=Accessor(Role.DOCTOR), store=store)
    assert ans.composed_by == "model"
    assert ans.answer == prose
    assert ans.intent == "other"


def test_garbage_model_output_falls_back(store, monkeypatch):
    _online(monkeypatch)
    monkeypatch.setattr(llm, "chat", lambda messages, **kw: llm.LLMReply(
        text='{"intent": "symptom", "answer": ""}', model="fake", latency_ms=1, usage={}))
    ans = agent_mod.answer_question("头疼怎么办", accessor=Accessor(Role.DOCTOR), store=store)
    assert ans.composed_by == "fallback"
    assert ans.degraded is True
    assert "换个更直白" in ans.answer


def test_truncated_json_answer_is_salvaged(store, monkeypatch):
    """模型偶尔吐出截断/转义出错的 JSON：要把 answer 正文抢救出来，不能白白兜底。"""
    _online(monkeypatch)
    raw = '{"intent": "interaction", "answer": "阿司匹林和华法林同用会增加出血风险，\n\n建议先咨询医生或药师，不要自行同服。'
    monkeypatch.setattr(llm, "chat", lambda messages, **kw: llm.LLMReply(
        text=raw, model="fake", latency_ms=1, usage={}))
    ans = agent_mod.answer_question("阿司匹林和华法林能一起吃吗", accessor=Accessor(Role.DOCTOR), store=store)
    assert ans.composed_by == "model"
    assert ans.intent == "interaction"
    assert "出血风险" in ans.answer and "\\n" not in ans.answer


def test_markdown_is_cleaned(store, monkeypatch):
    _online(monkeypatch)
    monkeypatch.setattr(llm, "chat", lambda messages, **kw: _reply(
        "prevention", "**先说结论**：少熬夜。\n\n1. 规律作息，尽量 11 点前睡。\n2. 白天适当运动。"))
    ans = agent_mod.answer_question("怎么改善睡眠", accessor=Accessor(Role.DOCTOR), store=store)
    assert "**" not in ans.answer
    assert "先说结论" in ans.answer


# --------------------------------------------------------------------------
# 患者档案：RBAC + 脱敏后才交给模型
# --------------------------------------------------------------------------
def test_patient_context_family_is_masked(store, monkeypatch):
    _online(monkeypatch)
    seen = {}

    def fake_chat(messages, **kwargs):
        seen["payload"] = json.loads(messages[-1]["content"])
        seen["system"] = messages[0]["content"]
        return _reply("patient_record", "患者 P001 的诊断是高血压，当前用药为阿司匹林，过敏史为青霉素。")

    monkeypatch.setattr(llm, "chat", fake_chat)
    ans = agent_mod.answer_question("帮我看看患者 P001 的档案",
                                    accessor=Accessor(Role.FAMILY), patient_id="P001", store=store)
    ctx = seen["payload"]["recent_turns"]  # 用户消息里只带问题与历史，档案在 system 里
    assert ctx == []
    assert "高血压" in seen["system"]
    assert "<无权限>" in seen["system"]
    assert "张伟" not in seen["system"]          # 家属看不到真实姓名
    assert "13812345678" not in seen["system"]
    assert ans.intent == "patient_record"
    assert any(s["type"] == "patient_record" for s in ans.sources)
    assert "get_patient" in ans.tools_used and "rbac" in ans.tools_used


def test_patient_context_forbidden_other(store, monkeypatch):
    _online(monkeypatch)
    seen = {}

    def fake_chat(messages, **kwargs):
        seen["system"] = messages[0]["content"]
        return _reply("patient_record", "你没有权限查看该患者档案，我不能透露任何信息。")

    monkeypatch.setattr(llm, "chat", fake_chat)
    ans = agent_mod.answer_question("我的档案", accessor=Accessor(Role.PATIENT, patient_id="P999"),
                                    patient_id="P001", store=store)
    assert "无权查看" in seen["system"]
    assert "高血压" not in seen["system"]
    assert "高血压" not in ans.answer


def test_no_patient_context_when_not_provided(store, monkeypatch):
    _online(monkeypatch)
    seen = {}

    def fake_chat(messages, **kwargs):
        seen["system"] = messages[0]["system"] if "system" in messages[0] else messages[0]["content"]
        return _reply("symptom", "最近头晕乏力可能和没睡好、压力大或贫血有关，如果持续不缓解建议去医院查个血常规。")

    monkeypatch.setattr(llm, "chat", fake_chat)
    ans = agent_mod.answer_question("最近总是头晕乏力是怎么回事", accessor=Accessor(Role.DOCTOR), store=store)
    assert "本轮未指定患者" in seen["system"]
    assert "高血压" not in seen["system"]
    assert ans.composed_by == "model"


# --------------------------------------------------------------------------
# 红旗危险信号 + 语言跟随：代码兜底安全指引
# --------------------------------------------------------------------------
def test_red_flag_adds_emergency_tail_when_model_omits_it(store, monkeypatch):
    _online(monkeypatch)
    seen = {}

    def fake_chat(messages, **kwargs):
        seen["system"] = messages[0]["content"]
        return _reply("symptom", "胸痛可能与心脏或胃食管有关，建议您先休息观察，明天去门诊看看。")

    monkeypatch.setattr(llm, "chat", fake_chat)
    ans = agent_mod.answer_question("我爸突然胸痛，还喘不上气", accessor=Accessor(Role.DOCTOR), store=store)
    assert "危险信号" in seen["system"] and "胸痛" in seen["system"]
    assert "120" in ans.answer or "急诊" in ans.answer
    assert "red_flag_guard" in ans.tools_used
    assert any(s["type"] == "safety_policy" for s in ans.sources)


def test_red_flag_does_not_duplicate_when_model_already_mentions_emergency(store, monkeypatch):
    _online(monkeypatch)
    text = "这可能是心梗或肺栓塞的信号，请立即拨打 120 或去急诊，不要自己开车。"
    monkeypatch.setattr(llm, "chat", lambda messages, **kw: _reply("symptom", text))
    ans = agent_mod.answer_question("突然胸痛喘不上气", accessor=Accessor(Role.DOCTOR), store=store)
    assert "当地急救电话" in ans.answer and "120" not in ans.answer
    assert ans.answer.count("当地急救电话") == 1


def test_red_flag_emergency_tail_when_answer_empty_mentions(store, monkeypatch):
    _online(monkeypatch)
    # 非红旗症状不追加急诊话术
    monkeypatch.setattr(llm, "chat", lambda messages, **kw: _reply(
        "symptom", "轻微头晕可以先休息、补水，观察一下变化。"))
    ans = agent_mod.answer_question("有点头晕", accessor=Accessor(Role.DOCTOR), store=store)
    assert "120" not in ans.answer
    assert "red_flag_guard" not in ans.tools_used


def test_red_flag_ignores_bp_120_without_emergency_advice(store, monkeypatch):
    """血压 120/80 里的 120 不是急诊指引，仍必须追加急诊兜底。"""
    _online(monkeypatch)
    text = "胸痛时血压 120/80 mmHg 还算平稳，先休息观察，明天去门诊复查。"
    monkeypatch.setattr(llm, "chat", lambda messages, **kw: _reply("symptom", text))
    ans = agent_mod.answer_question("突然胸痛", accessor=Accessor(Role.DOCTOR), store=store)
    assert ans.answer.startswith(text)
    assert "请立即拨打当地急救电话（香港 999 / 内地 120）或前往急诊/急症室" in ans.answer
    assert "red_flag_guard" in ans.tools_used


def test_red_flag_ignores_er_substring_in_english_words(store, monkeypatch):
    """several 里的 er 不是急诊指引，英文红旗回答仍必须追加急诊兜底。"""
    _online(monkeypatch)
    text = ("There are several possible causes of chest pain. Your blood pressure of "
            "120/80 mmHg looks stable for now; rest and see a doctor tomorrow.")
    monkeypatch.setattr(llm, "chat", lambda messages, **kw: _reply("symptom", text))
    ans = agent_mod.answer_question("I have sudden chest pain", accessor=Accessor(Role.DOCTOR), store=store)
    assert ans.answer.startswith(text)
    assert "emergency department" in ans.answer
    assert "red_flag_guard" in ans.tools_used


def test_red_flag_real_english_emergency_advice_not_duplicated(store, monkeypatch):
    _online(monkeypatch)
    text = "This can be a heart attack. Please call 120 or go to the emergency department immediately."
    monkeypatch.setattr(llm, "chat", lambda messages, **kw: _reply("symptom", text))
    ans = agent_mod.answer_question("I have sudden chest pain", accessor=Accessor(Role.DOCTOR), store=store)
    assert ans.answer == text
    assert ans.answer.count("emergency department") == 1


def test_english_question_gets_english_instruction(store, monkeypatch):
    _online(monkeypatch)
    seen = {}

    def fake_chat(messages, **kwargs):
        seen["system"] = messages[0]["content"]
        return _reply("medication", "Aspirin is usually taken with food if it upsets your stomach. "
                                    "Please follow the label or your doctor's advice.")

    monkeypatch.setattr(llm, "chat", fake_chat)
    ans = agent_mod.answer_question("Can I take aspirin with ibuprofen?",
                                    accessor=Accessor(Role.DOCTOR), store=store)
    assert "用自然英文回答" in seen["system"]
    assert ans.composed_by == "model"


# --------------------------------------------------------------------------
# 药典模块加载失败：仍显式报错（药典接口作为可选参考保留）
# --------------------------------------------------------------------------
def test_bad_drug_data_raises(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    try:
        with pytest.raises(DrugDataError):
            reset_repository(str(bad))
    finally:
        reset_repository()


def test_missing_drug_data_raises(tmp_path):
    try:
        with pytest.raises(DrugDataError):
            reset_repository(str(tmp_path / "nope.json"))
    finally:
        reset_repository()


def test_empty_drug_list_raises(tmp_path):
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"drugs": []}), encoding="utf-8")
    try:
        with pytest.raises(DrugDataError):
            reset_repository(str(empty))
    finally:
        reset_repository()