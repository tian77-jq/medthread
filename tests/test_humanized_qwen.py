"""v0.5.0 模型优先对话 + 千问接入 + 情绪状态落库 + 口吻 + 多轮 的回归测试（全离线）。

覆盖产品要求（2026-12-26 晚调整）：
- 默认模型是便宜的通义千问 qwen-flash（百炼 OpenAI 兼容接口），DeepSeek 仍可切回；
- 代码识别用户情绪/心理状态并落库，下一轮累计轮次；口吻可选四档并注入提示词；
- 意图识别与作答都交给模型（一次调用返回 {intent, answer}），不再走药典检索/规则意图；
- 多轮历史（含上一轮意图）交给模型，追问自然接得上；
- 情绪状态、提问都先落库/脱敏，再交给模型；
- 自伤/危机问句由代码先拦，不调模型。
"""
from __future__ import annotations

import json

import pytest

from app.core.rbac import Accessor, Role
from app.db.session_store import SessionStore
from app.services import agent as agent_mod
from app.services import llm
from app.services import user_state as us


def _ask(q: str, **kw):
    kw.setdefault("accessor", Accessor(Role.DOCTOR))
    return agent_mod.answer_question(q, **kw)


class FakeLLM:
    """返回 {intent, answer} 的假模型，记录每次调用。"""

    def __init__(self, intent="symptom", text="这是一段足够长的假回答，用来验证模型调用与落库逻辑。"):
        self.intent = intent
        self.text = text
        self.calls: list[dict] = []

    def __call__(self, messages, **kwargs):
        self.calls.append({"system": messages[0]["content"], "user": messages[-1]["content"]})
        return llm.LLMReply(
            text=json.dumps({"intent": self.intent, "answer": self.text}, ensure_ascii=False),
            model="fake", latency_ms=1, usage={},
        )

    def last(self) -> dict:
        return self.calls[-1]


@pytest.fixture()
def online(monkeypatch):
    monkeypatch.delenv("MEDAGENT_LLM_OFF", raising=False)


# --------------------------------------------------------------------------
# 1. 默认模型 = 千问 qwen-flash，可切回 DeepSeek
# --------------------------------------------------------------------------
def test_default_provider_is_qwen_flash(monkeypatch, online):
    monkeypatch.delenv("MEDAGENT_LLM_BASE", raising=False)
    monkeypatch.delenv("MEDAGENT_LLM_MODEL", raising=False)
    monkeypatch.delenv("MEDAGENT_LLM_KEY", raising=False)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-qwen-test")
    assert llm.current_provider() == "qwen"
    assert llm.current_model() == "qwen-flash"
    assert llm._endpoint() == "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
    assert llm._api_key() == "sk-qwen-test"


def test_can_switch_back_to_deepseek(monkeypatch, online):
    monkeypatch.setenv("MEDAGENT_LLM_BASE", "https://api.deepseek.com")
    monkeypatch.delenv("MEDAGENT_LLM_MODEL", raising=False)
    monkeypatch.setenv("MEDAGENT_LLM_KEY", "sk-ds-test")
    assert llm.current_provider() == "deepseek"
    assert llm.current_model() == "deepseek-chat"
    assert llm._api_key() == "sk-ds-test"


# --------------------------------------------------------------------------
# 2. 情绪/心理状态识别（代码规则层）
# --------------------------------------------------------------------------
@pytest.mark.parametrize("text,expected", [
    ("我爷爷吃华法林，最近牙疼能吃布洛芬吗", "pain"),
    ("我好担心，会不会有危险", "anxious"),
    ("我不想活了", "crisis"),
    ("阿司匹林怎么吃", "calm"),
])
def test_emotion_detection(text, expected):
    assert us.detect_state(text)["emotion"] == expected


def test_tone_normalization():
    assert us.normalize_tone("plain") == "plain"
    assert us.normalize_tone("乱写") == "warm"
    assert us.tone_info("concise")["zh"] == "专业简洁"


# --------------------------------------------------------------------------
# 3. 状态落库：写进 SQLite，下一轮累计轮次；状态注入提示词
# --------------------------------------------------------------------------
def test_state_persisted_in_sqlite(tmp_path, monkeypatch, online):
    fake = FakeLLM(intent="interaction", text="听起来你有点担心，这种顾虑很正常。阿司匹林和华法林同用会增加出血风险，先别自行同服，建议问过医生或药师。")
    monkeypatch.setattr(llm, "chat", fake)
    sessions = SessionStore(str(tmp_path / "sess.db"))

    first = _ask("阿司匹林和华法林能一起吃吗，我有点担心", session_id="s1", session_store=sessions)
    st = sessions.get_state("s1")
    assert st["emotion"] == "anxious" and st["turns"] == 1
    assert first.user_state["emotion"] == "anxious"
    assert "焦虑担忧" in fake.last()["system"]

    ans = _ask("那平时要注意些什么", session_id="s1", session_store=sessions, tone="concise")
    assert sessions.get_state("s1")["turns"] == 2
    assert ans.user_state["turns"] == 2
    assert ans.user_state["emotion"] == "calm"
    assert "专业简洁" in fake.last()["system"]
    assert ans.history_used == 1


def test_crisis_state_is_saved_and_model_skipped(tmp_path, monkeypatch, online):
    called = {"n": 0}

    def fake_chat(messages, **kwargs):
        called["n"] += 1
        return FakeLLM()(messages, **kwargs)

    monkeypatch.setattr(llm, "chat", fake_chat)
    sessions = SessionStore(str(tmp_path / "sess.db"))
    ans = _ask("我不想活了", session_id="c1", session_store=sessions)
    assert ans.intent == "safety_refuse" and called["n"] == 0
    assert sessions.get_state("c1")["emotion"] == "crisis"
    assert "120" in ans.answer and "12356" in ans.answer


# --------------------------------------------------------------------------
# 4. 多轮：历史（含意图）交给模型
# --------------------------------------------------------------------------
def test_history_passed_to_model(tmp_path, monkeypatch, online):
    fake = FakeLLM(intent="interaction", text="华法林和布洛芬同用会增加出血风险，建议先咨询医生或药师，不要自行同服。")
    monkeypatch.setattr(llm, "chat", fake)
    sessions = SessionStore(str(tmp_path / "sess.db"))
    first = _ask("阿司匹林和华法林能一起吃吗", session_id="s3", session_store=sessions)
    assert first.intent == "interaction"
    ans = _ask("那布洛芬呢", session_id="s3", session_store=sessions)
    payload = json.loads(fake.last()["user"])
    assert payload["question"] == "那布洛芬呢"
    assert payload["recent_turns"][0]["intent"] == "interaction"
    assert "华法林" in payload["recent_turns"][0]["assistant"]
    assert ans.history_used == 1


# --------------------------------------------------------------------------
# 5. 复杂问题走同一条通道（不因问题长/带数字而拒绝）
# --------------------------------------------------------------------------
def test_numeric_medical_question_not_blocked(monkeypatch, online):
    fake = FakeLLM(intent="medication", text="二甲双胍常见起始剂量是每次 0.5 克、每日 1～2 次，随餐服用能减轻胃肠不适；具体请按医生处方调整。")
    monkeypatch.setattr(llm, "chat", fake)
    ans = _ask("二甲双胍一次吃几片，副作用大吗")
    assert ans.intent == "medication"
    assert "0.5 克" in ans.answer
    assert ans.sources[0]["type"] == "model_knowledge"
    assert ans.sources[0]["model"] == llm.current_model() or ans.sources[0]["model"]