"""API 层集成测试：验证隐私脱敏 + RBAC + 对话兜底在 HTTP 层真正生效。"""
import json
import os
import tempfile

import pytest
from fastapi.testclient import TestClient

# 用临时数据库，避免污染默认 var/medagent.db
_tmp = tempfile.mkdtemp()
os.environ["MEDAGENT_DB"] = os.path.join(_tmp, "test.db")
os.environ["MEDAGENT_API_TOKEN"] = "test-token"

from app.main import app  # noqa: E402

TOKEN = "test-token"


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


def _auth(role: str = "doctor", patient_id: str = "") -> dict:
    h = {"Authorization": f"Bearer {TOKEN}", "X-Role": role}
    if patient_id:
        h["X-Patient-Id"] = patient_id
    return h


def _seed(client, role="doctor"):
    body = {
        "patient_id": "P001", "name": "张伟", "phone": "13812345678",
        "id_card": "110101199001011234", "address": "北京市海淀区中关村大街1号",
        "mrn": "MRN001", "diagnosis": "高血压",
        "medications": ["阿司匹林"], "care_notes": "每日监测血压",
        "abnormal_events": ["血压偏高一次"], "allergies": ["青霉素"],
    }
    r = client.put("/api/v1/patients/P001", json=body, headers=_auth(role))
    assert r.status_code == 200, r.text


def test_health():
    with TestClient(app) as c:
        data = c.get("/health").json()
        assert data["status"] == "ok"
        assert data["version"] == "1.2.64"
        assert data["llm"]["mode"] == "model-first"


def test_requires_token(client):
    r = client.get("/api/v1/patients/P001")
    assert r.status_code == 401


def test_doctor_sees_masked_identity(client):
    _seed(client)
    r = client.get("/api/v1/patients/P001", headers=_auth("doctor"))
    assert r.status_code == 200
    p = r.json()["patient"]
    assert p["name"] == "张*"          # 医生可见但脱敏
    assert p["phone"] == "138****5678"  # 脱敏
    assert p["diagnosis"] == "高血压"    # 临床字段原文


def test_nurse_blocked_id_card(client):
    _seed(client)
    r = client.get("/api/v1/patients/P001", headers=_auth("nurse"))
    p = r.json()["patient"]
    assert p["id_card"] == "<无权限>"
    assert p["name"] == "张*"  # 护士可见姓名（脱敏后）


def test_family_blocked_identity(client):
    _seed(client)
    r = client.get("/api/v1/patients/P001", headers=_auth("family"))
    p = r.json()["patient"]
    assert p["name"] == "<无权限>"
    assert p["phone"] == "<无权限>"
    assert p["diagnosis"] == "高血压"  # 家属可见摘要


def test_patient_cannot_see_others(client):
    _seed(client)
    r = client.get("/api/v1/patients/P001", headers=_auth("patient", "P999"))
    assert r.status_code == 403


def test_patient_sees_own(client):
    _seed(client)
    r = client.get("/api/v1/patients/P001", headers=_auth("patient", "P001"))
    assert r.status_code == 200
    assert r.json()["patient"]["diagnosis"] == "高血压"


def test_patient_cannot_list_all(client):
    _seed(client)
    r = client.get("/api/v1/patients", headers=_auth("patient", "P001"))
    assert r.status_code == 403


def test_medication_query(client):
    # 药典接口作为可选参考保留，但对话已不依赖它
    r = client.get("/api/v1/medications/阿司匹林", headers=_auth())
    assert r.status_code == 200
    assert r.json()["name"] == "阿司匹林"


def test_medication_not_found(client):
    r = client.get("/api/v1/medications/不存在的药", headers=_auth())
    assert r.status_code == 404


def test_unknown_role(client):
    r = client.get("/api/v1/patients/P001", headers=_auth("hacker"))
    assert r.status_code == 400


def test_interaction_route_not_shadowed_by_name_param(client):
    # 回归：/medications/interaction 曾被 /medications/{name} 动态路由吞掉
    r = client.get(
        "/api/v1/medications/interaction",
        params={"a": "阿司匹林", "b": "阿莫西林"},
        headers=_auth(),
    )
    assert r.status_code == 200
    assert r.json()["pair"] == ["阿司匹林", "阿莫西林"]


# --------------------------------------------------------------------------
# 自然语言对话（HTTP 层）
# --------------------------------------------------------------------------
def test_chat_requires_token(client):
    r = client.post("/api/v1/chat", json={"question": "阿司匹林怎么吃"})
    assert r.status_code == 401


def test_chat_model_off_returns_friendly_fallback(client, monkeypatch):
    # 模型关闭 -> 不再把 503/错误码甩给用户，返回人话兜底（200）并标 model_unavailable
    monkeypatch.setenv("MEDAGENT_LLM_OFF", "1")
    r = client.post("/api/v1/chat", json={"question": "最近总是头晕乏力是怎么回事"}, headers=_auth())
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["model_unavailable"] is True
    assert data["composed_by"] == "fallback"
    assert "换个更直白" in data["answer"]
    assert "LLM_UNAVAILABLE" not in r.text
    assert data["user_state"]["tone"]


def test_chat_crisis_offline_still_answers(client, monkeypatch):
    # 模型关闭也不影响安全红线：自伤问句由代码兜底，200 返回共情与求助渠道
    monkeypatch.setenv("MEDAGENT_LLM_OFF", "1")
    r = client.post("/api/v1/chat", json={"question": "我不想活了", "session_id": "api-crisis"},
                    headers=_auth())
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["intent"] == "safety_refuse"
    assert "120" in data["answer"] and "12356" in data["answer"]
    assert data["user_state"]["emotion"] == "crisis"
    assert data.get("model_unavailable") is not True


def test_chat_model_path_returns_intent_and_state(client, monkeypatch):
    monkeypatch.delenv("MEDAGENT_LLM_OFF", raising=False)
    from app.services import llm

    def fake_chat(messages, **kwargs):
        return llm.LLMReply(
            text=json.dumps({"intent": "symptom",
                             "answer": "先是有点担心很正常。头晕乏力常见于没睡好、压力大或贫血，建议这两天规律作息，如果一直不缓解就去医院查个血常规。"},
                            ensure_ascii=False),
            model="qwen-flash", latency_ms=20, usage={},
        )

    monkeypatch.setattr(llm, "chat", fake_chat)
    r = client.post("/api/v1/chat", json={
        "question": "我有点担心，也有点害怕，阿司匹林和华法林能一起吃吗", "session_id": "api-s1", "tone": "plain",
    }, headers=_auth())
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["intent"] == "symptom"
    assert data["intent_zh"] == "症状与不适"
    assert data["composed_by"] == "model"
    assert data["user_state"]["emotion"] == "anxious"
    assert data["user_state"]["tone_zh"] == "通俗大白话"
    assert any(s["type"] == "model_knowledge" for s in data["sources"])
    assert data["request_id"]


def test_health_reports_dependencies(client):
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["drug_data"]["ok"] is True
    assert "configured" in data["llm"]

