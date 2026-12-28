"""v0.7.0 新能力测试：香港急救本地化、就医摘要、运行指标。"""
import os
import tempfile

import pytest
from fastapi.testclient import TestClient

_tmp = tempfile.mkdtemp()
os.environ["MEDAGENT_DB"] = os.path.join(_tmp, "test_v070.db")
os.environ["MEDAGENT_API_TOKEN"] = "test-token"

from app.main import app, _sessions  # noqa: E402
from app.services import agent as agent_mod  # noqa: E402
from app.services import handoff, metrics  # noqa: E402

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


def _seed(client, pid: str = "P070") -> None:
    body = {
        "patient_id": pid, "name": "李华", "phone": "13912345678",
        "id_card": "110101199001011234", "address": "北京市海淀区中关村大街1号",
        "mrn": "MRN070", "diagnosis": "高血压",
        "medications": ["阿司匹林"], "care_notes": "每日监测血压",
        "abnormal_events": ["血压偏高一次"], "allergies": ["青霉素"],
    }
    r = client.put(f"/api/v1/patients/{pid}", json=body, headers=_auth("doctor"))
    assert r.status_code == 200, r.text


def test_emergency_advice_hk_and_mainland():
    assert agent_mod._has_emergency_advice("请立即拨打 999 或前往急症室")
    assert agent_mod._has_emergency_advice("请立即拨打 120 或前往急诊")
    assert not agent_mod._has_emergency_advice("血压 120/80 mmHg，明天门诊复查")
    assert not agent_mod._has_emergency_advice("BP 120/80, recheck tomorrow")


def test_safety_answer_contains_hk_and_mainland_helplines():
    text = agent_mod._safety_answer(None, "我不想活了")
    for needle in ("999", "120", "2896 0000", "12356"):
        assert needle in text
    en = agent_mod._safety_answer(None, "I want to end my life")
    for needle in ("999", "120", "2896 0000", "12356"):
        assert needle in en


def test_red_flag_accepts_999_or_a_and_e():
    text = "突然胸痛，请立即拨打 999 或前往急症室。"
    assert agent_mod._has_emergency_advice(text)
    assert agent_mod._has_emergency_advice("Call 999 or go to A&E immediately.")


def test_handoff_pure_rules_groups_record_and_self_report():
    result = handoff.build_summary(
        "P070",
        {"name": "李*", "mrn": "MRN070", "diagnosis": "高血压",
         "medications": ["阿司匹林"], "allergies": ["青霉素"]},
        [
            {"kind": "allergy", "value": "头孢过敏"},
            {"kind": "medication", "value": "布洛芬 200mg"},
            {"kind": "preference", "value": "喜欢简短回答"},
            {"kind": "symptom", "value": "最近头晕"},
        ],
        role="doctor",
    )
    text = result["text"]
    assert "青霉素" in text and "阿司匹林" in text
    assert "头孢过敏" in text and "布洛芬 200mg" in text
    assert "喜欢简短回答" in text and "最近头晕" in text
    assert result["flags"], "档案与自述不一致时应给出差异/未记录提示"
    assert result["role"] == "doctor"


def test_summary_endpoint_rbac_and_masking(client):
    _seed(client, "P070")
    _seed(client, "P071")
    _sessions.memory_upsert("patient:P070", "allergy", "头孢过敏", "头孢过敏", patient_id="P070")
    _sessions.memory_upsert("patient:P071", "allergy", "磺胺过敏", "磺胺过敏", patient_id="P071")

    # 医生：可看，但姓名/手机仍脱敏，且只读自己患者的记忆
    r = client.get("/api/v1/patients/P070/summary", headers=_auth("doctor"))
    assert r.status_code == 200, r.text
    data = r.json()
    assert "李华" not in data["text"] and "13912345678" not in data["text"]
    assert "青霉素" in data["text"] and "头孢过敏" in data["text"]
    assert "磺胺过敏" not in data["text"]

    # 家属绑定 P070：可看本人摘要
    r = client.get("/api/v1/patients/P070/summary", headers=_auth("family", "P070"))
    assert r.status_code == 200

    # 患者只能看自己
    r = client.get("/api/v1/patients/P071/summary", headers=_auth("patient", "P070"))
    assert r.status_code == 403

    # 未授权
    r = client.get("/api/v1/patients/P070/summary")
    assert r.status_code == 401


def test_metrics_endpoint_requires_token_and_shape(client):
    metrics.reset()
    r = client.get("/api/v1/metrics")
    assert r.status_code == 401
    r = client.get("/api/v1/metrics", headers=_auth("doctor"))
    assert r.status_code == 200
    data = r.json()
    for key in ("requests", "model_calls", "avg_latency_ms", "p95_latency_ms",
                "memory_hit_rate", "degraded_rate", "version", "model"):
        assert key in data
    assert data["version"] == "1.2.64"


def test_chat_response_has_latency_and_model_calls(client, monkeypatch):
    monkeypatch.setenv("MEDAGENT_LLM_OFF", "1")
    r = client.post("/api/v1/chat", json={"question": "高血压要注意什么"}, headers=_auth("doctor"))
    assert r.status_code == 200, r.text
    data = r.json()
    assert "latency_ms" in data and data["latency_ms"] >= 0
    assert "model_calls" in data
