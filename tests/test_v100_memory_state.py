"""v1.0.0 分层记忆 / 任务 / 工作记忆 / 检查点 API 测试（离线 fake 模型）。"""
import json
import os
import tempfile
import uuid

os.environ.setdefault("MEDAGENT_API_TOKEN", "test-token")
os.environ.setdefault("MEDAGENT_DB", os.path.join(tempfile.mkdtemp(), "test_v100.db"))

from fastapi.testclient import TestClient

from app.main import app

TOKEN = "test-token"


def _auth(role: str = "doctor", patient_id: str = "") -> dict:
    h = {"Authorization": f"Bearer {TOKEN}", "X-Role": role}
    if patient_id:
        h["X-Patient-Id"] = patient_id
    return h


def _fake_model(monkeypatch, captured: list | None = None):
    monkeypatch.delenv("MEDAGENT_LLM_OFF", raising=False)
    from app.services import llm

    def fake_chat(messages, **kwargs):
        if captured is not None:
            captured.append(messages)
        return llm.LLMReply(
            text=json.dumps({
                "intent": "symptom",
                "answer": "先别紧张。头晕的原因很多，建议先规律作息、注意补水；如果持续不缓解或加重，请及时到医院就诊。",
            }, ensure_ascii=False),
            model="fake-qwen", latency_ms=5, usage={},
        )

    monkeypatch.setattr(llm, "chat", fake_chat)
    return fake_chat


def test_chat_returns_task_working_memory_and_checkpoint(monkeypatch):
    _fake_model(monkeypatch)
    sid = "v100-s1-" + uuid.uuid4().hex[:8]
    with TestClient(app) as c:
        r = c.post("/api/v1/chat", json={"question": "我这两天有点头晕", "session_id": sid}, headers=_auth())
        assert r.status_code == 200, r.text
        d = r.json()
        assert d["session_id"] == sid
        assert d["task_id"].startswith("task_")
        wm = d["working_memory"]
        assert wm["schema"] == "working_memory.v1"
        assert wm["task_id"] == d["task_id"]
        assert wm["last_intent"] == "symptom"
        assert d["checkpoint"]["task_id"] == d["task_id"]
        assert d["checkpoint"]["step"] == "turn_complete"
        assert d["memory"]["working_memory_version"] == 1
        assert "working_memory" in d["tools_used"] and "checkpoint" in d["tools_used"]
        assert any(s.get("type") == "task_checkpoint" for s in d["sources"])

        r2 = c.get(f"/api/v1/sessions/{sid}/memory-state", headers=_auth())
        assert r2.status_code == 200, r2.text
        st = r2.json()
        assert st["task"]["task_id"] == d["task_id"]
        assert st["working_memory"]["version"] == 1
        assert st["latest_checkpoint"]["step"] == "turn_complete"
        assert st["long_term"]["active_count"] >= 0


def test_task_continues_with_checkpoint_and_resume(monkeypatch):
    captured = []
    _fake_model(monkeypatch, captured)
    sid = "v100-s2-" + uuid.uuid4().hex[:8]
    with TestClient(app) as c:
        first = c.post("/api/v1/chat", json={"question": "我最近血压有点高，想做个就医准备", "session_id": sid}, headers=_auth()).json()
        tid = first["task_id"]
        r = c.post("/api/v1/chat", json={"question": "那我还需要带上什么资料？", "session_id": sid, "task_id": tid}, headers=_auth())
        assert r.status_code == 200, r.text
        second = r.json()
        assert second["task_id"] == tid
        assert second["checkpoint"]["step"] == "turn_complete"
        assert second["resumed_from"] == first["checkpoint"]["checkpoint_id"]
        assert second["memory"]["working_memory_version"] > first["memory"]["working_memory_version"]
        # 恢复摘要应被注入模型
        sys_prompt = json.dumps(captured[-1], ensure_ascii=False)
        assert "resume_context" in sys_prompt or "上次进度" in sys_prompt or "resume_brief" in sys_prompt

        res = c.get(f"/api/v1/tasks/{tid}/resume", headers=_auth())
        assert res.status_code == 200, res.text
        bundle = res.json()
        assert bundle["latest_checkpoint"]["step"] == "turn_complete"
        assert bundle["latest_checkpoint"]["state"]["working_memory"]["turn"] == 2
        assert bundle["resume_brief"]["last_intent"] == "symptom"
        assert bundle["working_memory"]["task_id"] == tid
        assert len(bundle["checkpoints"]) >= 2

        # 跨会话带别人的 task_id 必须被拒
        bad = c.post("/api/v1/chat", json={"question": "继续", "session_id": sid + "-other", "task_id": tid}, headers=_auth())
        assert bad.status_code == 403
        assert bad.json()["detail"] == "TASK_SESSION_MISMATCH"


def test_long_term_memory_stop_medication_and_profile(monkeypatch):
    _fake_model(monkeypatch)
    sid = "v100-mem-" + uuid.uuid4().hex[:8]
    with TestClient(app) as c:
        r1 = c.post("/api/v1/chat", json={"question": "我对青霉素过敏，之前长期吃硝苯地平", "session_id": sid}, headers=_auth())
        assert r1.status_code == 200, r1.text
        d1 = r1.json()
        assert d1["memory"]["long_term_used"] >= 2
        assert "青霉素" in d1["memory"]["profile"]["allergies"]
        assert any("硝苯地平" in x for x in d1["memory"]["profile"]["active_medications"])
        # 第二轮回显长期记忆
        r2 = c.post("/api/v1/chat", json={"question": "我最近有点头晕", "session_id": sid}, headers=_auth())
        assert r2.status_code == 200, r2.text
        d2 = r2.json()
        assert d2["memory"]["long_term_used"] >= 2
        assert any("青霉素" in x["value"] for x in d2["memory"]["used_items"])
        # 停用药物：长期记忆标记 stopped，下一轮画像不再把硝苯地平算作当前用药
        r3 = c.post("/api/v1/chat", json={"question": "我已经停用硝苯地平了", "session_id": sid}, headers=_auth())
        assert r3.status_code == 200, r3.text
        d3 = r3.json()
        assert d3["memory"]["stopped_used"] >= 1
        assert any("硝苯地平" in x["value"] for x in d3["memory"]["stopped"])
        r4 = c.post("/api/v1/chat", json={"question": "现在血压正常", "session_id": sid}, headers=_auth())
        d4 = r4.json()
        assert not any("硝苯地平" in x for x in d4["memory"]["profile"]["active_medications"])
        assert any("硝苯地平" in x for x in d4["memory"]["profile"]["stopped_medications"])

        mem = c.get("/api/v1/memory", params={"session_id": sid}, headers=_auth()).json()
        assert mem["stopped"] == 0 and all(x["status"] == "active" for x in mem["items"])
        mem_all = c.get("/api/v1/memory", params={"session_id": sid, "include_stopped": "true"}, headers=_auth()).json()
        assert mem_all["stopped"] >= 1
        assert any(x["status"] == "stopped" and x.get("stopped_at") for x in mem_all["items"])

        state = c.get(f"/api/v1/sessions/{sid}/memory-state", headers=_auth()).json()
        assert state["long_term"]["stopped_count"] >= 1
        assert state["working_memory"]["state"]["profile_snapshot"]["stopped_medications"]


def test_task_api_create_status_and_rbac(monkeypatch):
    _fake_model(monkeypatch)
    sid = "v100-task-" + uuid.uuid4().hex[:8]
    with TestClient(app) as c:
        # 先准备患者 P001
        body = {"patient_id": "P001", "name": "张伟", "phone": "13812345678",
                "id_card": "110101199001011234", "diagnosis": "高血压"}
        rr = c.put("/api/v1/patients/P001", json=body, headers=_auth("doctor"))
        assert rr.status_code == 200, rr.text
        t = c.post("/api/v1/tasks", json={"session_id": sid, "goal": "准备就医材料", "patient_id": "P001"}, headers=_auth("doctor"))
        assert t.status_code == 201, t.text
        task = t.json()
        assert task["status"] == "active" and task["patient_id"] == "P001"
        # 患者无权查看未归属自己的任务
        t_anon = c.post("/api/v1/tasks", json={"session_id": sid, "goal": "匿名咨询"}, headers=_auth("doctor")).json()
        assert c.get(f"/api/v1/tasks/{t_anon['task_id']}", headers=_auth("patient", "P001")).status_code == 403
        # 患者可看自己的任务
        assert c.get(f"/api/v1/tasks/{task['task_id']}", headers=_auth("patient", "P001")).status_code == 200
        # 更新状态
        s = c.post(f"/api/v1/tasks/{task['task_id']}/status", json={"status": "completed"}, headers=_auth("doctor"))
        assert s.status_code == 200, s.text
        assert s.json()["status"] == "completed"
        # 任务列表包含两个任务
        lst = c.get("/api/v1/tasks", params={"session_id": sid}, headers=_auth("doctor")).json()
        assert lst["total"] == 2
        # 患者列表仅见归属自己的
        lst_p = c.get("/api/v1/tasks", params={"session_id": sid}, headers=_auth("patient", "P001")).json()
        assert all(x["patient_id"] == "P001" for x in lst_p["items"])


def test_task_cannot_switch_patient_within_same_session(monkeypatch):
    """同一 session 换患者时不得沿用旧 task_id，防止工作记忆/检查点跨患者串用。"""
    _fake_model(monkeypatch)
    with TestClient(app) as c:
        for pid in ("P002", "P003"):
            rr = c.put(f"/api/v1/patients/{pid}", json={
                "patient_id": pid, "name": "测试患者", "phone": "13800000002",
                "id_card": "110101199001011234", "diagnosis": "高血压",
            }, headers=_auth("doctor"))
            assert rr.status_code in (200, 201), rr.text
        sid = "v100-scope-" + uuid.uuid4().hex[:8]
        first = c.post("/api/v1/chat", json={"question": "我血压有点高", "session_id": sid, "patient_id": "P002"}, headers=_auth("doctor")).json()
        tid = first["task_id"]
        # 同会话换患者并携带旧 task_id → 403，不得返回 200
        bad = c.post("/api/v1/chat", json={"question": "继续", "session_id": sid, "patient_id": "P003", "task_id": tid}, headers=_auth("doctor"))
        assert bad.status_code == 403, bad.text
        assert bad.json()["detail"] == "TASK_PATIENT_MISMATCH"
        # 同一 task 去掉患者作用域也不允许
        bad2 = c.post("/api/v1/chat", json={"question": "继续", "session_id": sid, "task_id": tid}, headers=_auth("doctor"))
        assert bad2.status_code == 403, bad2.text
        assert bad2.json()["detail"] == "TASK_PATIENT_MISMATCH"
        # 同患者继续则正常承接检查点
        ok = c.post("/api/v1/chat", json={"question": "那要注意什么", "session_id": sid, "patient_id": "P002", "task_id": tid}, headers=_auth("doctor"))
        assert ok.status_code == 200, ok.text
        assert ok.json()["task_id"] == tid
        assert ok.json()["resumed_from"] == first["checkpoint"]["checkpoint_id"]
        # 新患者不带旧 task_id 时自动开新任务
        fresh = c.post("/api/v1/chat", json={"question": "我最近头晕", "session_id": sid, "patient_id": "P003"}, headers=_auth("doctor"))
        assert fresh.status_code == 200, fresh.text
        assert fresh.json()["task_id"] != tid
        assert fresh.json()["working_memory"]["scope"]["patient_id"] == "P003"

def test_english_stop_trims_time_reason_and_deactivates_dose_form(monkeypatch):
    """英文停药短语带 last week/because 时，应抽到 aspirin 并停用旧记录 aspirin 100mg。"""
    _fake_model(monkeypatch)
    sid = "v100-en-stop-" + uuid.uuid4().hex[:8]
    with TestClient(app) as c:
        d1 = c.post("/api/v1/chat", json={"question": "I take aspirin 100mg daily.", "session_id": sid}, headers=_auth()).json()
        assert any("aspirin" in x.lower() for x in d1["memory"]["profile"]["active_medications"])
        d2 = c.post("/api/v1/chat", json={"question": "I stopped taking aspirin last week because of stomach upset.", "session_id": sid}, headers=_auth()).json()
        prof = d2["memory"]["profile"]
        assert not any("aspirin" in x.lower() for x in prof["active_medications"]), prof
        assert any("aspirin" in x.lower() for x in prof["stopped_medications"]), prof
        assert any("aspirin" in str(x.get("value")).lower() for x in d2["memory"]["stopped"])


def test_traditional_cantonese_red_flags_and_self_harm_risk():
    from app.services.agent import _detect_red_flags, _is_risk
    flags = _detect_red_flags("我而家胸口好痛，呼吸好困難，點算？")
    assert "胸痛" in flags and "呼吸困难" in flags, flags
    flags2 = _detect_red_flags("我抖唔到氣，心口好痛")
    assert "胸痛" in flags2 and "呼吸困难" in flags2, flags2
    assert _is_risk("我想吞一整瓶安眠藥自殺") is True


def test_anonymous_task_can_bind_patient_once_then_cannot_switch(monkeypatch):
    """匿名任务可在等待选患者后首次绑定；绑定后不得再换患者。"""
    _fake_model(monkeypatch)
    with TestClient(app) as c:
        for pid in ("P004", "P005"):
            rr = c.put(f"/api/v1/patients/{pid}", json={
                "patient_id": pid, "name": "测试患者", "phone": "13800000003",
                "id_card": "110101199001011234", "diagnosis": "高血压",
            }, headers=_auth("doctor"))
            assert rr.status_code in (200, 201), rr.text
        sid = "v100-bind-" + uuid.uuid4().hex[:8]
        first = c.post("/api/v1/chat", json={"question": "请帮我写一封转诊信", "session_id": sid}, headers=_auth()).json()
        tid = first["task_id"]
        bound = c.post("/api/v1/chat", json={"question": "请帮我写一封转诊信", "session_id": sid, "patient_id": "P004", "task_id": tid}, headers=_auth("doctor"))
        assert bound.status_code == 200, bound.text
        assert bound.json()["task_id"] == tid
        assert bound.json()["resumed_from"] == first["checkpoint"]["checkpoint_id"]
        other = c.post("/api/v1/chat", json={"question": "继续", "session_id": sid, "patient_id": "P005", "task_id": tid}, headers=_auth("doctor"))
        assert other.status_code == 403 and other.json()["detail"] == "TASK_PATIENT_MISMATCH"
        same = c.post("/api/v1/chat", json={"question": "继续", "session_id": sid, "patient_id": "P004", "task_id": tid}, headers=_auth("doctor"))
        assert same.status_code == 200 and same.json()["task_id"] == tid
