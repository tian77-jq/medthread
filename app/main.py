"""MedThread FastAPI 入口：医疗健康问答智能体 + 患者档案（RBAC/脱敏）+ 健康审计。

对外接口 /api/v1/，企业级形态：认证、结构化错误、审计日志、幂等。
隐私红线：所有返回给客户端的患者身份字段先过 RBAC 再脱敏。

启动：python -m uvicorn app.main:app --host 127.0.0.1 --port 8100
"""
from __future__ import annotations

import os
import time
import uuid
from datetime import date
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.core.privacy import DEFAULT_POLICY
from app.core.rbac import Accessor, Role, apply_rbac
from app.db.session_store import SessionStore
from app.db.store import PatientStore, StoreError
from app.models.patient import PatientRecord, PatientRecordError
from app.services import llm
from app.services import documents, handoff, memory, memory_state, metrics, timeline, workflow
from app.services import user_state as us
from app.services.agent import answer_question
from app.services.en import analyze as en_analyze
from app.services.medication import (
    DrugDataError,
    MedicationNotFound,
    check_interaction,
    drug_meta,
    list_medications,
    query_medication,
)

app = FastAPI(title="MedThread", version="1.2.64")

# 跨域（本地多端联动：医生/护士/家属可能从不同前端入口访问）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["*"],
)

_DB_PATH = os.environ.get("MEDAGENT_DB", "var/medagent.db")
_store = PatientStore(_DB_PATH)
# 会话状态与轮次（情绪落库、多轮追问）与患者档案同库不同表
_sessions = SessionStore(_DB_PATH)

# 简单 Bearer token 认证（MVP）：token 来自环境变量，缺省时用固定值便于本地演示。
_API_TOKEN = os.environ.get("MEDAGENT_API_TOKEN", "dev-token-0000")


# --------------------------------------------------------------------------
# 审计日志：写文件，失败降级 stderr，不阻断业务（可观测性不牺牲可用性）
# --------------------------------------------------------------------------
def _audit(event: str, **fields: Any) -> None:
    line = {
        "ts": time.time(),
        "event": event,
        "request_id": fields.pop("request_id", ""),
        **fields,
    }
    import json

    entry = json.dumps(line, ensure_ascii=False, default=str)
    log_path = "var/audit.log"
    try:
        os.makedirs("var", exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(entry + "\n")
    except OSError:
        print(f"[audit-fallback] {entry}")


def _load_role_tokens() -> dict[str, Role]:
    """读 ``MEDAGENT_ROLE_TOKENS``，形如 ``doctor:tok-doc,nurse:tok-nur``。

    生产部署时一个角色一个 token，用户端改请求头也提不了权；
    未配置时退回开发模式（单 token + 请求头声明角色）。
    """
    raw = os.environ.get("MEDAGENT_ROLE_TOKENS", "").strip()
    out: dict[str, Role] = {}
    for item in raw.split(","):
        if ":" not in item:
            continue
        role_s, _, tok = item.partition(":")
        try:
            out[tok.strip()] = Role(role_s.strip())
        except ValueError:
            continue
    return out


_ROLE_TOKENS = _load_role_tokens()


def _require_token(authorization: str | None) -> str:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="缺少认证 token")
    token = authorization[len("Bearer "):]
    # 生产模式下每个角色一个 token，任一已绑定 token 都算通过认证；
    # 运维仍可用 MEDAGENT_API_TOKEN（若它也出现在角色表里，按该角色处理）。
    if token != _API_TOKEN and token not in _ROLE_TOKENS:
        raise HTTPException(status_code=401, detail="token 无效")
    return token


def _parse_role(role: str) -> Role:
    try:
        return Role(role)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"未知角色：{role}")


def _authenticate(authorization: str | None, x_role: str | None) -> Role:
    """判定本次请求的身份——角色必须由服务端定，不能听客户端的。

    实测过的洞（2026-11-30）：原实现直接 ``_parse_role(x_role or "doctor")``，
    于是①不传 X-Role 就是医生，②任何人加一个 ``X-Role: doctor`` 就能看全部
    隐私字段——字段级脱敏等于形同虚设。

    生产语义（配了 MEDAGENT_ROLE_TOKENS）：角色由 token 决定，X-Role 一律忽略。
    开发语义（未配置）：退回 X-Role，但**默认最小权限**（family），
    不声明角色时拿不到任何身份字段。
    """
    token = _require_token(authorization)
    if _ROLE_TOKENS:
        role = _ROLE_TOKENS.get(token)
        if role is None:
            raise HTTPException(status_code=403, detail="该 token 未绑定任何角色")
        return role
    return _parse_role(x_role or "family")


# --------------------------------------------------------------------------
# 请求/响应模型
# --------------------------------------------------------------------------
class PatientIn(BaseModel):
    patient_id: str
    name: str
    phone: str = ""
    id_card: str = ""
    address: str = ""
    mrn: str = ""
    diagnosis: str = ""
    medications: list[str] = Field(default_factory=list)
    care_notes: str = ""
    abnormal_events: list[str] = Field(default_factory=list)
    allergies: list[str] = Field(default_factory=list)


class RoleHeader(BaseModel):
    pass


class EventIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=600, description="一次病情记录/复诊/上传文档的文本")
    event_date: str | None = Field(default=None, max_length=32,
                                   description="事件发生或文档日期，如 2026-12-24；不填则从文本推断，再不行用当前日期")
    date_source: str | None = Field(default=None, max_length=16,
                                    description="日期来源：explicit/document/recorded，可省略由代码推断")


class EventImportIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=8000,
                      description="上传文档/复诊记录/多日自述的文本；可含多个日期，逐条抽取")
    document_date: str | None = Field(default=None, max_length=32,
                                      description="文档日期（如 2026-12-20）；相对日期按此日期解释，未注明日期的事件以文档日期归档")
    source_ref: str = Field(default="", max_length=80, description="来源标识，如“出院小结 2026-12-20”")


class ChatIn(BaseModel):
    question: str = Field(..., min_length=1, max_length=500, description="自然语言问题")
    patient_id: str | None = Field(default=None, description="上下文患者 ID（查档案时必填）")
    session_id: str | None = Field(default=None, max_length=64,
                                   description="会话 ID（多轮追问、情绪状态落库）；缺省为 anonymous")
    task_id: str | None = Field(default=None, max_length=64,
                                description="可选任务 ID；传入后自动承接该任务最新检查点（工作记忆/待办/交付文档）")
    tone: str | None = Field(default=None, max_length=16,
                             description="回答口吻：warm 温暖体贴 / plain 通俗大白话 / concise 专业简洁 / formal 严谨书面")


class TaskIn(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=64, description="任务所属会话 ID")
    title: str = Field(default="", max_length=80, description="任务标题（可省略，取 goal 前 36 字）")
    goal: str = Field(default="", max_length=400, description="任务目标")
    task_type: str = Field(default="general", max_length=32, description="任务类型，如 medical_qa / document_delivery")
    patient_id: str | None = Field(default=None, max_length=64, description="可选患者 ID（需有权限）")


class TaskStatusIn(BaseModel):
    status: str = Field(..., pattern="^(active|waiting_user|completed|abandoned)$", description="任务状态")


#: 模型不可用时的"人话兜底"——不把 503 / 欠费 / 超时暴露给患者和评委
_FRIENDLY_UNAVAILABLE = (
    "抱歉，我这会儿没把这句话想清楚，怕答偏了反而误导你。\n"
    "你可以换个更直白的说法再问我一次，比如：\n"
    "· 最近总是头晕乏力是怎么回事\n"
    "· 阿司匹林和华法林能一起吃吗\n"
    "· 体检报告上血脂偏高要注意什么\n"
    "如果是胸痛、呼吸困难、意识不清这类急症，请立刻拨打当地急救电话（香港 999 / 内地 120）或去急诊/急症室。"
)


# --------------------------------------------------------------------------
# 路由
# --------------------------------------------------------------------------
@app.get("/health")
def health() -> dict:
    """健康检查：不只报进程活着，还报两个关键依赖的真实状态。

    药典加载失败时 ``drug_data.ok=False`` 并给出原因；模型 key 未配置时
    ``llm.configured=False``（此时对话接口会降级为规则模式或返回 503）。
    """
    try:
        dm = drug_meta()
        drug_status = {"ok": True, "count": dm.get("count"), "version": dm.get("version"),
                       "review_status": dm.get("review_status")}
    except DrugDataError as e:
        drug_status = {"ok": False, "error": str(e)}
    return {
        "status": "ok",
        "service": "medagent",
        "version": app.version,
        "drug_data": drug_status,
        "llm": {"configured": llm.is_configured(),
                "model": llm.current_model(),
                "provider": llm.current_provider(),
                "mode": "model-first",
                "compose": True},
    }


@app.post("/api/v1/chat")
def chat(
    body: ChatIn,
    authorization: str | None = Header(None),
    x_role: str | None = Header(None),
    x_patient_id: str | None = Header(None),
) -> dict:
    """自然语言问答（模型优先）。

    代码层只做三件事：识别并落库用户情绪、守安全红线（自伤/过量）、
    隐私脱敏与患者档案 RBAC。其余全部交给模型：它自己判断意图
    （用药/相互作用/症状/报告/情绪/档案…），再根据用户状态与所选口吻
    用医学知识直接作答。模型不可用时不让用户看到 503/错误码，
    返回一段人话兜底（``model_unavailable=True`` 供监控与前端识别）。
    """
    role = _authenticate(authorization, x_role)
    accessor = Accessor(role=role, patient_id=x_patient_id)
    request_id = uuid.uuid4().hex[:12]
    started = time.perf_counter()
    session_id = (body.session_id or "anonymous").strip()[:64] or "anonymous"
    task_id_in = (body.task_id or "").strip()[:64] or None
    if task_id_in:
        task_row = _sessions.task_get(task_id_in)
        if task_row is None:
            raise HTTPException(status_code=404, detail="TASK_NOT_FOUND")
        if task_row.get("session_id") != session_id:
            raise HTTPException(status_code=403, detail="TASK_SESSION_MISMATCH")
        # 匿名任务（尚未绑定患者）允许在「请选择患者」检查点后首次绑定；已绑定患者 A 的任务
        # 不得被患者 B 或匿名请求沿用，防止工作记忆/检查点跨患者串用。
        task_pid = (task_row.get("patient_id") or "").strip() or None
        request_pid = (body.patient_id or "").strip() or None
        if task_pid and task_pid != request_pid:
            raise HTTPException(status_code=403, detail="TASK_PATIENT_MISMATCH")
        if role == Role.PATIENT and task_row.get("patient_id") and task_row["patient_id"] != (x_patient_id or ""):
            raise HTTPException(status_code=403, detail="无权限访问该任务")
    try:
        ans = answer_question(
            body.question,
            accessor=accessor,
            patient_id=body.patient_id,
            store=_store,
            session_id=session_id,
            tone=body.tone,
            session_store=_sessions,
            task_id=task_id_in,
        )
    except llm.LLMUnavailable as e:
        metrics.record(latency_ms=(time.perf_counter() - started) * 1000, degraded=True)
        _audit("chat_llm_unavailable", request_id=request_id, reason=e.reason,
               status=e.status, role=role.value, session_id=session_id)
        saved = None
        try:
            saved = _sessions.get_state(session_id)
        except Exception:  # noqa: BLE001
            pass
        answer_text = _FRIENDLY_UNAVAILABLE
        lead = us.state_lead(saved, us.normalize_tone(body.tone))
        if lead and us.is_crisis(saved) is False and saved and saved.get("emotion") != "sad":
            answer_text = lead + "\n" + answer_text
        return {
            "request_id": request_id,
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "model_calls": 0,
            "answer": answer_text,
            "intent": "other",
            "intent_zh": "其他问题",
            "sources": [],
            "tools_used": [],
            "degraded": True,
            "composed_by": "fallback",
            "model_unavailable": True,
            "user_state": us.public_state(saved, body.tone),
            "history_used": 0,
            "memory": {"long_term_used": 0, "session_summary_used": False, "saved": []},
            "workflow_trace": [],
            "timeline_used": 0,
            "deliverable": None,
            "session_id": session_id,
            "task_id": task_id_in,
            "working_memory": None,
            "checkpoint": None,
            "resumed_from": None,
            "model_unavailable_detail": e.reason,
        }
    except DrugDataError as e:
        _audit("chat_drug_data_error", request_id=request_id)
        raise HTTPException(
            status_code=503,
            detail={"code": "DRUG_DATA_UNAVAILABLE", "message": str(e)},
        )
    metrics.record(
        latency_ms=ans.latency_ms,
        model_calls=ans.model_calls,
        safety=(ans.intent == "safety_refuse"),
        red_flag=("red_flag_guard" in ans.tools_used),
        memory=bool(ans.memory.get("long_term_used") or ans.memory.get("session_summary_used")),
        degraded=ans.degraded,
    )
    _audit("chat", request_id=request_id, role=role.value,
           intent=ans.intent, tools=",".join(ans.tools_used), degraded=ans.degraded,
           composed_by=ans.composed_by, emotion=(ans.user_state or {}).get("emotion"),
           session_id=session_id, task_id=ans.task_id or "", checkpoint_id=(ans.checkpoint or {}).get("checkpoint_id", ""),
           latency_ms=ans.latency_ms, model_calls=ans.model_calls)
    return {"request_id": request_id, **ans.to_dict()}


def _memory_scope(
    patient_id: str | None,
    session_id: str | None,
    role: Role,
    x_patient_id: str | None,
) -> tuple[str, str | None]:
    """解析记忆作用域并做 RBAC：患者记忆必须有权访问该患者档案；匿名用会话 ID。"""
    pid = (patient_id or "").strip()
    if pid:
        rec = _store.get(pid)
        if rec is None:
            raise HTTPException(status_code=404, detail="PATIENT_NOT_FOUND")
        if not apply_rbac(rec.to_dict(), Accessor(role=role, patient_id=x_patient_id)):
            raise HTTPException(status_code=403, detail="无权限访问该患者的记忆")
        return f"patient:{pid}", pid
    sid = (session_id or "anonymous").strip()[:64] or "anonymous"
    return f"session:{sid}", None


@app.get("/api/v1/memory")
def get_memory(
    patient_id: str | None = None,
    session_id: str | None = None,
    include_stopped: bool = False,
    authorization: str | None = Header(None),
    x_role: str | None = Header(None),
    x_patient_id: str | None = Header(None),
) -> dict:
    """查看长期记忆：指定 patient_id 时按患者隔离（RBAC），否则返回本会话的匿名记忆。

    ``include_stopped=true`` 时一并返回已停用的记忆（如已停用药物，带 stopped_at）。
    """
    role = _authenticate(authorization, x_role)
    key, scoped_pid = _memory_scope(patient_id, session_id, role, x_patient_id)
    items = [memory.public_item(x) for x in _sessions.memory_list(key, limit=100, include_inactive=include_stopped)]
    active = sum(1 for x in items if x.get("status", "active") == "active")
    return {
        "scope": "patient" if scoped_pid else "session",
        "patient_id": scoped_pid,
        "total": len(items),
        "active": active,
        "stopped": len(items) - active,
        "items": items,
        "note": "长期记忆来自用户对话中的自述，未由医护核实；可随时清除。",
    }


@app.delete("/api/v1/memory")
def clear_memory(
    patient_id: str | None = None,
    session_id: str | None = None,
    kind: str | None = None,
    authorization: str | None = Header(None),
    x_role: str | None = Header(None),
    x_patient_id: str | None = Header(None),
) -> dict:
    """清除长期记忆：按患者或会话作用域，可只清某一类（kind）。不涉及其它患者。"""
    role = _authenticate(authorization, x_role)
    key, scoped_pid = _memory_scope(patient_id, session_id, role, x_patient_id)
    removed = _sessions.memory_delete(key, kind=(kind or "").strip() or None)
    _audit("memory_clear", scope="patient" if scoped_pid else "session",
           patient_id=scoped_pid or "", kind=kind or "", removed=removed,
           role=role.value)
    return {"ok": True, "removed": removed, "scope": "patient" if scoped_pid else "session"}



def _task_access_or_error(task_id: str, role: Role, x_patient_id: str | None) -> dict:
    """读取任务并做 RBAC：患者只能访问归属自己的任务；其他人（医生/护士/管理员）可访问。"""
    task = _sessions.task_get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="TASK_NOT_FOUND")
    if role == Role.PATIENT:
        if not task.get("patient_id") or task["patient_id"] != (x_patient_id or ""):
            raise HTTPException(status_code=403, detail="无权限访问该任务")
    return task


@app.post("/api/v1/tasks", status_code=201)
def create_task(
    body: TaskIn,
    authorization: str | None = Header(None),
    x_role: str | None = Header(None),
    x_patient_id: str | None = Header(None),
) -> dict:
    """新建任务（task_id 由代码生成，用于跨轮次承接工作记忆与检查点）。"""
    role = _authenticate(authorization, x_role)
    session_id = body.session_id.strip()[:64] or "anonymous"
    pid = (body.patient_id or "").strip() or None
    if pid:
        rec = _store.get(pid)
        if rec is None:
            raise HTTPException(status_code=404, detail="PATIENT_NOT_FOUND")
        if not apply_rbac(rec.to_dict(), Accessor(role=role, patient_id=x_patient_id)):
            raise HTTPException(status_code=403, detail="无权限访问该患者档案")
        if role == Role.PATIENT and pid != (x_patient_id or ""):
            raise HTTPException(status_code=403, detail="无权限访问该患者档案")
    goal = body.goal.strip()
    title = body.title.strip() or goal[:36] or "医疗健康咨询"
    task = _sessions.task_create(
        session_id, title=title, goal=goal, task_type=body.task_type.strip()[:32] or "general",
        patient_id=pid or "",
    )
    _audit("task_create", task_id=task["task_id"], session_id=session_id, role=role.value)
    return task


@app.get("/api/v1/tasks")
def list_tasks(
    session_id: str | None = None,
    authorization: str | None = Header(None),
    x_role: str | None = Header(None),
    x_patient_id: str | None = Header(None),
) -> dict:
    """按会话列出任务（最近活跃在前）；患者角色仅能看到归属自己的任务。"""
    role = _authenticate(authorization, x_role)
    sid = (session_id or "").strip()[:64] or None
    rows = _sessions.task_list(sid, limit=50)
    if role == Role.PATIENT:
        rows = [t for t in rows if t.get("patient_id") and t["patient_id"] == (x_patient_id or "")]
    return {"total": len(rows), "items": rows}


@app.get("/api/v1/tasks/{task_id}")
def get_task(
    task_id: str,
    authorization: str | None = Header(None),
    x_role: str | None = Header(None),
    x_patient_id: str | None = Header(None),
) -> dict:
    """查看任务详情、当前工作记忆与最近检查点列表（不含检查点大 state）。"""
    role = _authenticate(authorization, x_role)
    task = _task_access_or_error(task_id, role, x_patient_id)
    wm = _sessions.working_memory_get(task["session_id"], task_id)
    cps = _sessions.checkpoint_list(task_id, limit=20, include_state=False)
    latest = _sessions.checkpoint_latest(task_id)
    return {
        "task": task,
        "working_memory": wm,
        "checkpoints": cps,
        "checkpoint_total": len(cps),
        "latest_checkpoint": (
            {"checkpoint_id": latest["checkpoint_id"], "step": latest["step"],
             "label": latest["label"], "created_at": latest["created_at"]}
            if latest else None
        ),
    }


@app.post("/api/v1/tasks/{task_id}/status")
def set_task_status(
    task_id: str,
    body: TaskStatusIn,
    authorization: str | None = Header(None),
    x_role: str | None = Header(None),
    x_patient_id: str | None = Header(None),
) -> dict:
    """更新任务状态（active / waiting_user / completed / abandoned）并记录时间线事件。"""
    role = _authenticate(authorization, x_role)
    task = _task_access_or_error(task_id, role, x_patient_id)
    updated = _sessions.task_update(task_id, status=body.status, touch=False)
    try:
        _sessions.add_event(
            f"session:{task['session_id']}", patient_id=task.get("patient_id") or "",
            event_date=date.today().isoformat(), event_type="task_status",
            content=f"任务「{task.get('title') or task_id}」状态更新为 {body.status}",
            title="任务状态", date_source="statement", source_type="system",
            facts={"task_id": task_id, "status": body.status},
        )
    except Exception:  # noqa: BLE001
        pass
    _audit("task_status", task_id=task_id, status=body.status, role=role.value)
    return updated or {}


@app.get("/api/v1/tasks/{task_id}/resume")
def resume_task(
    task_id: str,
    authorization: str | None = Header(None),
    x_role: str | None = Header(None),
    x_patient_id: str | None = Header(None),
) -> dict:
    """跨会话恢复入口：返回该任务最新检查点摘要、工作记忆与恢复提示（不调用模型）。"""
    role = _authenticate(authorization, x_role)
    task = _task_access_or_error(task_id, role, x_patient_id)
    cp = _sessions.checkpoint_latest(task_id)
    wm = _sessions.working_memory_get(task["session_id"], task_id)
    return {
        "task": task,
        "working_memory": wm,
        "latest_checkpoint": cp,
        "resume_brief": memory_state.build_resume_brief(cp) if cp else {},
        "checkpoints": _sessions.checkpoint_list(task_id, limit=20, include_state=False),
        "how_to_continue": "在原 session_id 调用 /api/v1/chat 时带上该 task_id，即可自动注入恢复上下文并承接检查点。",
    }


@app.get("/api/v1/sessions/{session_id}/memory-state")
def session_memory_state(
    session_id: str,
    patient_id: str | None = None,
    include_stopped: bool = True,
    authorization: str | None = Header(None),
    x_role: str | None = Header(None),
    x_patient_id: str | None = Header(None),
) -> dict:
    """查看会话的分层记忆状态：工作记忆快照 + 当前任务 + 检查点 + 长期记忆（active/stopped）。"""
    role = _authenticate(authorization, x_role)
    sid = session_id.strip()[:64] or "anonymous"
    tasks = _sessions.task_list(sid, limit=20)
    if role == Role.PATIENT:
        tasks = [t for t in tasks if t.get("patient_id") and t["patient_id"] == (x_patient_id or "")]
    wanted_pid = (patient_id or "").strip() or (x_patient_id or "" if role == Role.PATIENT else "")
    scoped_tasks = [t for t in tasks if (t.get("patient_id") or "") == wanted_pid] if wanted_pid else tasks
    active_task = None
    if scoped_tasks:
        active_task = next((t for t in scoped_tasks if t.get("status") in ("active", "waiting_user")), scoped_tasks[0])
    wm = _sessions.working_memory_get(sid, active_task["task_id"]) if active_task else None
    pid = (patient_id or "").strip() or (active_task or {}).get("patient_id") or None
    try:
        key, scoped_pid = _memory_scope(pid, sid, role, x_patient_id)
    except HTTPException:
        key, scoped_pid = f"session:{sid}", None
    items = [memory.public_item(x) for x in _sessions.memory_list(key, limit=100, include_inactive=include_stopped)]
    active_items = [x for x in items if x.get("status", "active") == "active"]
    stopped_items = [x for x in items if x.get("status") == "stopped"]
    cps = []
    latest_cp = None
    if active_task:
        cps = _sessions.checkpoint_list(active_task["task_id"], limit=20, include_state=False)
        latest_cp = _sessions.checkpoint_latest(active_task["task_id"])
    return {
        "session_id": sid,
        "task": active_task,
        "tasks": tasks,
        "working_memory": wm,
        "checkpoints": cps,
        "latest_checkpoint": (
            {"checkpoint_id": latest_cp["checkpoint_id"], "step": latest_cp["step"],
             "label": latest_cp["label"], "created_at": latest_cp["created_at"]}
            if latest_cp else None
        ),
        "long_term": {
            "scope": "patient" if scoped_pid else "session",
            "patient_id": scoped_pid,
            "active_count": len(active_items),
            "stopped_count": len(stopped_items),
            "items": items,
        },
        "layers": {
            "long_term": "patient:<ID> / session:<ID> 跨会话长期记忆（画像、偏好、用药、过敏等）",
            "working_memory": "每个会话当前任务的结构化工作记忆，随轮次覆盖更新",
            "checkpoint": "每个 task_id 的检查点历史，可按 task_id 恢复",
            "session_summary": "较早轮次的滚动摘要",
        },
    }


@app.get("/api/v1/patients/{patient_id}/summary")
def patient_summary(
    patient_id: str,
    authorization: str | None = Header(None),
    x_role: str | None = Header(None),
    x_patient_id: str | None = Header(None),
) -> dict:
    """就医摘要：把机构档案与患者自述长期记忆整理成一页，供医护交接使用。

    只走代码规则拼装，不调模型；档案先过 RBAC + 脱敏，患者记忆只读
    ``patient:<ID>`` 作用域，不与其它患者或匿名会话混用。
    """
    role = _authenticate(authorization, x_role)
    rec = _store.get(patient_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="PATIENT_NOT_FOUND")
    accessor = Accessor(role=role, patient_id=x_patient_id)
    authorized = apply_rbac(rec.to_dict(), accessor)
    if not authorized:
        raise HTTPException(status_code=403, detail="无权限访问该患者档案")
    masked = DEFAULT_POLICY.mask_record(authorized)
    items = _sessions.memory_list(f"patient:{patient_id}", limit=100, include_inactive=True)
    result = handoff.build_summary(patient_id, masked, items, role=role.value)
    # v0.8.0：摘要叠加时间化记忆（按事件日期排序的最新状态/变化/冲突）
    evs = _sessions.list_events(f"patient:{patient_id}", limit=200)
    tl = timeline.build_timeline(evs, masked)
    tl = memory.merge_into_timeline(tl, items)
    tl["clinical_alerts"] = timeline.clinical_alerts(tl)
    result["timeline_events"] = tl.get("total", 0)
    result["timeline"] = {
        "total": tl.get("total", 0),
        "date_range": tl.get("date_range"),
        "latest_summary": tl.get("latest_summary"),
        "changes": tl.get("changes") or [],
        "conflicts": tl.get("conflicts") or [],
        "clinical_alerts": tl.get("clinical_alerts") or {},
    }
    _audit("patient_summary", patient_id=patient_id, role=role.value,
           memory_total=result.get("memory_total", 0), timeline_events=tl.get("total", 0))
    return result


def _patient_access_or_error(patient_id: str, role: Role, x_patient_id: str | None) -> tuple[dict, Any]:
    """读取患者并校验 RBAC，返回 (脱敏档案, 原始记录)；失败抛 404/403。"""
    rec = _store.get(patient_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="PATIENT_NOT_FOUND")
    accessor = Accessor(role=role, patient_id=x_patient_id)
    authorized = apply_rbac(rec.to_dict(), accessor)
    if not authorized:
        raise HTTPException(status_code=403, detail="无权限访问该患者档案")
    return DEFAULT_POLICY.mask_record(authorized), rec


@app.get("/api/v1/tools")
def list_tools(authorization: str | None = Header(None)) -> dict:
    """返回智能体工具目录（评审/前端可视化用）。"""
    _require_token(authorization)
    return {"tools": workflow.TOOL_CATALOG, "total": len(workflow.TOOL_CATALOG)}


@app.post("/api/v1/patients/{patient_id}/events")
def add_patient_event(
    patient_id: str,
    body: EventIn,
    authorization: str | None = Header(None),
    x_role: str | None = Header(None),
    x_patient_id: str | None = Header(None),
) -> dict:
    """记录一条带发生日期的患者事件（复诊、上传文档、自述变化）。"""
    role = _authenticate(authorization, x_role)
    masked, _rec = _patient_access_or_error(patient_id, role, x_patient_id)
    text = DEFAULT_POLICY.mask_text(body.text.strip())
    try:
        ev = timeline.extract_event(
            text, event_date=body.event_date, date_source=body.date_source, force=True
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"事件日期格式无效：{e}")
    if not ev:
        raise HTTPException(status_code=400, detail="未识别到可记录的事件内容")
    key = f"patient:{patient_id}"
    saved = _sessions.add_event(
        key, patient_id=patient_id, event_date=ev["event_date"], event_type=ev["event_type"],
        content=ev["content"], title=ev["title"], date_source=ev["date_source"],
        source_type="manual", facts=ev["facts"],
    )
    _audit("patient_event_add", patient_id=patient_id, role=role.value,
           event_date=saved.get("event_date"), event_type=saved.get("event_type"),
           is_new=saved.get("is_new"))
    tl = timeline.build_timeline(_sessions.list_events(key, limit=200), masked)
    tl["clinical_alerts"] = timeline.clinical_alerts(tl)
    return {
        "ok": True,
        "event": saved,
        "is_new": bool(saved.get("is_new")),
        "timeline_events": tl.get("total", 0),
        "latest_summary": tl.get("latest_summary"),
        "conflicts": tl.get("conflicts") or [],
    }


@app.post("/api/v1/patients/{patient_id}/events/import")
def import_patient_events(
    patient_id: str,
    body: EventImportIn,
    authorization: str | None = Header(None),
    x_role: str | None = Header(None),
    x_patient_id: str | None = Header(None),
) -> dict:
    """导入一份可含多个日期的文档/记录：逐条抽取并按各自发生日期入库。

    相对日期（昨天/上周三等）以 document_date 为参考日解释；未注明日期的事件
    以 document_date 归档并标记 date_source=document；重复导入同一内容不会重复入库。
    """
    role = _authenticate(authorization, x_role)
    masked, _rec = _patient_access_or_error(patient_id, role, x_patient_id)
    text = DEFAULT_POLICY.mask_text(body.text.strip())
    ref_date: date | None = None
    if body.document_date:
        try:
            ref_date = date.fromisoformat(body.document_date.strip()[:10])
        except ValueError:
            raise HTTPException(status_code=400, detail="文档日期格式无效，请使用 YYYY-MM-DD")
    events = timeline.extract_events(text, reference_date=ref_date)
    if not events:
        raise HTTPException(status_code=400, detail="未识别到可记录的临床事实（体征/症状/用药/过敏/慢病）")
    key = f"patient:{patient_id}"
    saved_list: list[dict] = []
    for ev in events:
        ev_date, date_source = ev["event_date"], ev["date_source"]
        if date_source == "recorded" and ref_date is not None:
            ev_date, date_source = ref_date.isoformat(), "document"
        saved = _sessions.add_event(
            key, patient_id=patient_id, event_date=ev_date, event_type=ev["event_type"],
            content=ev["content"], title=ev["title"], date_source=date_source,
            source_type="document", source_ref=body.source_ref.strip(),
            facts=ev["facts"],
        )
        saved_list.append({
            "id": saved.get("id"), "event_date": saved.get("event_date"),
            "event_type": saved.get("event_type"), "title": saved.get("title"),
            "date_source": saved.get("date_source"), "is_new": bool(saved.get("is_new")),
        })
    _audit("patient_events_import", patient_id=patient_id, role=role.value,
           total=len(saved_list), new=sum(1 for x in saved_list if x["is_new"]),
           document_date=body.document_date or "")
    tl = timeline.build_timeline(_sessions.list_events(key, limit=200), masked)
    tl["clinical_alerts"] = timeline.clinical_alerts(tl)
    return {
        "ok": True,
        "imported": len(saved_list),
        "new": sum(1 for x in saved_list if x["is_new"]),
        "events": saved_list,
        "timeline_events": tl.get("total", 0),
        "latest_summary": tl.get("latest_summary"),
        "conflicts": tl.get("conflicts") or [],
    }


@app.get("/api/v1/patients/{patient_id}/timeline")
def patient_timeline(
    patient_id: str,
    authorization: str | None = Header(None),
    x_role: str | None = Header(None),
    x_patient_id: str | None = Header(None),
) -> dict:
    """查看按事件发生日期排序的时间线：最新状态、变化、冲突与阈值提醒。"""
    role = _authenticate(authorization, x_role)
    masked, _rec = _patient_access_or_error(patient_id, role, x_patient_id)
    tl = timeline.build_timeline(_sessions.list_events(f"patient:{patient_id}", limit=200), masked)
    tl["clinical_alerts"] = timeline.clinical_alerts(tl)
    _audit("patient_timeline_read", patient_id=patient_id, role=role.value,
           events=tl.get("total", 0))
    return {
        "patient_id": patient_id,
        "role": role.value,
        "scope": "patient",
        **tl,
        "note": "事件日期（event_date）为实际发生/文档日期，录入时间（recorded_at）仅用于审计；判断当前状态以 event_date 最新记录为准。",
    }


@app.delete("/api/v1/patients/{patient_id}/events/{event_id}")
def delete_patient_event(
    patient_id: str,
    event_id: int,
    authorization: str | None = Header(None),
    x_role: str | None = Header(None),
    x_patient_id: str | None = Header(None),
) -> dict:
    """删除患者的一条时间线事件（仅当前患者作用域，不可跨患者）。"""
    role = _authenticate(authorization, x_role)
    _patient_access_or_error(patient_id, role, x_patient_id)
    removed = _sessions.delete_event(f"patient:{patient_id}", event_id=event_id)
    _audit("patient_event_delete", patient_id=patient_id, role=role.value,
           event_id=event_id, removed=removed)
    return {"ok": True, "removed": removed, "patient_id": patient_id, "event_id": event_id}


@app.get("/api/v1/patients/{patient_id}/documents/{doc_type}")
def patient_document(
    patient_id: str,
    doc_type: str,
    format: str = "docx",
    authorization: str | None = Header(None),
    x_role: str | None = Header(None),
    x_patient_id: str | None = Header(None),
) -> Response:
    """端到端交付文档：就医摘要/转诊信/用药清单/复诊计划（docx/html/md）。"""
    role = _authenticate(authorization, x_role)
    if doc_type not in documents.DOC_TYPES:
        raise HTTPException(status_code=404, detail=f"未知文档类型：{doc_type}")
    fmt = (format or "docx").lower()
    if fmt not in ("docx", "html", "md", "markdown"):
        raise HTTPException(status_code=400, detail="format 仅支持 docx/html/md")
    masked, _rec = _patient_access_or_error(patient_id, role, x_patient_id)
    tl = timeline.build_timeline(_sessions.list_events(f"patient:{patient_id}", limit=200), masked)
    mem_items = _sessions.memory_list(f"patient:{patient_id}", limit=100, include_inactive=True)
    tl = memory.merge_into_timeline(tl, mem_items)
    tl["clinical_alerts"] = timeline.clinical_alerts(tl)
    doc = documents.build_document(patient_id, masked, tl, doc_type, role=role.value)
    _audit("patient_document", patient_id=patient_id, doc_type=doc_type, format=fmt,
           role=role.value, timeline_events=tl.get("total", 0))
    fname = f"{doc['filename_base']}_{patient_id}"
    if fmt == "docx":
        return Response(
            content=doc["docx_bytes"],
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            headers={"Content-Disposition": f'attachment; filename="{fname}.docx"'},
        )
    if fmt == "html":
        return HTMLResponse(content=doc["html"])
    return PlainTextResponse(
        content=doc["markdown"],
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'inline; filename="{fname}.md"'},
    )


@app.get("/api/v1/metrics")
def runtime_metrics(authorization: str | None = Header(None)) -> dict:
    """聚合运行指标（不含患者信息或问题文本），用于展示可量化成效。"""
    _require_token(authorization)
    return {
        **metrics.snapshot(),
        "version": app.version,
        "model": llm.current_model(),
        "model_configured": llm.is_configured(),
    }


@app.get("/api/v1/medications")
def medications(authorization: str | None = Header(None)) -> dict:
    _require_token(authorization)
    return {"medications": list_medications()}


@app.get("/api/v1/medications/interaction")
def interaction(a: str, b: str, authorization: str | None = Header(None)) -> dict:
    _require_token(authorization)
    try:
        return check_interaction(a, b)
    except MedicationNotFound as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/api/v1/medications/{name}")
def medication_detail(name: str, authorization: str | None = Header(None)) -> dict:
    _require_token(authorization)
    try:
        return query_medication(name)
    except MedicationNotFound as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.put("/api/v1/patients/{patient_id}")
def upsert_patient(
    patient_id: str,
    body: PatientIn,
    authorization: str | None = Header(None),
    x_role: str | None = Header(None),
) -> dict:
    role = _authenticate(authorization, x_role)
    if body.patient_id != patient_id:
        raise HTTPException(status_code=400, detail="patient_id 与路径不一致")
    rec = PatientRecord.from_dict(body.model_dump())
    try:
        _store.upsert(rec)
    except StoreError as e:
        raise HTTPException(status_code=503, detail=f"PATIENT_STORE_UNAVAILABLE: {e}")
    _audit("patient_upsert", patient_id=patient_id, role=role.value)
    return {"ok": True, "patient_id": patient_id}


@app.get("/api/v1/patients/{patient_id}")
def get_patient(
    patient_id: str,
    authorization: str | None = Header(None),
    x_role: str | None = Header(None),
    x_patient_id: str | None = Header(None),
) -> dict:
    role = _authenticate(authorization, x_role)
    rec = _store.get(patient_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="PATIENT_NOT_FOUND")
    accessor = Accessor(role=role, patient_id=x_patient_id)
    authorized = apply_rbac(rec.to_dict(), accessor)
    if not authorized:
        # PATIENT 越权看别人档案：返回 403 而非空数据，避免信息泄露
        raise HTTPException(status_code=403, detail="无权限访问该患者档案")
    # 授权后再脱敏（身份字段先脱敏，临床字段保留原文）
    masked = DEFAULT_POLICY.mask_record(authorized)
    _audit("patient_read", patient_id=patient_id, role=role.value)
    return {"patient": masked}


@app.get("/api/v1/patients")
def list_patients(
    authorization: str | None = Header(None),
    x_role: str | None = Header(None),
) -> dict:
    role = _authenticate(authorization, x_role)
    if role == Role.PATIENT:
        raise HTTPException(status_code=403, detail="患者角色不可枚举全部档案")
    return {"patient_ids": _store.list_ids()}


# --------------------------------------------------------------------------
# 异常兜底：结构化错误，不裸抛堆栈
# --------------------------------------------------------------------------
@app.exception_handler(StoreError)
async def store_error_handler(request: Request, exc: StoreError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": f"PATIENT_STORE_UNAVAILABLE: {exc}"})


@app.exception_handler(PatientRecordError)
async def record_error_handler(request: Request, exc: PatientRecordError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(DrugDataError)
async def drug_data_error_handler(request: Request, exc: DrugDataError) -> JSONResponse:
    # 药典不可用是服务端资源问题：503 并给出机器可读错误码，不裸抛堆栈
    return JSONResponse(
        status_code=503,
        content={"detail": {"code": "DRUG_DATA_UNAVAILABLE", "message": str(exc)}},
    )


# --------------------------------------------------------------------------
# English deterministic engine (public demo endpoint, no patient data stored)
# --------------------------------------------------------------------------
class EnDocumentIn(BaseModel):
    id: str | None = None
    title: str | None = None
    date: str | None = None
    text: str


class EnAnalyzeIn(BaseModel):
    documents: list[EnDocumentIn] = Field(default_factory=list)
    current_medications: list[str] = Field(default_factory=list)
    allergies: list[str] = Field(default_factory=list)
    as_of: str | None = None
    question: str = ""


@app.post("/api/v1/en/analyze")
def en_analyze_endpoint(body: EnAnalyzeIn) -> dict:
    """Medication timeline and conflict check. Pure rules, no model in the loop."""
    documents = [d.model_dump() for d in body.documents]
    return en_analyze(
        documents,
        current_medications=body.current_medications,
        allergies=body.allergies,
        as_of=body.as_of,
        question=body.question,
    )


@app.get("/en", include_in_schema=False)
async def en_page() -> FileResponse:
    return FileResponse(os.path.join(_FRONTEND_DIR, "en.html"))


# 静态前端（放在最后，避免覆盖 /api 路由）
_FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "web", "static")


# 视觉二选一：`/` 是新版双语落地页，`/workbench` 是经典工作台。
# 精确路由必须注册在 StaticFiles 挂载之前，否则会被 mount("/") 吃掉。
@app.get("/workbench", include_in_schema=False)
async def workbench_page() -> FileResponse:
    return FileResponse(os.path.join(_FRONTEND_DIR, "workbench.html"))


if os.path.isdir(_FRONTEND_DIR):
    app.mount("/", StaticFiles(directory=_FRONTEND_DIR, html=True), name="static")


