"""工作记忆、任务与检查点（v1.0.0）。

代码负责“记住状态”，模型只负责“用状态”：
- **会话 Session**：同一浏览器/对话的连续上下文（``session_id``）；
- **任务 Task**：一次明确目标（如“为 P001 生成转诊信”），有 ``task_id`` 与状态；
- **工作记忆 Working Memory**：本会话/本任务此刻的目标、上一轮意图、用户画像快照、
  工具结果摘要、待办与尚未完成的交付；每轮覆盖保存并带版本号；
- **长期记忆 Long-term Memory**：跨轮/跨会话稳定事实（过敏、用药、慢病、偏好…），
  由 ``memory.extract_memories`` 抽取，按患者/会话隔离；
- **检查点 Checkpoint**：任务每一步结束时的可恢复快照（工作记忆 + 任务目标 + 工具轨迹摘要），
  可按 ``task_id`` 恢复并在下一轮把恢复摘要交给模型；
- **滚动摘要 Summary**：把较早完整轮次压缩，避免上下文无限增长。

隐私：工作记忆/检查点只存结构化摘要（类型/值/任务状态），不存 ``source_text``、
姓名、电话、身份证、地址等原文；所有接口沿用 Bearer token / RBAC / 审计。
"""
from __future__ import annotations

import re
import time
from datetime import datetime
from typing import Any

WM_SCHEMA = "working_memory.v1"

_EMOTION_ZH_CACHE: dict[str, str] = {}


def _compact(text: Any, limit: int) -> str:
    t = re.sub(r"\s+", " ", str(text or "")).strip()
    t = re.sub(r"[*#`]+", "", t)
    return t[:limit] + ("…" if len(t) > limit else "")


def _iso(ts: float | None = None) -> str:
    return datetime.fromtimestamp(ts or time.time()).astimezone().isoformat(timespec="seconds")


def _public_deliverable(d: dict | None) -> dict | None:
    if not isinstance(d, dict) or not d.get("doc_type"):
        return None
    return {
        "doc_type": d.get("doc_type"),
        "title": d.get("title") or d.get("doc_type"),
        "requires_patient": bool(d.get("requires_patient")),
        "formats": d.get("formats") if isinstance(d.get("formats"), dict) else None,
    }


def build_working_memory(
    *,
    session_id: str,
    task_id: str,
    turn: int,
    question: str,
    intent: str,
    user_state: dict | None,
    memory_key: str | None,
    patient_id: str | None,
    profile: dict | None,
    timeline: dict | None,
    risk: dict | None,
    medication: dict | None,
    deliverable: dict | None,
    session_summary: str = "",
    recent_turns: int = 0,
    previous: dict | None = None,
    resumed_from: str | None = None,
) -> dict:
    """构造本轮工作记忆快照（纯代码，不做推断，只整理已确定的结构化状态）。"""
    prev_state = (previous or {}).get("state") if isinstance(previous, dict) else None
    prev_wm = prev_state if isinstance(prev_state, dict) else {}
    same_task = str(prev_wm.get("task_id") or "") == str(task_id or "")
    task_goal = (prev_wm.get("task_goal") if same_task and prev_wm.get("task_goal") else "") or _compact(question, 120)
    tl = timeline or {}
    latest_event = tl.get("latest_event") or {}
    deliv = _public_deliverable(deliverable)
    awaiting = None
    if deliv:
        awaiting = "patient_selection" if deliv.get("requires_patient") else "deliverable_download"
    us = user_state or {}
    wm = {
        "schema": WM_SCHEMA,
        "session_id": session_id,
        "task_id": task_id,
        "turn": int(turn or 0),
        "task_goal": task_goal,
        "last_question": _compact(question, 160),
        "last_intent": intent or "other",
        "user_state": {
            "emotion": us.get("emotion") or "",
            "emotion_zh": us.get("emotion_zh") or "",
            "tone": us.get("tone") or "",
            "turns": int(us.get("turns") or turn or 0),
        },
        "scope": {"memory_key": memory_key or "", "patient_id": patient_id or ""},
        "profile_snapshot": profile or {},
        "context": {
            "session_summary_used": bool(session_summary),
            "recent_turns": int(recent_turns or 0),
            "timeline_events": int(tl.get("total") or 0),
            "latest_event_date": latest_event.get("event_date") or (tl.get("date_range") or {}).get("end"),
            "latest_summary": _compact(tl.get("latest_summary") or "", 320),
            "active_conflicts": [str(x) for x in (tl.get("conflicts") or [])][:6],
            "risk_emergency": bool((risk or {}).get("requires_emergency")),
            "medication_alerts": len((medication or {}).get("alerts") or []),
        },
        "deliverable": deliv,
        "awaiting": awaiting,
        "resumed_from": resumed_from or prev_wm.get("resumed_from") or None,
        "updated_at": time.time(),
        "updated_iso": _iso(),
    }
    return wm


def checkpoint_meta(*, intent: str, degraded: bool, deliverable: dict | None,
                    emergency: bool, turn: int) -> dict:
    """按本轮结果决定检查点步骤、标签与建议任务状态。"""
    if degraded:
        return {"step": "fallback", "label": "模型不可用，已返回兜底（可重试）", "task_status": "active"}
    if intent == "safety_refuse":
        return {"step": "safety_guard", "label": "安全边界已拦截（未调用模型）", "task_status": "active"}
    if isinstance(deliverable, dict) and deliverable.get("doc_type"):
        if deliverable.get("requires_patient"):
            return {"step": "deliverable_waiting_patient",
                    "label": "已识别交付意图，等待选择有权限的患者", "task_status": "waiting_user"}
        return {"step": "deliverable_ready",
                "label": f"交付文档已识别：{deliverable.get('title') or deliverable.get('doc_type')}（可预览/下载）",
                "task_status": "active"}
    if emergency:
        return {"step": "safety_escalated", "label": "已触发急诊提醒与红旗安全提示", "task_status": "active"}
    return {"step": "turn_complete", "label": f"第 {int(turn or 0)} 轮完成", "task_status": "active"}


def build_checkpoint_state(*, working_memory: dict, task: dict | None,
                           workflow_trace: list[dict] | None,
                           sources: list[dict] | None = None) -> dict:
    """检查点快照：工作记忆 + 任务目标 + 工具轨迹摘要（不含完整回答原文与身份原文）。"""
    trace_brief = [
        {"tool": x.get("tool"), "status": x.get("status"), "duration_ms": x.get("duration_ms")}
        for x in (workflow_trace or [])
    ]
    return {
        "schema": "checkpoint.v1",
        "working_memory": working_memory,
        "task": {
            "task_id": (task or {}).get("task_id") or working_memory.get("task_id"),
            "title": (task or {}).get("title") or "",
            "goal": (task or {}).get("goal") or working_memory.get("task_goal") or "",
            "status": (task or {}).get("status") or "active",
            "patient_id": (task or {}).get("patient_id") or "",
        },
        "tool_trace": trace_brief,
        "source_types": [s.get("type") for s in (sources or []) if isinstance(s, dict)],
    }


def build_resume_brief(checkpoint: dict | None) -> dict:
    """把最新检查点压缩成给模型的“恢复摘要”，用于同 task_id 续跑。"""
    if not isinstance(checkpoint, dict):
        return {}
    st = checkpoint.get("state") if isinstance(checkpoint.get("state"), dict) else {}
    wm = st.get("working_memory") if isinstance(st.get("working_memory"), dict) else {}
    ctx = wm.get("context") or {}
    return {
        "checkpoint_id": checkpoint.get("checkpoint_id"),
        "label": checkpoint.get("label"),
        "step": checkpoint.get("step"),
        "turn": wm.get("turn"),
        "task_id": checkpoint.get("task_id"),
        "task_goal": wm.get("task_goal") or (st.get("task") or {}).get("goal") or "",
        "last_question": wm.get("last_question") or "",
        "last_intent": wm.get("last_intent") or "",
        "awaiting": wm.get("awaiting"),
        "deliverable": wm.get("deliverable"),
        "profile_snapshot": wm.get("profile_snapshot") or {},
        "latest_event_date": ctx.get("latest_event_date"),
        "latest_summary": ctx.get("latest_summary") or "",
        "active_conflicts": ctx.get("active_conflicts") or [],
        "note": "从任务最新检查点恢复：优先承接 awaiting / deliverable / task_goal；不要重复询问已记录信息。",
    }


__all__ = [
    "WM_SCHEMA",
    "build_working_memory",
    "checkpoint_meta",
    "build_checkpoint_state",
    "build_resume_brief",
]
