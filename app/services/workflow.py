"""工具注册与编排：代码负责确定性工具调用，模型负责综合与表达。

v0.8.0 的核心变化是把“医疗智能体”做成真正可见的工作流，而不是只让模型聊天：

    记忆/事件抽取 → 时间线检索 → 风险/红旗评估 → 用药与过敏核对
      → 交付文档意图识别 → 模型综合（结合工具结果给出人话回答）

每个工具都确定性执行、计时并留痕（workflow_trace），模型只能看到工具
输出的结构化事实，不能绕过 RBAC/脱敏、安全底线或时间顺序。
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

from app.services import medication, memory, timeline

TOOL_CATALOG: list[dict[str, str]] = [
    {"name": "memory_extract", "title": "记忆/事件抽取", "description": "从自然语言抽取长期记忆与带日期事件"},
    {"name": "timeline_retrieval", "title": "时间线检索", "description": "按 event_date 排序并计算最新状态/变化/冲突"},
    {"name": "risk_assessment", "title": "风险与红旗评估", "description": "代码识别危险症状与最新读数阈值，给出就医提示"},
    {"name": "medication_check", "title": "用药与过敏核对", "description": "当前用药相互作用核对与过敏名称匹配"},
    {"name": "deliverable_match", "title": "交付文档识别", "description": "识别就医摘要/转诊信/用药清单/复诊计划交付意图"},
    {"name": "llm_synthesis", "title": "模型综合回答", "description": "模型基于工具结果与时间线给出自然语言回答"},
]

_DOC_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("referral_letter", re.compile(r"转诊|转介|referral", re.I)),
    ("medication_list", re.compile(r"用药清单|药单|药物清单|medication\s*list", re.I)),
    ("followup_plan", re.compile(r"复诊计划|复诊安排|随访计划|追蹤計劃|follow[\s-]*up", re.I)),
    ("handoff_summary", re.compile(r"就医摘要|医护交接|交接摘要|handoff|生成.{0,6}摘要", re.I)),
]
_GENERIC_DOC = re.compile(r"生成.{0,6}(文档|文件|报告)|导出.{0,6}(文档|文件)|交付文档", re.I)


@dataclass
class WorkflowResult:
    timeline: dict = field(default_factory=dict)
    risk: dict = field(default_factory=dict)
    medication: dict = field(default_factory=dict)
    deliverable: dict | None = None
    trace: list[dict] = field(default_factory=list)
    tools_used: list[str] = field(default_factory=list)


def _step(trace: list[dict], tool: str, title: str, fn, *, include_in_tools: bool = True) -> Any:
    started = time.perf_counter()
    try:
        result = fn()
        status = "ok"
    except Exception as e:  # noqa: BLE001 工具失败不拖垮对话，记录并继续
        result = {"error": f"{type(e).__name__}: {e}"}
        status = "error"
    dur = round((time.perf_counter() - started) * 1000, 2)
    if tool not in {x.get("tool") for x in trace}:
        trace.append({
            "step": len(trace) + 1, "tool": tool, "title": title,
            "status": status, "duration_ms": dur,
            "output_summary": _summarize(tool, result),
        })
    return result


def _summarize(tool: str, result: Any) -> str:
    if not isinstance(result, dict):
        return str(result)[:80]
    if result.get("error"):
        return "工具不可用：" + str(result["error"])[:80]
    if tool == "timeline_retrieval":
        n = result.get("total", 0)
        rng = result.get("date_range") or {}
        return (f"{n} 条时间线事件（{rng.get('start') or '—'} 至 {rng.get('end') or '—'}），"
                f"最新事件 {((result.get('latest_event') or {}).get('event_date') or '—')}")
    if tool == "risk_assessment":
        n = len(result.get("alerts") or [])
        return ("需立即就医评估" if result.get("requires_emergency") else
                (f"{n} 条需关注提示" if n else "未发现代码阈值内的紧急提示"))
    if tool == "medication_check":
        cur = result.get("current") or []
        n = len(result.get("alerts") or [])
        sp = len(result.get("special_population") or [])
        sr = len(result.get("self_reported_active") or []) + len(result.get("self_reported_stopped") or [])
        return (f"当前用药 {len(cur)} 种，安全提示 {n} 条"
                + (f"，特殊人群提醒 {sp} 条" if sp else "")
                + (f"，已并入长期记忆自述 {sr} 条" if sr else ""))
    if tool == "deliverable_match":
        if result.get("doc_type"):
            return f"识别为「{result.get('title')}」交付文档"
        return "未触发文档交付意图"
    return "完成"


def _detect_deliverable(question: str, patient_id: str, patient_found: bool) -> dict | None:
    q = question or ""
    doc_type = ""
    for key, pat in _DOC_RULES:
        if pat.search(q):
            doc_type = key
            break
    if not doc_type and _GENERIC_DOC.search(q):
        doc_type = "handoff_summary"
    if not doc_type:
        return None
    titles = {
        "handoff_summary": "就医摘要",
        "referral_letter": "转诊信",
        "medication_list": "用药清单",
        "followup_plan": "复诊计划",
    }
    if not patient_id or not patient_found:
        return {
            "doc_type": doc_type, "title": titles[doc_type], "requires_patient": True,
            "message": "识别到交付文档需求，但当前未选择有权限的患者；请选择患者后再生成。",
        }
    base = f"/api/v1/patients/{patient_id}/documents/{doc_type}"
    return {
        "doc_type": doc_type,
        "title": titles[doc_type],
        "requires_patient": False,
        "formats": {
            "docx": base + "?format=docx",
            "html": base + "?format=html",
            "md": base + "?format=md",
        },
        "note": "文档由代码基于时间线确定性生成，事实均带事件日期；可预览或下载 DOCX。",
    }


def _mentioned_drugs_in_question(question: str) -> list[str]:
    """识别问题中提到的药典药物（主名/别名），按在问句中出现的先后返回。"""
    q = question or ""
    hits: list[tuple[int, str]] = []
    try:
        repo = medication.get_repository()
    except Exception:  # noqa: BLE001
        return []
    for name in repo.names():
        positions = [q.find(name)] if name in q else []
        try:
            med = repo.get(name)
            positions += [q.find(a) for a in med.aliases if a and a in q]
        except Exception:  # noqa: BLE001
            pass
        if positions:
            hits.append((min(p for p in positions if p >= 0), name))
    hits.sort(key=lambda x: x[0])
    return [name for _pos, name in hits]


def _medication_check(current_meds: list[str], allergies: list[str],
                      question_meds: list[str] | None = None) -> dict:
    current = [str(m).strip() for m in (current_meds or []) if str(m).strip()]
    mentioned = [str(m).strip() for m in (question_meds or []) if str(m).strip()]
    mentioned_only = [m for m in mentioned if m not in current]
    to_check = list(current) + mentioned_only
    alerts: list[str] = []
    checks: list[dict] = []
    not_checked: list[str] = []
    for i, a in enumerate(to_check):
        for b in to_check[i + 1:]:
            try:
                res = medication.check_interaction(a, b)
                checks.append({
                    "pair": [a, b], "max_level": res.get("max_level", "none"),
                    "interactions": res.get("interactions") or [],
                    "from_question": a in mentioned_only or b in mentioned_only,
                })
                if res.get("details"):
                    level = {"major": "严重", "moderate": "中等", "minor": "轻微"}.get(
                        res.get("max_level", ""), res.get("max_level", "")
                    )
                    alerts.append(f"{a} + {b}（{level}）：{'；'.join(res.get('interactions') or [])}")
            except medication.MedicationNotFound:
                not_checked.append(f"{a} + {b}")
            except medication.DrugDataError:
                not_checked.append(f"{a} + {b}（药典不可用）")
    allergy_matches: list[dict] = []
    repo = None
    try:
        repo = medication.get_repository()
    except Exception:  # noqa: BLE001 药典不可用时保留名称匹配，不阻断对话
        repo = None
    for al in allergies or []:
        a = str(al or "").strip()
        if a.endswith("过敏") and len(a) > 2:
            a = a[:-2]
        if not a:
            continue
        for m in to_check:
            direct = (a in m or m in a)
            evidence = ""
            category = ""
            if repo is not None:
                try:
                    med = repo.get(m)
                    category = med.category or ""
                    # 药典禁忌字段由执业药师审核；过敏词出现在禁忌描述里（如“青霉素”与“青霉素类药物过敏史”）
                    for c in med.contraindications:
                        if a in c or (len(a) >= 2 and a.replace("类", "") in c):
                            evidence = c
                            break
                except medication.MedicationNotFound:
                    pass
            if direct:
                if not evidence:
                    alerts.append(f"过敏史「{a}」与当前用药「{m}」名称匹配，请医生/药师立即核对")
                else:
                    alerts.append(
                        f"过敏史「{a}」与当前用药「{m}」名称匹配，且药典禁忌提示「{evidence}」，"
                        f"请医生/药师立即核对"
                    )
                allergy_matches.append({"allergy": a, "drug": m, "kind": "name", "evidence": evidence or "名称匹配"})
            elif evidence:
                alerts.append(
                    f"过敏史「{a}」与当前用药「{m}」（{category or '同类/相关药物'}）存在交叉过敏或慎用提示："
                    f"药典禁忌写有「{evidence}」，请医生/药师立即核对，不要自行停药或换药"
                )
                allergy_matches.append({"allergy": a, "drug": m, "kind": "class_or_contraindication", "evidence": evidence})
    return {
        "current": current,
        "question_meds": mentioned_only,
        "checks": checks,
        "alerts": alerts,
        "allergy_matches": allergy_matches,
        "not_checked": not_checked,
        "note": "自动核对仅覆盖药典已收录药物；未收录或名称未匹配不等于安全，请医生/药师按完整药单核对。",
    }


def run(
    question: str,
    *,
    session_store,
    scope_key: str | None,
    patient_id: str | None,
    patient_ctx: dict | None,
    masked_record: dict | None,
    long_term_items: list[dict] | None = None,
    red_flags: list[str] | None = None,
    memory_info: dict | None = None,
) -> WorkflowResult:
    """按固定顺序执行确定性工具，返回给模型使用的上下文与调用轨迹。"""
    trace: list[dict] = []
    tools_used: list[str] = []
    mem = memory_info or {}
    q_flags = list(red_flags or [])
    patient_found = bool(patient_ctx and patient_ctx.get("found") is True)

    # 0) 记忆/事件抽取（真正工作在 agent 中已完成，这里记录轨迹，保证模型前可见）
    saved_n = len(mem.get("saved") or [])
    ev_saved = mem.get("events_saved") or []
    trace.append({
        "step": len(trace) + 1, "tool": "memory_extract", "title": "记忆/事件抽取",
        "status": "ok", "duration_ms": float(mem.get("extract_ms") or 0.0),
        "output_summary": f"新增长期记忆 {saved_n} 条，时间线事件 {len(ev_saved)} 条"
                          + (f"（{ev_saved[-1].get('event_date')}）" if ev_saved else ""),
    })
    tools_used.append("memory_extract")
    if ev_saved:
        tools_used.append("event_timeline")

    # 1) 时间线检索（患者作用域优先；匿名会话也可读取自己的事件）
    def _get_timeline() -> dict:
        if not scope_key or session_store is None:
            return timeline.build_timeline([], masked_record or {})
        events = session_store.list_events(scope_key, limit=200)
        tl = timeline.build_timeline(events, masked_record or {})
        tl["clinical_alerts"] = timeline.clinical_alerts(tl)
        return tl

    tl = _step(trace, "timeline_retrieval", "时间线检索", _get_timeline)
    if "error" in (tl or {}):
        tl = timeline.build_timeline([], masked_record or {})
        tl["clinical_alerts"] = timeline.clinical_alerts(tl)
    else:
        tools_used.append("timeline_retrieval")
    # 长期记忆（用户自述，含已停用）并入时间线：用药核对/风险/交付文档不只看机构档案与事件
    tl = memory.merge_into_timeline(tl, long_term_items)
    tl["clinical_alerts"] = timeline.clinical_alerts(tl)

    # 2) 风险与红旗评估（问题红旗 + 最新读数阈值）
    def _get_risk() -> dict:
        alerts = (tl.get("clinical_alerts") or timeline.clinical_alerts(tl))
        combined = list(q_flags) + [a["label"] for a in alerts.get("alerts") or []]
        return {
            "question_flags": q_flags,
            "vital_alerts": alerts.get("alerts") or [],
            "alerts": alerts.get("alerts") or [],
            "requires_emergency": bool(q_flags or alerts.get("requires_emergency")),
            "has_urgent": bool(alerts.get("has_urgent")),
            "labels": combined,
            "advice": alerts.get("advice", ""),
        }

    risk = _step(trace, "risk_assessment", "风险与红旗评估", _get_risk)
    if "error" not in (risk or {}):
        tools_used.append("risk_assessment")

    # 3) 用药与过敏核对
    def _get_medcheck() -> dict:
        meds_obj = tl.get("medications") or {}
        current = list(meds_obj.get("current") or [])
        if not current and masked_record:
            current = [x for x in str(masked_record.get("medications") or "").replace("、", ",").split(",") if x.strip()]
        allergies = list((tl.get("allergies") or {}).get("all") or [])
        res = _medication_check(current, allergies, _mentioned_drugs_in_question(question))
        snap = ((tl.get("memory") or {}).get("profile") or {})
        special: list[str] = []
        age = snap.get("age_years")
        if isinstance(age, int):
            if age >= 65:
                special.append(f"年龄 {age} 岁（65 岁及以上）：多种用药与剂量需医生/药师重点核对，避免自行加减")
            elif age < 18:
                special.append(f"年龄 {age} 岁（未成年人）：用药需儿科医生/药师按体重与年龄评估，勿自行使用成人剂量")
        for stage in snap.get("life_stage") or []:
            if stage in ("怀孕", "备孕"):
                special.append(f"{stage}：用药前请产科/医生/药师核对妊娠期安全性，不要自行用药或停药")
            elif stage == "哺乳期":
                special.append("哺乳期：部分药物可进入乳汁，用药前请医生/药师核对哺乳期安全性")
            elif stage in ("透析", "化疗", "放疗", "手术后"):
                special.append(f"{stage}：器官功能与药物清除可能改变，剂量与相互作用需专科医生/药师核对")
        res["special_population"] = special
        res["self_reported_active"] = list(meds_obj.get("self_reported_active") or [])
        res["self_reported_stopped"] = list(meds_obj.get("self_reported_stopped") or [])
        return res

    medcheck = _step(trace, "medication_check", "用药与过敏核对", _get_medcheck)
    if "error" not in (medcheck or {}):
        tools_used.append("medication_check")

    # 4) 交付文档识别
    deliverable = _step(
        trace, "deliverable_match", "交付文档识别",
        lambda: _detect_deliverable(question, patient_id or "", patient_found) or {"doc_type": ""},
    )
    if isinstance(deliverable, dict) and not deliverable.get("doc_type"):
        deliverable = None
        # 未触发交付时不保留空工具轨迹，避免前端误以为在生成文档
        trace = [x for x in trace if x.get("tool") != "deliverable_match"]
        for i, x in enumerate(trace, 1):
            x["step"] = i
    else:
        tools_used.append("deliverable_match")

    return WorkflowResult(
        timeline=tl,
        risk=risk if isinstance(risk, dict) else {},
        medication=medcheck if isinstance(medcheck, dict) else {},
        deliverable=deliverable,
        trace=trace,
        tools_used=tools_used,
    )


__all__ = ["WorkflowResult", "run", "TOOL_CATALOG"]
