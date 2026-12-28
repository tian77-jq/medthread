"""就医摘要（患者交接卡）：把机构档案与患者自述的长期记忆整理成一页给医护看。

设计边界
--------
- 纯代码规则拼装，不调用模型，不新增推演或诊断结论；
- 只接收已经过 RBAC + 脱敏的档案字段与 ``patient:<ID>`` 作用域的记忆；
- 长期记忆必须标注“患者自述，未由医护核实”，与机构档案分开显示，冲突时提示核实；
- 缺过敏史/当前用药时明确写“未记录”，不编造。
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from app.services import memory

_NA = {"", "（无记录）", "<无权限>", "无", "None", "null"}


def _clean_list(values: Any) -> list[str]:
    if not isinstance(values, list):
        values = [values] if values else []
    out: list[str] = []
    for v in values:
        s = str(v).strip()
        if s and s not in _NA and s not in out:
            out.append(s)
    return out


def _clean_text(value: Any) -> str:
    s = str(value or "").strip()
    return "" if s in _NA else s


def _memory_groups(items: list[dict]) -> dict[str, list[str]]:
    """按类别分组；已停用（status=stopped）的用药不进入当前用药，单独归入 stopped。"""
    groups: dict[str, list[str]] = {kind: [] for kind in memory.KIND_ZH}
    groups["stopped"] = []
    for it in items:
        kind = str(it.get("kind") or "")
        value = str(it.get("value") or "").strip()
        if not value:
            continue
        status = str(it.get("status") or "active")
        if status == "stopped":
            if kind == "medication" and value not in groups["stopped"]:
                groups["stopped"].append(value)
            continue
        if kind in groups and value not in groups[kind]:
            groups[kind].append(value)
    return groups


def build_summary(patient_id: str, masked_record: dict, memory_items: list[dict],
                  role: str = "") -> dict:
    """返回结构化摘要与可直接复制的纯文本。"""
    rec = masked_record or {}
    groups = _memory_groups(memory_items or [])

    # 机构档案字段（已按角色 RBAC + 脱敏）
    arch_allergies = _clean_list(rec.get("allergies"))
    arch_meds = _clean_list(rec.get("medications"))
    diagnosis = _clean_text(rec.get("diagnosis"))
    care_notes = _clean_text(rec.get("care_notes"))
    abnormal = _clean_list(rec.get("abnormal_events"))

    # 患者自述长期记忆
    m_allergies = groups.get("allergy", [])
    m_meds = groups.get("medication", [])
    stopped_meds = groups.get("stopped", [])
    m_conditions = groups.get("condition", [])
    m_family = groups.get("family_history", [])
    m_prefs = groups.get("preference", [])
    m_goals = groups.get("goal", [])
    m_symptoms = groups.get("symptom", [])
    m_profile = groups.get("profile", [])

    # 冲突/差异标记：档案写了的与自述不同的，不自行合并成结论，提示核实
    flags: list[str] = []
    arch_allergy_set = set(arch_allergies)
    for a in m_allergies:
        if arch_allergy_set and a not in arch_allergy_set:
            flags.append(f"过敏史存在差异：档案记录「{'、'.join(arch_allergies)}」，患者自述「{a}」，请核实")
    if not arch_allergies and not m_allergies:
        flags.append("过敏史未记录，请向患者核实")
    if not arch_meds and not m_meds:
        flags.append("当前用药未记录，请向患者核实")

    problems: list[str] = []
    if diagnosis:
        problems.append(diagnosis)
    problems.extend([c for c in m_conditions if c not in problems])

    lines: list[str] = []
    lines.append("MedThread 就医摘要（供医护参考）")
    lines.append(f"患者编号：{patient_id}" + (f"｜查看角色：{role}" if role else ""))
    lines.append(f"生成时间：{datetime.now(timezone.utc).astimezone().strftime('%Y-%m-%d %H:%M')}")
    lines.append("")
    lines.append("【过敏史】")
    lines.append("· 机构档案：" + ("、".join(arch_allergies) if arch_allergies else "未记录"))
    lines.append("· 患者自述：" + ("、".join(m_allergies) if m_allergies else "未提及"))
    lines.append("【当前用药】")
    lines.append("· 机构档案：" + ("、".join(arch_meds) if arch_meds else "未记录"))
    lines.append("· 患者自述：" + ("、".join(m_meds) if m_meds else "未提及"))
    if stopped_meds:
        lines.append("· 已自述停用：" + "、".join(stopped_meds))
    lines.append("【诊断 / 主要问题】")
    lines.append("· " + ("；".join(problems) if problems else "未记录"))
    if care_notes:
        lines.append("【护理要点】")
        lines.append("· " + care_notes)
    if abnormal:
        lines.append("【异常事件】")
        lines.append("· " + "；".join(abnormal))
    extra: list[str] = []
    if m_profile:
        extra.append("基本情况：" + "、".join(m_profile))
    if m_family:
        extra.append("家族史：" + "、".join(m_family))
    if m_symptoms:
        extra.append("近期症状（自述）：" + "、".join(m_symptoms))
    if m_goals:
        extra.append("健康目标：" + "、".join(m_goals))
    if m_prefs:
        extra.append("沟通偏好：" + "、".join(m_prefs))
    if extra:
        lines.append("【其他（患者自述，未核实）】")
        for x in extra:
            lines.append("· " + x)
    if flags:
        lines.append("【需要核实】")
        for f in flags:
            lines.append("· " + f)
    lines.append("")
    lines.append("说明：机构档案字段已按当前角色做 RBAC 过滤与身份脱敏；患者自述来自对话中的长期记忆，"
                 "未由医护核实。本摘要只做信息整理，不构成诊断或处方，请以临床判断为准。")

    return {
        "patient_id": patient_id,
        "role": role,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "allergies": {"record": arch_allergies, "self_reported": m_allergies},
        "medications": {"record": arch_meds, "self_reported": m_meds, "stopped": stopped_meds},
        "problems": problems,
        "care_notes": care_notes,
        "abnormal_events": abnormal,
        "self_reported": {
            "profile": m_profile, "family_history": m_family, "symptoms": m_symptoms,
            "goals": m_goals, "preferences": m_prefs,
        },
        "memory_total": len(memory_items or []),
        "flags": flags,
        "text": "\n".join(lines),
        "note": "纯代码整理，不调用模型；自述内容未由医护核实；身份字段已按角色脱敏。",
    }