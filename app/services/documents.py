"""端到端交付文档：把时间化患者记忆整理成可预览、可下载的医护文档。

支持 4 类文档（DOCX / HTML / Markdown）：
- handoff_summary 就医摘要（医护交接）
- referral_letter 转诊信
- medication_list 用药清单（时间线核对）
- followup_plan 复诊计划

所有事实均带事件日期 / 来源；不调用模型，不生成诊断或处方。DOCX 由标准库
直接生成 OOXML，不引入额外依赖，云端可部署。
"""
from __future__ import annotations

import html
import io
import zipfile
from datetime import datetime
from typing import Any
from xml.sax.saxutils import escape as xml_escape

from app.services import medication

DOC_TYPES: dict[str, dict[str, str]] = {
    "handoff_summary": {
        "title": "MedThread 就医摘要（医护交接）",
        "short": "就医摘要",
        "filename": "MedThread_handoff_summary",
    },
    "referral_letter": {
        "title": "MedThread 转诊信（医护参考）",
        "short": "转诊信",
        "filename": "MedThread_referral_letter",
    },
    "medication_list": {
        "title": "MedThread 用药清单（时间线核对）",
        "short": "用药清单",
        "filename": "MedThread_medication_list",
    },
    "followup_plan": {
        "title": "MedThread 复诊计划（时间线依据）",
        "short": "复诊计划",
        "filename": "MedThread_followup_plan",
    },
}

DISCLAIMER = (
    "本文件由 MedThread 根据机构档案与时间化记录自动整理，仅作健康信息整理与就医沟通参考，"
    "不构成诊断或处方，不能替代医生面诊；自述/上传文档内容未由医护核实，请以临床判断为准。"
    "身份字段已按当前查看角色做 RBAC 过滤与脱敏；如出现胸痛、呼吸困难、意识不清、说话不清或一侧无力等，"
    "请立即拨打香港 999（内地 120）或前往急症室/急诊。"
)


def _clean_list(values: Any) -> list[str]:
    if isinstance(values, list):
        out = [str(x).strip() for x in values if str(x).strip()]
    else:
        s = str(values or "").strip()
        out = [x.strip() for x in s.replace("、", ",").replace("，", ",").split(",") if x.strip()]
    return [x for x in out if x not in ("（无记录）", "<无权限>", "未记录", "无", "None", "null")]


def _record_fields(rec: dict) -> dict:
    """兼容 masked_record 与患者上下文里的中文字段。"""
    rec = rec or {}
    fields = rec.get("fields") if isinstance(rec.get("fields"), dict) else rec
    def pick(*keys: str) -> Any:
        for k in keys:
            if k in fields and fields[k] not in (None, ""):
                return fields[k]
        return ""
    return {
        "name": pick("name", "姓名"),
        "mrn": pick("mrn", "病历号"),
        "diagnosis": pick("diagnosis", "诊断"),
        "medications": pick("medications", "当前用药"),
        "allergies": pick("allergies", "过敏史"),
        "care_notes": pick("care_notes", "护理要点"),
        "abnormal_events": pick("abnormal_events", "异常事件"),
    }


def _event_line(e: dict) -> str:
    src_map = {"chat": "自述/对话", "document": "上传文档", "manual": "手动记录", "clinic": "机构记录"}
    src = src_map.get(str(e.get("source_type") or ""), str(e.get("source_type") or "记录"))
    if e.get("source_ref"):
        src += f"（{e.get('source_ref')}）"
    title = str(e.get("title") or "").strip()
    content = str(e.get("content") or "").strip()
    detail = title if title and title in content else (f"{title}｜{content}" if title and content else (title or content))
    return f"{e.get('event_date')}｜{detail[:160]}｜来源：{src}"


def _med_safety_notes(current_meds: list[str], allergies: list[str]) -> list[str]:
    notes: list[str] = []
    cur = [m for m in current_meds if m]
    for i, a in enumerate(cur):
        for b in cur[i + 1:]:
            try:
                res = medication.check_interaction(a, b)
                if res.get("details"):
                    notes.append(f"{a} + {b}：{'；'.join(res['interactions'])}")
                else:
                    notes.append(f"{a} + {b}：药典未提示已知相互作用（仍需医生/药师核对剂量与适应症）")
            except medication.MedicationNotFound:
                notes.append(f"{a} + {b}：药典未收录其中药物，无法自动核对，请药师核对")
            except medication.DrugDataError:
                notes.append(f"{a} + {b}：药典数据不可用，未完成自动核对")
    for al in allergies:
        for m in cur:
            if al and (al in m or m in al):
                notes.append(f"过敏史「{al}」与当前用药「{m}」名称匹配，请医生/药师立即核对")
    if not notes:
        notes.append("当前用药不足两种或未记录，未发现可自动核对的项目；请医生/药师按完整药单核对。")
    return notes


def _followup_window(tl: dict, alerts: dict) -> list[str]:
    out: list[str] = []
    if alerts.get("requires_emergency"):
        out.append("存在需立即处理的提示：请立即前往急症室/急诊或拨打 999（内地 120），不要等待常规复诊。")
    for a in alerts.get("alerts") or []:
        if a.get("level") == "urgent":
            out.append("尽快复诊：" + a["text"])
    lv = tl.get("latest_vitals") or {}
    bp = lv.get("血压")
    if bp and not alerts.get("requires_emergency"):
        sys_v, dia_v = bp.get("systolic"), bp.get("diastolic")
        if sys_v is not None and sys_v >= 140 or (dia_v is not None and dia_v >= 90):
            out.append(f"血压最新读数 {bp.get('raw')}（{bp.get('event_date')}）仍高于 140/90：建议 1–2 周内由主诊医生复评，并带上连续家庭血压记录。")
        elif sys_v is not None:
            out.append(f"血压最新读数 {bp.get('raw')}（{bp.get('event_date')}）：若读数稳定且无不适，按主诊医生既定复诊安排；如再次升高或症状反复，提前复诊。")
    if not out:
        out.append("按主诊医生既定复诊时间安排；如症状加重、出现新症状或读数明显波动，请提前复诊。")
    return out


def _profile_notes(profile: dict | None) -> list[str]:
    """长期记忆里的个人情况/自述用药，供交付文档显式标注“用户自述、未核实”。"""
    p = profile or {}
    out: list[str] = []
    bits: list[str] = []
    if isinstance(p.get("age_years"), int):
        bits.append(f"{p['age_years']}岁")
    bits.extend([str(x) for x in (p.get("life_stage") or []) if x])
    if bits:
        out.append("个人情况（长期记忆·用户自述，未核实）：" + "、".join(bits))
    if p.get("active_medications"):
        out.append("自述正在用药（已并入当前用药核对）：" + "、".join(p["active_medications"]))
    if p.get("stopped_medications"):
        out.append("自述已停用（已从当前用药移除）：" + "、".join(p["stopped_medications"]))
    if p.get("allergies"):
        out.append("自述过敏史（已并入过敏核对）：" + "、".join(p["allergies"]))
    return out


def _special_population_notes(profile: dict | None) -> list[str]:
    p = profile or {}
    notes: list[str] = []
    age = p.get("age_years")
    if isinstance(age, int):
        if age >= 65:
            notes.append(f"年龄 {age} 岁（65 岁及以上）：多种用药与剂量需医生/药师重点核对，避免自行加减。")
        elif age < 18:
            notes.append(f"年龄 {age} 岁（未成年人）：用药需儿科医生/药师按体重与年龄评估。")
    for stage in p.get("life_stage") or []:
        if stage in ("怀孕", "备孕"):
            notes.append(f"{stage}：用药前请产科/医生/药师核对妊娠期安全性，不要自行用药或停药。")
        elif stage == "哺乳期":
            notes.append("哺乳期：部分药物可进入乳汁，用药前请医生/药师核对哺乳期安全性。")
        elif stage in ("透析", "化疗", "放疗", "手术后"):
            notes.append(f"{stage}：器官功能与药物清除可能改变，剂量与相互作用需专科医生/药师核对。")
    return notes


def build_document(
    patient_id: str,
    masked_record: dict,
    timeline: dict,
    doc_type: str = "handoff_summary",
    *,
    role: str = "",
    question: str = "",
    generated_at: datetime | None = None,
) -> dict:
    """构建结构化交付文档（含 markdown / html / docx 字节）。"""
    if doc_type not in DOC_TYPES:
        raise ValueError(f"未知文档类型：{doc_type}")
    meta_doc = DOC_TYPES[doc_type]
    rec = _record_fields(masked_record)
    tl = timeline or {}
    events = tl.get("events") or []
    alerts = tl.get("clinical_alerts") or {}
    allergies_rec = _clean_list(rec["allergies"])
    allergies_all = _clean_list((tl.get("allergies") or {}).get("all"))
    for a in allergies_rec:
        if a not in allergies_all:
            allergies_all.insert(0, a)
    meds_obj = tl.get("medications") or {}
    current_meds = _clean_list(meds_obj.get("current"))
    if not current_meds:
        current_meds = _clean_list(rec["medications"])
    mem_info = tl.get("memory") if isinstance(tl.get("memory"), dict) else {}
    profile = mem_info.get("profile") if isinstance(mem_info.get("profile"), dict) else {}
    profile_lines = _profile_notes(profile)
    special_notes = _special_population_notes(profile)
    now = generated_at or datetime.now().astimezone()
    gen_text = now.strftime("%Y-%m-%d %H:%M")
    date_range = tl.get("date_range") or {}
    range_text = (f"{date_range.get('start')} 至 {date_range.get('end')}"
                  if date_range.get("start") else "暂无时间线事件")

    meta_lines = [
        f"患者编号：{patient_id}",
        f"查看角色：{role or '未标注'}　｜　生成时间：{gen_text}",
        f"依据：机构档案（已按角色脱敏）+ 时间化患者记忆（{tl.get('total', 0)} 条，{range_text}）"
        + (f" + 长期记忆（{mem_info.get('count', 0)} 条用户自述，未由医护核实）" if mem_info else ""),
    ]
    if question:
        meta_lines.append(f"本次交付触发问题：{question[:160]}")
    meta_lines.append("提示：每条事实均标注事件发生日期（event_date）与来源；录入时间不等于发生时间。")

    sections: list[tuple[str, list[str]]] = []
    if doc_type == "handoff_summary":
        sections.append(("一、基本信息与过敏/用药", [
            f"患者编号：{patient_id}" + (f"｜病历号：{rec['mrn']}" if rec["mrn"] else ""),
            "主要问题/诊断：" + (rec["diagnosis"] or "未记录（需向患者核实）"),
            "过敏史（档案）：" + ("、".join(allergies_rec) if allergies_rec else "未记录"),
            "过敏史（合并时间线）：" + ("、".join(allergies_all) if allergies_all else "未记录/未提及"),
            "当前用药（时间线推导）：" + ("、".join(current_meds) if current_meds else "未记录，请核实"),
            "机构档案记录用药：" + ("、".join(_clean_list(rec["medications"])) if _clean_list(rec["medications"]) else "未记录"),
            *profile_lines,
            *(["特殊人群用药提示：" + "；".join(special_notes)] if special_notes else []),
        ]))
        sections.append(("二、按事件日期排列的时间线", [_event_line(e) for e in events[-15:]] or ["暂无带日期的事件记录。"]))
        sections.append(("三、最新状态与变化", [
            tl.get("latest_summary") or "暂无足够记录形成最新状态。",
            *[c.get("text", "") for c in (tl.get("changes") or []) if c.get("text")],
        ]))
        sections.append(("四、需核实与冲突", list(tl.get("conflicts") or []) or ["未发现档案与时间线之间的明显冲突；仍请向患者核实过敏与当前用药。"]))
    elif doc_type == "referral_letter":
        sections.append(("致：接诊医生 / 家庭医生 / 急症室评估团队", [
            f"患者编号：{patient_id}" + (f"｜病历号：{rec['mrn']}" if rec["mrn"] else ""),
            f"转介日期：{now.strftime('%Y-%m-%d')}",
            "转介事由：根据患者截至最新事件日期的记录，整理病情变化、用药与风险信息，供接诊团队评估；本信不替代医生诊断。",
        ]))
        sections.append(("一、主要问题与时间线（按事件日期）", [
            "已知诊断/问题：" + (rec["diagnosis"] or "未记录"),
            *([_event_line(e) for e in events[-12:]] or ["暂无带日期的事件记录，建议接诊时补充本次起病经过与既往检查。"]),
        ]))
        sections.append(("二、最新生命体征与变化", [
            tl.get("latest_summary") or "暂无可用的最新生命体征记录。",
            *[c.get("text", "") for c in (tl.get("changes") or []) if c.get("text")],
        ]))
        sections.append(("三、用药与过敏（请接诊时核对）", [
            "过敏史：" + ("、".join(allergies_all) if allergies_all else "未记录/未提及，请核实"),
            "当前用药（时间线推导）：" + ("、".join(current_meds) if current_meds else "未记录"),
            "近期用药变化：" + ("；".join(c.get("text", "") for c in (meds_obj.get("changes") or [])) or "无记录"),
            *profile_lines,
            *(_med_safety_notes(current_meds, allergies_all)[:4] if doc_type == "referral_letter" else []),
            *(["特殊人群用药提示：" + "；".join(special_notes)] if special_notes else []),
        ]))
        sections.append(("四、需接诊团队关注", [
            *([a.get("text", "") for a in (alerts.get("alerts") or [])] or []),
            *(tl.get("conflicts") or []),
            "患者自述与上传文档未由医护核实；如需用药调整，请由医生面诊后决定。",
        ]))
    elif doc_type == "medication_list":
        sections.append(("一、当前用药（按时间线推导）", [
            "当前用药：" + ("、".join(current_meds) if current_meds else "未记录，请向患者核实"),
            "机构档案用药：" + ("、".join(_clean_list(rec["medications"])) if _clean_list(rec["medications"]) else "未记录"),
            *([f"{c.get('date')}｜{c.get('text')}" for c in (meds_obj.get("changes") or [])] or ["时间线中暂无加药/停药记录。"]),
            *profile_lines,
        ]))
        sections.append(("二、过敏史核对", [
            "过敏史（合并时间线）：" + ("、".join(allergies_all) if allergies_all else "未记录/未提及，请核实"),
            *(tl.get("conflicts") or []),
        ]))
        sections.append(("三、用药安全自动提示（不替代药师审核）", [
            *_med_safety_notes(current_meds, allergies_all),
            *special_notes,
        ]))
        sections.append(("四、需核实", list(tl.get("conflicts") or []) or ["无已知冲突；仍请携带药盒或完整处方供医生/药师核对。"]))
    elif doc_type == "followup_plan":
        sections.append(("一、依据（最新事件日期为准）", [
            tl.get("latest_summary") or "暂无带日期的事件记录。",
            *[c.get("text", "") for c in (tl.get("changes") or []) if c.get("text")],
            *profile_lines,
        ]))
        sections.append(("二、建议复诊时间窗（供参考，最终以医生安排为准）", _followup_window(tl, alerts)))
        sections.append(("三、复诊时建议携带", [
            "本时间线/就医摘要、近期家庭血压/血糖记录（含测量日期与时间）、当前药盒或完整药单。",
            "过敏史与近期新增症状/用药变化清单；如为香港就诊，可携带公立/私营门诊预约记录及药物名单。",
        ]))
        sections.append(("四、日常监测与记录（非处方）", [
            "如医生已建议量血压：可早晚各测一次并记录日期/时间/读数，复诊时交给医生判断；不要自行调整药物剂量。",
            "出现药物不良反应、新症状或读数明显波动时，记录发生日期并及时咨询医生/药师。",
        ]))
        sections.append(("五、需要立即就医的红旗症状", [
            "胸痛、呼吸困难、意识不清、说话不清或一侧无力、大出血、剧烈头痛、持续高热等：请立即拨打香港 999（内地 120）或前往急症室/急诊。",
            *[a.get("text", "") for a in (alerts.get("alerts") or [])],
        ]))

    # 过滤空段落
    sections = [(h, [l for l in body if l]) for h, body in sections]
    md = _render_markdown(meta_doc["title"], meta_lines, sections)
    html_doc = _render_html(meta_doc["title"], meta_lines, sections, now)
    docx_bytes = _render_docx(meta_doc["title"], meta_lines, sections, now)
    suffix = now.strftime("%Y%m%d")
    filename_base = f"{meta_doc['filename']}_{patient_id}_{suffix}"
    return {
        "patient_id": patient_id,
        "doc_type": doc_type,
        "title": meta_doc["title"],
        "short": meta_doc["short"],
        "role": role,
        "generated_at": now.isoformat(timespec="seconds"),
        "timeline_events": tl.get("total", 0),
        "filename_base": filename_base,
        "markdown": md,
        "html": html_doc,
        "docx_bytes": docx_bytes,
        "note": "纯代码整理，不调用模型；所有事实标注事件日期与来源；身份字段已按角色脱敏。",
    }


def _render_markdown(title: str, meta: list[str], sections: list[tuple[str, list[str]]]) -> str:
    lines = [f"# {title}", ""]
    lines.extend(f"> {x}" for x in meta)
    lines.append("")
    for heading, body in sections:
        lines.append(f"## {heading}")
        for x in body:
            lines.append(f"- {x}" if not str(x).startswith(("·", "-")) else str(x))
        lines.append("")
    lines.extend(["---", f"说明：{DISCLAIMER}", ""])
    return "\n".join(lines)


def _render_html(title: str, meta: list[str], sections: list[tuple[str, list[str]]], now: datetime) -> str:
    esc = html.escape
    sec_html = []
    for heading, body in sections:
        items = "".join(f"<li>{esc(str(x))}</li>" for x in body)
        sec_html.append(f"<section><h2>{esc(heading)}</h2><ul>{items}</ul></section>")
    meta_html = "".join(f"<div>{esc(x)}</div>" for x in meta)
    return f"""<!DOCTYPE html>
<html lang="zh-HK">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)}</title>
<style>
  @page {{ size: A4; margin: 16mm; }}
  body {{ font-family: -apple-system, "Segoe UI", "Microsoft YaHei", "PingFang HK", sans-serif;
         color: #1f2a2a; line-height: 1.65; max-width: 860px; margin: 0 auto; padding: 28px 24px; }}
  header {{ border-bottom: 3px solid #0b6e69; padding-bottom: 14px; margin-bottom: 18px; }}
  h1 {{ font-size: 24px; color: #0b6e69; margin: 0 0 10px; }}
  .meta {{ font-size: 12.5px; color: #4b5c5c; background: #f2f8f7; border-radius: 8px; padding: 10px 14px; }}
  .meta div + div {{ margin-top: 3px; }}
  section {{ margin-top: 18px; }}
  h2 {{ font-size: 16px; color: #0b6e69; border-left: 4px solid #0b6e69; padding-left: 10px; margin-bottom: 8px; }}
  ul {{ margin: 0; padding-left: 20px; }}
  li {{ margin: 6px 0; font-size: 14px; }}
  footer {{ margin-top: 24px; padding-top: 12px; border-top: 1px solid #d8e3e2; font-size: 12px; color: #5d6d6d; }}
  @media print {{ body {{ padding: 0; }} section {{ break-inside: avoid; }} }}
</style>
</head>
<body>
<header><h1>{esc(title)}</h1><div class="meta">{meta_html}</div></header>
{"".join(sec_html)}
<footer>生成时间：{now.strftime('%Y-%m-%d %H:%M')}　｜　说明：{esc(DISCLAIMER)}</footer>
</body>
</html>"""


def _docx_paragraph(text: str, style: str | None = None) -> str:
    ppr = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    return f'<w:p>{ppr}<w:r><w:t xml:space="preserve">{xml_escape(str(text))}</w:t></w:r></w:p>'


def _render_docx(title: str, meta: list[str], sections: list[tuple[str, list[str]]], now: datetime) -> bytes:
    body: list[str] = []
    body.append(_docx_paragraph(title, "Title"))
    for x in meta:
        body.append(_docx_paragraph(x, "Meta"))
    for heading, items in sections:
        body.append(_docx_paragraph(heading, "Heading1"))
        for x in items:
            body.append(_docx_paragraph("• " + str(x) if not str(x).startswith(("·", "•")) else str(x)))
    body.append(_docx_paragraph(f"生成时间：{now.strftime('%Y-%m-%d %H:%M')}", "Meta"))
    body.append(_docx_paragraph("说明：" + DISCLAIMER, "Meta"))
    sect = ('<w:sectPr><w:pgSz w:w="11906" w:h="16838"/>'
            '<w:pgMar w:top="1134" w:right="1134" w:bottom="1134" w:left="1134" '
            'w:header="720" w:footer="720" w:gutter="0"/></w:sectPr>')
    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:body>' + "".join(body) + sect + '</w:body></w:document>'
    )
    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:eastAsia="Microsoft YaHei"/>'
        '<w:sz w:val="21"/></w:rPr></w:rPrDefault>'
        '<w:pPrDefault><w:pPr><w:spacing w:after="100" w:line="300" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults>'
        '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style>'
        '<w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:basedOn w:val="Normal"/>'
        '<w:pPr><w:jc w:val="center"/><w:spacing w:after="220"/></w:pPr>'
        '<w:rPr><w:b/><w:sz w:val="36"/><w:color w:val="0B6E69"/></w:rPr></w:style>'
        '<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/>'
        '<w:pPr><w:spacing w:before="260" w:after="100"/><w:outlineLvl w:val="0"/></w:pPr>'
        '<w:rPr><w:b/><w:sz w:val="26"/><w:color w:val="0B6E69"/></w:rPr></w:style>'
        '<w:style w:type="paragraph" w:styleId="Meta"><w:name w:val="Meta"/><w:basedOn w:val="Normal"/>'
        '<w:pPr><w:spacing w:after="60"/></w:pPr><w:rPr><w:sz w:val="18"/><w:color w:val="4B5C5C"/></w:rPr></w:style>'
        '</w:styles>'
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
        '</Types>'
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        '</Relationships>'
    )
    doc_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        '</Relationships>'
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content_types)
        z.writestr("_rels/.rels", rels)
        z.writestr("word/document.xml", document_xml)
        z.writestr("word/styles.xml", styles_xml)
        z.writestr("word/_rels/document.xml.rels", doc_rels)
    return buf.getvalue()


__all__ = ["DOC_TYPES", "build_document", "DISCLAIMER"]
