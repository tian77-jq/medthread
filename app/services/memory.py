"""患者/用户记忆层：工作记忆 + 长期记忆 + 会话滚动摘要。

三层分工
--------
1. **工作记忆**：当前会话最近几轮完整问答（``conversation_turns``）+ 当前情绪/口吻状态。
2. **长期记忆**：从用户自述中抽取的稳定信息（过敏、用药、慢病、家族史、个人情况、
   沟通偏好、健康目标、近期不适），按 ``patient:<id>`` 或 ``session:<sid>`` 隔离存入 SQLite。
   只保存用户明确说过的信息，标注“用户自述”，不替换机构患者档案，也不会跨患者读取。
3. **摘要化**：当会话超过最近窗口（默认 4 轮）后，把更早轮次压成滚动摘要
   （``session_summaries``），模型看到“较早摘要 + 最近完整轮次”，既记住前情又不无限塞上下文。

所有抽取与摘要都在代码层完成，不额外调用模型、不增加延迟；模型只负责在回答时使用这些记忆。
"""
from __future__ import annotations

import copy
import re
from datetime import datetime

KIND_ZH = {
    "allergy": "过敏史",
    "medication": "正在用药",
    "condition": "健康状况",
    "family_history": "家族史",
    "profile": "个人情况",
    "preference": "沟通偏好",
    "goal": "健康目标",
    "symptom": "近期不适",
    "other": "其他记忆",
}

_MEMORY_LIMIT = 40
_SUMMARY_KEEP_RECENT = 4
_SUMMARY_MAX_CHARS = 600

_QUESTION_WORDS = re.compile(
    r"吗|呢|怎么|什么|多少|是否|是不是|能不能|可以|能否|要不要|该不该|如何|为什么|"
    r"多久|哪天|哪种|哪个|请问|帮我|想知道|需要注意|要紧|严重|怎么办|好不好|行不行"
)
_NEGATION = re.compile(r"没有|没吃|未|不过敏|无过敏|停用|停了|不再吃|不吃了|不能吃|不可以吃")
_THIRD_PARTY = re.compile(
    r"(我爸|我妈|我父亲|我母亲|父亲|母亲|孩子|儿子|女儿|老公|老婆|丈夫|妻子|"
    r"爷爷|奶奶|外公|外婆|哥哥|姐姐|弟弟|妹妹)"
)

_CONDITIONS = (
    "高血压", "糖尿病", "冠心病", "高血脂", "高胆固醇", "哮喘", "慢阻肺", "甲亢", "甲减",
    "甲状腺结节", "慢性肾病", "痛风", "贫血", "抑郁症", "焦虑症", "乙肝", "丙肝", "肿瘤",
    "癌症", "心律失常", "房颤", "脑梗", "中风", "骨质疏松", "关节炎", "胃溃疡",
    "胃食管反流", "脂肪肝", "肥胖",
)
_CONDITION_RE = "|".join(sorted([re.escape(x) for x in _CONDITIONS], key=len, reverse=True))
_SYMPTOMS = (
    "头晕", "乏力", "头疼", "头痛", "失眠", "睡不着", "咳嗽", "发烧", "发热", "胸闷",
    "心慌", "胃痛", "腹痛", "恶心", "呕吐", "腹泻", "便秘", "关节痛", "腰疼", "背痛",
    "耳鸣", "视物模糊",
)
_SYMPTOM_RE = "|".join(sorted([re.escape(x) for x in _SYMPTOMS], key=len, reverse=True))

_EN_CONDITION = (
    r"hypertension|diabetes|asthma|high cholesterol|coronary heart disease|"
    r"chronic kidney disease|gout|anemia|depression|anxiety|hypothyroidism|hyperthyroidism"
)

_GENERIC_VALUES = {
    "药", "吃药", "什么", "点", "些", "这个", "那个", "它", "他", "她", "过敏药",
}

# 明确停药：记作 medication=stopped，不能像普通否定句那样直接丢掉。
_STOP_PATTERNS = (
    re.compile(r"(?:停用|停了|停止|已停|停掉|停服|不再吃|不再服用|不再用|不吃了)\s*"
               r"([A-Za-z\u4e00-\u9fff·\-]{2,18})"),
    re.compile(r"([A-Za-z\u4e00-\u9fff·\-]{2,18})\s*(?:已停|停了|停用|停掉了|不再吃了?|不吃了)"),
)
_EN_STOP = re.compile(
    r"\b(?:i\s+)?(?:stopped|discontinued|quit)\s+(?:taking\s+)?([A-Za-z][A-Za-z0-9\- ]{1,24})\b"
    r"|\bno\s+longer\s+taking\s+([A-Za-z][A-Za-z0-9\- ]{1,24})\b",
    re.I,
)


def _clean_med_value(raw: str) -> str:
    v = re.sub(r"\s+", " ", (raw or "").strip(" ：:，,。；;"))
    v = re.sub(r"^(我|本人|患者|已经|已|把|目前|现在|长期|正在|一直|规律|了|的)+", "", v)
    v = re.sub(r"(?:了|的|药片|胶囊|(?:肠溶|缓释|控释|分散|咀嚼|泡腾|薄膜衣)?片)$", "", v).strip()
    v = re.split(r"每天|一日|一次|一片|两片|半片|\d|毫克|mg", v)[0].strip(" ：:，,。；;了")
    return v[:30]


_MED_NAME_SUFFIX = re.compile(
    r"(?:药|片|胶囊|颗粒|冲剂|口服液|丸|散|膏|贴|喷雾|吸入剂|注射液|针|滴眼液|软膏|乳膏|凝胶|栓|膜|剂|"
    r"林|平|尔|汀|坦|利|嗪|唑|芬|洛|雷|韦|酯|酸|素|糖|钙|铁|锌|镁|钾|钠|碘|胺|酮|醇|肽|酶|菌|苗|胍|脲|"
    r"明|隆|帕|尼|昔|辛|啶|喹|嘧|啡|因|松|龙|布|他汀|单抗|胰岛素|维生素|保健品)$"
)
_MED_TEXT_STOP = re.compile(r"后|之后|完|出现|导致|引起|不舒服|脸肿|咳|喘|痛|晕|吐|泻|红|肿|发热|发烧")


def _looks_like_med_name(name: str) -> bool:
    s = (name or "").strip()
    if len(s) < 2 or len(s) > 30 or s in _GENERIC_VALUES:
        return False
    if _MED_TEXT_STOP.search(s):
        return False
    return bool(_MED_NAME_SUFFIX.search(s))


def _extract_stopped_meds(clause: str) -> list[str]:
    c = clause or ""
    if "?" in c or "？" in c:
        return []
    # “能不能停药/可以停吗”是咨询，不是已停药事实
    if re.search(r"(能不能|可以|能否|要不要|该不该|是否|能|可不可以).{0,6}(停|停药|停用|停止)", c):
        return []
    out: list[str] = []
    for m in _STOP_PATTERNS:
        for hit in m.finditer(c):
            raw = hit.group(1)
            # “停用阿司匹林后出现胃痛”这类仍是在说已停药；保留
            for part in _split_meds(raw):
                name = _clean_med_value(part)
                if name and name not in _GENERIC_VALUES and name not in out:
                    out.append(name)
    return out


def _now_date() -> str:
    return datetime.now().strftime("%Y-%m-%d")


def normalize_value(value: str) -> str:
    """归一化用于去重：小写、去空白和首尾标点。"""
    v = (value or "").strip().lower()
    v = re.sub(r"[\s，,。；;！!？?、]+", "", v)
    return v.strip("的了呢吧啊")


def _clauses(text: str) -> list[str]:
    return [c.strip() for c in re.split(r"[，,。；;！!\n]+", text or "") if c.strip()]


def _is_question(clause: str) -> bool:
    c = clause.strip()
    if "?" in c or "？" in c:
        return True
    if _QUESTION_WORDS.search(c):
        return True
    if re.match(r"^(what|how|can|could|should|is|are|do|does|why|when|which)\b", c, re.I):
        return True
    return False


def _add(out: list[dict], kind: str, value: str, clause: str,
         normalized: str | None = None, *, action: str = "add",
         status: str = "active") -> None:
    v = re.sub(r"\s+", " ", (value or "").strip(" ：:，,。；;"))
    if not v or len(v) < 1 or len(v) > 30 or v in _GENERIC_VALUES:
        return
    norm = normalized or normalize_value(v)
    if not norm or any(x["kind"] == kind and x["normalized"] == norm for x in out):
        return
    out.append({
        "kind": kind,
        "value": v[:30],
        "normalized": norm[:60],
        "source_text": clause[:160],
        "action": action,
        "status": status,
    })


def _split_meds(value: str) -> list[str]:
    return [p.strip() for p in re.split(r"和|、|及|与|,|，|/", value) if p.strip()]


def _extract_clause(clause: str, out: list[dict]) -> None:
    if _is_question(clause):
        return
    c = clause.strip()
    is_english = bool(re.search(r"[A-Za-z]", c)) and len(re.findall(r"[\u4e00-\u9fff]", c)) == 0

    if is_english:
        _extract_english(c, out)
        return

    # 第三方亲属：单独记为家族史，不误记到当前患者头上
    m_rel = _THIRD_PARTY.search(c)
    if m_rel:
        rel_raw = m_rel.group(1)
        rel = {
            "我爸": "父亲", "我父亲": "父亲", "我妈": "母亲", "我母亲": "母亲",
            "老公": "丈夫", "老婆": "妻子",
        }.get(rel_raw, rel_raw)
        m_cond = re.search(rf"(?:有|患|得过|确诊为?|存在)\s*({_CONDITION_RE})", c)
        if m_cond:
            _add(out, "family_history", f"{rel}：{m_cond.group(1)}", c)
        return

    stopped = _extract_stopped_meds(c)
    if stopped:
        for med in stopped:
            _add(out, "medication", med, c, normalized=normalize_value(med),
                 action="stop", status="stopped")
        return

    if _NEGATION.search(c):
        return

    # 过敏史（「抗过敏药」等是药名，不是过敏史；过滤动词/代词碎片）
    allergy_text = re.sub(r"抗?过敏(?:药|史|体质|反应|性(?:鼻炎|哮喘|休克)?|原)", " ", c)
    m = re.search(r"(?:我|本人|患者)?\s*(?:对|有)?\s*([A-Za-z\u4e00-\u9fff·\-]{1,10}?)\s*过敏", allergy_text)
    if m:
        val = m.group(1).strip(" ：:，,。；;的")
        val = re.sub(r"^(?:(?:我|本人|患者|明确|曾经|以前|之前)\s*)*(?:对|有)?\s*", "", val).strip(" ：:，,。；;的")
        bad = re.search(r"[能可以吞吃服自己就抗药个没会是要想先再看问说给让把被无不很都也还]", val)
        if val and not bad and val not in ("是否", "不", "会", "容易", "皮肤", "药物", "食物"):
            _add(out, "allergy", val, c)

    # 正在服用的药物（只记自述，不记“能吃什么/怎么吃”；只收像药名的片段，避免把食物/症状当药）
    m = re.findall(
        r"(?:我|本人|患者)?\s*(?:正在|在|长期|每天|一直|规律)?\s*(?:吃了|服了|用了|吃|服用|用)\s*"
        r"([A-Za-z\u4e00-\u9fff·\-]{2,18}?)"
        r"(?=$|每天|一日|一次|一片|两片|半片|\d|毫克|mg|后|之后|完|就|会|出现|导致|引起|过敏|不舒服|咳|喘|痛|晕|吐|泻|肿|[，,。；;！!？?])",
        c,
    )
    for raw in m:
        for med in _split_meds(raw):
            cleaned = _clean_med_value(med)
            if cleaned not in ("饭", "水", "药", "东西", "点", "些") and _looks_like_med_name(cleaned):
                _add(out, "medication", cleaned, c)

    # 慢病 / 健康状况
    m = re.search(rf"(?:我|本人|患者)?\s*(?:有|患有|确诊为?|得了|存在)\s*({_CONDITION_RE})", c)
    if m:
        _add(out, "condition", m.group(1), c)
    m = re.search(rf"({_CONDITION_RE})\s*病史", c)
    if m:
        _add(out, "condition", m.group(1), c)

    # 个人情况：年龄、孕产、哺乳
    m = re.search(r"(?:我|本人|患者)?\s*(?:今年|现在)?\s*(\d{1,3})\s*岁", c)
    if m and (re.search(r"我|本人|患者|今年|现在", c)):
        _add(out, "profile", f"{m.group(1)}岁", c, normalized=f"{m.group(1)}岁")
    m = re.search(
        r"(?:我|本人|患者)?\s*(怀孕|备孕|哺乳期)(?:了|中|呢|啊)?(?:\s*\d+\s*周)?|"
        r"(?:我|本人|患者)?\s*(?:在哺乳|在备孕|孕\s*\d+\s*周)",
        c,
    )
    if m:
        val = m.group(1) or m.group(2)
        val = re.sub(r"\s+", "", val)
        if val == "在备孕":
            val = "备孕"
        elif val == "在哺乳":
            val = "哺乳期"
        _add(out, "profile", val, c)
    m = re.search(r"(?:我|本人|患者)?\s*(?:在做|需要)?\s*(透析|化疗|放疗|手术后)", c)
    if m:
        _add(out, "profile", m.group(1), c)

    # 沟通偏好
    m = re.search(r"(?:我)?(?:喜欢|希望|习惯|更愿意|偏好)\s*(简短|简洁|简单|详细|通俗|专业|正式|英文|中文|粤语|广东话|普通话)", c)
    if m:
        _add(out, "preference", m.group(1), c)
    m = re.search(r"(?:请|以后|今后)?\s*(?:用|说)\s*(英文|中文|粤语|广东话|普通话|繁体|简体)(?:回答|解释|交流)?", c)
    if m and not _is_question(c):
        _add(out, "preference", m.group(1), c)
    m = re.search(r"(?:回答|解释)(简短|简洁|简单|详细|通俗|专业|正式)(?:一点|些|点)?", c)
    if m:
        _add(out, "preference", m.group(1), c)

    # 健康目标
    m = re.search(
        r"(?:我想|我要|我打算|我的目标是|希望可以?)\s*"
        r"(戒烟|戒酒|减重|减肥|控制体重|降血压|降血糖|降血脂|控制血糖|改善睡眠|多运动|按时吃药|规律作息)",
        c,
    )
    if m:
        _add(out, "goal", m.group(1), c)

    # 近期不适（只记明确的自我陈述）
    m = re.search(
        r"(?:我|本人|患者)\s*(?:最近|这几天|总是|经常|一直|有点|有些|最近总是|最近一直)*\s*"
        rf"(?:有点|有些)?\s*({_SYMPTOM_RE})",
        c,
    )
    if m:
        _add(out, "symptom", m.group(1), c)


def _extract_english(clause: str, out: list[dict]) -> None:
    c = clause.strip()
    if c.endswith("?") or re.match(r"^(what|how|can|could|should|is|are|do|does|why|when|which)\b", c, re.I):
        return
    m_stop = _EN_STOP.search(c)
    if m_stop:
        raw_stop = m_stop.group(1) or m_stop.group(2) or ""
        # 英文停药短语常跟时间/原因（last week / because of ...），先截断再清洗，
        # 避免把 “aspirin last week because” 整段当成药名，导致旧剂量记录没被停用。
        raw_stop = re.split(
            r"\b(?:last|yesterday|today|tonight|this|that|these|those|because|due|since|as|after|for|and|about|around|when|while|if|to|of)\b",
            raw_stop, maxsplit=1, flags=re.I,
        )[0]
        med = _clean_med_value(raw_stop)
        if med and med.lower() not in _GENERIC_VALUES:
            _add(out, "medication", med, c, normalized=normalize_value(med),
                 action="stop", status="stopped")
        return
    if re.search(r"\b(not|no|never|don'?t|doesn'?t|does not|do not)\b", c, re.I):
        return
    m = re.search(r"\ballergic\s+to\s+([A-Za-z][A-Za-z0-9\- ]{1,24})", c, re.I)
    if m:
        _add(out, "allergy", m.group(1).strip(), c)
    m = re.search(r"\b(?:i\s+(?:take|am taking|have been taking|started)|patient takes)\s+"
                  r"([A-Za-z][A-Za-z0-9\- ]{1,24}?)(?=\s+(?:daily|every day|once|twice|for)\b|$)", c, re.I)
    if m:
        _add(out, "medication", m.group(1).strip(), c)
    m = re.search(rf"\b(?:i\s+have|diagnosed with|patient has)\s+({_EN_CONDITION})\b", c, re.I)
    if m:
        _add(out, "condition", m.group(1).lower(), c)
    m = re.search(r"\b(?:i am|i'm)\s+(\d{1,3})\s+years?\s+old\b", c, re.I)
    if m:
        _add(out, "profile", f"{m.group(1)}岁", c, normalized=f"{m.group(1)}岁")
    if re.search(r"\b(i am|i'm)\s+pregnant\b", c, re.I):
        _add(out, "profile", "怀孕", c)
    if re.search(r"\b(i am|i'm)\s+breastfeeding\b", c, re.I):
        _add(out, "profile", "哺乳期", c)
    m = re.search(r"\b(?:i prefer|please answer)\s+(brief|short|simple|plain|detailed|professional|in english|in chinese)\b", c, re.I)
    if m:
        _add(out, "preference", m.group(1).lower(), c)
    m = re.search(r"\b(?:i want to|i'm trying to|my goal is to)\s+"
                  r"(lose weight|quit smoking|quit drinking|lower my blood pressure|lower my blood sugar|sleep better)\b", c, re.I)
    if m:
        _add(out, "goal", m.group(1).lower(), c)


def extract_memories(text: str) -> list[dict]:
    """从用户这句话里抽取可长期保存的自述信息（确定性规则，不调模型）。"""
    out: list[dict] = []
    for clause in _clauses(text or ""):
        _extract_clause(clause, out)
    return out


def prompt_block(memories: list[dict], limit: int = 20) -> list[dict]:
    """把长期记忆整理成给模型看的精简结构（含已停用标记，避免把停药当成仍在吃）。"""
    out = []
    for m in (memories or [])[:limit]:
        item = {
            "type": KIND_ZH.get(m.get("kind", ""), "其他记忆"),
            "value": m.get("value", ""),
            "source": "用户自述（未由医护核实）",
        }
        if m.get("status") == "stopped":
            item["status"] = "已停用"
        if m.get("updated_at"):
            try:
                item["updated"] = datetime.fromtimestamp(float(m["updated_at"])).strftime("%Y-%m-%d")
            except (ValueError, OSError, TypeError):
                pass
        out.append(item)
    return out


def public_item(m: dict) -> dict:
    """给 API / 前端展示的长期记忆条目（不含内部 source_text 原文）。"""
    return {
        "id": m.get("id"),
        "type": KIND_ZH.get(m.get("kind", ""), "其他记忆"),
        "kind": m.get("kind", "other"),
        "value": m.get("value", ""),
        "status": m.get("status", "active"),
        "updated_at": m.get("updated_at"),
        "stopped_at": m.get("stopped_at") or 0,
        "last_used_at": m.get("last_used_at") or 0,
        "use_count": int(m.get("use_count") or 0),
    }


def profile_snapshot(items: list[dict] | None) -> dict:
    """把长期记忆压成一份结构化「用户画像」快照（代码生成，供工作记忆/工具/交付文档共用）。

    只保存从自述中抽取的临床与沟通特征，不包含 source_text、姓名、电话、身份证等原文。
    """
    snap: dict = {
        "age_years": None, "life_stage": [], "allergies": [],
        "active_medications": [], "stopped_medications": [],
        "conditions": [], "preferences": [], "goals": [],
        "recent_symptoms": [], "family_history": [],
    }
    for m in (items or []):
        kind = str(m.get("kind") or "")
        val = re.sub(r"\s+", " ", str(m.get("value") or "")).strip()
        if not val:
            continue
        status = str(m.get("status") or "active")
        if kind == "profile":
            ma = re.fullmatch(r"(\d{1,3})\s*岁", val)
            if ma:
                age = int(ma.group(1))
                if 0 <= age <= 120:
                    snap["age_years"] = age
            elif val not in snap["life_stage"]:
                snap["life_stage"].append(val)
        elif kind == "allergy":
            if status == "active" and val not in snap["allergies"]:
                snap["allergies"].append(val)
        elif kind == "medication":
            bucket = "stopped_medications" if status == "stopped" else "active_medications"
            if val not in snap[bucket]:
                snap[bucket].append(val)
        elif kind == "condition" and status == "active":
            if val not in snap["conditions"]:
                snap["conditions"].append(val)
        elif kind == "preference" and status == "active":
            if val not in snap["preferences"]:
                snap["preferences"].append(val)
        elif kind == "goal" and status == "active":
            if val not in snap["goals"]:
                snap["goals"].append(val)
        elif kind == "symptom" and status == "active":
            if val not in snap["recent_symptoms"]:
                snap["recent_symptoms"].append(val)
        elif kind == "family_history" and status == "active":
            if val not in snap["family_history"]:
                snap["family_history"].append(val)
    return snap


def merge_into_timeline(tl: dict | None, items: list[dict] | None) -> dict:
    """把长期记忆（自述，含已停用）并入时间线视图，供风险/用药核对/交付文档使用。

    - 自述正在用药：补入 current（去重）；自述已停用：从 current 移除；
    - 自述过敏/慢病/个人情况：补入对应字段；
    - 自述与机构档案不一致：追加到 conflicts（标“长期记忆（用户自述）”，请核实）；
    - 不改动 events 与事件日期，时间线仍以 event_date 为主。
    """
    out = copy.deepcopy(tl or {})
    snap = profile_snapshot(items)
    active_count = sum(1 for m in (items or []) if (m.get("status") or "active") == "active")
    stopped_count = sum(1 for m in (items or []) if m.get("status") == "stopped")

    meds = out.setdefault("medications", {})
    current = list(meds.get("current") or [])
    stopped_self = set(snap["stopped_medications"])
    current = [x for x in current if x not in stopped_self]
    for drug in snap["active_medications"]:
        if drug not in current:
            current.append(drug)
    meds["current"] = current
    meds["self_reported_active"] = list(snap["active_medications"])
    meds["self_reported_stopped"] = list(snap["stopped_medications"])

    al = out.setdefault("allergies", {})
    all_list = list(al.get("all") or [])
    for a in snap["allergies"]:
        if a not in all_list:
            all_list.append(a)
    al["all"] = all_list
    al["self_reported"] = list(snap["allergies"])

    conds = list(out.get("conditions") or [])
    for c in snap["conditions"]:
        if c not in conds:
            conds.append(c)
    out["conditions"] = conds

    conflicts = list(out.get("conflicts") or [])
    rec_meds = list(meds.get("record") or [])
    rec_allergies = list((al.get("record") or []))
    for drug in snap["active_medications"]:
        if rec_meds and drug not in rec_meds:
            msg = f"长期记忆（用户自述）记录正在使用「{drug}」，机构档案未记录，请核实并考虑更新档案"
            if msg not in conflicts:
                conflicts.append(msg)
    for drug in snap["stopped_medications"]:
        if drug in rec_meds:
            msg = f"用户自述已停用「{drug}」，但机构档案仍列为当前用药，请核实"
            if msg not in conflicts:
                conflicts.append(msg)
    for a in snap["allergies"]:
        if a not in rec_allergies:
            msg = f"长期记忆（用户自述）提及对「{a}」过敏，机构档案未记录，请核实并考虑更新档案"
            if msg not in conflicts:
                conflicts.append(msg)
    out["conflicts"] = conflicts

    profile_bits: list[str] = []
    if snap["age_years"] is not None:
        profile_bits.append(f"{snap['age_years']}岁")
    profile_bits.extend(snap["life_stage"])
    parts: list[str] = []
    if profile_bits:
        parts.append("个人情况：" + "、".join(profile_bits))
    if snap["active_medications"]:
        parts.append("自述正在用药：" + "、".join(snap["active_medications"]))
    if snap["stopped_medications"]:
        parts.append("自述已停用：" + "、".join(snap["stopped_medications"]))
    if snap["allergies"]:
        parts.append("自述过敏：" + "、".join(snap["allergies"]))
    self_line = "长期记忆（用户自述，未由医护核实）：" + "；".join(parts) if parts else ""
    out["memory"] = {
        "count": active_count, "stopped_count": stopped_count,
        "profile": snap, "self_reported_summary": self_line,
    }
    if self_line and self_line not in str(out.get("latest_summary") or ""):
        base = str(out.get("latest_summary") or "").strip()
        out["latest_summary"] = (base + ("" if (not base or base.endswith("。")) else "。") + self_line + "。")
    return out


def scope_for(patient_ctx: dict | None, patient_id: str | None,
              session_id: str | None) -> tuple[str | None, str | None]:
    """决定记忆作用域，返回 (memory_key, patient_scope_id)。

    - 指定了患者且通过 RBAC 找到档案：``patient:<ID>``（跨会话长期记忆）；
    - 指定了患者但无权/不存在：不读也不写任何患者记忆；
    - 未指定患者：``session:<会话ID>``（匿名用户在同一浏览器/会话内长期保留）。
    """
    if patient_id:
        if patient_ctx and patient_ctx.get("found") is True:
            return f"patient:{patient_id}", patient_id
        return None, None
    sid = (session_id or "").strip() or "anonymous"
    return f"session:{sid}", None


def _compact(text: str, limit: int) -> str:
    t = re.sub(r"\s+", " ", text or "").strip()
    t = re.sub(r"[*#`]+", "", t)
    return t[:limit] + ("…" if len(t) > limit else "")


def _append_turns(previous: str, turns: list[dict]) -> str:
    lines: list[str] = []
    for t in turns:
        q = _compact(t.get("q", ""), 60)
        a = _compact(t.get("a", ""), 80)
        if q:
            # 摘要保留“用户问了什么、助手建议了什么”，供后续轮次理解指代与避免重复询问
            lines.append(f"· 用户：{q} → 助手：{a}")
    body = "\n".join(lines)
    text = (previous.strip() + "\n" if previous.strip() else "") + body
    if len(text) > _SUMMARY_MAX_CHARS:
        text = text[-_SUMMARY_MAX_CHARS:]
        cut = text.find("\n")
        if cut != -1 and cut < len(text) - 40:
            text = text[cut + 1:]
    return text.strip()


def maybe_update_summary(session_store, session_id: str | None,
                         keep_recent: int = _SUMMARY_KEEP_RECENT,
                         task_id: str = "") -> str | None:
    """把超出最近窗口的旧轮次滚动压成摘要；无新轮次可压时返回 None。

    按 (session_id, task_id) 隔离：同一会话切换患者时摘要不会混入前一位患者的内容。
    """
    if not session_id or session_store is None:
        return None
    tid = (task_id or "")[:64]
    prev = session_store.summary_get(session_id, task_id=tid) or {
        "summary": "", "last_turn_id": 0, "turns_covered": 0,
    }
    turns = session_store.turns_after(session_id, int(prev.get("last_turn_id") or 0), limit=50, task_id=tid)
    if len(turns) <= keep_recent:
        return None
    fold = turns[:-keep_recent]
    if not fold:
        return None
    summary = _append_turns(prev.get("summary", ""), fold)
    session_store.summary_save(
        session_id, summary, int(fold[-1]["id"]),
        int(prev.get("turns_covered") or 0) + len(fold), task_id=tid,
    )
    return summary


__all__ = [
    "KIND_ZH",
    "extract_memories",
    "prompt_block",
    "public_item",
    "profile_snapshot",
    "merge_into_timeline",
    "scope_for",
    "maybe_update_summary",
    "normalize_value",
]