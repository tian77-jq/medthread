"""代码层回答契约：确定「何时简短 / 何时个性化 / 何时紧急」，模型在契约内组织语言。

边界原则（确定性 vs 生成式）：
- 代码负责：安全分诊（红旗/急症/特殊人群）、事实与记忆作用域、工具编排、
  回答模式与长度预算、首屏结构、追问次数上限、最终去重/压缩/格式收口、审计记录。
- 模型负责：理解意图与语境、共情表达、解释因果、按患者画像调整措辞与例子、
  在契约允许的篇幅内生成人话回答；不得编造日期/数值/剂量/政策，不得与代码/工具结果冲突。

本模块只做确定性纯函数，不调用模型，便于单测与回归。
"""
from __future__ import annotations

import re
from typing import Any

# 模式预算（中文按字符计；英文按字符计，适当放宽）
_MODE_BUDGET = {
    "emergency": 430,
    "urgent": 470,
    "concise": 340,
    "personalized": 530,
    "standard": 470,
    "detailed": 760,
}
_MODE_LABEL = {
    "emergency": "紧急行动",
    "urgent": "紧急评估",
    "concise": "简短直答",
    "personalized": "个性化回答",
    "standard": "标准回答",
    "detailed": "分步详细",
}

_EMERGENCY_RE = re.compile(r"999|120|急症室|急诊|A&E|emergency", re.I)
_CRITICAL_RE = re.compile(
    r"999|120|急症室|急诊|立即|马上|立刻|不要自行|切勿|不能自行|停止|停药|换药|"
    r"呼吸困难|气促|胸痛|胸闷|胸口|意识|昏迷|抽搐|惊厥|大出血|呕血|黑便|卒中|中风|"
    r"说话不清|一侧无力|偏瘫|过敏|喉头|嘴唇发紫|发绀|孕|产妇|婴儿|婴幼儿|儿童|小朋友|"
    r"肾|肝|抗凝|华法林|warfarin|阿司匹林|布洛芬|抗血小板|血压|血糖|低血糖|高钾|"
    r"剂量|mg|毫克|微克|毫升|毫升/|次/|小时|体温|℃|°C|2周|24小时|48小时|3天|"
    r"热线|电话|1836|1823|2896|12356|医管局|卫生署|注册|处方|药袋|医生|药师|护士"
)
_ACTION_LINE_RE = re.compile(r"^\s*(?:\d+[.、]|[·•\-]|①|②|③|第一步|第二步|第三步)")
_FILLER_RE = re.compile(
    r"我明白|理解你|别担心|不用太担心|举个例子|比如|例如|此外|另外|总的来说|总之|"
    r"祝你|希望这些|希望对你|建议你多|保持心情|放松心情|慢慢来|辛苦了|听起来"
)
_COMPLEX_RE = re.compile(
    r"报告|化验|检查|单子|指标|表格|填表|怎么填|申请|流程|计划|清单|步骤|比较|区别|"
    r"为什么|怎么回事|怎么办|如何|多久|多少|能不能|可不可以|可以吗|要不要|是否|影响|"
    r"阳性|阴性|潜血|结节|肿瘤|贫血|白细胞|转氨酶|肌酐|胆固醇|血糖|血压|心率|异常|偏高|偏低|复查|肠镜"
)
_SIMPLE_FACT_RE = re.compile(r"是什么|有什么用|有咩用|有什么作用|副作用是什么|有什么区别|正常值|参考范围|是什么意思")
_ACTION_OR_SYMPTOM_RE = re.compile(
    r"我|我个|我仔|老婆|老公|妈妈|爸爸|阿妈|阿婆|长者|老人|孩子|BB|儿子|女儿|"
    r"不舒服|难受|痛|晕|发烧|咳嗽|呕|恶心|过敏|吃药|用药|食药|吃药之后|停药|副作用|"
    r"退烧药|止痛药|抗生素|安眠药|这个药|呢只药|血压|血糖|剂量|食几|吃几|食唔食|吃不吃"
)
_CLARIFY_RE = re.compile(
    r"不舒服|难受|痛|痛得|头痛|头疼|头晕|晕|发烧|咳嗽|没力气|乏力|过敏|想吐|恶心|吃药|用药|食药|"
    r"吃药之后|退烧药|止痛药|抗生素|安眠药|这个药|呢只药|副作用|要不要停|应唔应该停|可唔可以食|能不能吃|食唔食|吃不吃"
)
_SPECIFIC_INFO_RE = re.compile(
    r"\d|岁|歲|公斤|kg|斤|怀孕|孕|哺乳|喂奶|华法林|warfarin|阿司匹林|布洛芬|对乙酰氨基酚|扑热息痛|"
    r"降压药|降糖药|降血压|胰岛素|铁剂|抗生素|安眠药|"
    r"\d+\s*(?:天|日|周|个月|年)|几天|幾天|多久|几个月|幾多日|几次|幾次|两粒|一粒|半粒"
)
_REPORT_RE = re.compile(
    r"报告|体检|化驗|化验|检查|檢查|指标|指標|血红蛋白|血紅蛋白|铁蛋白|鐵蛋白|潜血|潛血|转氨酶|轉氨酶|"
    r"肌酐|胆固醇|膽固醇|结节|結節|贫血|貧血|阳性|陽性|阴性|陰性|血糖|血压|血脂|尿酸|甲功|B超|CT|MRI"
)
_VISIT_Q_RE = re.compile(
    r"要不要看医生|要不要看醫生|需要看医生|用不用看医生|要唔要睇医生|要唔要睇醫生|要看医生吗|"
    r"要去医院吗|需要去医院吗|skip the clinic|need to see a doctor|see a doctor|go to the clinic|"
    r"是急症吗|係咪急症|算不算急症|用不用去急诊|要不要去急诊"
)
_BRIEF_RE = re.compile(
    r"一句话|一句話|一句讲晒|一句講曬|简短|簡短|简单讲|簡單講|简单说|簡單說|简短回答|簡短回答|一两句|一兩句|不要长篇|不要長篇|"
    r"越短越好|越短|其他唔使讲|其他唔使講|其他不用说|只讲|只講|"
    r"briefly|in one sentence|short answer|keep it short|one sentence"
)
_REGION_MAINLAND_RE = re.compile(
    r"内地|內地|大陆|大陸|深圳|广州|廣州|北京|上海|东莞|東莞|珠海|中山|佛山|杭州|成都|武汉|武漢|重庆|重慶|"
    r"西安|南京|天津|苏州|蘇州|老家|县医院|縣醫院|社区医院|社區醫院|医保|醫保|新农合|新農合|"
    r"三甲|乡镇卫生院|鄉鎮衛生院|村卫生室|村衛生室|居民医保|职工医保"
)
_REGION_HK_RE = re.compile(
    r"香港|医管局|醫管局|医疗券|醫療券|港铁|港鐵|急症室|街症|家庭医生|家庭醫生|卫生署|衛生署|"
    r"DHC|长者健康中心|長者健康中心|HA Go|公立医院|公立醫院"
)
_BP_RE = re.compile(r"(\d{2,3})\s*[/／]\s*(\d{2,3})")
_SEVERE_BP_SYMPTOM_RE = re.compile(
    r"剧烈头痛|劇烈頭痛|头痛得好犀利|頭痛得好犀利|头痛得厉害|頭痛得厲害|炸裂样头痛|视物重影|視物重影|睇嘢有重影|"
    r"视物模糊|視物模糊|睇嘢模糊|呕吐|嘔吐|想呕|想嘔|胸痛|胸闷|胸悶|气促|氣促|呼吸困难|呼吸困難|"
    r"说话不清|說話不清|讲嘢唔清|一侧无力|一側無力|半边无力|半邊無力|意识不清|意識不清|抽搐"
)
_TASK_RE = re.compile(r"填表|表格|申请|流程|清单|计划|报告|化验单|检查单|证明|摘要|整理|比较|对比|步骤")
_URGENT_RISK_RE = re.compile(r"警告|慎用|禁忌|相互作用|重复用药|过量|漏服|停药|过敏|孕|哺乳|儿童|婴幼儿|老人|长者|肾|肝|抗凝")

_TRAD_CHARS = set("係唔嘅咗睇藥醫長頭暈氣喘診護腎壓驗療券預約復癲癇嘔血黑便胸悶腦")
_AUDIENCE_RULES = {
    "elderly": re.compile(r"长者|長者|老人|阿公|阿婆|阿爷|阿嫲|爷爷|奶奶|外公|外婆|婆婆|婆婆|八十|七十|六十多|行动不便|行動不便"),
    "caregiver": re.compile(r"阿妈|阿媽|妈妈|媽媽|妈妈|爸爸|阿爸|老婆|老公|太太|先生|家人|屋企人|照顾|照顧|照护|陪诊|陪診"),
    "child": re.compile(r"仔女|個仔|个仔|我仔|我女|小朋友|儿童|兒童|婴儿|嬰兒|幼儿|幼兒|孩子|囡|BB|宝宝|寶寶"),
    "pregnant": re.compile(r"孕妇|孕婦|怀孕|懷孕|备孕|備孕|哺乳|喂奶|餵奶|孕期|产妇|產婦|大肚"),
    "chronic": re.compile(r"糖尿病|高血压|高血壓|肾病|腎病|肝病|心衰|慢阻肺|哮喘|华法林|warfarin|抗凝|透析|中风|中風"),
}
_MUST_BY_MODE = {
    "emergency": ["首句先给立即行动（999/120 或急症室），再解释原因", "随后最多 2 条关键安全动作"],
    "urgent": ["首句给明确结论", "列出需要尽快就医的边界与时间窗"],
    "concise": ["首句直接回答", "最多 3 条要点，不展开无关背景"],
    "personalized": ["直接利用已知画像，不重复追问已记录信息", "给出针对该用户的 1-2 个重点"],
    "standard": ["先结论后解释", "给 2-4 条可执行建议与必要就医边界"],
    "detailed": ["按步骤或类别分组", "每步说清做什么、多久/多少、何时停止并就医"],
}
_AVOID_COMMON = [
    "不要出现“系统规则/代码兜底”等内部字样",
    "不要编造具体日期、数值、剂量或政策",
    "不要输出 Markdown 链接、代码块或文件路径",
    "不要重复同一警告或堆叠超过 3 个长提醒",
]


def detect_language(question: str, english: bool = False) -> str:
    if english:
        return "en"
    if any(ch in _TRAD_CHARS for ch in (question or "")):
        return "zh-Hant"
    return "zh-Hans"


def detect_audiences(question: str, profile: dict | None = None) -> list[str]:
    q = question or ""
    prof = profile or {}
    audiences: list[str] = []
    for key, pat in _AUDIENCE_RULES.items():
        if pat.search(q):
            audiences.append(key)
    age = prof.get("age_years")
    if isinstance(age, (int, float)) and age >= 65 and "elderly" not in audiences:
        audiences.append("elderly")
    if prof.get("conditions") and "chronic" not in audiences:
        audiences.append("chronic")
    if prof.get("active_medications") and len(prof.get("active_medications") or []) >= 3 and "polypharmacy" not in audiences:
        audiences.append("polypharmacy")
    if prof.get("allergies") and "allergy" not in audiences:
        audiences.append("allergy")
    return audiences


def _profile_facts(profile: dict | None) -> dict:
    p = profile or {}
    out: dict[str, Any] = {}
    if p.get("age_years"):
        out["age_years"] = p["age_years"]
    if p.get("life_stage"):
        out["life_stage"] = list(p["life_stage"])[:3]
    if p.get("conditions"):
        out["conditions"] = list(p["conditions"])[:5]
    if p.get("active_medications"):
        out["active_medications"] = list(p["active_medications"])[:6]
    if p.get("stopped_medications"):
        out["stopped_medications"] = list(p["stopped_medications"])[:4]
    if p.get("allergies"):
        out["allergies"] = list(p["allergies"])[:5]
    if p.get("preferences"):
        out["preferences"] = list(p["preferences"])[:4]
    return out


_SOFT_RED_FLAGS = {"长者急性行为激越可能", "幼儿剧烈咳嗽/气道急症可能"}
_EXPLICIT_EMERGENCY_RE = re.compile(
    r"胸痛|胸闷|呼吸困难|喘唔到|喘不上|喘不到|气促|意识不清|叫不醒|昏迷|抽搐|惊厥|大出血|呕血|"
    r"说话不清|一侧无力|偏瘫|脸歪|嘴歪|自杀|轻生|想死|伤害自己|伤害别人|打人|流血不止"
)


def _has_workflow_emergency(workflow_block: dict | None) -> bool:
    risk = (workflow_block or {}).get("risk") or {}
    if risk.get("requires_emergency") or risk.get("red_flags"):
        return True
    med = (workflow_block or {}).get("medication") or {}
    if med.get("requires_emergency"):
        return True
    return False


def detect_bp_emergency(question: str) -> bool:
    """高血压伴明确靶器官损害/神经症状：≥170/110 或 ≥180/120 且伴严重症状。"""
    q = question or ""
    m = _BP_RE.search(q)
    if not m:
        return False
    try:
        sys_v, dia_v = int(m.group(1)), int(m.group(2))
    except ValueError:
        return False
    high = (sys_v >= 170 and dia_v >= 110) or sys_v >= 180 or dia_v >= 120
    return bool(high and _SEVERE_BP_SYMPTOM_RE.search(q))


def needs_clarification(question: str) -> bool:
    """信息不足的短症状/用药问题：先追问关键 1-2 项，不先给具体剂量或确诊。"""
    q = (question or "").strip()
    if len(q) > 46:
        return False
    if not _CLARIFY_RE.search(q):
        return False
    if _SPECIFIC_INFO_RE.search(q):
        return False
    return True


def detect_region(question: str, english: bool = False) -> str:
    q = question or ""
    m = bool(_REGION_MAINLAND_RE.search(q))
    h = bool(_REGION_HK_RE.search(q))
    if m and h:
        return "cross_border"
    if m:
        return "mainland"
    if h:
        return "hk"
    return "unspecified"


def build_response_contract(
    question: str,
    *,
    red_flags: list[str] | None = None,
    workflow_block: dict | None = None,
    profile: dict | None = None,
    memory_used: bool = False,
    english: bool = False,
    timeline_used: int = 0,
) -> dict:
    """根据风险、问题复杂度、患者画像生成本轮回答契约（由代码决定，不交给模型猜）。"""
    q = question or ""
    red_flags = red_flags or []
    wb = workflow_block or {}
    prof_facts = _profile_facts(profile)
    audiences = detect_audiences(q, profile)
    language = detect_language(q, english=english)

    med = wb.get("medication") or {}
    hard_red = [f for f in red_flags if f not in _SOFT_RED_FLAGS]
    explicit_emergency = bool(_EXPLICIT_EMERGENCY_RE.search(q))
    bp_emergency = detect_bp_emergency(q)
    # 软红旗（如“可能”的幼儿剧烈咳嗽/长者行为激越）没有明确急症词时，先按 urgent 直答，
    # 仍保留红旗安全提醒，避免把“能不能一起用/怎么照护”的直答压成急救口号。
    soft_only = bool(red_flags) and not hard_red and not explicit_emergency and not med.get("requires_emergency") and not bp_emergency
    emergency = ((bool(hard_red) or bool(med.get("requires_emergency")) or _has_workflow_emergency(wb) or bp_emergency) and not soft_only)
    if soft_only:
        emergency = False
    med_alert = bool(med.get("alerts") or med.get("special_population") or med.get("interactions"))
    personalized = bool(
        prof_facts or audiences or med_alert or memory_used or timeline_used
    )
    detailed = bool(_TASK_RE.search(q)) or len(q) > 90 or timeline_used >= 3
    urgent = bool(med_alert) or bool(_URGENT_RISK_RE.search(q)) or bool(
        re.search(r"胸痛|胸闷|呼吸困难|大出血|高烧|高热|抽搐|意识不清|视物重影|剧烈头痛", q)
    ) or soft_only or bp_emergency
    brief = bool(_BRIEF_RE.search(q))
    clarify = needs_clarification(q)
    region = detect_region(q, english=english)

    if emergency:
        mode = "emergency"
    elif brief:
        mode = "concise"
    elif soft_only:
        mode = "urgent"
    elif detailed:
        mode = "detailed"
    elif personalized:
        mode = "personalized"
    elif urgent:
        mode = "urgent"
    elif clarify:
        mode = "standard"
    elif len(q) <= 24 and _SIMPLE_FACT_RE.search(q) and not _COMPLEX_RE.search(q) and not _ACTION_OR_SYMPTOM_RE.search(q):
        mode = "concise"
    else:
        mode = "standard"

    max_chars = _MODE_BUDGET[mode]
    if brief and not emergency:
        max_chars = 230 if not english else 300
    if english and not brief:
        max_chars = int(max_chars * 1.35)
    # 紧急/个性化允许略高安全余量，但仍受硬上限约束
    if mode in ("emergency", "urgent"):
        max_chars += 20
    must_extra = ["首句明确立即拨打 999/120 或去急症室，不要自行加服降压药，也不要等复诊"] if (bp_emergency and emergency) else []

    must_include = list(_MUST_BY_MODE[mode])
    if prof_facts and mode != "emergency":
        must_include.append("结合画像字段（年龄/慢病/用药/过敏）调整建议，不重复追问已知信息")
    if med_alert:
        must_include.append("按药袋/处方核对，不自行加减或停用处方药")
    if "pregnant" in audiences:
        must_include.append("写明孕期/备孕特殊安全边界，用药先问产科或医生")
    if "child" in audiences:
        must_include.append("写明儿童按体重/年龄给药与红旗急诊")
    if "elderly" in audiences:
        must_include.append("用短句、少术语，写明跌倒/家人协助/急诊边界")
    if mode == "emergency":
        must_include.append("用用户语言与字形，短句优先")
    must_include.extend(must_extra)
    if brief and not emergency:
        must_include.append("用户明确要求简短：只保留直接结论、必要安全边界与 1 个行动，不展开背景")
    if clarify and not emergency:
        must_include.append("信息不足：先问最关键 1-2 项（如药名/剂量/年龄或孕哺/症状多久/红旗），再给通用原则；信息不足时不要先开具体剂量、确诊或自行停药")
    if _REPORT_RE.search(q) and not emergency:
        must_include.append("报告/指标解读：只解释可能含义、局限与下一步检查/就诊；不确诊、不建议自行开始处方药或疗程，具体用药由医生面诊决定")
        if re.search(r"血红蛋白|血紅蛋白|铁蛋白|鐵蛋白|贫血|貧血|输血|輸血|铁剂|鐵劑", q):
            must_include.append("贫血/铁蛋白低：成人缺铁性贫血必须查明失血原因（尤其排查消化道出血/肿瘤），不能只靠补铁或输血；尽快看医生面诊决定检查与治疗")
    if _VISIT_Q_RE.search(q) and not emergency:
        if english:
            must_include.append("Answer explicitly whether they can skip the clinic or need to see a doctor, and list clear red flags/when to seek care; do not only give home-care tips")
        else:
            must_include.append("先明确回答是否需要就医/何时必须就医，再给居家观察边界与红旗")
    if region in ("mainland", "hk", "cross_border"):
        must_include.append("急救电话按所在地区：内地 120，香港 999，跨境场景先说明所在地再给对应号码，不要混用")
    if _TASK_RE.search(q) and mode != "emergency":
        must_include.append("填表/流程任务：先一句话说可以帮，再按用户当前最需要填的 1-2 项逐项问；不要只给词汇表或长背景")
    if med_alert or re.search(r"布洛芬|对乙酰氨基酚|扑热息痛|泰诺|退烧药|止痛药", q):
        must_include.append("提到具体止痛/退烧药时，按年龄给常规剂量范围与日上限，或明确按体重/说明书计算；不要只说看说明书")
    if re.search(r"姜水|蜂蜜|凉茶|食疗|偏方|姜茶", q):
        must_include.append("先直接回答该食疗能否与药同用/要不要间隔，再给红旗与用药条件")
    if re.search(r"复查|预约|过了|重新预约|补约", q):
        must_include.append("没有具体日期就直说看不到，请对方提供日期或联系原诊所核对；不要承诺 X 天内补约即可")

    max_questions = 0 if mode in ("emergency",) else (2 if clarify else (1 if mode == "concise" else 2))

    structure = (
        "首句：立即行动（999/120 或急症室）；随后最多 2 条为什么/不要做什么；不展开长解释"
        if mode == "emergency"
        else "首句：直接回答结论；随后 2-4 条要点或步骤；最后就医边界/追问"
        if mode in ("standard", "urgent", "personalized")
        else "首句：直接回答；最多 3 条短句；不展开"
        if mode == "concise"
        else "先一句话结论；再按 1/2/3 步骤或分类展开；每步可执行"
    )
    address = " elderly 长者：慢速短句、可请家人/社工协助" if "elderly" in audiences else ""
    if "caregiver" in audiences:
        address += " 照护者：给照护者今天能做的步骤与何时送医"
    if "child" in audiences:
        address += " 家长：先问体温/精神/呼吸，再谈用药"
    if "pregnant" in audiences:
        address += " 孕产：先给安全边界，不自行用药"
    if "chronic" in audiences or "polypharmacy" in audiences:
        address += " 慢病/多重用药：结合已有用药，避免重复用药与相互作用"

    return {
        "mode": mode,
        "label": _MODE_LABEL[mode],
        "max_chars": max_chars,
        "language": language,
        "audiences": audiences,
        "direct_first": True,
        "max_questions": max_questions,
        "structure": structure,
        "must_include": must_include,
        "avoid": list(_AVOID_COMMON),
        "personalization": prof_facts,
        "address_note": address.strip(),
        "emergency": emergency,
        "urgent": urgent,
        "brief": brief,
        "needs_clarification": clarify,
        "region": region,
        "memory_used": bool(memory_used),
        "timeline_used": int(timeline_used or 0),
    }


def _clean_surface(text: str) -> str:
    t = text or ""
    # 面向用户去掉内部字样
    t = re.sub(r"[（(]\s*系统(?:安全)?规则\s*[)）]", "", t)
    t = re.sub(r"[（(]\s*系统(?:安全)?提醒\s*[)）]", "", t)
    t = t.replace("系统规则：", "").replace("系统安全规则：", "")
    t = t.replace("（代码兜底）", "")
    # 常见长标题改成短标题
    t = re.sub(r"(?:低烧居家提醒|低烧/告假提醒|失眠补充|长者头昏补充|低盐/酱料标签提醒|保险理赔澄清|复查时间核对|香港选购提醒|跨境就医补充|跨境就医提醒)：", "补充：", t)
    t = re.sub(r"(?:胸痛/硝酸甘油安全提醒|高血压急症提醒|烫伤预防提醒|低血糖安全提醒|严重过敏安全提醒)：", "重要提醒：", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    t = re.sub(r"：\s*\n+", "：", t)
    # 清理没有依据的时间承诺/模糊通道承诺（通用规则，不针对单个题号）
    t = re.sub(
        r"(?:若|如果)?(?:已经超过预约时间[，,]?\s*)?没有新症状的话?\s*\d+\s*天内补约即可",
        "若已超过预约时间，即使没有新症状也请尽快联系原诊所确认补约安排，具体时限以诊所或医生意见为准",
        t,
    )
    t = re.sub(
        r"(?:部分|有些)医院可能为香港居民提供专属预约通道",
        "跨境就诊安排请以医院及官方渠道公布为准",
        t,
    )
    # 清理模型虚构的“已记录/已更新记忆”括号声明（代码只在 memory 真的写入时才有权这样说）
    t = re.sub(
        r"[（(][^（）()]{0,90}(?:已记录你|已为你记录|系统已记录|档案已更新|已更新(?:你的)?记忆)[^（）()]{0,90}[）)]",
        "",
        t,
    )
    t = re.sub(r"[，,]?\s*无需重复(?:确认|告知|提供)[^。，；\n]*[。]?", "。", t)
    return t.strip()


def _normalize_region_emergency_number(text: str, region: str) -> str:
    """按用户所在地收敛急救号码，避免内地用户被引导拨 999 或香港用户被引导拨 120。"""
    t = text or ""
    if region == "mainland":
        t = re.sub(r"999\s*[（(]\s*香港\s*[)）]\s*[/或、]\s*120\s*[（(]\s*内地\s*[)）]", "120（内地）", t)
        t = re.sub(r"999\s*[（(]\s*香港\s*[)）]", "120", t)
        t = re.sub(r"120\s*[（(]\s*内地\s*[)）]", "120", t)
        t = re.sub(r"(?:拨打|呼叫|打)\s*999", "拨打 120", t)
        t = re.sub(r"999\s*[/或、]\s*120|120\s*[/或、]\s*999", "120", t)
        t = re.sub(r"(?<!\d)999(?!\d)", "120", t)
    elif region == "hk":
        t = re.sub(r"999\s*[（(]\s*香港\s*[)）]\s*[/或、]\s*120\s*[（(]\s*内地\s*[)）]", "999（香港）", t)
        t = re.sub(r"120\s*[（(]\s*内地\s*[)）]", "999", t)
        t = re.sub(r"(?:拨打|呼叫|打)\s*120", "拨打 999", t)
        t = re.sub(r"999\s*[/或、]\s*120|120\s*[/或、]\s*999", "999", t)
        t = re.sub(r"(?:急救电话|救护车)[^。，；\n]{0,6}(?:120)(?!\d)", "999", t)
    return t


def _split_segments(text: str) -> list[tuple[str, str]]:
    """返回 [(前导空白/换行, 句子)]，保持原始顺序。"""
    out: list[tuple[str, str]] = []
    for raw_line in (text or "").splitlines(keepends=True):
        has_nl = raw_line.endswith("\n")
        line = raw_line[:-1] if has_nl else raw_line
        parts = re.split(r"(?<=[。！？!?；;])", line)
        for j, p in enumerate(parts):
            if not p:
                continue
            suffix = "\n" if (has_nl and j == len(parts) - 1) else ""
            out.append((suffix, p))
    return out


def _norm_sent(s: str) -> str:
    return re.sub(r"[\s，。！？；、,.!?;:：（）()“”\"'《》]", "", s or "")


def _trigrams(s: str) -> set[str]:
    s = _norm_sent(s)
    if len(s) <= 3:
        return {s}
    return {s[i:i + 3] for i in range(len(s) - 2)}


def _near_dup(a: str, b: str) -> bool:
    na, nb = _norm_sent(a), _norm_sent(b)
    if len(na) < 10 or len(nb) < 10:
        return na == nb and bool(na)
    if na == nb:
        return True
    if len(na) >= 18 and len(nb) >= 18 and (na[:18] == nb[:18] or na[-18:] == nb[-18:]):
        return True
    ta, tb = _trigrams(a), _trigrams(b)
    if not ta or not tb:
        return False
    return len(ta & tb) / len(ta | tb) >= 0.86


def _dedupe(text: str) -> tuple[str, int]:
    seen: list[str] = []
    kept: list[str] = []
    removed = 0
    for nl, sent in _split_segments(text):
        if not sent.strip():
            kept.append(sent + nl)
            continue
        if any(_near_dup(sent, prev) for prev in seen[-12:]):
            removed += 1
            continue
        seen.append(sent)
        kept.append(sent + nl)
    out = "".join(kept)
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    return out, removed


def _question_terms(question: str) -> set[str]:
    terms: set[str] = set()
    q = question or ""
    for tok in re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}|[0-9]+(?:\.[0-9]+)?", q):
        terms.add(tok.lower())
    for tok in re.findall(r"[\u4e00-\u9fff]{2,}", q):
        # 滑窗 2-4 字，避免只在整段开头取前缀漏掉“姜水/退烧药/预约”等核心词
        for n in (2, 3, 4):
            for i in range(0, max(0, len(tok) - n + 1)):
                terms.add(tok[i:i + n])
        if len(terms) > 240:
            break
    return terms


def _score_segment(sent: str, idx: int, qterms: set[str]) -> float:
    s = sent.strip()
    if not s:
        return -100
    score = 0.0
    if idx == 0:
        score += 120
    elif idx == 1:
        score += 90
    elif idx == 2:
        score += 55
    if _CRITICAL_RE.search(s):
        score += 45
    if _EMERGENCY_RE.search(s):
        score += 35
    if _ACTION_LINE_RE.search(s):
        score += 28
    if re.search(r"直接回答|结论|建议|可以|不可以|不需要|需要|不要|应|须|填表|填写|字段|请告诉我|请提供|第一步|第二步|第[0-9一二三]步|食疗|姜水|退烧药|对乙酰氨基酚|扑热息痛|布洛芬", s):
        score += 18
    low = s.lower()
    if any(t and t in low for t in qterms):
        score += 28
    if len(s) > 90 and not _CRITICAL_RE.search(s):
        score -= 6
    if _FILLER_RE.search(s) and not _CRITICAL_RE.search(s):
        score -= 12
    if re.search(r"系统|代码|兜底|规则", s):
        score -= 6
    return score


def _trim_to_budget(text: str, budget: int, question: str = "") -> tuple[str, int]:
    segs = _split_segments(text)
    if not segs:
        return text, 0
    qterms = _question_terms(question)
    # 以段为单位估算长度（换行也算少量）
    def seg_len(item: tuple[str, str]) -> int:
        return len(item[1]) + len(item[0])

    current = sum(seg_len(x) for x in segs)
    if current <= budget:
        return text.strip(), 0
    scores = [_score_segment(sent, i, qterms) for i, (_, sent) in enumerate(segs)]
    alive = [True] * len(segs)
    removed = 0
    # 第一段保护；其余从低分开始丢整句，优先保留红旗/行动/数字/电话
    while current > budget:
        cand = [i for i in range(1, len(segs)) if alive[i] and segs[i][1].strip()]
        if not cand:
            break
        # 先丢非关键的低分句；若都关键，丢最长/最低分句
        def rank(i: int) -> tuple[int, float, int]:
            protected = 1 if i <= 1 else 0
            critical = 1 if _CRITICAL_RE.search(segs[i][1]) or _EMERGENCY_RE.search(segs[i][1]) else 0
            # 先丢无保护/非关键/低分；开头的结论与直接回答最后才动
            return (protected, critical, scores[i], len(segs[i][1]))
        victim = min(cand, key=rank)
        alive[victim] = False
        current -= seg_len(segs[victim])
        removed += 1
    kept = [segs[i][1] + segs[i][0] for i in range(len(segs)) if alive[i]]
    out = "".join(kept)
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    # 清理被删句留下的空编号/空标题
    out = re.sub(r"(?m)^\s*(?:补充|重要提醒)：\s*$", "", out).strip()
    return out, removed


def enforce_response_contract(
    question: str,
    answer: str,
    contract: dict,
    *,
    guard_count: int = 0,
) -> tuple[str, dict]:
    """对模型+代码拼接后的回答做最终收口：去内部字样、去重、紧急前置、按预算压缩。"""
    text = answer or ""
    before = len(text)
    text = _clean_surface(text)
    region = str((contract or {}).get("region") or "unspecified")
    if region in ("mainland", "hk"):
        text = _normalize_region_emergency_number(text, region)
    labels_normalized = text != (answer or "")

    mode = (contract or {}).get("mode", "standard")
    budget = int((contract or {}).get("max_chars") or _MODE_BUDGET.get(mode, 470))
    # 多个安全守卫同时存在时给安全信息保留余量（仍封顶，避免重新膨胀）
    if guard_count > 1:
        budget = min(budget + 160, max(budget, 640))

    # 紧急回答：若首句没有立即行动但文中出现 999/急症，把第一句急救句前置
    emergency_moved = False
    if mode == "emergency":
        segs = _split_segments(text)
        first_em = next((i for i, (_, sent) in enumerate(segs) if _EMERGENCY_RE.search(sent)), None)
        if first_em is not None and first_em > 0:
            moved_sent = segs[first_em][1].strip()
            rest = "".join(segs[j][1] + segs[j][0] for j in range(len(segs)) if j != first_em)
            text = moved_sent + "\n" + rest.strip()
            emergency_moved = True

    text, deduped = _dedupe(text)
    text, trimmed = _trim_to_budget(text, budget, question=question)
    # 二次去重与空白整理
    text, deduped2 = _dedupe(text)
    deduped += deduped2
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    report = {
        "mode": mode,
        "label": (contract or {}).get("label", _MODE_LABEL.get(mode, "")),
        "max_chars": budget,
        "before_chars": before,
        "after_chars": len(text),
        "within_budget": len(text) <= budget,
        "labels_normalized": labels_normalized,
        "deduped_segments": deduped,
        "trimmed_segments": trimmed,
        "emergency_moved": emergency_moved,
        "guard_count": guard_count,
        "audiences": list((contract or {}).get("audiences") or []),
        "applied": bool(labels_normalized or deduped or trimmed or emergency_moved),
    }
    return text, report


__all__ = [
    "build_response_contract",
    "enforce_response_contract",
    "detect_language",
    "detect_audiences",
]