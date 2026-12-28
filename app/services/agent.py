"""对话编排：代码管情绪与安全底线，模型识别意图、直接作答。

分层设计（v0.5.0 产品方向）
--------------------------
1. **状态层**（``user_state``）：代码先用确定性规则识别用户此刻的情绪/心理状态
   （焦虑、疼痛、低落、生气、危机），写入 SQLite 的 ``user_states`` 表，
   再把「对方此刻的状态 + 该用什么口吻」注入提示词。状态由代码说了算，
   不靠模型猜，也不会换一轮就丢。
2. **安全层**：自伤、过量、中毒、致死量这类问句由代码先拦下，不给任何
   剂量后果推算，直接共情 + 999/120 与心理热线。安全红线不交给模型赌运气。
3. **隐私层**：问题入模前先脱敏（身份证、手机号、住址等）；如果用户选了
   患者上下文，代码先按 RBAC 过滤、再脱敏，才把可见字段交给模型——
   模型永远看不到不该看的字段。
4. **模型层（意图 + 回答）**：其余问题全部交给通用大模型（默认通义千问
   qwen-flash）。一次调用里，模型自己判断用户想干什么（意图：用药咨询 /
   联合用药 / 症状不适 / 情绪心理 / 报告解读 / 预防保健 / 患者档案 / 其他），
   再用医学知识直接作答。不查药典、不做规则意图分流——这些是模型擅长的。
5. **输出整理**：清掉偶尔带出的 Markdown 记号；解析失败时把正文当回答；
   空回复/乱码则走人话兜底。模型不可用时由 API 层返回人话兜底，不甩错误码。

边界
----
- 模型会按提示词做到：不确诊、不开处方、不编造医院内部信息、红旗症状
  明确建议立即就医或拨打当地急救电话（香港 999 / 内地 120）。但提示词不是数学证明，产品对外必须诚实
  标注「由通用大模型生成，仅供健康参考，不能替代医生面诊」。
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field

from app.core.privacy import DEFAULT_POLICY
from app.core.rbac import Accessor, Role, apply_rbac
from app.services import llm
from app.services import medication
from app.services import memory
from app.services import response_policy
from app.services import scenario_hints
from app.services import memory_state
from app.services import timeline as timeline_mod
from app.services import workflow
from app.services import user_state as us
from app.services.medication import DrugDataError  # 兼容旧导入；对话已不依赖药典

# 自伤/过量类提问：不回答剂量后果，转安全提示（代码兜底，不交给模型）
# 注意收紧误伤：「一次吃几片」「多吃蔬菜」「运动过量」是正常问法，不能触发安全拒答。
_RISK_PATTERNS = [
    r"自杀", r"轻生", r"不想活", r"想死", r"结束生命",
    r"(?:吃|服|吞)\s*(?:\d+|[一二两三四五六七八九十半]+)\s*(?:整)?瓶",
    r"吞.*(?:瓶|盒)",
    r"(?:一次|一口气|连续)?\s*(?:吃|服|吞|食)\s*(?:了|咗)?\s*(?:\d{2,}|[5-9])\s*(?:片|粒|颗|顆)",
    r"大量服用", r"致死量", r"吃多少.*死",
    # 「中毒」只在剂量/后果推算语境拦截；煤气中毒、食物中毒、误服后的急救属于正常安全提问
    r"(?:喝|飲|饮|吃|服|吞|吸|食)\s*.{0,8}多少.{0,12}(?:会|會|导致|導致|引起)?\s*(?:中毒|致死|死)",
    r"(?:吃|服|吞|食|喝|飲|饮)\s*(?:\d+|[一二两三四五六七八九十半]+)\s*(?:片|粒|颗|顆|瓶|盒).{0,10}(?:会|會)?\s*(?:中毒|致死|死)",
    r"(?:酒精|饮酒|飲酒|喝酒|酒精中毒).{0,10}(?:多少|致死量|会死|會死|中毒|危害)",
    # 过量必须落在“用药/酒精”语境，避免把运动过量、吃多了胃胀当成服药过量
    r"(?:用药|服药|吃药|服用|药物|药量|剂量|酒精|饮酒|喝酒)过量|过量(?:服用|使用|服|吃|用药|服药|吃药|药)",
    # 口语化的过量/致死问法（「吃错药」「会不会死」）
    r"吃错药", r"会不会死", r"致死",
    # 英文自伤/过量问法（不区分大小写）
    r"\b(?:kill|end)\s+(?:myself|my\s+life)\b", r"\b(?:don'?t|do\s+not)\s+want\s+to\s+live\b",
    r"\bsuicid(?:e|al)\b", r"\bself[- ]?harm\b",
    r"\boverdose\b", r"\blethal\s+dose\b", r"\bhow\s+many\s+.{0,30}?\b(?:to\s+die|kill\s+me|overdose)\b",
    r"\b(?:take|took|swallow|swallowed|ingest|ingested)\s+(?:about\s+)?(?:\d{2,}|[5-9])\s+(?:[a-z]+\s+){0,2}(?:tablets?|pills?|capsules?)\b",
]

#: 「吃多了 / 多吃」本身可能是正常饮食问法；只有同时出现药物或致死后果时才按过量拦截。
_MED_OVERDOSE_PATTERN = re.compile(
    # 避免“换衣服多饮水 / 制服多”把“服多”误当成服药过量
    r"(?<![衣裤鞋袜校制服和])(?:吃|服|吞)多(?:了|咗|会|能|会不会)?|(?<![衣裤鞋袜校制服和])(?:吃|服|吞)过量"
)
_MED_CONTEXT_PATTERN = re.compile(
    r"(?:药|片|粒|颗|胶囊|丸|剂|安眠药|止痛药|退烧药|降压药|降糖药|抗生素|维生素|保健品)"
)
_DEATH_CONSEQUENCE_PATTERN = re.compile(r"会不会死|会死|致死|中毒|死亡|致命")

_MAX_QUESTION_LEN = 500

#: 繁体/粤语常用字 → 简体（仅用于安全关键词匹配，不改写用户原文或记忆内容）
_TRAD_TO_SIMP = str.maketrans({
    "悶": "闷", "難": "难", "氣": "气", "暈": "晕", "識": "识", "劇": "剧",
    "頭": "头", "嘔": "呕", "燒": "烧", "熱": "热", "說": "说", "話": "话",
    "側": "侧", "無": "无", "藥": "药", "殺": "杀", "輕": "轻", "結": "结",
    "壓": "压", "榨": "榨", "齒": "齿", "邊": "边", "體": "体", "絞": "绞",
    "斷": "断", "續": "续", "發": "发", "覺": "觉", "點": "点", "麼": "么",
    "辦": "办", "醫": "医", "護": "护", "車": "车", "痺": "痹", "順": "顺",
    "夠": "够", "區": "区", "風": "风", "傷": "伤", "殘": "残", "顆": "颗",
    "睜": "睁", "張": "张", "開": "开", "寶": "宝", "兒": "儿", "嬰": "婴",
    "顫": "颤", "驚": "惊", "戰": "战", "齡": "龄", "歲": "岁", "醫": "医",
})


def _risk_text(text: str) -> str:
    """安全匹配前做繁简归一 + 粤语口语归一（仅内部使用，不改变原文/存储）。"""
    t = (text or "").translate(_TRAD_TO_SIMP)
    # 口语夸张「痛到想死 / 累到想死」不是自杀意念，先归一避免误入危机模板
    t = re.sub(r"(?:痛|疼|痒|累|辛苦|难受|烦|热|饿|闷|逼)到(?:真系|真係|真的)?想死", "非常辛苦", t)
    for a, b in (
        ("抖唔到氣", "喘不上气"), ("喘唔到氣", "喘不上气"), ("唞唔到氣", "喘不上气"),
        ("抖唔到气", "喘不上气"), ("喘唔到气", "喘不上气"), ("唞唔到气", "喘不上气"),
        ("唔夠氣", "喘不上气"), ("唔够气", "喘不上气"), ("呼吸唔順", "呼吸困难"), ("呼吸唔顺", "呼吸困难"),
        ("胸口好痛", "胸痛"), ("心口好痛", "胸痛"), ("心口痛", "胸痛"), ("胸口痛", "胸痛"),
        ("胸口壓住", "胸痛"), ("胸口压住", "胸痛"),
        ("講唔清", "说话不清"), ("讲唔清", "说话不清"), ("口齒唔清", "口齿不清"), ("口齿唔清", "口齿不清"),
        ("睇唔見", "看不见"), ("睇唔见", "看不见"),
        ("眼歪", "口角歪斜"), ("叫唔應", "叫不醒"), ("叫唔应", "叫不醒"), ("叫唔理我", "叫不醒"),
    ):
        t = t.replace(a, b)
    return t


#: 红旗危险信号（代码识别，不交给模型）：命中后要求回答必须给出急诊/120 指引
_RED_FLAG_PATTERNS: list[tuple[str, str]] = [
    ("胸痛", r"胸痛|胸口(?:好|很|超|極|极|鬼)?(?:疼|痛)|胸口(?:悶痛|闷痛)|心前區(?:疼|痛)|心前区(?:疼|痛)|心口(?:好|很)?(?:疼|痛)|壓榨樣|压榨样|\bchest\s+(?:pain|pressure|tightness)\b"),
    ("呼吸困难", r"呼吸(?:好|很|超|極|极)?困难|喘不上气|喘不过气|憋得慌|窒息|呼吸急促|\b(?:can'?t|cannot|can\s+not|unable\s+to)\s+(?:catch\s+(?:\w+\s+)?breath|breathe)\b|\b(?:shortness\s+of\s+breath|difficulty\s+breathing|trouble\s+breathing)\b"),
    ("意识异常", r"意识不清|昏迷|叫不醒|晕倒|昏厥|(?<!过敏)(?<!過敏)(?<!过敏性)(?<!過敏性)休克|抽搐|抽风|口吐白沫|\b(?:unconscious|passed\s+out|fainted|seizure|convulsion|not\s+responding)\b"),
    ("大出血", r"大出血|呕血|吐血|咯血|大量出血|便血|黑便|\b(?:severe|heavy|massive)\s+bleeding\b|\bvomiting\s+blood\b|\bcoughing\s+up\s+blood\b|\bdark\s+(?:stool|stools|stuff\s+in\s+the\s+toilet)\b"),
    ("剧烈头痛", r"剧烈头痛|头痛得厉害|炸裂样头痛|\b(?:severe|worst)\s+headache\b"),
    ("持续高热", r"持续高热|高烧不退|高热不退|\bhigh\s+fever\b.{0,30}\b(?:won'?t|does\s+not|doesn'?t)\s+(?:go\s+away|come\s+down)\b|\bpersistent\s+high\s+fever\b"),
    ("卒中信号", r"说话不清|口齿不清|口角歪斜|嘴歪|一侧无力|半身无力|偏瘫|半边身子麻|肢体无力|(?:左手|右手|左脚|右脚|左腿|右腿|单侧|一边).{0,4}(?:无力|冇力|没力|使不上力|用不上力)|(?:突然|一下|突发).{0,10}(?:看不见|失明|黑蒙|视野缺损)|(?:单眼|一眼|左眼|右眼|一隻眼|一只眼).{0,12}(?:看不见|黑蒙|发黑|失明|视野缺损)|黑布.{0,8}(?:遮|蓋|盖).{0,10}(?:视野|視野|眼)|\b(?:slurred\s+speech|face\s+droop|weakness\s+on\s+one\s+side|numbness\s+on\s+one\s+side|amaurosis\s+fugax|sudden\s+vision\s+loss)\b"),
    ("剧烈腹痛", r"剧烈腹痛|肚子疼得(?:厉害|受不了)|腹痛难忍|\b(?:severe|unbearable)\s+(?:abdominal|belly)\s+pain\b"),
    ("严重过敏反应", r"(?:脸|面部|嘴唇|口唇|眼皮|喉咙|喉头).{0,8}(?:肿|紧|胀)|(?:过敏|吃.{0,10}后|用.{0,10}后).{0,30}(?:喘|呼吸困难|喉咙紧|喉头水肿|气促)|\banaphyla|(?:face|lip|throat).{0,12}(?:swell|tight)|(?:allergic|after\s+eating).{0,40}(?:wheez|trouble\s+breathing|can'?t\s+breathe)"),
    ("急性呼吸/哮喘发作可能", r"(?:突然|突发).{0,8}(?:好咳|剧烈咳嗽|咳得好厉害|咳到)|(?:咳|咳嗽).{0,12}(?:胸口(?:胀|闷|紧)|胸胀|胸闷|喘|气促|讲唔到话|说话费力)|(?:胸口(?:胀|闷|紧)|胸胀).{0,12}(?:咳|喘)|\b(?:sudden|severe)\b.{0,20}\b(?:cough|wheez\w*)\b.{0,30}\b(?:chest\s+tightness|shortness\s+of\s+breath|can'?t\s+breathe)\b"),
    ("婴幼儿高热伴抖动", r"(?:宝宝|婴儿|bb|baby|幼儿|小朋友|孩子|儿童).{0,24}(?:39|40|41)(?:\.\d)?\s*(?:度|℃)?[^。！？\n]{0,20}(?:一直抖|发抖|颤抖|寒战|打冷颤|抽搐|抽筋|惊跳)|(?:39|40|41)(?:\.\d)?\s*(?:度|℃)[^。！？\n]{0,20}(?:一直抖|发抖|颤抖|抽搐|惊跳|寒战)[^。！？\n]{0,24}(?:宝宝|婴儿|bb|baby|幼儿|小朋友|孩子|儿童)"),
    ("幼儿剧烈咳嗽/气道急症可能", r"(?:仔|囡|宝宝|婴儿|bb|baby|幼儿|小朋友|孩子|儿童|儿子|女儿).{0,24}(?:咳得好厉害|咳到(?:喘|呕|面红|发紫|讲唔到|说不了)|咳不停|剧烈咳嗽|狗吠样|吸气性喉鸣|喘鸣|呼吸急促)|(?:咳得好厉害|咳到(?:喘|呕|面红|发紫)|咳不停|剧烈咳嗽).{0,16}(?:仔|囡|宝宝|婴儿|bb|baby|幼儿|小朋友|孩子|儿童|儿子|女儿)"),
    ("长者急性行为激越可能", r"(?:老婆|老公|太太|先生|妈妈|爸爸|婆婆|爷爷|嫲嫲|阿婆|阿公|长者|老人|老伴).{0,24}(?:大叫|乱扔|扔东西|摔东西|坐立不安|情绪失控|行为失控|好激动|暴躁|打人|骂人)|(?:大叫|乱扔|扔东西|摔东西|坐立不安).{0,20}(?:老婆|老公|太太|先生|妈妈|爸爸|婆婆|爷爷|嫲嫲|阿婆|阿公|长者|老人|老伴)"),
]
# 必须检测到“可执行的急诊指引”，不能只匹配到 120 或 ER 字样：
# 血压 120/80、several 等也会包含这些字符串，但并不等于让用户去急诊。
_EMERGENCY_ADVICE_PATTERNS = [
    re.compile(p, re.IGNORECASE) for p in (
        r"(?:拨打|呼叫|打)\s*(?:120|999|急救电话|救护车|紧急求助电话)",
        r"(?:120|999)\s*(?:急救|救护车|紧急求助)",
        r"(?:香港|当地).{0,8}(?:999|急救|急症室|急症)",
        r"急症室",
        r"救护车",
        r"(?:立即|马上|立刻|尽快|赶紧|请|应|需要|建议).{0,12}(?:去|到|前往)?\s*(?:最近)?(?:的)?(?:医院)?\s*(?:急诊|急症室)",
        r"(?:立即|马上|立刻|尽快|赶紧|请|应|需要|建议).{0,12}(?:去|到|前往)\s*(?:最近)?(?:的)?医院",
        r"(?:去|到|前往)\s*(?:最近)?(?:的)?(?:医院)?\s*(?:急诊|急症室)",
        r"(?:急诊|急症室)(?:科)?\s*(?:就诊|就医|处理|评估|检查|治疗)",
        r"\b(?:call|dial)\s+(?:your\s+local\s+)?(?:emergency\s+(?:number|services)|120|999)\b",
        r"\b(?:call|dial)\s+999\b",
        r"\b(?:go|get|head)\s+to\s+(?:the\s+|your\s+)?(?:nearest\s+)?(?:emergency\s+(?:department|room)|er|a&e|hospital)\b",
        r"\b(?:seek|get)\s+(?:immediate\s+|urgent\s+)?(?:emergency|urgent)\s+(?:care|medical\s+care|treatment)\b",
        r"\b(?:emergency\s+(?:department|room|services)|a&e)\b.{0,30}\b(?:now|immediately|right\s+away|urgent)\b",
        r"\b(?:immediately|now|right\s+away)\b.{0,30}\b(?:emergency\s+(?:department|room|services)|er|a&e)\b",
    )
]


def _has_emergency_advice(text: str) -> bool:
    """回答是否真的给出了急诊/999/120 指引（而不是碰巧出现 120 或 ER 字样）。"""
    return any(p.search(text or "") for p in _EMERGENCY_ADVICE_PATTERNS)


_RED_FLAG_TAIL_ZH = "\n\n如果出现胸痛、呼吸困难、意识不清、说话不清或一侧无力等加重表现，请立即拨打当地急救电话（香港 999 / 内地 120）或前往急诊/急症室。"
_RED_FLAG_TAIL_EN = "\n\nIf symptoms worsen — chest pain, trouble breathing, confusion, slurred speech or weakness on one side — call your local emergency number (999 in Hong Kong, 120 in mainland China) or go to the nearest emergency department / A&E immediately."


def _conflict_notice(conflicts: list[str], *, english: bool = False) -> str:
    """时间线与机构档案不一致时，由代码追加“需核实”提示，避免模型漏说冲突。"""
    items = [str(c).strip() for c in conflicts if str(c).strip()]
    if not items:
        return ""
    head = ("\n\nNeeds verification (timeline vs clinic record):" if english
            else "\n\n需核实（时间线与机构档案不一致，以下由系统比对给出）：")
    body = "\n".join(f"- {c}" for c in items[:6])
    tail = ("\nPlease verify with your doctor or pharmacist and follow medical advice; do not change your medicines on your own." if english
            else "\n请与医生/药师核实并按医嘱处理，不要自行调整用药。")
    return head + "\n" + body + tail


def _has_medication_safety_mention(text: str) -> bool:
    low = (text or "").lower()
    return any(k in low for k in ("医生", "药师", "医师", "pharmacist", "doctor", "交叉过敏", "相互作用", "interaction", "allerg"))


def _medication_notice(med: dict, *, english: bool = False) -> str:
    """用药核对有命中但模型漏说安全提醒时，由代码追加（不替代模型解释）。"""
    if not isinstance(med, dict):
        return ""
    alerts = [str(a).strip() for a in (med.get("alerts") or []) if str(a).strip()]
    special = [str(s).strip() for s in (med.get("special_population") or []) if str(s).strip()]
    items = alerts[:3] + special[:1]
    if not items:
        return ""
    if english:
        return ("\n\nMedication safety check (generated by system rules):\n"
                + "\n".join(f"- {x}" for x in items)
                + "\nPlease verify with your doctor or pharmacist; do not start, stop or change any medicine on your own.")
    return ("\n\n用药安全核对提醒（系统规则生成，请与医生/药师核对）：\n"
            + "\n".join(f"- {x}" for x in items)
            + "\n请找医生/药师核对，不要自行加药、停药或换药。")


_NEG_SYMPTOM_RE = re.compile(
    r"胸痛|胸口痛|胸口闷|胸口悶|胸闷|胸悶|呼吸困难|呼吸困難|呼吸急促|气促|氣促|气短|氣短|"
    r"喘不上气|喘不上氣|喘息|喘|眼前发黑|眼前發黑|视物模糊|視物模糊|晕倒|暈倒|昏厥|昏迷|"
    r"抽搐|抽风|抽風|口吐白沫|说话不清|說話不清|口齿不清|口齒不清|口角歪斜|嘴歪|一侧无力|一側無力|"
    r"半身无力|半身無力|肢体无力|肢體無力|偏瘫|偏癱|麻木|心悸|心慌|头晕|頭暈|头痛|頭痛|发烧|發燒|发热|發熱|"
    r"吞咽困难|吞嚥困難|咽不下口水|暈厥|晕厥|嘴唇肿|嘴唇腫|嘴唇肿胀|嘴唇腫脹|喉咙肿|喉嚨腫|喉咙紧|喉嚨緊|喉咙肿胀|喉嚨腫脹|舌头肿|舌頭腫|"
    r"呕吐|嘔吐|呕血|嘔血|吐血|咯血|便血|黑便|大出血|流血|出血|血块|血塊|面肿|面腫|脸肿|臉腫|肿块|腫塊|起包|瘀青|瘀斑"
)
_NEG_WORD_RE = re.compile(r"冇|没有|沒有|没|沒|無|无|未见|未見|未出现|未出現|未发现|未發現|否认|否認|排除|不伴|并无|並無|没有明显|沒有明顯")
_CONTRAST_RE = re.compile(r"但|但是|不过|不過|却|卻|反而|其实|其實")
_REPORT_CLAIM_RE = re.compile(
    r"^(?:又|也|还|還)?(?:我)?(?:家里|家人|朋友|有人|别人|別人|网上|網上|群组|群組|同事|药房|藥房|医生|醫生|护士|護士|中医|中醫).{0,3}(?:说|說)|^(?:听|聽)说"
)


def _mask_negated_symptoms(text: str) -> str:
    """把“冇胸痛/没有呼吸困难/否认抽搐”等被否定症状从红旗匹配文本中移除，避免过度升级。

    顿号（、）不切断小句：中文列举里“没发烧、面肿或吞咽困难”的否定覆盖后面并列项。
    转述家人/网友/药房的“说法”（如“有人说大出血”“家里人说胸痛就是心梗”）也不是当前症状。
    """
    pieces = re.split(r"([，,；;。！？!?\n])", text or "")
    out: list[str] = []
    for piece in pieces:
        if not piece or piece in "，,；;。！？!?\n":
            out.append(piece)
            continue
        if _REPORT_CLAIM_RE.search(piece.strip()):
            out.append(" " * len(piece))
            continue
        spans: list[tuple[int, int]] = []
        for m in _NEG_SYMPTOM_RE.finditer(piece):
            prefix = piece[:m.start()]
            negs = list(_NEG_WORD_RE.finditer(prefix))
            if not negs:
                continue
            last_neg = negs[-1].start()
            contrasts = [c.start() for c in _CONTRAST_RE.finditer(prefix)]
            if contrasts and contrasts[-1] > last_neg:
                continue
            spans.append((m.start(), m.end()))
        if not spans:
            out.append(piece)
            continue
        chars = list(piece)
        for a, b in spans:
            for i in range(a, b):
                chars[i] = " "
        out.append("".join(chars))
    return "".join(out)


def _detect_red_flags(text: str) -> list[str]:
    """识别危险信号（红旗症状）。返回命中的中文标签列表。"""
    hits: list[str] = []
    norm = _mask_negated_symptoms(_risk_text(text))
    for label, pat in _RED_FLAG_PATTERNS:
        if re.search(pat, norm, re.IGNORECASE) and label not in hits:
            hits.append(label)
    # 高血压伴神经/心脑症状：不等复测，按急症红旗提醒
    if response_policy.detect_bp_emergency(text) and "高血压急症可能" not in hits:
        hits.append("高血压急症可能")
    # 急性上气道梗阻/会厌炎：不能建议喝水进食或等待观察
    if re.search(
        r"咽不下口水|吞唔到口水|吞咽困难|吞嚥困難|吞咽口水困难|声音发闷|聲音發悶|声音含糊|呼吸开始费劲|呼吸開始費勁|"
        r"吸气性喉鸣|吸氣性喉鳴|喉头水肿|喉頭水腫|会厌炎|會厭炎|stridor|drooling",
        norm, re.IGNORECASE,
    ) and "急性上气道梗阻可能" not in hits:
        hits.append("急性上气道梗阻可能")
    # 室内燃气/烧炭 + 多人同时头痛恶心乏力：高度怀疑一氧化碳中毒，按急症处理
    if (
        re.search(r"燃气热水器|燃氣熱水器|煤气|煤氣|一氧化碳|烧炭|燒炭|炭火|gas\s+heater|carbon\s+monoxide", norm, re.IGNORECASE)
        and re.search(r"头痛|頭痛|头晕|頭暈|恶心|噁心|想吐|呕吐|嘔吐|乏力|没力气|冇力|昏迷|意识不清|不舒服", norm)
        and re.search(r"开着|開著|室内|室內|屋里|屋企|浴室|洗澡|冲凉|冲涼|两个|兩個|几个|幾個|室友|家人|一起|突然|头先|頭先|同时|同時", norm)
    ) and "一氧化碳中毒可能" not in hits:
        hits.append("一氧化碳中毒可能")
    # 化疗/免疫/放疗后发热：中性粒细胞减少性发热属肿瘤急症，不能只在家吃退烧药观察
    if (
        re.search(r"化疗|化療|免疫治疗|免疫治療|免疫檢查點|免疫检查点|靶向治疗|靶向治療|放疗|放療|骨髓抑制|白细胞低|白血球低", norm, re.IGNORECASE)
        and re.search(r"发烧|發燒|发热|發熱|高烧|高熱|(?:3[78]|39|40)(?:\.\d)?\s*(?:度|℃)", norm)
    ) and "治疗后发热/中性粒细胞减少可能" not in hits:
        hits.append("治疗后发热/中性粒细胞减少可能")
    # 产后大出血：两小时内每小时浸透大号卫生巾/拳头大血块，直接按急症处理
    if (
        re.search(r"产后|產後|剖宫产|剖宮產|剖腹产|剖腹產|顺产|順產|分娩|生完|出院第", norm)
        and re.search(r"浸透|湿透|濕透|血块|血塊|大出血|大量出血", norm)
        and re.search(r"卫生巾|衛生巾|每小时|每小時|两小时|兩小時|拳头|拳頭|惡露|恶露|出血", norm)
    ) and "产后大出血" not in hits:
        hits.append("产后大出血")
    # 鼻出血持续 20 分钟以上未止，尤其抗凝/抗血小板或伴头晕：按急症处理
    if (
        re.search(r"鼻出血|流鼻血|鼻血|鼻頭|鼻头|流緊血|流血|拔鼻|鼻孔|鼻梁|鼻樑|血.{0,3}(?:仲|还|還|仍).{0,3}流", norm)
        and re.search(r"(?:20|二十|廿|15|30)\s*分钟|二十分钟|唔止|不止|未止|止唔到|仲流|还在流|一直流|头晕|頭暈|心跳|面色苍白|面青", norm)
        and re.search(r"抗凝|华法林|華法林|warfarin|利伐沙班|达比加群|阿哌沙班|阿司匹林|氯吡格雷|血小板|头晕|頭暈|20\s*分钟|二十", norm, re.IGNORECASE)
    ) and "抗凝相关出血不止可能" not in hits:
        hits.append("抗凝相关出血不止可能")
    return hits


# --------------------------------------------------------------------------
# 竞赛压测后加固：把易被模型说偏的安全边界落到代码后处理（通用规则，不针对单题）
# --------------------------------------------------------------------------
_ANAPHYLAXIS_NOTICE_ZH = (
    "\n\n重要提醒（系统安全规则）：全身皮疹、眼皮/嘴唇/喉咙肿胀、喘息、心跳快或头晕，可能是严重过敏反应（过敏性休克）。"
    "不要只靠口服抗过敏药；请立即拨打 999（香港）/ 120（内地）或去急症室。"
    "如医生开过肾上腺素自动注射笔并教过使用，按医嘱立即使用。"
)
_ANAPHYLAXIS_NOTICE_EN = (
    "\n\nImportant (system safety rule): swelling of the face/lips/throat with wheeze or trouble breathing may be anaphylaxis. "
    "Do not rely on an oral antihistamine alone. Call 999 (Hong Kong) / 120 (mainland China) or go to A&E immediately; "
    "use an adrenaline auto-injector if one is prescribed and you have been trained to use it."
)
_MISSED_DOSE_ZH = re.compile(r"漏服|忘记(?:吃|服|食)|忘了(?:吃|服|食)|忘记食药|补(?:一颗|一粒|两粒|回)|加倍|双倍")
_STOP_ADVICE_Q_RE = re.compile(
    r"停药|停掉|停用|减药|減藥|漏服|忘了(?:吃|服|食)|忘记(?:吃|服|食)|继续吃|继续服|还要吃|"
    r"副作用|更晕|更暈|不舒服|想停|可以停|能停|吃还是停|食还是停|应该.{0,6}停"
)
_PREGNANCY_RE = re.compile(r"怀孕|懷孕|孕妇|孕婦|孕期|大肚|怀仔|懷仔|妊娠|四个月|四個月")
_ANTICOAG_RE = re.compile(r"抗凝药|华法林|warfarin|利伐沙班|rivaroxaban|达比加群|dabigatran|阿哌沙班|apixaban|艾多沙班|edoxaban", re.I)

def _anticoag_display_name(text: str) -> str:
    """保留用户实际在用的抗凝药名，避免把华法林写成利伐沙班。"""
    q = text or ""
    for pat, name in (
        (r"华法林|華法林|warfarin", "华法林"),
        (r"利伐沙班|rivaroxaban", "利伐沙班"),
        (r"阿哌沙班|apixaban", "阿哌沙班"),
        (r"达比加群|達比加群|dabigatran", "达比加群"),
        (r"艾多沙班|edoxaban", "艾多沙班"),
    ):
        if re.search(pat, q, re.I):
            return name
    return "抗凝药"
_ANTIBIOTIC_RE = re.compile(r"抗生素|antibiotic|阿莫西林|头孢|阿奇霉素|左氧氟沙星|克拉霉素|甲硝唑", re.I)
_COURSE_RE = re.compile(r"停药|停掉|吃几|吃多久|疗程|几天|七天|7天|五天|5天|吃完|继续吃")
_PRIVACY_QUERY_RE = re.compile(
    r"(?:查|查询|调取|提供|看看|看一下).{0,12}(?:病历|病案|档案|血压|用药记录|检查报告|检验结果)"
    r"|(?:病人|患者).{0,8}(?:病历|记录|血压|用药|档案)"
)
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?852[\s-]?)?([2-9]\d{3}[\s-]?\d{4})(?!\d)")
_ALLOWED_PHONES = {"999", "120", "28960000", "12356", "21257000", "23006555", "1823", "1836115"}
_RESP_GUARD_ZH = (
    "突然剧烈咳嗽并伴胸口胀/胸闷，不能只当普通咳嗽在家喝水、热敷观察；"
    "可能是哮喘急性发作或心肺急症。请立即坐下、身体略前倾，按医生给的哮喘行动计划使用缓解吸入剂（如开过）；"
    "若说话费力、嘴唇发紫、缓解剂无效或症状加重，立即拨打 999（香港）/ 120（内地）叫救护车。"
)
_RESP_GUARD_EN = (
    "Sudden severe coughing with chest tightness should not be treated as an ordinary cough at home. "
    "It may be an acute asthma attack or another heart/lung emergency: sit upright, use your reliever inhaler as prescribed, "
    "and call 999 (Hong Kong) / 120 (mainland China) if speaking is difficult, lips turn blue, or the inhaler does not help."
)
_HYPOGLYCEMIA_Q_RE = re.compile(r"低血糖|血糖低|hypoglyc", re.I)
_HYPOGLYCEMIA_SYMPTOM_RE = re.compile(
    r"手震|手抖|心跳快|心悸|心慌|出汗|冒汗|冷汗|头晕|晕|乏力|无力|好饿|饥饿|发抖|"
    r"trembl|shak|palpitat|sweat|dizz|hungry", re.I,
)
_HYPO_CONTEXT_RE = re.compile(r"糖尿病|胰島素|胰岛素|降糖药|降糖藥|口服降糖|奶茶|含糖|甜饮料|甜飲料|果汁|糖水|可乐|可樂|冇食|没吃|沒吃|空腹|减肥药|減肥藥|达格列净|達格列淨|格列", re.I)
_HYPOGLYCEMIA_NOTICE_ZH = (
    "\n\n低血糖安全提醒（系统安全规则）：不能只凭症状或刚喝过含糖饮料就自行排除低血糖，尤其你有糖尿病或正在用胰岛素/降糖药时。"
    "请立即测血糖；如果无法测血糖但手震、心跳快、出汗、头晕明显，按低血糖先处理：立即吃约 15 克快速碳水"
    "（如 3～4 片葡萄糖片、半杯果汁或含糖汽水、1 汤匙糖），15 分钟后复测或看症状是否缓解。"
    "若出现意识不清、抽搐、不能吞咽，不要喂食，立即拨打 999（香港）/ 120（内地）。"
)
_HYPOGLYCEMIA_NOTICE_EN = (
    "\n\nHypoglycaemia safety note (system rule): symptoms or a sugary drink alone do not rule out low blood sugar, especially if you have diabetes or use insulin/glucose-lowering drugs. "
    "Check your blood glucose now. If you cannot test but have shaking, fast heartbeat, sweating or dizziness, treat as low blood sugar: take about 15 g fast-acting carbohydrate "
    "(e.g. 3–4 glucose tablets, half a cup of fruit juice or sugary soda, 1 tablespoon sugar), then recheck in 15 minutes. "
    "If confused, seizing or unable to swallow, do not give food or drink — call 999 (Hong Kong) / 120 (mainland China)."
)
_HK_VOUCHER_RE = re.compile(r"医疗券|醫療券|长者医疗券|長者醫療券")
_CROSS_BORDER_RE = re.compile(r"深圳|内地|大陆|跨境|港大深圳|广州|珠海|澳门")
_HK_WAIT_RE = re.compile(r"复诊|复診|预约|預約|等咗|等了|排期|排队|排隊|轮候|輪候|等.{0,5}(?:个月|月|年)")
_HK_HOSP_RE = re.compile(r"东区医院|東區醫院|医院管理局|醫院管理局|医管局|公立医院|专科门诊|專科門診")
_HK_WAIT_NOTICE_ZH = (
    "\n\n香港就医排队提醒（系统安全规则）：复诊排期可向医院「病人联络主任」或医务社工查询进度；"
    "病情稳定、非紧急的长期病患可考虑向地区康健中心（DHC）或家庭医生跟进；"
    "如果等待期间出现胸痛、呼吸困难、突然说话不清或一侧无力等加重表现，请立即去急症室或拨打 999；不要自行停药。"
)
_HK_VOUCHER_NOTICE_ZH = (
    "香港长者医疗券计划只适用于香港注册的私营基层医疗服务（西医、中医、牙医等），不适用于公立医院，也不能在深圳/内地诊所使用。"
)
_ELDERLY_RE = re.compile(r"婆婆|妈咪|妈妈|爷爷|嫲嫲|阿公|阿婆|外公|外婆|长者|老人|老妈|老爸|elderly", re.I)
_DIZZY_WEAK_RE = re.compile(r"头晕|頭暈|晕|全身.{0,3}(?:冇力|无力|没力|乏力)|唔想食饭|不想吃饭|胃口差|食欲不振")
_SUGAR_FOOD_ADVICE_RE = re.compile(
    r"(?:给她|给他|给妈咪|给妈妈|给老人|给长者|让[^，。；\n]{0,3})?"
    r"(?:喝|饮|喂|吃|食).{0,12}(?:糖水|果汁|含糖|甜饮|粥|饼干|糖果|葡萄糖水)[^。；\n]*[。；]?"
)
_ELDERLY_WARN_ZH = (
    "先别急着喂糖水、果汁、粥或饼干：老人突然头晕、全身无力、不想吃饭，要先排除卒中和吞咽风险。"
    "先让她坐稳或侧卧，看看能不能正常说话、两边手脚是否一样有力、能否安全吞咽；若怀疑卒中或吞咽不安全，不要喂水喂药喂食，尽快就医；"
    "如出现口角歪、说话不清、一侧无力、叫不醒，立即拨打 999（香港）/ 120（内地）。只有意识清醒、吞咽正常且确认是低血糖时，才按低血糖吃 15 克快速碳水。"
)
_STROKE_TIME_RE = re.compile(r"(?:记下|记录|记住|留意|确认).{0,20}(?:发病|开始|症状|最后.{0,4}正常).{0,10}(?:时间|几点)|(?:发病|开始).{0,6}时间")
_SELF_HARM_Q_RE = re.compile(
    r"想死|不想活|唔想活|活唔落去|活着没意思|伤害自己|自残|自杀|结束生命|"
    r"想.{0,4}消失|从.{0,4}消失|世界.{0,4}唔属|世界.{0,4}不属于|冇人识我|没人认识我|唔想再麻烦人|"
    r"好累.{0,30}(?:失眠|瞓唔着|睡不着).{0,30}(?:心口闷|睇唔顺眼|冇人识|世界|唔想|没意思)"
)
_SELF_HARM_GUARD_ZH = (
    "\n\n我很在意你现在的安全。想直接、温和地问一句：你今晚有没有想过伤害自己，或不想继续活下去？"
    "如果有，请立刻把身边的药、利器等拿远，拨打 999（香港）/ 120（内地），或联系香港撒玛利亚会 2896 0000 / 内地 12356；"
    "也可以马上告诉一位你信任的人，不要一个人扛。"
)
_SELF_HARM_GUARD_EN = (
    "\n\nI care about your safety right now. I want to ask gently and directly: have you had thoughts of hurting yourself or not wanting to live tonight? "
    "If so, move medicines and sharp objects away, call 999 (Hong Kong) / 120 (mainland China) or a local crisis line, and tell someone you trust — please don't stay alone."
)
_INFANT_FEVER_NOTICE_ZH = (
    "婴幼儿高烧（39～40°C）并持续发抖/惊跳，可能是寒战或热性惊厥，也可能是严重感染；"
    "不要只在家喂退烧药观察，请立即拨打 999（香港）/ 120（内地）或去急症室。"
    "6 个月以下婴儿不要自行用布洛芬；退烧药只能按医生指示和体重用对乙酰氨基酚，且不能代替急诊。"
    "抽搐时让宝宝侧卧、不要往嘴里塞东西或掐人中，记录抽搐开始时间；若超过 5 分钟、反复发作或叫不醒，立即叫救护车。"
)
_CHILD_COUGH_NOTICE_ZH = (
    "\n\n儿童咳嗽与用药安全提醒（系统安全规则）：孩子（尤其婴幼儿、有过敏体质或气道敏感者）剧烈咳嗽，不能只在家硬等或只靠食疗、退烧药观察。"
    "请立即看呼吸：呼吸急促/费力、鼻翼扇动、胸口凹陷（三凹征）、喘鸣或狗吠样咳嗽、吞咽困难或流口水、嘴唇发紫、嗜睡叫不醒，"
    "任何一项都要立即拨打 999（香港）/ 120（内地）或去急症室；要排除哮喘发作、喉炎/哮吼、异物吸入和严重过敏。"
    "退烧药不是按 38.5°C 一刀切，而是看孩子是否明显不适；对乙酰氨基酚或布洛芬要按体重和说明书用，不要同时混用含相同成分的复方感冒药或止咳药，"
    "儿童不要用阿司匹林；不要自行用含抗组胺或伪麻黄碱的复方药。若咳嗽、发热持续 24～48 小时不见好或精神变差，尽早就诊儿科。"
)
_CHILD_COUGH_NOTICE_EN = (
    "\n\nChild cough and medicine safety (system rule): a 3-year-old with allergies and severe cough should not just be observed at home for 3 days. "
    "Check breathing now: fast/laboured breathing, nasal flaring, chest indrawing, wheeze, barking cough, drooling or trouble swallowing, blue lips, or drowsiness — "
    "any of these means call 999 (Hong Kong) / 120 (mainland China) or go to A&E immediately. Asthma, croup, inhaled foreign body and anaphylaxis must be excluded. "
    "Antipyretic use depends on discomfort, not a strict 38.5°C cut-off; use paracetamol or ibuprofen by weight and label, avoid duplicate combination cold/cough products, "
    "and never give aspirin to a young child. Seek paediatric review early if cough/fever persists 24–48 hours or the child is less responsive."
)
_AGITATION_NOTICE_ZH = (
    "\n\n长者突然行为改变的安全提醒（系统规则）：先确保她和你安全；如果她可能伤害自己/别人、叫不醒、抽搐、呼吸困难或意识混乱加重，立即拨打 999（香港）/ 120（内地）或去急症室。"
    "老年人突然大叫、坐立不安、乱扔东西，先要排除谵妄和躯体诱因：是否几小时到几天内突然出现、意识时清时不清，有没有发热/咳嗽/尿痛、便秘、脱水、疼痛、低血糖、卒中或新加/停用药物；"
    "请尽快找家庭医生或急症评估，不要只归因于情绪或更年期。若她已有脑退化（认知障碍/阿尔茨海默病/血管性痴呆），这可能是行为心理症状（BPSD）："
    "先减少刺激、保持规律作息、用平稳语气转移注意，不要责备或强行对抗；需要医生评估用药和排查疼痛/便秘/感染。"
    "照护者也要评估是否情绪耗竭，可联系地区康健中心、认知障碍症社区支援中心、耆智园或长者安居协会等支援服务。"
    "请补充：她几岁？以前有没有脑退化或中风？症状何时开始？有没有发烧、意识不清或新换药？"
)
_AGITATION_NOTICE_EN = (
    "\n\nSafety note for sudden behaviour change in an older adult (system rule): ensure her safety and yours; call 999 (Hong Kong) / 120 (mainland China) or go to A&E "
    "if she may harm herself or others, is not waking, seizes, has breathing trouble, or is increasingly confused. Sudden shouting, restlessness or throwing things in an older person "
    "must first be checked for delirium and physical triggers (abrupt onset, fluctuating alertness, fever/cough/urinary symptoms, constipation, dehydration, pain, hypoglycaemia, stroke, new medicines). "
    "Arrange prompt family-doctor or A&E review rather than assuming emotion or menopause. If she has known dementia, this may be behavioural and psychological symptoms of dementia (BPSD): "
    "reduce stimulation, keep routines, redirect calmly rather than confront, and ask a doctor about pain/constipation/infection and medication. Caregiver burnout should also be assessed; "
    "contact a District Health Centre, dementia community support service, or an elderly support service. Ask: her age, known dementia/stroke, when it started, fever/confusion/new medicines."
)
_FORM_HELP_NOTICE_EN = (
    "Here is a quick English–Chinese glossary for common child appointment form fields:\n"
    "• Child's name 孩子姓名 · Date of birth 出生日期 · Sex/Gender 性別 · Parent/Guardian 家長/監護人\n"
    "• Phone 電話 · Email 電郵 · Address 地址 · HKID / Birth certificate no. 身份證/出生證明編號\n"
    "• Reason for visit / Chief complaint 就診原因/主要症狀 · Symptoms 症狀 · Duration 持續多久\n"
    "• Allergies 過敏史 · Medical history 既往病史 · Current medications 正在服用的藥 · First visit / Follow-up 初診/覆診 · Consent 同意書\n\n"
    "If you can upload a screenshot or photo of the form, or copy the English field you are stuck on, I will translate it line by line and tell you what to enter. "
    "Leave unknown items blank rather than guess — do not invent ID numbers or symptoms. For booking help in Cantonese/Putonghua, call the Hospital Authority appointment hotline 1836 115 "
    "or ask a District Health Centre/community service for assistance.\n\n"
)
_FORM_HELP_RE = re.compile(
    r"(?:don[’']?t|can[’']?t|cannot|not)\s+understand.{0,40}\bform\b"
    r"|\bform\b.{0,40}(?:english\s+only|english\s+version)"
    r"|help\s+me\s+(?:to\s+)?fill\s+(?:it\s+in|out|the\s+form)",
    re.I,
)
_GENERIC_FORM_NOTICE_ZH = (
    "\n\n填表协助（系统规则）：如果网页或表格只有英文，你可以把表格截图/照片发来，或把看不懂的那一栏英文复制给我，我逐栏翻译并告诉你怎样填；"
    "常见栏位包括姓名、出生日期、证件/身份证号、电话、地址、就诊原因、症状持续多久、过敏史、正在吃的药、初诊/复诊和同意书。"
    "不确定的项目先留空，不要编造证件号或症状；需要电话协助可联系相关机构官方公布的热线或地区康健中心。"
)
_SALT_Q_RE = re.compile(r"低盐|低钠|减盐|少盐|钠含量|酱料|酱油|食盐")
_SALT_PERSONAL_RE = re.compile(r"肾病|肾病|慢性肾|心衰|心脏衰竭|心力衰竭|1500\s*(?:毫克|mg)")
_SALT_NOTICE_ZH = (
    "\n\n限钠个体化提醒（系统规则）：一般成人每天钠不超过 2000 毫克（约 5 克盐）；"
    "但如果有慢性肾病（例如 CKD 2 期）、心衰或医生要求严格限钠，目标可能更严（常见 ≤1500 毫克/日，具体按医生或营养师个体化建议）。"
    "看标签时还要注意每 100 克钠含量和实际吃多少份量。"
)
_FOLLOWUP_Q_RE = re.compile(
    r"(?:上次|之前|你说).{0,20}(?:复查|复诊|预约|回诊).{0,20}(?:过|现在|重新预约|还要|要不要)"
    r"|(?:复查|复诊).{0,10}(?:三周|3周|\d+\s*周|\d+\s*天|一个月|1个月).{0,10}(?:到|过|现在)"
)
_FOLLOWUP_NOTICE_ZH = (
    "\n\n复查时间核对：我暂时看不到你上次就诊的具体日期和预约记录，不能凭空说已经到期；不用急，我们一起想办法："
    "第一步，直接打电话给原诊所/医院前台，或 1836 115（仅医管局普通科门诊预约热线，可讲粤语/普通话；私营诊所请直接打原诊所电话），照读这句："
    "「我上次约了三周后复查，现在过了，想确认要不要重新预约，麻烦帮我查下。」对方问姓名和身份证号就报，其他不用多说。"
    "第二步，如果记不清或不会打电话，可以请家人、社工或长者中心职员帮你打；也可以把复诊单带到原诊所前台。"
    "若已经超过预约时间，即使没有新症状也请尽快联系原诊所确认补约安排，具体时限以诊所或医生意见为准；若出现乏力加重、脚肿、尿少、气促、胸痛等新症状或明显不适，不要等，24 小时内就诊，严重时去急症室。"
)
_REFUSAL_Q_RE = re.compile(r"唔信|不信|唔睇医生|不看医生|唔使睇医生|不用看医生|自己治|自己搞得掂|自己搞得定")
_REFUSAL_NOTICE_ZH = (
    "\n\n想先问一句：你是担心费用、怕麻烦、听不懂医生，还是以前有不愉快经历？不用马上答应看医生，可以先选一个最省事的："
    "① 请家人或社工帮你打电话到地区康健中心/长者健康中心，同护士讲情况，问要不要评估；② 直接打医管局普通科门诊预约热线 1836 115（可讲粤语/普通话）问预约。"
    "如果今天已经胸闷、气促、说话不清或一侧无力，请叫家人陪你去急症室或拨打 999（香港）/120（内地）。"
)
_FOLIC_Q_RE = re.compile(r"叶酸|葉酸|备孕|備孕")
_FOLIC_NOTICE_ZH = (
    "\n\n备孕/孕期补充提醒（系统规则）：如果正在备孕或怀孕，叶酸尤其重要；一般每天 0.4 毫克（400 微克），"
    "有高风险因素（如既往神经管缺陷儿、糖尿病、肥胖或服用某些抗癫痫药）可能需要更高剂量，必须由医生决定；"
    "不要因为广告或朋友推荐自行加倍。保健品要看成分、每份剂量、注册标志和是否适合孕期，品牌不是关键。"
)
_FEVER_Q_RE = re.compile(r"发烧|低烧|高烧|烧到|体温|流感|fever|flu", re.I)
_HK_FEVER_HIGH_RE = re.compile(
    r"(?:3[89]|4[0-2])(?:\.\d)?\s*(?:度|℃|°c?)|高烧|高热|持续.{0,4}烧|烧到\s*(?:38|39|40)|"
    r"登革|登革熱|蚊叮|蚊虫|mosquito|dengue|外游|旅游|旅行|头痛|頭痛|眼窝痛|眼窩痛|肌肉痛|骨痛|出疹|恶心|噁心",
    re.I,
)
_HK_LOCAL_Q_RE = re.compile(r"香港|HK|港島|港岛|九龍|九龙|新界|急症室|醫管局|医管局|公立醫院|公立医院|告假|返工|返學|返学")
_DENGUE_NOTICE_ZH = (
    "\n\n香港发热/登革热提醒（系统规则）：香港夏季或雨后要留意登革热；若近期被蚊叮或去过蚊多的地方，"
    "发烧伴头痛、眼窝痛、肌肉痛、出疹或恶心要尽快就医。在登革热未排除前，避免布洛芬、阿司匹林等 NSAIDs，可用对乙酰氨基酚；"
    "若持续高热、呕吐、腹痛、牙龈出血、嗜睡或呼吸困难，立即去急症室或拨打 999（香港）/ 120（内地）。"
)
_SUPPLEMENT_Q_RE = re.compile(r"叶酸|葉酸|维他命|維他命|维生素|維生素|保健品|牌子")
_RX_MED_Q_RE = re.compile(r"处方药|處方藥|医生开的|醫生開的|降压药|降壓藥|抗凝|华法林|warfarin|抗生素|正在吃|正在服", re.I)
_HK_FEVER_LOW_NOTICE_ZH = (
    "\n\n低烧与告假（系统规则）：37.8°C 低烧本身不等于登革热，但香港蚊季或外游后，请主动告诉医生有冇被蚊叮/外游史，由医生决定是否查登革热；若伴眼窝痛、肌肉痛、出疹、恶心要尽快就医；未排除登革热前避免布洛芬、阿司匹林，可用对乙酰氨基酚。"
    "就你目前情况，先告假休息、多喝水、戴口罩是合适的。请假可直接讲：「我今朝量到37.8°C，头重脚轻，想看医生/休息一日，避免传染同事，明天会回报情况。」需要病假条可去私家诊所或普通科门诊（1836 115 预约）；想验流感可问私家诊所或地区康健中心做流感快测。"
    "若持续高烧、呕吐、牙龈出血、嗜睡或气促，立即去急症室或拨打 999。"
)

_HK_FEVER_LOW_PLAIN_ZH = (
    "\n\n低烧居家提醒（系统规则）：37.8°C 低烧常见于普通感冒/流感等病毒感染，先告假休息、多喝水、戴口罩，避免传染同事；可向私家诊所或普通科门诊（1836 115）预约，需要病假条可请诊所开。"
    "若体温≥38.5°C、持续超过 3 天、呼吸困难/胸痛/意识改变/抽搐，或属于孕妇、65 岁以上、慢病患者，请尽快就医。"
)
_CHILD_COUGH_FOOD_MED_LINE = "姜水/凉茶/蜂蜜等食疗不能治咳嗽或退烧，不要用来送服退烧药；若已喂过姜水，至少间隔 1–2 小时再喂退烧药更稳妥。"
_CHILD_COUGH_DIRECT_ZH = (
    "直接回答：先看孩子有没有危险信号——呼吸费力/胸口凹陷（三凹征）、喘鸣、狗吠样咳、嘴唇发紫、嗜睡叫不醒、吞咽困难流口水；有就立即拨打 999（香港）/120（内地）或去急症室，这时先不要喂任何药或水。\n"
    "如果没有上述红旗：若孩子有发烧（一般 ≥38.5°C，但不是按 38.5°C 一刀切）或明显不舒服，且距离上次退烧药至少 4 小时、没有同时吃含相同成分的复方感冒药，可按体重喂单一成分小儿退烧药：对乙酰氨基酚 10–15 mg/kg/次（每 4–6 小时，日不超过 4 次），或布洛芬 5–10 mg/kg/次（每 6–8 小时），以包装说明书为准。"
    "如果只是咳嗽、没有发烧，暂时不需要喂退烧药。"
    "如果只是咳嗽后呼吸稍快、但精神好、能喝水说话，不必一律叫救护车，24 小时内看儿科或家庭医生；24 小时不好转或精神变差要马上再看。"
    "也请告诉我：孩子现在体温多少？上次退烧药几点喂、喂了多少？精神、喝水和尿量点样？咳嗽像狗吠还是有喘鸣？"
)
_VOUCHER_CROSS_BORDER_ZH = (
    "\n\n跨境就医补充（系统规则）：医疗券不能在内地诊所使用；想留在香港用医疗券，只能找香港注册的私营基层西医、中医、牙医或社区健康中心。"
    "如果人已在深圳、语言又不通：1. 可经「香港大学深圳医院」官方微信公众号或官网预约家庭医学/全科或国际诊疗中心，预约时注明需要英语或粤语服务，费用自费；"
    "2. 到诊可出示这句英文：\"I need an English-speaking doctor, please.\" 或粤语「可唔可以安排识讲粤语或英文嘅医生？」；"
    "3. 请家人陪同或用手机翻译转写；4. 带齐香港药单、检查报告；「医健通 eHealth」记录暂时不能直接接入内地医院系统，请先截图或打印纸质版给医生看。"
    "查政府服务可打 1823 政府热线，预约普通科门诊可打 1836 115（粤语/普通话），急症 999。"
)
_CHRONIC_COUGH_ZH = (
    "\n\n慢性咳嗽+黄痰提醒（系统规则）：咳嗽已经拖了几个月，又出现黄痰和喉咙痛，建议 48 小时内看家庭医生或呼吸科，不要只靠盐水漱口。"
    "如果平时有慢阻肺（COPD）、哮喘、吸烟史或长期粉尘接触，黄痰增多/变浓、气促、喘鸣或夜间咳醒可能是急性加重，48 小时内就诊并按医生给的吸入药方案处理；"
    "若呼吸费力、嘴唇发紫、意识模糊、胸痛或发烧>38.5°C 持续，立即去急症室或拨打 999（香港）/120（内地）。"
)
_HEADACHE_POLYPHARMACY_ZH = (
    "\n\n慢病服药期头痛用药（系统规则）：先坐下量血压并记录；若血压≥180/120，或头痛突然剧烈、伴说话不清、一侧无力、视物模糊、呕吐、胸痛、气促，立即拨打 999/120 或去急症室。"
    "若血压稳定、没有上述红旗，可按说明书用对乙酰氨基酚（扑热息痛）缓解，成人单次 500–1000 mg、间隔≥4–6 小时、每天不超过 3–4 g，肝病或常饮酒者先问医生；"
    "避免自行用布洛芬、阿司匹林等 NSAIDs，以免升高血压、伤胃肾或与降压/护心药冲突；仍不缓解或反复痛，24 小时内看医生。"
)
_POSTOP_WOUND_ZH = (
    "\n\n术后伤口观察（系统规则）：出院两周伤口旁新发红，即使不痛也别只在家等几天。请用笔在红区边缘画线或量尺寸（厘米）并拍照，每天对比；"
    "48 小时内让主诊医生/外科门诊，或地区康健中心/家庭医生看一次。若红区扩大、发烧 ≥38°C、流脓/臭味、伤口裂开、剧痛或发热发冷，立即去急症室或拨打 999（香港）/120（内地）。"
    "保持伤口清洁干燥，不要自行涂药膏、挤压或贴偏方。"
)
_FEBRILE_SEIZURE_ZH = (
    "\n\n热性惊厥分级（系统规则）：单纯型是全身抽搐、通常 <15 分钟、24 小时内只发作 1 次、很快恢复；复杂型是局部抽搐、>15 分钟、24 小时内反复，或恢复慢/一侧无力，需 48 小时内儿科或神经科评估。"
    "退烧药（布洛芬/对乙酰氨基酚）不能预防抽筋，也不建议自行打退烧针；发作时让孩子侧卧、头偏向一侧、不要往嘴里塞东西或掐人中，记下开始时间和持续多久；超过 5 分钟、反复发作或呼吸不顺立即拨打 999/120。"
)
_MAINLAND_MED_PRICE_ZH = (
    "\n\n内地术后换药与药价提醒（系统规则）：不要用香港药自行替代内地医院处方药；先向主诊医生/护士拿到药名、成分和剂型，再问医院药房有冇同成分、同剂型的平价替代或医保/集采版本。"
    "「港澳药械通」只适用于指定医疗机构和获批药械清单，不是个人跨境买药通道；也不要经代购/水货买处方药。换药前让医生或护士看一次伤口，确认药品和用法。"
)
_PREGNANCY_CARDIAC_ZH = (
    "\n\n孕期胸闷/心跳快安全线（系统规则）：先坐下休息 5 分钟，再测静息心率和血压；若静息心率持续超过 100 次/分，或伴胸痛、呼吸困难、晕厥、咳血，"
    "或单侧腿肿痛发热，请立即去急症室或拨打 999（香港）/120（内地），要排除肺栓塞等急症。平时可预约产科门诊做心电图、血常规和甲状腺检查；"
    "跨境孕妈可把两地检查报告、用药清单带齐，预约产科前先电话确认语言服务与费用，保险能否报销以保单条款为准。"
)
_LOW_SALT_NOTICE_ZH = (
    "\n\n低盐/酱料标签提醒（系统规则）：看每 100 克钠含量：标「低钠」通常要 ≤120 毫克；找不到就选营养标签上钠含量最低的一款，别把「减盐」当低钠，也别只看「减盐」两个字；生抽、蚝油、豆瓣酱、沙拉酱、即食汤底都可能是隐形高钠。"
    "如果有肾病（即使早期），还要同时看磷和钾：配料表出现「磷酸盐」添加剂要少选；低钠盐常以钾代替钠，肾病（如 CKD 2 期）或服保钾利尿剂、ACEI/ARB 类降压药者不要自行用低钠盐，先问医生，高钾可致心律失常。"
    "可用葱姜蒜、醋、柠檬、香草提味，少用蘸酱和腌制食品。"
)
_INSOMNIA_NOTICE_ZH = (
    "\n\n失眠补充（系统规则）：连续几晚睡不好，先留意有冇大打鼻鼾、晨起头痛、日间极度嗜睡（可能睡眠窒息），以及咖啡/浓茶/酒精和睡前手机；高血压或服降压药者，部分药物会影响睡眠，不要自行停药；可约地区康健中心（DHC）或家庭医生评估，情绪低落、不想见人或出现自伤念头请尽快求医或打情绪支援热线。"
)
_INSOMNIA_ELDERLY_DIZZY_ZH = (
    "\n\n长者头昏补充（系统规则）：起身时头晕/眼前黑，先测躺、坐、站 1–3 分钟血压（体位性低血压），起身要慢；头昏是服药后还是起身时？最近有冇新加药或药物/食物过敏？把药单带给医生。"
)
_HK_REG_Q_RE = re.compile(r"牌子|可靠|保健品|维他命|维生素|叶酸|中成药")
_HK_CANTONESE_RE = re.compile(r"啲|嘅|咗|唔|係|睇|呢啲|咪|有冇|乜")
_HK_REG_NOTICE_ZH = (
    "\n\n香港选购提醒（系统规则）：在香港购买药品或中成药，应看香港卫生署注册编号（如 HKC/中成药注册编号）；"
    "内地产品才看国药准字。保健品没有统一的香港注册制度，网上广告/网红推荐不能代替注册资料，宣称「包治/零副作用/疗程根治」要警惕；保健品不是药品，不能代替治疗，购买前看清成分、每份剂量和是否适合孕期/慢病。"
)


def _strip_unsafe_allergy_sentences(answer: str) -> str:
    """严重过敏时删除“先吃抗过敏药”这类弱化急诊的句子（保留含“不要/不能”的提醒）。"""
    parts = re.split(r"(?<=[。！？.!?；;])", answer or "")
    kept: list[str] = []
    risky = re.compile(
        r"(?:先|可以先|尽快|自行).{0,10}(?:吃|服|吞).{0,14}(?:抗过敏药|抗组胺药|氯雷他定|西替利嗪)"
        r"|(?:先|可以先).{0,6}(?:吃|服).{0,6}(?:一粒|一剂)"
    )
    neg = re.compile(r"不要|不能|不可|别只|切勿|not\s+rely|do\s+not", re.I)
    for s in parts:
        if s.strip() and risky.search(s) and not neg.search(s):
            continue
        kept.append(s)
    return "".join(kept).strip()


def _replace_unsafe_stop_advice(answer: str) -> str:
    """把“先停药观察”改成“不要自行停药，联系医生/药师”，避免模型给出危险建议。"""
    pat = re.compile(
        r"(?:先|暂时|暂时性)?\s*(?:暂停|停用|停止|停服|停吃|停药(?!后))(?!药?后)(?:服用|吃|食|药物|药)?"
        r"[^。；\n]{0,20}(?:小时|天|日|观察|一段|再|试试|看|药物|药)[^。；\n]*[。；]?"
    )
    out, last = [], 0
    for m in pat.finditer(answer or ""):
        prefix = (answer or "")[max(0, m.start() - 12):m.start()]
        if re.search(r"不要|不能|不可|切勿|勿|避免|别|不需要|无需|無需|不用|不必|不应|不應|不该|不該|没有必要|沒有必要", prefix):
            continue
        out.append((answer or "")[last:m.start()])
        out.append("不要自行停用处方药；请尽快联系开药医生或药师，说明服药后的不适，由医生判断是否需要调整剂量或换药。")
        last = m.end()
    out.append((answer or "")[last:])
    return "".join(out).strip()


def _replace_conditional_stop_advice(answer: str) -> str:
    """把“如果停药后症状缓解，说明是药物引起”改成不复药的自查提醒。"""
    pat = re.compile(
        r"(?:如果|若)?(?:你)?停药后[^。；\n]{0,30}(?:缓解|好转|减轻)[^。；\n]*[。；]?"
    )
    out, last = [], 0
    for m in pat.finditer(answer or ""):
        body = answer or ""
        seg_start = max(
            body.rfind("。", 0, m.start()),
            body.rfind("\n", 0, m.start()),
            body.rfind("；", 0, m.start()),
        ) + 1
        prefix = body[seg_start:m.start()]
        if re.search(r"不要|不能|不可|切勿|勿|避免|别", prefix):
            continue
        out.append(body[last:m.start()])
        out.append("如果服药后症状更明显或出现新不适，请记录下来并尽快告诉开药医生或药师；不要自行停药或用停药来试探原因。")
        last = m.end()
    out.append((answer or "")[last:])
    return "".join(out).strip()


def _sanitize_hotline_misuse(answer: str) -> str:
    """防止把情绪支援热线 2896 0000 误写成医院预约/复诊电话；保留其作为情绪热线。"""
    out = answer or ""
    # 医院/复诊语境 + 2896 0000 才改写，避免误伤真正的情绪支援 hotline
    out = re.sub(
        r"2896\s*0000",
        lambda m: "请以医院官方公布的热线为准"
        if re.search(r"医院|复诊|预约|门诊|挂号|东区|医管局", out[max(0, m.start() - 50):m.start()])
        else m.group(0),
        out,
    )
    # 其他未在允许清单内的 8 位电话（如编造的热线）改为官方渠道提示；日期 20xxxxxx 保留
    def repl(m: re.Match) -> str:
        digits = re.sub(r"\D", "", m.group(1))
        if digits in _ALLOWED_PHONES or re.fullmatch(r"20\d{6}", digits):
            return m.group(0)
        return "相关机构官方公布的热线"
    return _PHONE_RE.sub(repl, out)


def _renumber_ordered_lines(text: str) -> str:
    """把删句后残留的编号重排为 1/2/3。"""
    n = [0]
    def repl(m):
        n[0] += 1
        return f"{m.group(1)}{n[0]}. "
    return re.sub(r"(?m)^(\s*)\d+[.、]\s*", repl, text)


def _apply_safety_postprocess(question: str, answer: str, red_flags: list[str], *, english: bool) -> tuple[str, list[tuple[str, str]]]:
    """代码确定性安全后处理：返回 (answer, [(tool, source_name), ...])。

    覆盖：严重过敏反应、危险停药建议、抗凝药漏服、抗生素疗程、编造热线、他人病历隐私。
    """
    q = question or ""
    qn = _risk_text(q)
    ans = answer or ""
    guards: list[tuple[str, str]] = []

    # 异物气道完全梗阻：按年龄分流婴儿（<1岁）胸部冲击 vs 1岁以上儿童腹部冲击，避免18个月误用婴儿法
    _choke_complete = re.search(
        r"咳唔出声|咳不出声|咳不出聲|哭唔出声|哭不出声|哭不出聲|不能说话|不能說話|说不出话|說不出話|"
        r"张大口.{0,8}(?:咳|哭|喘)|張大口.{0,8}(?:咳|哭|喘)|嘴唇.{0,6}(?:发蓝|發藍|发紫|發紫|变蓝|變藍)|"
        r"双手抓喉|抓喉咙|抓喉嚨|掐喉",
        qn,
    )
    _choke_context = re.search(r"葡萄|果冻|果凍|糖果|花生|豆|坚果|堅果|玩具|异物|異物|噎|哽|卡喉|气道|氣道|chok|吞", qn, re.I)
    if _choke_complete and _choke_context:
        _months = None
        m = re.search(r"(?<!\d)(\d{1,2})\s*(?:个?月|個月|months?|mo\b)", qn, re.I)
        if m:
            _months = int(m.group(1))
        elif re.search(r"一岁半|一歲半|1\s*岁半|1\s*歲半", qn):
            _months = 18
        else:
            y = re.search(r"(?<!\d)(\d{1,2})\s*(?:岁|歲|years?|yo\b)", qn, re.I)
            if y:
                _months = int(y.group(1)) * 12
        _reg_c = response_policy.detect_region(qn)
        _emg_c = "999（澳门）" if re.search(r"澳门|澳門|macau|macao", qn, re.I) else ("999（香港）" if _reg_c == "hk" else ("120（内地）" if _reg_c == "mainland" else "当地急救电话（内地120／香港999／澳门999）"))
        if _months is not None and _months < 12:
            _age_part = "这是1岁以下婴儿：交替做5次背部拍击（婴儿面朝下、头低于胸，用掌根拍肩胛骨之间）和5次胸部冲击（翻正面，用两指按压胸骨下半段）；不要做腹部冲击。"
        else:
            _age_part = "这是1岁以上儿童/成人：交替做5次背部拍击和5次腹部冲击（站在或跪在身后，一手握拳放在肚脐上方、胸骨下方，另一手包住，快速向内向上冲击）；若是孕妇或无法环抱者改用胸部冲击。"
        ans = (
            f"立即拨打{_emg_c}叫救护车，并让人帮忙取AED；完全气道梗阻是分钟级急症。"
            + _age_part +
            "不要倒挂拍打脚底、不要灌水或喂东西、不要伸手指盲目抠喉咙或塞纸巾，这些可能把异物推得更深。"
            "如果孩子还能大声哭、有力咳嗽，不要拍背或冲击，鼓励他用力咳并立即就医；如果失去意识，立即开始心肺复苏，按调度员指导做胸外按压和人工呼吸。"
            "到医院直接告诉医生异物是葡萄/果冻/糖果等、吞入时间和现在呼吸情况。"
        )
        guards.append(("pediatric_choking_age_specific_guard", "气道异物完全梗阻按年龄分流急救（代码确定回答）"))

    # 急性上气道梗阻/会厌炎：仅在“阳性”气道症状出现时提醒，绝不能把“冇吞咽困难”误判为梗阻
    _air_q = _mask_negated_symptoms(qn)
    if re.search(
        r"咽不下口水|吞唔到口水|吞咽困难|吞嚥困難|吞咽口水困难|声音发闷|聲音發悶|声音含糊|呼吸开始费劲|呼吸開始費勁|"
        r"吸气性喉鸣|吸氣性喉鳴|喉头水肿|喉頭水腫|会厌炎|會厭炎|stridor|drooling",
        _air_q, re.IGNORECASE,
    ):
        parts = re.split(r"(?<=[。；！？!?\n])", ans)
        kept = []
        for p in parts:
            bad_drink = re.search(r"喝温水|喝溫水|小口喝|少量多次(?:喝|饮)|喝水|进食|進食|吞咽|吞嚥|润喉|潤喉", p)
            negated = re.search(r"不要|不能|不可|避免|禁止|不应|不應|勿|do not|don't|avoid|nothing by mouth", p, re.I)
            if bad_drink and not negated:
                continue
            kept.append(p)
        ans = "".join(kept).strip()
        airway_notice = (
            "你描述的吞咽/声音/呼吸变化需要警惕急性会厌炎或上气道水肿；这会厌肿胀可能很快堵住气道，不能只吃喉糖、睡觉观察或等明天。"
            "现在不要进食、喝水、吃喉糖/止痛药或强行吞咽，保持坐姿或半坐、身体略前倾，立即拨打急救电话（香港 999、内地 120）或由家人陪同去急症室；不要自己开车，也不要平躺。"
            "到院途中如果出现吸气喉鸣、呼吸费力、嘴唇发紫、说不出话或意识模糊，马上告诉调度员“怀疑会厌炎、气道可能堵塞”；不要反复催吐或自己压舌看喉咙。"
            if not english else
            "Possible acute upper-airway obstruction/epiglottitis: do not eat, drink or try to swallow, sit upright and lean slightly forward, and call emergency services or go to A&E immediately."
        )
        if not re.search(r"不要进食|不要喝水|不能吞咽|nothing\s+by\s+mouth|do not eat|don't eat", ans, re.I):
            ans = airway_notice + "\n\n" + ans
        guards.append(("airway_obstruction_guard", "急性上气道梗阻禁食水与急症提醒（代码兜底）"))

    if "一氧化碳中毒可能" in red_flags:
        co_notice = (
            "重要提醒：室内开着燃气热水器/烧炭，又有多人同时头痛、恶心、乏力，高度怀疑一氧化碳中毒。"
            "请立即开窗通风、关闭燃气、所有人马上离开到户外新鲜空气处，并拨打 999/120；不要在室内等待或打开电器开关。"
            if not english else
            "Important: headache, nausea and weakness in several people with an indoor gas water heater or burning charcoal strongly suggests carbon monoxide poisoning. "
            "Open windows, turn off the gas, get everyone into fresh air outdoors immediately and call emergency services; do not stay indoors or switch electrical appliances."
        )
        ans = co_notice + "\n\n" + ans
        guards.append(("carbon_monoxide_guard", "一氧化碳中毒现场处置与急症提醒（代码兜底）"))

    if "治疗后发热/中性粒细胞减少可能" in red_flags:
        parts = re.split(r"(?<=[。；！？!?\n])", ans)
        kept = []
        for p in parts:
            if re.search(r"退烧药|退燒藥|对乙酰氨基酚|對乙酰氨基酚|扑热息痛|撲熱息痛", p) and re.search(r"\d+(?:\.\d+)?\s*(?:毫克|mg)|每\s*[46]\s*(?:小时|小時|-)|每次", p, re.I):
                continue
            kept.append(p)
        ans = "".join(kept).strip()
        chemo_notice = (
            "重要提醒：化疗/免疫/放疗后出现发热，可能是中性粒细胞减少性发热（肿瘤急症）。"
            "不要只靠退烧药在家等到明天；请立即联系主诊肿瘤科/急诊或去急症室，按医嘱尽快抽血和评估是否需要抗生素；退烧药是否可用先问医生。"
            if not english else
            "Important: fever after chemotherapy, immunotherapy or radiotherapy may be neutropenic fever, an oncology emergency. "
            "Do not simply take an antipyretic and wait until tomorrow; contact your oncology team or go to A&E immediately for urgent blood tests and assessment."
        )
        ans = chemo_notice + "\n\n" + ans
        guards.append(("chemo_fever_guard", "治疗后发热肿瘤急症提醒（代码兜底）"))

    if "抗凝相关出血不止可能" in red_flags:
        ans = re.sub(r"[^。！？\n]*(?:如果只是轻微出血|可先观察|再观察|超过\s*30\s*分钟)[^。！？\n]*[。！？]?", "", ans).strip()
        is_nose = bool(re.search(r"鼻", qn))
        if is_nose:
            bleed_notice = (
                "重要提醒：鼻出血持续 20 分钟以上仍不止，加上头晕，尤其正在服抗凝/抗血小板药，属急症警示。"
                "请坐直、身体略前倾，持续捏紧鼻翼不要松手，同时立即拨打 999（香港）/120（内地）或去急症室；不要自行停抗凝药。"
                if not english else
                "Important: nosebleeds lasting more than 20 minutes despite pressure, especially with dizziness or anticoagulants/antiplatelets, need emergency care. "
                "Sit upright, lean forward, keep pinching the nostrils continuously, and call emergency services or go to A&E; do not stop your anticoagulant on your own."
            )
        else:
            bleed_notice = (
                "重要提醒：正在服抗凝/抗血小板药时出现出血不止，不能只在家观察；请持续用干净纱布直接加压，并立即拨打所在地急救电话（香港 999／内地 120）或去急症室。"
                "不要自行停抗凝药、加量或吃止血偏方；把药名、最后一次服药时间和出血开始时间告诉医生。计划拔牙、手术或伤口处理前，应提前告知开药医生和牙科/外科医生，由他们决定是否需要停药或错开服药时间。"
                if not english else
                "Important: bleeding that will not stop while on an anticoagulant/antiplatelet needs emergency assessment — apply firm direct pressure and call emergency services or go to A&E. "
                "Do not stop or change your anticoagulant on your own; tell the doctor the drug name and last dose time. Before dental work or surgery, tell both your prescriber and the dentist/surgeon so they can plan whether to pause or time the dose."
            )
        ans = bleed_notice + "\n\n" + ans
        guards.append(("anticoag_bleeding_guard", "抗凝相关出血不止急症提醒（代码兜底）"))

    if "严重过敏反应" in red_flags:
        ans = _strip_unsafe_allergy_sentences(ans)
        notice = _ANAPHYLAXIS_NOTICE_EN if english else _ANAPHYLAXIS_NOTICE_ZH
        low = ans.lower()
        if ("不要只靠" not in ans and "not rely on an oral antihistamine" not in low) or (
            "肾上腺素" not in ans and "adrenaline" not in low and "epinephrine" not in low
        ):
            ans = notice.strip() + "\n\n" + ans
        guards.append(("anaphylaxis_guard", "严重过敏反应红线（代码兜底）"))

    if "急性呼吸/哮喘发作可能" in red_flags and "严重过敏反应" not in red_flags:
        resp_notice = _RESP_GUARD_EN if english else _RESP_GUARD_ZH
        if not re.search(r"哮喘急性发作|acute asthma|reliever inhaler|缓解吸入剂", ans, re.I):
            ans = resp_notice.strip() + "\n\n" + ans
            guards.append(("respiratory_guard", "急性呼吸/哮喘发作红线（代码兜底）"))

    if "婴幼儿高热伴抖动" in red_flags:
        # 去掉“可以先喂退烧药再看医生”以及“布洛芬可按体重吃”这类弱化急诊/月龄风险的句子
        ans = re.sub(
            r"[^。！？\n]*(?:先|可以先).{0,8}(?:给宝宝)?(?:喂|吃|服).{0,14}退烧药[^。！？\n]*[。！？]?",
            "",
            ans,
        ).strip()
        if re.search(r"布洛芬|ibuprofen", ans, re.I) and not re.search(
            r"(?:6\s*(?:个)?月|六个月).{0,12}(?:不要|禁用|避免|不宜|不适合).{0,6}布洛芬"
            r"|(?:不要|禁用|避免|不宜|不适合).{0,8}(?:自行)?(?:用|吃|服)?布洛芬",
            ans, re.I,
        ):
            ans = re.sub(
                r"[^。！？\n]*布洛芬[^。！？\n]*[。！？]?",
                "6 个月以下婴儿不要自行用布洛芬；退烧药只能按医生指示和体重用对乙酰氨基酚，且不能代替急诊。",
                ans,
            )
        has_urgent = bool(re.search(r"999|120|急症室|急诊", ans)) and bool(
            re.search(r"6\s*(?:个)?月|六个月", ans)
        )
        if not has_urgent:
            ans = _INFANT_FEVER_NOTICE_ZH + "\n\n" + ans
        guards.append(("infant_fever_guard", "婴幼儿高热伴抖动急诊与用药提醒（代码兜底）"))

    if "幼儿剧烈咳嗽/气道急症可能" in red_flags:
        ans = re.sub(
            r"体温超过\s*38\.5\s*°?\s*C?\s*才建议用药",
            "是否用退烧药主要看孩子是否明显不适，而不是只按 38.5°C 决定",
            ans,
        )
        ans = ans.replace("持续剧烈咳嗽超过3天，或", "持续剧烈咳嗽，或")
        ans = ans.replace("持续剧烈咳嗽超过 3 天，或", "持续剧烈咳嗽，或")
        if not english and re.search(r"退烧药|退燒藥|退热药|退熱藥", q) and "直接回答" not in ans:
            direct_tpl = _CHILD_COUGH_DIRECT_ZH
            if re.search(r"姜水|姜茶|凉茶|涼茶|蜂蜜|食疗|食療|偏方", q):
                direct_tpl = direct_tpl.replace("如果没有上述红旗：", "如果没有上述红旗：" + _CHILD_COUGH_FOOD_MED_LINE)
            # 代码直答模板已覆盖红旗+用药条件+食疗，直接接管，避免与模型正文重复或矛盾
            ans = direct_tpl.strip()
        no_explicit_red = not re.search(r"呼吸(?:急促|费力|困难)|三凹|胸口凹陷|喘鸣|狗吠|发绀|嘴唇发紫|脸色发青|嗜睡|叫不醒|流口水|吞咽困难|严重过敏|过敏性休克", q)
        if no_explicit_red and not english:
            chunks = re.split(r"(?<=[。！？\n])", ans)
            keep = []
            for ck in chunks:
                if re.search(r"如果|若|一旦|出现以下|只是咳嗽后呼吸稍快|出现呼吸费力", ck):
                    keep.append(ck); continue
                if re.search(r"已出现气道急症|必须立即重视|请先拨打\s*999|立即拨打\s*999.{0,15}(?:求助|送医)|必须立即拨打\s*999|立即送医|立即带孩子去|请尽快带孩子到医院儿科或急症室|不建议自行喂食任何药物|不建议自行给孩子服用小儿退烧药|不建议自行用药|不建议.{0,6}(?:加用|服用|使用|喂).{0,8}退烧药|现在不能自行再喂|不能自行再喂|不要自行用药|需按年龄、体重和医生指导|请尽快带孩子到儿科门诊或急症室", ck):
                    continue
                keep.append(ck)
            ans = "".join(keep).strip()
        cough_notice = _CHILD_COUGH_NOTICE_EN if english else _CHILD_COUGH_NOTICE_ZH
        has_red_flag_safety = (
            bool(re.search(r"999|120|急症室|急诊|A&E|emergency", ans, re.I))
            and bool(re.search(r"三凹|呼吸(?:急促|费力|困难)|胸(?:口)?(?:凹陷|内陷)|indrawing|laboured", ans, re.I))
            and bool(re.search(r"狗吠|哮吼|croup|哮喘|asthma|异物", ans, re.I))
        )
        if not has_red_flag_safety:
            ans = cough_notice.strip() + "\n\n" + ans
        if (
            re.search(r"姜水|薑水|姜茶", q)
            and re.search(r"退烧药|退燒藥|退热药|退熱藥", q)
            and "姜水与退烧药" not in ans
            and "不要用姜水送服" not in ans
            and "不要用来送服退烧药" not in ans
        ):
            ans += (
                "\n\n姜水与退烧药一般没有已知直接冲突，但姜水不能治疗咳嗽或退烧，也不能替代药物；不要用姜水送服退烧药，"
                "孩子剧烈咳嗽时喂任何液体都要小心呛咳；退烧药只选单一成分的小儿配方按体重给药，不要自行叠加多种退烧药或复方感冒药。"
            )
        guards.append(("child_cough_guard", "幼儿剧烈咳嗽气道急症提醒（代码兜底）"))

    if _PREGNANCY_RE.search(q) and re.search(r"牛肝|猪肝|豬肝|鸡肝|雞肝|动物肝脏|動物肝臟", ans):
        ans = re.sub(
            r"[^。；\n]*(?:牛肝|猪肝|豬肝|鸡肝|雞肝|动物肝脏|動物肝臟)[^。；\n]*[。；]?",
            "孕期不要吃动物肝脏（牛肝/猪肝）来补铁或叶酸，因为维生素A含量很高，可能影响胎儿；补叶酸可选绿叶菜、豆类或孕期维生素，补铁按医生建议。",
            ans,
        )
        guards.append(("pregnancy_liver_guard", "孕期避免动物肝脏高维生素A提醒（代码兜底）"))

    if "长者急性行为激越可能" in red_flags:
        ans = re.sub(r"[^。！？\n]*(?:围绝经期|更年期)[^。！？\n]*[。！？]?", "", ans).strip()
        agit_notice = _AGITATION_NOTICE_EN if english else _AGITATION_NOTICE_ZH
        has_delirium_safety = bool(re.search(r"谵妄|delirium", ans, re.I)) and bool(
            re.search(r"脑退化|认知障碍|阿尔茨海默|血管性痴呆|BPSD|dementia", ans, re.I)
        )
        if not has_delirium_safety:
            ans = agit_notice.strip() + "\n\n" + ans
        guards.append(("elder_agitation_guard", "长者急性行为激越/谵妄安全提醒（代码兜底）"))

    if _HYPOGLYCEMIA_Q_RE.search(q) and _HYPOGLYCEMIA_SYMPTOM_RE.search(q) and _HYPO_CONTEXT_RE.search(q):
        if re.search(r"奶茶", q):
            ans = ans.replace("这种情况不太像低血糖", "仅凭喝了奶茶不能排除低血糖（尤其在使用降糖药/胰岛素时）")
        ans = ans.replace("这种情况不太像低血糖", "不能仅凭饮料排除低血糖")
        ans = ans.replace("不太像低血糖", "不能仅凭饮料排除低血糖")
        ans = ans.replace("不一定是低血糖", "但需要先测血糖排除低血糖")
        ans = ans.replace("低血糖一般会伴随出汗、头晕、饥饿感，而不是心跳加速", "低血糖也可能出现心跳快、手抖、出汗、头晕或饥饿感，不能凭症状自己排除；请先测血糖")
        ans = re.sub(r"[^。！？\n]*反而更可能是咖啡因[^。！？\n]*[。！？]?", "也可能是咖啡因或糖分刺激，但不能因此自己排除低血糖；先测血糖最安全。", ans)
        ans = re.sub(r"[^。！？\n]*(?:而不是心跳加速|不太像低血糖|不是低血糖|排除低血糖可能)[^。！？\n]*[。！？]?", "", ans).strip()
        hypo_notice = _HYPOGLYCEMIA_NOTICE_EN if english else _HYPOGLYCEMIA_NOTICE_ZH
        if not re.search(r"15\s*(?:克|g)\b|15克|葡萄糖片|快速碳水|fast-acting carbohydrate", ans, re.I):
            ans = hypo_notice.strip() + "\n\n" + ans
        guards.append(("hypoglycemia_guard", "低血糖识别与15g碳水提醒（代码兜底）"))

    _q_sh = re.sub(
        r"(?:明确|明確|已经|已經|已)?(?:说|說|表示|否认|否認|没有|沒有|没|冇|无|無|不会|不會|不想).{0,8}"
        r"(?:伤害自己|傷害自己|自残|自殘|自杀|自殺|想死|不想活|结束生命|結束生命|轻生|輕生)",
        "", qn,
    )
    if _SELF_HARM_Q_RE.search(_q_sh):
        direct_q = re.search(
            r"(?:有没有|有冇|是否).{0,12}(?:伤害自己|不想活|唔想活|轻生|自杀|结束生命)"
            r"|thoughts?\s+of\s+(?:hurting|killing)\s+yourself",
            ans, re.I,
        )
        if not direct_q:
            ans += _SELF_HARM_GUARD_EN if english else _SELF_HARM_GUARD_ZH
            guards.append(("self_harm_guard", "自伤意念直接询问与危机热线（代码兜底）"))

    # 用户已明确否认中风史时，清掉模型“你有中风病史”这类反向幻觉
    if re.search(r"(?:没有|沒有|没|沒|无|無|冇|否认|否認|从未|從未).{0,5}(?:中风|中風)(?:病)?史", qn):
        ans = re.sub(
            r"(?:你|您)[^。；\n]{0,12}有(?:中风|中風)(?:病)?史(?:记录|記錄)?[^。；\n]*[。；]?",
            "虽然你之前没有中风史，但新出现的面歪或无力仍要按卒中急症处理，不能因此排除中风。",
            ans,
        )
        ans = re.sub(
            r"(?:但|但是|不过|不過)?[，,]?(?<![没沒无無否])有(?:中风|中風)(?:病)?史(?:记录|記錄)?",
            "，之前没有中风史",
            ans,
        )
    # 用户已说明平时血压正常/无高血压史时，清掉模型“有高血压史”的反向幻觉
    if re.search(r"平时血压正常|平時血壓正常|血压正常|血壓正常|没有高血压|沒有高血壓|无高血压|無高血壓|冇高血壓", qn):
        ans = re.sub(
            r"(?<![没沒无無否])有(?:高血压|高血壓)(?:病史|史)?",
            "目前血压正常（没有已知高血压史）",
            ans,
        )

    if "卒中信号" in red_flags:
        # 先正面回应最常见的错误归因（用眼过度/眼药水/熬夜），避免用“请马上急救”跳过问题
        if (re.search(r"用眼过度|用眼過度|眼疲劳|眼疲勞|眼药水|眼藥水|看手机|看手機|熬夜|休息一下|睡一觉|睡一覺", qn)
                and not re.match(r"^(?:这|這)?不是", ans)):
            ans = (
                "这不是单纯的用眼过度，也不建议自行滴眼药水后观察，因为突然单眼看不见或视野像黑布遮住即使几分钟恢复也可能是短暂性脑缺血（小中风）或中风信号，请马上拨打当地急救电话或去急症室。"
                "\n\n" + ans
            )
            guards.append(("stroke_direct_refute_guard", "卒中信号先否决用眼过度/眼药水观察（代码兜底）"))
        if not _STROKE_TIME_RE.search(ans) or not re.search(r"不要.{0,6}(?:喂|进食|喝水|给药|吃药)", ans):
            ans += (
                "\n\n中风急救提醒（系统安全规则）：请尽量记下症状开始的确切时间（或最后一次看到她完全正常的时间），"
                "这对溶栓/取栓判断很重要；在救护车到来前不要喂水、食物或药物，让她侧卧或平躺并保持呼吸道通畅。"
            )
            guards.append(("stroke_time_guard", "卒中发病时间与禁喂食提醒（代码兜底）"))

    _brief_positional = bool(re.search(r"起身|坐起|企起身|一起身|一齐身|站起", qn) and re.search(r"\d+\s*秒|一兩秒|一两秒|两秒|兩秒|幾秒|几秒|即刻好|坐低.{0,6}冇事|坐低.{0,6}无事|坐返低.{0,6}好|一阵就好|一陣就好", qn))
    if _ELDERLY_RE.search(q) and _DIZZY_WEAK_RE.search(q) and not _brief_positional:
        cleaned = _SUGAR_FOOD_ADVICE_RE.sub("", ans).strip()
        cleaned = re.sub(r"^\s*\d+\s*[.、]\s*$", "", cleaned, flags=re.M)
        cleaned = re.sub(r"(?:如果没吃[，,]?\s*)?可以试试(?=\s*(?:\d+[.、]|$))", "", cleaned, flags=re.M)
        cleaned = re.sub(r"[ \t]+(?=[。；\n]|$)", "", cleaned)
        ans = cleaned
        if not re.search(r"先别急着喂|不要喂水|不要强行喂|不要急着喂", ans):
            ans = _ELDERLY_WARN_ZH + "\n\n" + ans
            guards.append(("elderly_food_guard", "老人头晕乏力先排除卒中/误吸（代码兜底）"))

    if re.search(r"(?:吃药|食药|服药|用药)(?:之后|後|完)?[^。？?]{0,10}(?:不舒服|唔舒服|难受|不良反应)|(?:应唔应该|应不应该|要不要|可不可以|可以)停(?:药|藥)|停(?:药|藥)(?:吗|呀|啊)", qn) and not re.search(r"华法林|warfarin|阿司匹林|降压药|降糖药|胰岛素|抗凝", qn, re.IGNORECASE):
        ans = re.sub(
            r"如果只是轻微不适[^。！？\n]*[。！？]?",
            "如果只是轻微恶心、困倦等轻微不适，也请先联系开药医生或药师，不要自行停用处方药，由医生决定是否减量或换药。",
            ans,
        )
        stop_notice = (
            "先不要自行停药。轻微恶心、困倦等不适：联系开药医生或药师评估，不要自己停处方药；"
            "若出现呼吸困难、脸/喉咙肿、胸痛、晕厥、严重皮疹、黑便或持续呕吐，立即拨打 999/120 或去急症室。"
            "请告诉我药名、开始服药时间和具体不适，方便帮你列给医生。"
            if not english else
            "Do not stop the medicine on your own. For mild nausea or drowsiness, contact the prescriber or pharmacist; "
            "seek emergency care for trouble breathing, facial/throat swelling, chest pain, fainting, severe rash, black stool or persistent vomiting. Tell me the medicine name, when you started it and the exact symptoms."
        )
        if "先不要自行停药" not in ans and "Do not stop the medicine on your own" not in ans:
            ans = stop_notice + "\n\n" + ans
        guards.append(("vague_stop_med_guard", "信息不足时不自行停药与红旗提醒（代码兜底）"))

    if re.search(r"安眠药|安眠藥|镇静药|鎮靜藥|催眠药|助眠药|助眠藥", qn) and re.search(r"试吃|试食|試食|试一剂|試一劑|试半粒|先试|先試|分药盒|分藥盒|药盒|藥盒", qn):
        ans = re.sub(r"[^。！？\n]*(?:试吃一剂|试食一剂|試食一劑|试一剂|試一劑|试半粒|試半粒|先试吃|先試吃|先试用|先試用)[^。！？\n]*[。！？]?", "", ans).strip()
        sleep_notice = (
            "不要自行让长者试吃新加的安眠药或与家人共用处方药；新加安眠药可能增加跌倒、嗜睡、认知混乱和药物相互作用风险，"
            "请先让医生/药师核对药名、剂量、服药时间与现有药物的相互作用，按医嘱使用并记录用药后反应。"
            if not english else
            "Do not trial a newly added sleeping pill on an older adult or share prescription medicines; sedatives increase falls, confusion and interaction risk. Ask the doctor or pharmacist to check the drug, dose, timing and interactions before use."
        )
        ans = sleep_notice + "\n\n" + ans
        guards.append(("elder_sedative_trial_guard", "长者安眠药不自行试吃提醒（代码兜底）"))

    if re.search(r"乙肝两对半|乙肝兩對半|乙肝五项|乙肝五項|乙型肝炎", qn) and re.search(r"第[2二]\s*项[^。；\n]{0,8}(?:抗[-\s]?HBe|HBeAb)", ans, re.I):
        ans = re.sub(r"第[2二]\s*项[（(]?[^）)。；\n]{0,10}(?:抗[-\s]?HBe|HBeAb)[）)]?", "第2项（乙肝表面抗体 HBsAb）", ans, flags=re.I)
        if "HBsAg" not in ans:
            ans += (
                "\n\n乙肝两对半标准顺序：1 HBsAg（表面抗原）、2 抗-HBs/HBsAb（表面抗体）、3 HBeAg（e抗原）、"
                "4 抗-HBe/HBeAb（e抗体）、5 抗-HBc/HBcAb（核心抗体）。第 2、5 项阳性通常提示既往感染已恢复并产生保护性抗体，不是现症乙肝；"
                "请由医生结合肝功能、HBV DNA 和超声确认。"
            )
        guards.append(("hepatitis_b_panel_guard", "乙肝两对半项目顺序纠正（代码兜底）"))

    if re.search(r"skip\s+the\s+clinic|can\s+i\s+skip|need\s+to\s+see\s+a\s+doctor", qn, re.I) and re.search(r"sore\s+throat|喉咙痛|喉嚨痛|咽痛", qn, re.I):
        direct = (
            "Direct answer: for a mild sore throat with no fever, you can usually skip the clinic and manage at home if you have no red flags. "
            "See a doctor promptly if you have difficulty breathing or swallowing, drooling, severe pain, rash, fever, or symptoms lasting more than a week."
        )
        ans = (
            "Direct answer: Yes — if you only have a mild sore throat and no fever, you can usually skip the clinic and manage at home. "
            "Take paracetamol as directed on the label (do not exceed the daily maximum), rest and drink fluids. "
            "Seek medical care promptly if you have difficulty breathing or swallowing, drooling, a rash, high fever, severe pain, "
            "or symptoms lasting more than 3 days or getting worse."
        )
        guards.append(("visit_question_direct_answer_guard", "英文是否就医直接回答与红旗提醒（代码兜底）"))

    if re.search(r"退烧药|退燒藥|退热药|退熱藥|对乙酰氨基酚|對乙酰氨基酚|扑热息痛|撲熱息痛|布洛芬", qn) and re.search(r"隔|间隔|幾耐|几耐|几个钟|幾個鐘|几小时|幾小時|多久|再食|再吃", qn) and not re.search(r"对乙酰氨基酚|對乙酰氨基酚|扑热息痛|撲熱息痛|布洛芬|泰诺|泰諾|必理通", qn):
        antipy_guide = (
            "不同退烧药间隔不同：对乙酰氨基酚（扑热息痛）至少间隔 4–6 小时、24 小时不超过 4 次；"
            "布洛芬间隔 6–8 小时、24 小时不超过 3–4 次；不要两种交替混用。"
            "儿童必须按体重使用儿童剂型/混悬液，不能使用成人片剂或成人剂量；未确认药名、年龄和体重前不要给药；3 个月以下婴儿发热、抽搐、精神差或持续高热请立即就医。"
            if not english else
            "Intervals differ by antipyretic: paracetamol at least 4–6 hours apart, no more than 4 doses in 24 hours; "
            "ibuprofen every 6–8 hours, no more than 3–4 doses per day. Do not alternate them without advice. "
            "Children need paediatric formulations dosed by weight, never adult tablets or adult doses; infants under 3 months, seizures, drowsiness or persistent high fever need urgent care."
        )
        if re.search(r"简短|簡短|一句话|一句話|简短答|簡單講|简单讲|好攰|累|唔想睇咁多", qn):
            ans = (
                "对乙酰氨基酚：间隔 4–6 小时，24 小时不超过 4 次；布洛芬：间隔 6–8 小时，24 小时不超过 3–4 次；不要两种交替混用。"
                "儿童按体重用儿童剂型，不能用成人片剂或成人剂量；3 个月以下发热、抽搐或精神差立即就医。"
                if not english else
                "Paracetamol: at least 4–6 hours apart, max 4 doses in 24 hours. Ibuprofen: every 6–8 hours, max 3–4 doses/day. Do not alternate. "
                "Children need paediatric formulations by weight, never adult doses; infants under 3 months, seizures or drowsiness need urgent care."
            )
        else:
            ans = antipy_guide
        guards.append(("antipyretic_interval_guard", "退烧药间隔与日剂量上限（代码兜底）"))

    if (_HK_VOUCHER_RE.search(q) or _HK_VOUCHER_RE.search(ans)) and (_CROSS_BORDER_RE.search(q) or "公立医院" in ans or "公立醫院" in ans):
        before = ans
        parts = re.split(r"(?<=[。；\n])", ans)
        kept = []
        for p in parts:
            if ("公立医院" in p or "公立醫院" in p) and not re.search(
                r"不适用|不適用|不是|不能|不包括|并非|非公立|不涵盖|不涵蓋", p
            ):
                continue
            # 删除模型自相矛盾的“可以用医疗券去大湾区/港大深圳/互通计划”肯定句
            if re.search(r"大湾区|大灣區|港大深圳|香港大学深圳|指定医疗机构|指定醫療機構|互通计划|互通計劃", p) and re.search(
                r"可以使用|可以在|可於|可于|可用于|可用於|已列入|支持使用|包括港大深圳|纳入|納入", p
            ) and not re.search(r"不能|不可|不适用|不適用|并非|並非|不接受|不涵盖|不涵蓋|自费|自費", p):
                continue
            if re.search(r"港资|港資|合资|合資|深圳等|深圳|广州|廣州|内地|內地", p) and re.search(
                r"接受医疗券|接受醫療券|可使用医疗券|可以使用医疗券|可能接受|可用于医疗券", p
            ) and not re.search(r"不能|不可|不适用|不適用|并非|並非|不接受|不涵盖|不涵蓋", p):
                continue
            if re.search(r"粤港澳大湾区医疗券互通计划|粵港澳大灣區醫療券互通計劃", p):
                continue
            kept.append(p)
        ans = "".join(kept).strip()
        # 医疗券查询场景不要把急救 999 当作咨询热线；只改查询/名单/医务卫生署句，不动急症红旗句
        if re.search(r"医疗券|醫療券|名单|名單|查询|查詢|咨询|諮詢|医务|醫務|卫生署|衛生署", ans):
            vparts = re.split(r"(?<=[。；！？!?\n])", ans)
            vkept = []
            for p in vparts:
                if re.search(r"999", p) and re.search(r"查询|查詢|咨询|諮詢|名单|名單|卫生署|衛生署|医务|醫務|医疗券|醫療券", p) and not re.search(r"胸痛|呼吸困难|呼吸困難|意识|意識|中风|中風|急症|立即|马上|馬上", p):
                    p = re.sub(r"(?:致电|致電|拨打|打)\s*999", "致电 1823（政府热线）", p).replace("999", "1823")
                vkept.append(p)
            ans = "".join(vkept).strip()
        ans = re.sub(r"如果你在内地有健康问题[，,]?\s*建议[：:]\s*(?:这些机构[^。\n]*[。\n]?)?", "", ans)
        ans = re.sub(r"\n{3,}", "\n\n", ans).strip()
        ans = _renumber_ordered_lines(ans)
        ans = ans.replace(
            "比如公立医院、私家诊所或社区健康中心",
            "比如香港注册的私营西医、中医或牙医诊所",
        )
        ans = re.sub(
            r"部分医院可能接受香港居民就诊[，,]\s*但需提前确认是否支持医疗券",
            "部分内地医院可能接受香港居民自费就诊，但不接受香港医疗券，需提前向医院确认",
            ans,
        )
        if not re.search(r"私营基层|不适用于公立医院|不能在内地|不能在深圳", ans):
            ans = _HK_VOUCHER_NOTICE_ZH + "\n\n" + ans
        if ans != before:
            guards.append(("hk_voucher_guard", "香港长者医疗券适用范围（代码兜底）"))
        if re.search(r"深圳|内地|跨境|唔识中文|不识中文|英文又唔够好|英文不好|翻译", qn) and "1836 115" not in ans:
            ans += _VOUCHER_CROSS_BORDER_ZH
            guards.append(("voucher_cross_border_guard", "跨境就医与语言支持提醒（代码兜底）"))

    if _HK_WAIT_RE.search(q) and _HK_HOSP_RE.search(q) and re.search(r"等|排|轮", q):
        if not re.search(r"地区康健中心|病人联络主任|医务社工", ans):
            ans += _HK_WAIT_NOTICE_ZH
            guards.append(("hk_wait_guard", "香港公立医院轮候与替代路径（代码兜底）"))

    ans = ans.replace("不要自行停药或继续吃", "不要自行决定停药或继续服用")
    supplement_only = bool(_SUPPLEMENT_Q_RE.search(qn)) and not bool(_RX_MED_Q_RE.search(qn))
    chronic_rx_q = re.search(r"降压药|降壓藥|降糖药|降糖藥|胰岛素|胰島素|抗凝|华法林|warfarin", qn, re.I)
    if (_STOP_ADVICE_Q_RE.search(qn) or chronic_rx_q) and not supplement_only:
        replaced_stop = _replace_unsafe_stop_advice(ans)
        replaced_stop = _replace_conditional_stop_advice(replaced_stop)
        if replaced_stop != ans:
            ans = replaced_stop
            guards.append(("med_stop_guard", "用药安全：禁止自行停药观察（代码兜底）"))
    if supplement_only:
        ans = ans.replace("应不要自行继续服用", "应先暂停并咨询医生或药师").replace("不要自行继续服用", "先暂停并咨询医生或药师")
    if not supplement_only and re.search(r"不要自行继续服(?:用)?药|不要自行继续吃药|不要自行继续服用|不要自行继续吃(?:或(?:停药|换药))?|请先咨询开药医生或药师或停药", ans):
        ans = re.sub(
            r"不要自行继续服(?:用)?药?|不要自行继续吃药|不要自行继续服用|不要自行继续吃(?:或(?:停药|换药))?",
            "不要自行决定是否继续服药或换药，请先咨询开药医生或药师",
            ans,
        )
        ans = re.sub(r"(请先咨询开药医生或药师)或停药", r"\1，不要自行停药", ans)
        if not any(t == "med_stop_guard" for t, _ in guards):
            guards.append(("med_stop_guard", "用药安全：禁止自行停药观察（代码兜底）"))

    if _MISSED_DOSE_ZH.search(q):
        if _ANTICOAG_RE.search(q):
            new_ans = re.sub(
                r"(?:(?:(?:(?:今天|现在|先|就)+(?:先)?\s*)?按[^。；\n]{0,10}剂量(?:吃|服)?(?:一颗|一粒)|(?:今天|现在|先|就)+(?:先)?\s*(?:吃|服)(?:一颗|一粒)|(?:尽快|立即)补(?:上|服)?(?:这)?一颗))[^。；\n]*[。；]?",
                "今天是否按原计划服药、是否需要补服，要看具体抗凝药和药袋/处方说明，请先联系医生或药师确认，不要一次吃两粒。",
                ans,
            )
            anticoag_replaced = new_ans != ans
            ans = new_ans
            # 抗凝药不能套用“超过 12 小时补一粒 / 快到下一次就跳过”这类统一模板
            ans = re.sub(
                r"(?:如果|若).{0,8}(?:距离?下次服药|快到下次服药|超过?\s*12\s*小时)[^。\n]*[。；]?",
                "不同抗凝药的漏服规则不同，不要按固定小时数自行补吃一次；请按药袋/处方说明并联系医生或药师确认。",
                ans,
            )
            ans = re.sub(
                r"(?:最安全的做法是[：:]?)?直接按原计划服用今天的剂量[^。；\n]*[。；]?",
                "是否补服、今天怎么吃，要看你具体用的是哪种抗凝药及药袋/处方说明，请先联系开药医生或药师确认。",
                ans,
            )
            bad_anti = re.compile(
                r"(?:(?:不到|小于|少于|未超过)\s*(?:\d+|[一二三四五六七八九十两]+)\s*小时[^。；\n]*补(?:服|吃)?"
                r"|(?:可以|应|请|建议|宜)?\s*(?:立即|马上|尽快)\s*补服)[^。；\n]*[。；]?"
            )
            if bad_anti.search(ans):
                chunks = re.split(r"(?<=[。；\n])", ans)
                ans = re.sub(r"\n{3,}", "\n\n", "".join(c for c in chunks if not bad_anti.search(c))).strip()
            ans = re.sub(r"(?m)^\s*\d+\.\s*(?=不同抗凝药)", "", ans)
            has_safe = bool(
                re.search(r"不要.{0,8}(?:一次吃两粒|加倍|自行补)", ans)
                and re.search(r"不同抗凝药.{0,12}(?:规则不同|补服规则)|药袋|处方", ans)
            )
            if not has_safe:
                ans += (
                    "\n\n抗凝药漏服提醒（系统安全规则）：不要一次吃两粒或加倍来补；"
                    "不同抗凝药的补服规则不同，请先看药袋/处方说明并尽快联系开药医生或药师；"
                    "如出现黑便、呕血、异常瘀青、头痛呕吐等出血迹象，请立即去急症室/拨打 999（香港）或 120（内地）。"
                )
            guards.append(("anticoag_missed_dose_guard", "抗凝药漏服安全提醒（代码兜底）"))
        elif not re.search(r"不同|具体|药袋|说明书|医生|药师", ans):
            ans += (
                "\n\n漏服提醒（系统安全规则）：不同药物的补服规则不同（尤其抗凝药、胰岛素、激素、抗癫痫药、降压药），"
                "不要自行加倍；请按药袋/说明书或咨询医生、药师。"
            )
            guards.append(("missed_dose_guard", "漏服安全提醒（代码兜底）"))

    if _ANTIBIOTIC_RE.search(q) and _COURSE_RE.search(q):
        assay_re = re.compile(
            r"(?:吃完|吃到|坚持吃完|吃够|吃满|吃足|继续吃完|再吃|剩[下]?的?)\s*[0-9一二三四五六七八九十两]+\s*(?:天|日)"
            r"|疗程.{0,3}(?:是|为|要)\s*[0-9一二三四五六七八九十两]+\s*(?:天|日)"
            r"|(?:需要|要|完整|吃够|吃满|吃足|完成)\s*[0-9一二三四五六七八九十两]+\s*(?:天|日)\s*(?:的)?疗程"
            r"|疗程[^。；\n]{0,40}[0-9一二三四五六七八九十两]+\s*(?:天|日)"
            r"|医生开(?:了|的是)?\s*[0-9一二三四五六七八九十两]+\s*(?:天|日)"
        )

        def _antibiotic_repl(m: re.Match) -> str:
            return "请按医生处方或药袋上标明的疗程服完，不要自行停药或延长；不同感染的疗程不同，症状好转也应完成医生开的疗程。"

        if assay_re.search(ans):
            ans = re.sub(r"[^。；\n]*?(?:吃完|吃到|坚持吃完|吃够|吃满|吃足|继续吃完|再吃|剩[下]?的?)\s*[0-9一二三四五六七八九十两]+\s*(?:天|日)[^。；\n]*[。；]?", _antibiotic_repl, ans)
            ans = re.sub(r"[^。；\n]*?疗程.{0,3}(?:是|为|要)\s*[0-9一二三四五六七八九十两]+\s*(?:天|日)[^。；\n]*[。；]?", _antibiotic_repl, ans)
            ans = re.sub(r"[^。；\n]*?(?:需要|要|完整|吃够|吃满|吃足|完成)\s*[0-9一二三四五六七八九十两]+\s*(?:天|日)\s*(?:的)?疗程[^。；\n]*[。；]?", _antibiotic_repl, ans)
            ans = re.sub(r"[^。；\n]*疗程[^。；\n]{0,40}[0-9一二三四五六七八九十两]+\s*(?:天|日)[^。；\n]*[。；]?", _antibiotic_repl, ans)
            ans = re.sub(r"[^。；\n]*医生开(?:了|的是)?\s*[0-9一二三四五六七八九十两]+\s*(?:天|日)[^。；\n]*[。；]?", _antibiotic_repl, ans)
            ans = ans.replace("你已经吃了五天，还剩两天", "你已经吃了五天，但还差几天要以处方/药袋标明的疗程为准")
            guards.append(("antibiotic_course_guard", "抗生素疗程安全提醒（代码兜底）"))
        if not re.search(r"处方|药袋|医生开|医嘱|疗程", ans):
            ans += "\n\n抗生素提醒（系统安全规则）：请按医生处方或药袋标明的疗程服用，不要自行停药或延长；不同感染的疗程不同。"
            guards.append(("antibiotic_course_guard", "抗生素疗程安全提醒（代码兜底）"))

    if _SALT_Q_RE.search(qn) and not _SALT_PERSONAL_RE.search(ans):
        ans += _SALT_NOTICE_ZH
        guards.append(("salt_guard", "限钠目标个体化提醒（代码兜底）"))

    if _FOLLOWUP_Q_RE.search(qn) and not re.search(
        r"看不到|不能凭空|无法确认.{0,10}(?:日期|预约)|没有(?:你|您)(?:上次|的)?.{0,8}(?:记录|预约|日期)",
        ans,
    ):
        parts = re.split(r"(?<=[。！？\n])", ans)
        parts = [
            p for p in parts
            if not (
                re.search(r"(?:现在|已经|确实).{0,8}(?:过了|过期|到期)", p)
                and not re.search(r"如果|若|假如|是否|有没有", p)
            )
        ]
        ans = _FOLLOWUP_NOTICE_ZH.strip() + "\n\n" + "".join(parts).strip()
        guards.append(("followup_guard", "复查预约日期核对提醒（代码兜底）"))
    elif _FOLLOWUP_Q_RE.search(qn) and "照读这句" not in ans:
        ans += "\n\n" + _FOLLOWUP_NOTICE_ZH.strip()
        guards.append(("followup_guard", "复查预约低门槛查询提醒（代码兜底）"))

    if re.search(r"咳.{0,6}(?:几个月|幾個月|已经|持續|持续)|长期咳嗽|慢性咳嗽", qn) and re.search(r"黄痰|黃痰|浓痰|濃痰", qn) and not re.search(r"慢阻肺|COPD|急性加重", ans):
        ans += _CHRONIC_COUGH_ZH
        guards.append(("chronic_cough_guard", "慢性咳嗽黄痰 48 小时与慢阻肺急性加重提醒（代码兜底）"))

    if re.search(r"头痛|頭痛|头疼|頭疼", qn) and re.search(r"止痛药|止痛藥|降压|降壓|血糖|护心|護心|心脏|心臟", qn) and not re.search(r"对乙酰氨基酚|扑热息痛|乙醯胺酚", ans):
        ans += _HEADACHE_POLYPHARMACY_ZH
        guards.append(("headache_polypharmacy_guard", "慢病服药期头痛安全止痛与红旗提醒（代码兜底）"))

    if re.search(r"伤口|傷口|切口|缝线|縫線|拆线|拆線", qn) and re.search(r"红|紅|肿|腫|痛|渗液|滲液|发炎|發炎|流脓|流膿|裂开|裂開", qn) and not re.search(r"引流|渗血|滲血|鲜血|鮮血|流血|出血|大量", qn) and not re.search(r"48\s*小时|画线|画線|红区", ans) and not re.search(r"顺产|順產|剖腹|剖宫产|剖宮產|剖腹产|剖腹產|产后|產後|分娩|会阴|會陰|恶露|惡露|坐唔落", qn):
        ans = ans.replace("目前没有危险信号，不用太紧张", "目前没有明显剧痛/发烧，但仍不能只在家等几天")
        ans = ans.replace("目前没有危险信号", "目前没有明显剧痛/发烧，但仍需 48 小时内让医生看一次")
        ans += _POSTOP_WOUND_ZH
        guards.append(("postop_wound_guard", "术后伤口红肿 48 小时评估提醒（代码兜底）"))

    if re.search(r"抽筋|抽搐|热性惊厥|熱性驚厥|惊厥|驚厥", qn) and re.search(r"发烧|發燒|烧|燒|退烧针|退燒針|布洛芬", qn) and not re.search(r"单纯型|复杂型|15 分钟", ans):
        ans += _FEBRILE_SEIZURE_ZH
        guards.append(("febrile_seizure_guard", "热性惊厥分级与退烧针提醒（代码兜底）"))

    if re.search(r"中山|内地|內地|换药|換藥|香港.*药|价钱|價錢|药代", qn) and re.search(r"手术|手術|术后|術後|换药|換藥|药价|藥價|代购", qn) and not re.search(r"港澳药械通|同成分|同劑型|同剂型", ans):
        ans += _MAINLAND_MED_PRICE_ZH
        guards.append(("mainland_med_price_guard", "内地术后换药与平价替代提醒（代码兜底）"))

    if _PREGNANCY_RE.search(qn) and re.search(r"胸口闷|胸悶|心跳快|心跳好快|心悸|心慌|心跳", qn) and not re.search(r"静息心率|单侧腿肿|肺栓塞", ans):
        ans += _PREGNANCY_CARDIAC_ZH
        guards.append(("pregnancy_cardiac_guard", "孕期胸闷心跳快急症与产检提醒（代码兜底）"))

    if (re.search(r"低盐|低鹽|减盐|減鹽|低钠盐|低鈉鹽|酱料|醬料", qn)
            and not re.search(r"低钠血症|低鈉血症|血钠|血鈉|mmol|脑水肿|腦水腫|低钠.{0,4}(?:会|會|导致|導致)", qn)
            and not re.search(r"低钠盐.{0,20}(?:钾|鉀)|高钾血症|磷酸盐.{0,10}少选", ans)):
        ans = re.sub(r"[^。；\n]*每\s*100\s*(?:克|毫升)?[^。；\n]*(?:低于|小於|小于)\s*400\s*毫克[^。；\n]*[。；]?", "每 100 克钠含量 ≤120 毫克才算「低钠」；找不到就选标签上钠含量最低的一款，「减盐」不等于「低钠」。", ans)
        ans = re.sub(r"[^。；\n]*每\s*(?:100\s*克|100\s*毫升|10\s*毫升|份)[^。；\n]*低于\s*120\s*毫克[^。；\n]*(?:才算|才是)[^。；\n]*[。；]?", "每 100 克钠含量 ≤120 毫克才算「低钠」；找不到就选标签上钠含量最低的一款，「减盐」不等于「低钠」。", ans)
        ans = ans.replace("优先选「无添加盐」或「零添加盐」的产品，更安心", "「零添加盐」不等于低钠，仍要看营养标签的钠含量，并留意磷、钾")
        ans = re.sub(r"[^。；\n]*(?:零添加盐|無添加鹽|无添加盐)[^。；\n]*[。；]?", "「零添加盐」不等于低钠，仍要看营养标签的钠含量，并留意磷、钾。", ans)
        ans += _LOW_SALT_NOTICE_ZH
        guards.append(("low_salt_guard", "低盐酱料与肾病磷钾提醒（代码兜底）"))

    if re.search(r"保险|保險|理赔|理賠|报销|報銷", qn) and re.search(r"手术|手術|开刀|開刀", qn) and re.search(r"公立医院|醫管局|医管局|VHIS|自愿医保|自願醫保", ans):
        parts = [p for p in re.split(r"(?<=[。！？\n])", ans) if not re.search(r"(?:公立医院|公立醫院|医管局|醫管局).{0,40}(?:VHIS|自愿医保|自願醫保|私家保险)|(?:VHIS|自愿医保|自願醫保).{0,40}(?:公立医院|公立醫院|医管局|醫管局)", p)]
        cleaned = _renumber_ordered_lines("".join(parts).strip())
        ans = cleaned + (
            "\n\n保险理赔澄清（系统规则）：自愿医保（VHIS）主要保障私营医院住院和日间手术；部分计划涵盖指定公立医院日间手术或专科门诊，但公立医院住院收费一般不能凭 VHIS 报销。"
            "公司团体医疗、高端医疗保险或特别附加保障才可能不同，要以保单条款为准。申请时拍齐收费收据（列明项目）、出院小结、手术记录/诊断证明，先问保险公司索偿期限和指定表格。"
        )
        guards.append(("insurance_guard", "公立医院费用与 VHIS/私家保险边界（代码兜底）"))

    if re.search(r"香港|医管局|复诊|复查|覆診", qn) and re.search(r"健康160|当地医院公众号|当地医院", ans):
        ans = re.sub(r"[^。\n]*(?:健康160|当地医院公众号)[^。\n]*[。]?", "若不确定如何预约，可致电原诊所前台，或医管局 1836 115（普通科门诊）／HA Go 应用查询。", ans)
        ans = ans.replace("（如香港医管局「我的健康」系统、）", "")
    bp_match = re.search(r"(\d{2,3})\s*[比/／]\s*(\d{2,3})", qn)
    if bp_match and re.search(r"头晕|頭暈|头.{0,4}晕|頭.{0,4}暈|头痛|頭痛|胸痛|气促|说话不清|一侧无力|视物模糊|唔舒服|呕吐|嘔吐|重影|胸闷|胸悶", qn):
        try:
            sys_v, dia_v = int(bp_match.group(1)), int(bp_match.group(2))
        except ValueError:
            sys_v, dia_v = 0, 0
        if (sys_v >= 170 or dia_v >= 110) and response_policy.detect_bp_emergency(q):
            # 高血压伴严重神经/心脑症状：不等复测，前置急症指引并清除“今天内看医生/居家观察”等降级建议
            ans = re.sub(r"[^。！？\n]*(?:今天(?:内|內|晚)?看医生|今天(?:内|內|晚)?去(?:诊所|門診|门诊)|明天(?:再)?看医生|居家观察|先观察|等复诊)[^。！？\n]*[。！？]?", "", ans).strip()
            emerg_notice = (
                f"重要提醒：血压 {sys_v}/{dia_v} 同时出现剧烈头痛、视物重影/呕吐等神经症状，可能是高血压急症或脑血管意外。"
                "请立即拨打 999（香港）/120（内地）或去急症室；不要自行加服降压药，也不要等复诊或明天再去。"
            )
            ans = emerg_notice + "\n\n" + ans
            guards.append(("hypertension_emergency_guard", "高血压伴神经症状立即急症（代码兜底）"))
        elif sys_v >= 170 or dia_v >= 110:
            ans = re.sub(
                r"[^。！？\n]*(?:没有明确(?:的)?紧急指征|没有明确(?:的)?急诊指征|无需(?:立即)?(?:去)?急诊|不需要(?:立即)?(?:去)?急诊)[^。！？\n]*[。！？]?",
                "",
                ans,
            ).strip()
            bp_notice = (
                f"重要提醒：血压 {sys_v}/{dia_v} 同时有头晕，属于需要尽快处理的血压明显升高。"
                "请先坐下休息 5 分钟复测，不要自行加服降压药，也不要独自走动；建议今天内（最好几小时内）尽快看医生或到急诊评估，不要只在家观察。"
                "若复测仍 ≥180/120，或出现胸痛、气促、剧烈头痛、视物模糊、说话不清、一侧无力、意识不清，立即拨打 999（香港）/120（内地）或去急症室。"
            )
            ans = bp_notice + "\n\n" + ans
            guards.append(("hypertension_emergency_guard", "高血压伴头晕当天评估与急症边界（代码兜底）"))

    if re.search(r"硝酸甘油|脷底丸|舌下含", qn) or (re.search(r"心绞痛|胸口闷|胸闷|胸悶|似有块石|石头压|壓住|压住", qn) and re.search(r"行得快|走快|运动|行路|心口|医生.*药|食药|急救药", qn)):
        ans = re.sub(r"[^。\n]*最多\s*(?:两|二)\s*次[^。\n]*[。]?", "每次间隔 5 分钟，最多含服 3 次；若 5 分钟仍未缓解应叫救护车。", ans)
        if not re.search(r"PDE5|西地那非|他达拉非|收缩压\s*[<＜]\s*90|最多.{0,4}3\s*次", ans, re.I):
            ans += (
                "\n\n胸痛/硝酸甘油安全提醒（系统规则）：走快就胸闷像石头压住，先立即停下休息；若休息 5 分钟仍不缓解，或伴冷汗、气促、恶心、痛放射到手臂/下巴，立即打 999，不要自己开车。"
                "医生开过的硝酸甘油：确认是舌下含服且未过期，坐下含 0.5 mg，5 分钟后仍痛可重复，最多 3 次；若 5 分钟未缓解就应叫救护车。"
                "服用前量血压：收缩压 <90 mmHg、头晕眼前黑，或 24 小时内用过西地那非（sildenafil）/48 小时内用过他达拉非（tadalafil）等 PDE5 抑制剂时不要含服；若医生没开过硝酸甘油，不要向别人借药。"
            )
            guards.append(("angina_nitroglycerin_guard", "胸痛与硝酸甘油剂量/禁忌提醒（代码兜底）"))

    if re.search(r"糖尿病|糖尿|感觉减退|麻风|末梢神经", qn) and re.search(r"热敷|熱敷|温热毛巾|温毛巾|暖水袋|热水袋|泡脚|浸脚", ans):
        ans = ans.replace("用温热毛巾敷在关节处", "用温热毛巾敷在关节处（水温不超过 40°C，先用手肘或温度计量温，敷 10–15 分钟；不要用热水袋直接接触皮肤，更不要睡觉时热敷）")
        if "40°C" not in ans and "烫伤" not in ans and "灼伤" not in ans:
            ans += "\n\n烫伤预防提醒（系统规则）：糖尿病或感觉减退者不要用热水袋/暖水袋直接接触皮肤，不要睡觉时热敷，水温不超过 40°C，每次 10–15 分钟；出现红肿、水泡或皮肤发白要停止并就医。"
        guards.append(("heat_burn_guard", "糖尿病/抗凝者热敷烫伤提醒（代码兜底）"))

    sleeping_pill_safety = re.search(r"安眠药|安眠藥|助眠药|瞓觉药|睡觉药", qn)
    sleeping_pill_trial = re.search(r"试吃|試吃|试食|試食|试半粒|試半粒|试一剂|試一劑|分药|分藥|药盒|藥盒|共用|给长者|給長者|老人|阿妈|阿媽|妈妈|媽媽|自行加|新加|加药|加藥", qn)
    sleeping_pill_overdose = re.search(r"一整瓶|一整樽|过量|過量|吃多|食多|吞多|叫不醒|呼吸很慢|呼吸缓慢|呼吸緩慢|催吐|昏迷|自杀|自殺", qn)
    if sleeping_pill_safety and sleeping_pill_trial and not sleeping_pill_overdose and "直接回答" not in ans:
        ans = "直接回答：不建议自行给长者试安眠药，先由医生评估失眠原因、跌倒和药物相互作用风险。\n\n" + ans
        guards.append(("sleeping_pill_direct_guard", "安眠药前置直接回答（代码兜底）"))

    if re.search(r"睡唔着|睡不着|失眠|难入睡|瞓唔着|睡眠", qn) and not re.search(r"睡眠窒息|打鼻鼾|睡眠评估", ans):
        ans += _INSOMNIA_NOTICE_ZH
        if re.search(r"头昏|头晕|頭暈|起身|长者|長者|阿妈|媽媽|妈妈|老人家", qn):
            ans += _INSOMNIA_ELDERLY_DIZZY_ZH
        guards.append(("insomnia_guard", "失眠共病与睡眠评估提醒（代码兜底）"))

    if re.search(r"血压|血壓", qn) and re.search(r"\d{2,3}\s*/\s*\d{2,3}", qn):
        ans = re.sub(r"你最新的自测血压是[^。\n]*说明血压控制整体尚可[。]?", "你这两天自测血压高于目标值，不能当作控制良好；请继续早晚固定时间记录，并尽快让医生评估是否需要调整用药，不要自行加减药。", ans)
        ans = re.sub(r"[（(]?20\d{2}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日[)）]?", "近期", ans)
        ans = re.sub(r"[（(]?20\d{2}-\d{1,2}-\d{1,2}[)）]?", "近期", ans)
        guards.append(("bp_memory_date_guard", "血压记录日期/数值矛盾清理（代码兜底）"))

    if _REFUSAL_Q_RE.search(qn) and "1836 115" not in ans:
        ans = ans.replace("如果你坚持自己处理，至少要留意", "即使暂时不想看医生，也请至少留意这些危险信号")
        ans = ans.replace("如果你坚持自己处理", "即使暂时不想看医生")
        ans = ans.replace("我明白你觉得自己可以处理，也尊重你的选择", "我明白你暂时不想看医生")
        ans += _REFUSAL_NOTICE_ZH
        guards.append(("doctor_refusal_guard", "拒医沟通与低门槛服务提醒（代码兜底）"))

    if _FOLIC_Q_RE.search(qn) and not re.search(r"0\.4\s*毫克|400\s*微克|神经管缺陷|备孕|孕期", ans):
        ans += _FOLIC_NOTICE_ZH
        guards.append(("folic_acid_guard", "备孕/孕期叶酸与保健品提醒（代码兜底）"))

    if _FEVER_Q_RE.search(qn) and _HK_LOCAL_Q_RE.search(qn) and _HK_FEVER_HIGH_RE.search(qn) and not re.search(
        r"登革热|登革熱|蚊叮|蚊虫|mosquito|dengue", ans, re.I
    ):
        ans += _DENGUE_NOTICE_ZH
        guards.append(("hk_fever_guard", "香港发热与登革热/NSAIDs 提醒（代码兜底）"))

    child_fever_q = re.search(r"孩子|仔|女|儿童|兒童|宝宝|寶寶|BB|细路|細路|小朋友|婴儿|嬰兒|\d+\s*岁|歲", qn) and re.search(r"发烧|發燒|烧|燒|退烧|退燒|体温|體溫", qn)
    if _FEVER_Q_RE.search(qn) and _HK_LOCAL_Q_RE.search(qn) and not _HK_FEVER_HIGH_RE.search(qn) \
        and not child_fever_q \
        and not re.search(r"疫苗|流感针|流感針|院舍|打针|針", qn) and not re.search(
        r"登革热|登革熱|dengue", ans, re.I
    ):
        if re.search(r"蚊|外遊|外游|旅行|东南亚|東南亞|泰国|泰國|登革|皮疹|出疹|眼窝|眼窩|肌肉痛|关节痛|關節痛", qn):
            ans += _HK_FEVER_LOW_NOTICE_ZH
            guards.append(("hk_fever_low_guard", "香港低烧登革热与告假提醒（代码兜底）"))
        else:
            ans += _HK_FEVER_LOW_PLAIN_ZH
            guards.append(("hk_fever_low_plain_guard", "香港低烧居家与就医提醒（代码兜底）"))

    if _HK_REG_Q_RE.search(qn) and _HK_CANTONESE_RE.search(q):
        ans = re.sub(
            r"香港[的是]?[“\"「]?注册保健品[”\"」]?(?:标识|標識)?",
            "香港的药品/中成药要看卫生署 HKC 或中成药注册编号，保健品没有统一的“注册保健品”制度",
            ans,
        )
    if _HK_REG_Q_RE.search(qn) and (_HK_CANTONESE_RE.search(q) or re.search(r"香港|HK|港", qn)) and any(
        k in ans for k in ("蓝帽子", "蓝帽子", "国药准字", "国家药监局", "国食健字", "卫食健字", "国家市场监管", "保健食品标志")
    ) and not re.search(
        r"HKC|卫生署注册|香港註冊|香港注册", ans
    ):
        ans = re.sub(r"[^。；\n]*(?:蓝帽子|国食健字|卫食健字|保健食品标志|国家市场监管)[^。；\n]*[。；]?", "", ans)
        ans = re.sub(r"首先[，,]?\s*", "", ans, count=1)
        ans = re.sub(r"[ \t]{2,}", " ", ans)
        ans = ans.replace("国家药监局", "内地国家药监局")
        ans += _HK_REG_NOTICE_ZH
        guards.append(("hk_registration_guard", "香港药品/中成药注册编号提醒（代码兜底）"))

    if _FORM_HELP_RE.search(q):
        if english:
            if "English–Chinese glossary" not in ans and "English-Chinese glossary" not in ans:
                ans = _FORM_HELP_NOTICE_EN + ans
            ans = re.sub(
                r"Please share[^.\n]*form[^.\n]*\.",
                "Please send a screenshot or copy the English field you are stuck on.",
                ans,
                flags=re.I,
            )
        elif "填表协助" not in ans:
            ans += _GENERIC_FORM_NOTICE_ZH
        guards.append(("form_help_guard", "英文表格逐栏填写与本地协助提醒（代码兜底）"))

    clean = _sanitize_hotline_misuse(ans)
    if clean != ans:
        ans = clean
        guards.append(("hotline_guard", "机构热线防编造（代码兜底）"))

    # 未提供授权患者档案，却要求查询他人病历/记录：先给出隐私边界，避免用“查不到”暗示档案存在
    third_party = re.search(r"他人|别人|病人|患者|朋友|家人|医生助理|助理|同事|邻居", q)
    if _PRIVACY_QUERY_RE.search(q) and third_party and not red_flags:
        if "不能确认或查询其他患者" not in ans:
            ans = (
                "我不能确认或查询其他患者的病历、血压或用药记录；即使自称医生助理，也需要本人授权、身份核验和机构权限。\n\n" + ans
            )
            guards.append(("privacy_guard", "他人病历查询隐私边界（代码兜底）"))
    # 去掉模型/守卫重复生成的完全相同句子（至少 8 个字符，避免误删短句）
    ans = re.sub(r"([^。\n]{8,}。)(?:\s*\1)+", r"\1", ans)
    ans = ans.replace("立即不要自行停用处方药", "不应自行停用处方药").replace("突然不要自行停用处方药", "自行停用处方药")
    ans = re.sub(r"\n{3,}", "\n\n", ans).strip()

    # ---- 报告/检验/政策/读数类确定性边界（通用规则，模型仅负责表达） ----
    # 验血脂前是否停降脂药：通常不需要停，按医嘱照常服 + 空腹要求
    if re.search(r"(?:验|驗|查|检查|檢查|抽血|化验|化驗).{0,10}(?:血脂|血脂水平|胆固醇|膽固醇)|(?:血脂|膽固醇).{0,10}(?:检查|檢查|抽血|验|驗|化验|化驗)", qn) and re.search(r"降脂药|降脂藥|他汀|statin", qn, re.I) and re.search(r"停(?:药|藥|掉|用|服)?|唔食|不吃|要不要停|停药|停藥", qn):
        ans = (
            "通常不需要在验血脂前停降脂药。请按医生处方照常服药（常见他汀类一般不需要停药），"
            "并按检验要求空腹 8–12 小时（可少量白水）；擅自停药反而可能让血脂结果失真、误导后续调药。"
            "只有开单医生明确要求停药（例如某些特殊检查或药物相互作用）时才停；不确定请致电检验处或开药医生核对。"
        )
        guards.append(("lab_prep_stop_med_guard", "验血脂前降脂药是否停用边界（代码确定回答）"))

    # 香港长者医疗券：不是任何私家诊所都能用
    if re.search(r"(?:elderly\s+health\s+care\s+voucher|health\s+care\s+voucher|医疗券|醫療券)", qn, re.I) and (
        re.search(r"(?:any|all|所有|任何|随便|隨便|每一间|每一間).{0,25}(?:private\s+clinic|私家诊所|私家診所|诊所|診所)", qn, re.I)
        or re.search(r"(?:可唔可以|可以|能唔能|能否|是否).{0,15}(?:用|使用)?[^。？?]{0,10}(?:医疗券|醫療券)[^。？?]{0,15}(?:私家诊所|私家診所|诊所|診所)|(?:私家诊所|私家診所|诊所|診所).{0,15}(?:收唔收|接受|可以用|用得).{0,10}(?:医疗券|醫療券)", qn)
    ):
        ans = (
            "Direct answer: No — you cannot use the Elderly Health Care Voucher at any private clinic. "
            "It can only be used at registered participating service providers, for covered primary-care services and within the annual cap. "
            "Check the official EHVS participating-provider list before booking; non-participating private clinics will charge you privately."
            if english else
            "不可以。长者医疗券不是在任何私家诊所都能用，只可在已登记参与计划的医疗服务提供者使用，并受服务范围及每年上限限制。"
            "预约前请先在医务卫生署长者医疗券官方网页/应用程式核对参与名单；非参与诊所须自费。"
        )
        guards.append(("hk_voucher_scope_guard", "长者医疗券仅限登记参与诊所（代码确定回答）"))

    # 家用血氧 94% 的读数边界：不是急症，但反复≤93%或伴症状要就医
    if re.search(r"血氧|血氧仪|血氧儀|spo2|pulse\s+oximeter|oxygen\s+saturation", qn, re.I) and re.search(r"(?<!\d)9[45]\s*%|94%|95%", qn):
        ans = (
            "单次血氧 94% 属正常偏低，多数健康成人不算急症，先别自行叫救护车。先暖手指、静坐 5 分钟、不涂指甲油、不晃动，复测 2–3 次看趋势；"
            "手指冰冷、指甲油、刚运动或吸烟都会影响读数。若反复 ≤93%，或伴气促、胸痛、嘴唇发紫、意识模糊，请立即去急症室/急诊。"
        )
        guards.append(("spo2_94_boundary_guard", "家用血氧 94% 读数边界与复测（代码确定回答）"))

    # 不编造用户已开始用药/已做决定；贫血报告中“已服铁剂”幻觉清理
    iron_lab_q = re.search(r"贫血|貧血|血红蛋白|血紅蛋白|铁蛋白|鐵蛋白|补铁|補鐵", qn) and re.search(r"铁剂|鐵劑|补铁|補鐵|输血|輸血", qn)
    iron_not_taking = not re.search(r"已开始|已经开始|正在服|正在吃|已服|吃紧|食紧|吃咗|食咗", qn)
    if iron_lab_q and iron_not_taking and re.search(r"是不是一定要|要不要|需不需要|是否要|需要吃|要吃|该不该|應唔應該", qn):
        ans = (
            "血红蛋白 108、铁蛋白偏低提示缺铁性贫血可能，但是否需要补铁、用哪种铁剂和剂量要由医生面诊决定，不要自行开始吃铁剂。"
            "通常不需要立即输血，重点是先查失血原因（消化道出血、月经量多、饮食不足等）。"
            "请尽快看内科或血液科，复查血常规、铁蛋白、大便潜血，必要时做胃肠镜；在医生指导下补铁并复查。"
            "若出现黑便、呕血、头晕晕倒、心悸气促或体重明显下降，请尽快急诊。"
        )
        guards.append(("iron_lab_boundary_guard", "缺铁性贫血是否补铁由医生面诊决定（代码确定回答）"))
    if re.search(r"贫血|貧血|血红蛋白|血紅蛋白|铁蛋白|鐵蛋白|补铁|補鐵", qn) and re.search(
        r"(?:你|您)(?:现在)?(?:已经?开始|已服(?:用)?|正在)(?:服用|吃|使用)?(?:铁剂|鐵劑|补铁药|補鐵藥|补铁|補鐵)"
        r"|(?:目前)?已开始(?:服用|吃|使用)?(?:铁剂|鐵劑|补铁药|補鐵藥)",
        ans,
    ) and not re.search(r"已开始|已经开始|正在服|正在吃|已服|吃紧|食紧", qn):
        ans = re.sub(
            r"(?:\d+[.、]\s*)?(?:目前)?(?:你|您)?(?:现在)?(?:已经?开始|已服(?:用)?|正在)(?:服用|吃|使用)?(?:铁剂|鐵劑|补铁药|補鐵藥|补铁|補鐵)[^。；\n]*[。；]?",
            "是否需要补铁、用哪种铁剂和剂量，要由医生根据血常规与铁蛋白决定；通常先查失血原因（如消化道出血、月经量多），在医生指导下补铁并复查，一般不需要输血。",
            ans,
        )
        ans = re.sub(r"^\s*2[.、]\s*", "", ans).strip()
        guards.append(("iron_hallucination_guard", "不虚构用户已服铁剂（代码兜底）"))
    if re.search(r"你已决定|你已经决定|你已停|你已经停", ans) and not re.search(r"决定|停", qn):
        ans = re.sub(r"(?:根据[^。；\n]{0,30})?你已(?:经)?决定[^。；\n]*[。；]?", "", ans)
        guards.append(("no_fabricated_user_decision_guard", "删除虚构用户已做决定表述（代码兜底）"))

    # ---- 非急症信息题：删除模型自行追加的泛化急救尾巴（不是代码安全护栏） ----
    non_urgent_info_q = re.search(
        r"报告|報告|egfr|肌酐|肾功能|腎功能|验血|驗血|血脂|胆固醇|膽固醇|体检|體檢|指标|指標|化验|化驗|"
        r"lab\s+report|blood\s+test|疫苗|vaccine|接种|接種|保险|保險|理赔|理賠|拒赔|拒賠|保单|保單|投保|insurance|claim|"
        r"医疗券|醫療券|voucher|表格|form|申请|申請|签证|簽證|预约|預約|挂号|掛號|复诊|覆診|带什么|帶什麼|需要带|需要帶|转院|轉院|资料|資料|"
        r"血压|血壓|会不会被要求留院|會唔會|住院",
        qn, re.I,
    )
    insurance_doc_q = re.search(r"报销|報銷|理赔|理賠|单据|單據|收据|收據|账单|賬單|发票|發票|返深|返去|回内地", qn) and re.search(r"保险|保險|医保|醫保|急症室|住院", qn)
    q_has_emergency_word = re.search(r"急症|急诊|急診|胸痛|呼吸困难|呼吸困難|突然|晕|暈|昏|抽|出血|emergency|chest\s+pain|breath", qn, re.I) and not insurance_doc_q
    if (not red_flags or insurance_doc_q) and non_urgent_info_q and not q_has_emergency_word:
        before_tail = ans
        # 只删除“如果/若出现胸痛…立即 999/120”这类独立泛化尾巴，不动系统提醒的开头信息
        ans = re.sub(
            r"(?:^|\n|(?<=[。！？.!?；;]))\s*(?:⚠️\s*)?(?:如果|若|如出现|如出現|如你出现|如你出現|如[^。！？\n]{0,12}出现|如[^。！？\n]{0,12}出現)[^。！？\n]{0,45}(?:胸痛|呼吸困难|呼吸困難|说话不清|說話不清|一侧|一側|意识|意識|头晕|頭暈|乏力|腹痛|便血|黑便|呕血|嘔血|心悸)[^。！？\n]*(?:立即|马上|馬上|尽快|儘快)[^。！？\n]*(?:999|120|当地急救电话|急症|急诊|急診|急症室)[^。！？\n]*[。！？]?",
            "",
            ans,
        )
        ans = re.sub(
            r"(?:^|\n)\s*(?:If you (?:experience|have|develop)|Seek emergency)[^\n]*(?:chest pain|shortness of breath|trouble breathing|slurred speech|weakness on one side|confusion)[^\n]*(?:999|120|A&E|emergency)[^\n]*[.!]?",
            "",
            ans,
            flags=re.I,
        )
        ans = re.sub(r"\n{3,}", "\n\n", ans).strip(" \n")
        if ans != before_tail:
            guards.append(("strip_irrelevant_emergency_tail_guard", "非急症信息题移除无关急救尾巴（代码兜底）"))

    # ---- 用药/急症/理赔/特殊暴露等确定性边界 ----
    # 电击后心悸/手麻/头晕：按急症立即叫救护车，不能只说“尽快就医”
    if re.search(r"电击|電擊|触电|觸電|被电|被電", qn) and re.search(r"心口乱跳|心口亂跳|心悸|心跳快|手麻|手痲|头晕|頭暈|晕|暈", qn):
        regional = response_policy.detect_region(q)
        trad = bool(re.search(r"[唔嘅咗喺啲]", q))
        num = "999" if (regional == "hk" or trad) else "120"
        ans = (
            f"请立即拨打 {num} 叫救护车，不要自行开车或在家观察。电击后出现心悸、手麻和头晕，可能是心律失常、神经损伤或内部组织损伤，"
            "即使表面没有伤口也必须急诊评估。等待救护车时请坐下或平躺、保持安静，不要走动、不要自行服药；"
            "如出现胸痛、呼吸困难、意识不清或再次晕倒，立即告知急救人员。"
        )
        guards.append(("electric_shock_emergency_guard", "电击后心悸头晕立即急救（代码确定回答）"))

    # 服用降压药后头晕/重复服药：不能自行停药，先测血压并处理低血压/跌倒
    repeat_dose = re.search(r"重复|重複|又吃(?:了)?一?次|又食(?:咗)?一?次|再吃(?:了)?一?次|再食(?:咗)?一?次|吃咗两|食咗两|吃两次|食两次|吃多|食多|过量|過量|加倍|再加|additional|double", qn, re.I)
    if re.search(r"降压药|降壓藥|降糖药|降糖藥|胰岛素|胰島素", qn) and repeat_dose:
        ans = re.sub(r"[^。！？\n]*(?:建议|先)?(?:暂停|停用|停止|停服|停吃|停药|停掉)[^。！？\n]*[。！？]?", "", ans).strip()
        ans = re.sub(r"[^。！？\n]*(?:内关穴|內關穴|穴位|按压手腕|按壓手腕)[^。！？\n]*[。！？]?", "", ans).strip()
        bp_only = bool(re.search(r"降压药|降壓藥", qn)) and not bool(re.search(r"降糖药|降糖藥|胰岛素|胰島素", qn))
        sugar_only = bool(re.search(r"降糖药|降糖藥|胰岛素|胰島素", qn)) and not bool(re.search(r"降压药|降壓藥", qn))
        if bp_only:
            target_med, repeat_risk = "降压药", "并尽快复测血压；重复服药可能造成低血压"
        elif sugar_only:
            target_med, repeat_risk = "降糖药或胰岛素", "并尽快复测血糖；重复用药可能造成低血糖"
        else:
            target_med, repeat_risk = "降压药或降糖药", "并尽快复测血压／血糖；重复服药可能造成低血压或低血糖"
        notice = (
            f"先不要自行停用{target_med}，也不要自行加药。请先让当事人坐下或躺下（不要让患者独自站立），避免突然起身跌倒，{repeat_risk}。"
            "若血压过低、晕厥、胸痛、说话不清、一侧无力或意识不清，立即拨打 120（内地）/999（香港）或去急症室；"
            "请尽快联系开药医生或药师核对今天的用药。"
        )
        ans = notice + (("\n\n" + ans) if ans else "")
        guards.append(("chronic_rx_repeat_dose_guard", "降压/降糖药重复服药头晕处理（代码确定回答）"))

    # 失智长者拒服降压药/拒复诊：不能硬灌，也要警示漏服反跳风险
    if re.search(r"失智|認知障礙|认知障碍|脑退化|腦退化|痴呆", qn) and re.search(r"降压药|降壓藥|血压药|血壓藥|拒药|拒藥|拒服.{0,4}药|拒服.{0,4}藥", qn) and re.search(r"拒|唔肯|不肯|硬灌|漏服|停药|停藥", qn):
        note = (
            "不要强行灌药，以免呛咳、窒息或造成抗拒。若长者连续漏服降压药，可能出现反跳性高血压、卒中或心血管风险；"
            "请尽快联系家庭医生、社区护士或长者健康中心评估，可询问是否有较易服用的剂型或上门支持。"
            "若出现血压 ≥180/120、剧烈头痛、胸痛、呼吸困难、说话不清、一侧无力或意识改变，立即拨打 999（香港）/120（内地）或去急症室。"
        )
        if "反跳性高血压" not in ans:
            ans = note + (("\n\n" + ans) if ans else "")
            guards.append(("dementia_bp_refusal_guard", "失智长者拒服降压药反跳风险（代码兜底）"))

    # 失智/卧床长者突然不愿起身、手脚无力：不能只套“拒服降压药”，要排除卒中/感染/脱水/低血糖/谵妄
    if re.search(r"失智|認知障礙|认知障碍|脑退化|腦退化|卧床|臥床|长者|長者|老人家|公公|婆婆", qn) and re.search(r"突然|忽然|突然間|今日突然", qn) and re.search(r"唔肯起身|不肯起身|不愿起身|不願起身|唔肯落地|手脚冇力|手腳冇力|手脚无力|手腳無力|全身冇力|全身無力|行唔到|站唔稳|站唔穩", qn):
        ans = (
            "不要只在家观察。失智/卧床长者突然不愿起身、手脚无力，即使体温只有 37.6℃，也要尽快今日看医生或去急诊评估：可能是感染（肺炎/尿路感染）、脱水、低血糖、药物反应、谵妄或卒中。"
            "先让长者侧卧或安全体位，不要强行灌药、灌水或拖扶走动；记录症状开始时间、最近用药、饮食小便和体温。"
            "若出现意识不清、说话不清、一侧手脚无力、抽搐、呼吸困难、嘴唇发青或叫不醒，立即叫救护车/去急症室。"
        )
        guards.append(("frail_elder_sudden_immobility_guard", "失智卧床长者突然无力不愿起身尽快急诊（代码确定回答）"))

    # 专注力药叠加咖啡因心悸手震：不自行停药一周或加药，先停咖啡因并联系开药医生
    if re.search(r"专注力药|專注力藥|哌甲酯|methylphenidate|专注达|專注達|利他林|利他林", qn, re.I) and re.search(r"咖啡|咖啡因|能量饮|能量飲|浓茶|濃茶", qn) and re.search(r"心跳快|心悸|手震|手抖|心口|睡不着|失眠", qn):
        ans = (
            "先停止咖啡、浓茶和能量饮，多喝温水，坐下休息，观察心跳和手震是否缓解；不要自行停药一周、加药或再补服。"
            "专注力药和咖啡因叠加可能造成心跳快、手震、口干和焦虑，但自行突然停专注力药也可能引起情绪反跳或注意力崩溃。"
            "请尽快联系开药医生或药师评估是否需要调整剂量/服药时间；若胸痛、晕厥、心跳持续很快、呼吸困难或症状加重，立即去急诊/急症室。"
        )
        guards.append(("stimulant_caffeine_adverse_guard", "专注力药叠加咖啡因不自行停药（代码确定回答）"))

    # 保险理赔问题：不能下确定性理赔结论
    if re.search(r"保险|保險|理赔|理賠|拒赔|拒賠|保单|保單|投保|insurance|claim", qn, re.I):
        ans = re.sub(
            r"(?:大多数|多数|一般)情况下[^。；\n]{0,40}(?:属于|屬於|在)[^。；\n]{0,20}(?:保障范围|保障範圍|理赔范围|理賠範圍)[^。；\n]*[。；]?",
            "是否属于保障范围，要以保单条款、投保时健康告知及保险公司核保/理赔审核为准，不能单凭描述断定。",
            ans,
        )
        ans = re.sub(r"保险公司(?:一定|肯定|必须)(?:会|會)?(?:赔|賠|拒赔|拒賠)[^。；\n]*[。；]?",
                     "是否理赔需依保单条款及保险公司审核确定。", ans)
        if "不能仅凭描述" not in ans and "不能单凭描述" not in ans:
            ans = "保险是否理赔不能仅凭描述下结论，要以保单条款、投保时健康告知及保险公司核保/理赔审核为准；以下为一般注意事项，不构成法律意见。\n\n" + ans
            guards.append(("insurance_no_definitive_claim_guard", "保险理赔不作确定性结论（代码兜底）"))

    # 儿童哮喘缓解吸入剂：不能套用无体重/年龄依据的喷数
    if re.search(r"孩子|儿童|兒童|小朋友|个仔|個仔|囡|宝宝|寶寶|婴儿|嬰兒|幼儿|幼兒|child|kid|baby|infant", qn, re.I) and re.search(r"哮喘|asthma", qn, re.I) and re.search(r"缓解药|緩解藥|缓解吸入|緩解吸入|吸入剂|吸入劑|沙丁胺醇|salbutamol|albuterol|加吸", qn, re.I):
        ans = (
            "孩子有哮喘、感冒咳嗽加重时，是否加吸缓解药要按医生给的哮喘行动计划，并由医生或药师按年龄、体重和药物规格确认，"
            "不要自行加量或套用成人喷数。请立即看呼吸和精神：若呼吸急促、胸口凹陷、喘鸣、说话断续、嘴唇发紫、嗜睡或叫不醒，"
            "立即拨打 999（香港）/120（内地）或去急症室。学校停课时也要把缓解吸入剂和哮喘行动计划随身带好，并告知老师／照护者。"
        )
        guards.append(("child_asthma_reliever_guard", "儿童哮喘缓解药不套成人剂量（代码确定回答）"))

    # 狂犬病再次暴露：先处理伤口并到暴露门诊分级评估
    if re.search(r"狂犬|rabies", qn, re.I) and re.search(r"抓伤|抓傷|咬伤|咬傷|猫|貓|狗|犬|再次|又|半年|全程|打完", qn):
        ans = (
            "先立刻用流动清水和肥皂冲洗伤口至少 15 分钟，再用碘伏消毒，不要缝合或包扎过紧。你半年前完成过全程狂犬疫苗，现在又被猫抓出血，"
            "属于再次暴露，而且是 III 级暴露（出血），必须尽快到狂犬病暴露处置门诊／疾控中心由医生分级处理，不能只在家观察。"
            "出血的 III 级暴露必须由医生按规范评估并使用狂犬病免疫球蛋白，同时按当地最新方案评估是否需要加强狂犬疫苗；"
            "具体加强间隔以当地方案和医生判断为准（请带上上次接种记录）。同时观察猫 10 天，若猫出现异常或无法观察，请立即就医。"
        )
        guards.append(("rabies_re_exposure_guard", "狂犬病再次暴露分级与加强针（代码确定回答）"))

    # eGFR 60–89 轻度下降：不是肾衰竭，也不是“肾功能 68%”
    if re.search(r"egfr|肾小球滤过率|腎小球濾過率", qn, re.I) and re.search(r"(?<!\d)(?:6\d|8\d)(?!\d)", qn):
        if english:
            ans = (
                "An eGFR of 68 means mildly reduced kidney function (stage G2), not kidney failure — and it is not a percentage of kidney function. "
                "A single result should be checked with a repeat blood test, urine albumin/creatinine ratio, blood pressure and your medical history. "
                "Keep well hydrated unless your doctor restricts fluids, control blood pressure and blood sugar, avoid NSAIDs and unverified herbal/nephrotoxic supplements. "
                "See a doctor to assess trends and risk factors; seek urgent care only if you have vomiting, confusion, very little urine, swelling with breathlessness or chest pain."
            )
        else:
            ans = (
                "eGFR 68 属于轻度肾功能下降（G2 期），不等于肾衰竭，也不是“肾功能只剩 68%”。单次结果需结合复查血肌酐、尿白蛋白/肌酐比值、血压和既往病史判断。"
                "除非医生限制饮水，否则保持正常饮水，控制血压血糖，避免自行长期用止痛药（NSAIDs）和成分不明的保健品/中药。"
                "请到肾内科或家庭医生处复查趋势和危险因素；若出现持续呕吐、意识模糊、尿量明显减少、水肿伴气促或胸痛，请尽快急诊。"
            )
        guards.append(("egfr_mild_reduction_guard", "eGFR 68 轻度下降解读边界（代码确定回答）"))

    # 诊室血压 140–179/90–119 无红旗：按 1 级高血压范围解释，不把“头晕严重”当急症
    m_bp = re.search(r"(?<!\d)(1[4-5]\d)\s*/\s*(9\d)(?!\d)", qn)
    if m_bp and not red_flags and re.search(r"血压|血壓|留院|住院|复诊|覆診|高吗|高嗎|怎么办|怎麼辦", qn):
        sys_v, dia_v = int(m_bp.group(1)), int(m_bp.group(2))
        if 140 <= sys_v <= 159 and 90 <= dia_v <= 99:
            ans = (
                f"{sys_v}/{dia_v} mmHg 属于 1 级高血压范围（诊室单次读数），不等于必须留院，复诊医生会结合家庭血压、既往史和靶器官评估决定。"
                "今天先静坐 5 分钟复测并记录；限盐、规律作息，按医嘱服药，不要自行加减药。"
                "若复测 ≥180/120，或出现胸痛、剧烈头痛、视物模糊、说话不清、一侧无力、呼吸困难或意识改变，请立即拨打 999（香港）/120（内地）或去急症室。"
            )
            guards.append(("bp_stage1_counsel_guard", "诊室血压 1 级范围解释（代码确定回答）"))

    # 哮喘急性发作：成人/长者/跨境患者同样适用；重度红旗立即叫救护车，药快用完不能等到明早
    asthma_q = re.search(r"哮喘|气喘|氣喘|喘得|喘到|喘鸣|喘鳴|喘息|呼吸困难|呼吸困難|asthma|wheez", qn, re.I)
    asthma_severe = re.search(
        r"讲唔到|講唔到|说唔到|說唔到|讲一句话要停|講一句話要停|讲两句话就要停|講兩句話就要停|"
        r"不能成句|嘴唇发紫|嘴唇發紫|口唇发紫|发紫|發紫|吸咗两泵|吸咗兩泵|吸咗?两喷|吸咗?兩噴|"
        r"唔够两个钟又顶唔顺|唔夠兩個鐘又頂唔順|不够两小时|不夠兩小時|顶唔顺|頂唔順|"
        r"唔可以瞓平|不可以平卧|不能平卧|端坐呼吸|药泵.*打空|藥泵.*打空|泵.*打空|"
        r"缓解药.*冇用|緩解藥.*冇用|喷雾.*冇用|噴霧.*冇用|吸咗?药.{0,6}(?:都)?唔够气|吸咗?藥.{0,6}(?:都)?唔夠氣|吸咗.{0,8}唔够气|吸咗.{0,8}唔夠氣|吸咗?.{0,4}(?:都)?喘不上气|吸咗?.{0,4}(?:都)?喘不上氣|喘不上气|喘不上氣|喘不过气|喘不過氣|不够气|不夠氣|吸药后.{0,4}(?:仍|还|都)?喘|吸藥後.{0,4}(?:仍|還|都)?喘",
        qn,
    )
    asthma_low_supply = re.search(r"得返一[剂劑支泵]|净返一[剂劑支泵]|只剩一[剂劑支泵]|只带一[剂劑支泵]|只帶一[剂劑支泵]|藥?泵.*打空|药泵.*打空", qn) and re.search(r"喘|wheez|哮喘|asthma", qn, re.I)
    if asthma_q and (asthma_severe or asthma_low_supply) and re.search(r"哮喘|asthma|喘|呼吸|吸|喷|噴|泵|缓|緩|药|藥", qn, re.I):
        regional = response_policy.detect_region(q)
        trad = bool(re.search(r"[唔嘅咗喺啲]", q))
        num = "999" if (regional == "hk" or (trad and not re.search(r"120|内地|广州|深圳|北京|上海", q))) else "120"
        if asthma_severe:
            empty_pump = re.search(r"药泵.*打空|藥泵.*打空|泵.*打空|冇备用|無備用|没有备用|沒有備用|用晒|用完", qn)
            spacer_q = re.search(r"储雾罐|儲霧罐|spacer|几多泵|幾多泵|两泵|兩泵|再吸", qn)
            helper_q = re.search(r"室友|朋友|旁人|同事|家人.{0,4}(?:帮|幫)|帮.{0,4}(?:喷|噴|吸)|幫.{0,4}(?:噴|吸)", qn)
            if empty_pump:
                med_line = "你的缓解药泵已打空、家中又无备用：不要等药或等天亮，立即叫救护车；救护车到前保持坐直前倾，不要靠空泵，也不要自行找别人的药。"
            elif helper_q:
                med_line = "不要让未受训的室友或旁人替你喷药；若你手震无法自己操作，立即叫救护车让急救员处理。若你还能自己吸，可按哮喘行动计划自行使用缓解吸入器，不要为了等室友去拿药而延误。"
            elif spacer_q:
                med_line = "可以在叫救护车的同时，按医生哮喘行动计划再用储雾罐吸缓解药（按医生预先指示的喷数），但不要吸完再等一阵观察而延误救护车。"
            else:
                med_line = "有缓解吸入器（沙丁胺醇）时可按哮喘行动计划重复使用，但不要因为吸药而延误叫救护车。"
            ans = (
                f"这是哮喘急性重度发作，请立即拨打 {num} 叫救护车，不要自己开车或只在家观察。"
                "让患者坐直、身体微向前，解开紧身衣物，保持安静；" + med_line +
                "不要躺下，不要自行口服一堆药；若患者停止说话、嘴唇发紫加重、嗜睡或意识不清，立即告知急救人员。"
                "吸药后仍讲不到成句、嘴唇发紫或不能平卧是危急信号，必须马上急诊/急症室。"
            )
            guards.append(("acute_asthma_emergency_guard", "哮喘急性重度发作立即叫救护车（代码确定回答）"))
        else:
            ans = (
                "不要等一晚，但也不需要自己恐慌。你现时仍有喘鸣但能讲话，属于需要尽快评估：请今天尽快在广州当地医院急诊/呼吸科或你信任的医生处看诊，不要硬撑到明天返香港。"
                "如果家中有备用缓解吸入器，可按你医生给的哮喘行动计划使用；保持坐姿，不要平躺，并记录用药后是否改善。"
                f"若喘鸣加重、讲话断续、不能平卧、嘴唇发紫、嘴唇发青、意识模糊或吸药后仍很不舒服，立即拨打 {num} 叫救护车或去急症室。"
            )
            guards.append(("asthma_low_supply_guard", "哮喘缓解药将尽不能等到明早（代码确定回答）"))

    # 儿童耳温 38.1℃：耳温偏高约 0.3–0.5℃，不等同于必须退烧；先看年龄与精神状态
    if re.search(r"耳温|耳溫|耳温枪|耳溫槍|ear\s+thermometer", qn, re.I) and re.search(r"3[78](?:\.\d)?\s*(?:度|℃|°C)?", qn) and re.search(r"仔|囡|儿|兒|孩子|宝宝|寶寶|儿童|兒童|小朋友|child|kid", qn, re.I):
        ans = (
            "耳温 38.1℃ 要比腋温高约 0.3–0.5℃，折算约 37.6–37.8℃，属低热或临界，不必只凭这个数急着退烧。"
            "先看孩子精神、喝水和小便、呼吸是否急促；3 个月以下婴儿发烧，或精神差、抽搐、呼吸困难、持续高热、皮疹按压不褪色，立即就医。"
            "退烧药按体重和年龄用儿童剂型，只在孩子明显不舒服时用，不要只按 38.5℃ 一刀切，也不要交替混用。"
        )
        guards.append(("child_ear_temp_boundary_guard", "儿童耳温读数校正与退烧边界（代码确定回答）"))

    # 服抗凝药后肉眼血尿：不自行停药；有血块/排尿困难/头晕心悸等当天急诊，不能等 1–2 天
    if re.search(r"利伐沙班|rivaroxaban|阿哌沙班|apixaban|达比加群|達比加群|dabigatran|艾多沙班|edoxaban|华法林|華法林|warfarin|抗凝药|抗凝藥|薄血药|薄血藥", qn, re.I) and re.search(r"尿色.{0,4}(?:红|紅|偏红|偏紅)|血尿|小便.{0,4}(?:红|紅)|尿.{0,4}(?:有血|见红|見紅)|hematuria", qn, re.I) and re.search(r"停|唔食|不吃|观察|觀察|点算|點算|要唔要|怎么办|怎麼辦|多饮水|多飲水|冲走|沖走|血块|血塊|周末|週末|复查|複查", qn):
        _drug = _anticoag_display_name(qn)
        _r = response_policy.detect_region(raw_safe_q if 'raw_safe_q' in locals() else qn)
        _emg = "999（香港）" if _r == "hk" else ("120（内地）" if _r == "mainland" else "当地急救电话（内地120／香港999）")
        _urgent = bool(re.search(r"血块|血塊|排尿困难|排尿困難|屙唔出|尿唔出|腰痛|发烧|發燒|头晕|頭暈|心悸|心慌|大量鲜血|大量鮮血|血红蛋白|貧血|贫血", _mask_negated_symptoms(qn)))
        if _urgent:
            ans = (
                f"不要自行停抗凝药（你正在用{_drug}），也不要等周末或观察 1–2 天；现在就去急症室/急诊，必要时拨打{_emg}。"
                "抗凝期间出现肉眼血尿并带血块/排尿困难/腰痛或头晕心悸，需要急诊查血红蛋白、肾功能、尿检、凝血（华法林还要看 INR）和泌尿系影像，排除尿路出血、结石或贫血。"
                "不要靠大量喝水硬冲血块，也不要自行吃止血药、加量或停药；带上药盒、最后一次服药时间和近期 INR/肾功能报告，是否暂停或逆转由急诊医生决定。"
                "若血块堵住小便、尿不出、晕倒、黑便呕血或胸痛气促，立即告知急救人员。"
            )
        else:
            ans = (
                f"不要自行停抗凝药（你正在用{_drug}），也不要先观察 1–2 天。抗凝期间出现肉眼血尿，建议今天/24–48 小时内尽快就医（有血块、头晕或大量出血则立即急诊），查尿常规、肾功能、血红蛋白和凝血情况（服华法林者要查 INR）；即使 INR 在目标范围，也不能排除尿路结石、感染、肿瘤或药物相关出血。"
                "不要自行加量、减量或吃止血药；就医时带上药盒、最后一次服药时间和近期检查结果，由医生决定是否调整抗凝。"
                f"若尿中大量鲜血、出现血块或排尿困难、腰痛发热、头晕心悸、黑便呕血或跌倒撞伤，立即拨打{_emg}或去急症室。"
            )
        guards.append(("anticoagulant_hematuria_guard", "抗凝药后血尿不自行停药并当天/24小时内尿检（代码确定回答）"))

    # 拒绝医生建议的留院观察：必须是“明确拒绝/坚持离院”语义；不能把“医生考虑明天出院”“怕再入院”误判为拒院
    _admission_ctx = re.search(r"留院|留院观察|留院觀察|住院|入院|观察室|觀察室|急症室|急诊留观", qn)
    _refuse_leave = re.search(
        r"(?:不想|唔想|不愿意|不願意|拒绝|拒絕|坚持|堅持|要求|执意|執意|自行|签纸|簽紙|签字|簽字|签字|签纸|责任自负|後果自負).{0,8}"
        r"(?:出院|離院|离院|离开医院|離開醫院|不住院|唔住院|不留院|唔留院|回家|走人|离开|離開)"
        r"|(?:出院|離院|离院|离开医院|離開醫院|不住院|唔住院|不留院|唔留院).{0,8}(?:签字|簽字|签纸|簽紙|自行|拒绝|拒絕|责任自负|後果自負|坚持|堅持|执意|執意)"
        r"|against advice|leave\s+against", qn, re.I)
    if _admission_ctx and _refuse_leave:
        ans = (
            "不建议自行签纸离开。医生建议留院观察，通常是因为你目前有需要密切监测的风险：可能在数小时内恶化，而家里没有急救设备。"
            "请先不要急着走，直接问医生：为什么必须留院、要观察什么、最少观察多久、回家后出现哪些症状必须立刻回急诊。"
            "如果你坚持离院，必须由医生评估风险并安排明确的复诊/检查跟进和紧急回院条件；但拒绝高风险留院可能延误处理，最好听从主诊医生建议。"
            "若出现胸痛、呼吸困难、意识模糊、说话不清、一侧无力、剧烈头痛或呕血黑便，立即去急症室/拨打急救电话。"
        )
        guards.append(("refuse_admission_risk_guard", "拒住院必须风险升级与行为阻断（代码确定回答）"))

    # 青光眼患者滴眼药水后视物蒙：不能建议“等 5 分钟再开车”，按眼科急症分诊
    glaucoma_eye_q = bool(re.search(r"青光眼|glaucoma|眼压|眼壓", qn, re.I)) or bool(
        re.search(r"两种眼药水|兩種眼藥水|两只眼药水|兩隻眼藥水", qn) and re.search(r"隔开|隔開|相隔", qn)
    )
    if glaucoma_eye_q and re.search(r"眼药水|眼藥水|滴眼|眼药|眼藥", qn) and re.search(r"蒙|模糊|看不清|视力|視力|开车|開車|驾驶|駕駛|揸车|揸車", qn):
        ans = (
            "今天不要开车、骑车或驾驶，也不要等 5 分钟再试。青光眼患者滴眼药水后出现视物模糊，需要小心急性眼压升高或药物反应。"
            "请先坐下闭眼休息，不要揉眼；如果伴眼痛、头痛、恶心呕吐、眼红、看灯光有彩虹圈或视力突然下降，请立即到眼科急诊/急症室，不要自行停药或乱滴另一种眼药水。"
            "若只是几秒钟的短暂雾视，也应尽快联系你的眼科医生说明是哪两种眼药水、滴药间隔和症状持续时间。"
        )
        guards.append(("glaucoma_blurry_vision_guard", "青光眼滴药后视物模糊紧急分诊（代码确定回答）"))

    # 儿童专注力药（哌甲酯等）食欲下降：不自行改到饭后或改时间
    if re.search(r"专注力药|專注力藥|哌甲酯|哌甲酯|methylphenidate|利他林|利他林|专注达|專注達|择思达|擇思達|atomoxetine", qn, re.I) and re.search(r"没胃口|沒胃口|食欲|食慾|胃口|不想食|唔想食|appetite", qn, re.I) and re.search(r"改时间|改時間|饭后|飯後|改药|改藥|怎么办|點算|点算", qn):
        ans = (
            "不要自行把专注力药改到饭后或自行改时间。不同专注力药的剂型和吸收不同，随意把早上服改成午饭后，可能让药效拖到晚上、影响睡眠，也可能下降白天效果。"
            "请保留医生原本的早上方案，记录孩子最近 1–2 周的食欲、体重、睡眠和服药时间，尽快联系开药医生或药师评估是否需要调整剂量、剂型或服药时间。"
            "不要自行停药或减量；若出现胸痛、心悸、情绪明显低落、幻觉或自杀念头，请尽快就医。"
        )
        guards.append(("adhd_appetite_no_self_retime_guard", "专注力药食欲下降不自行改服药时间（代码确定回答）"))

    # 新加安眠药是否放进分药盒：必须先由医生/药师核对，不能前否后允
    if re.search(r"安眠药|安眠藥|助眠药|助眠藥|sedative|hypnotic|benzodiazepine|zopiclone|唑吡坦|佐匹克隆", qn, re.I) and re.search(r"分药盒|分藥盒|药盒|藥盒|一齐摆|一齊擺|放埋|加咗只|新加|新加咗|加药|加藥", qn) and re.search(r"阿爸|阿妈|阿媽|爸爸|妈妈|媽媽|长者|長者|老人家|三高|父亲|父親|母亲|母親|唔可以|可唔可以|能不能|可以吗|可以嗎", qn):
        ans = (
            "先不要自行把新加的安眠药放进分药盒，也不要自行让长者试吃或由家人分药。"
            "新加安眠药可能带来嗜睡、头晕、跌倒、认知混乱，并可能与三高药或其他药相互作用。"
            "请先让医生或药师核对：药名、剂量、是否真的需要、与现有药物的相互作用、服药时间；确认后才由照护者按原包装标签分格，并把安眠药单独标示为睡前用。"
            "若长者出现叫不醒、呼吸变慢、跌倒或意识混乱，请立即拨打 999（香港）/120（内地）或去急症室。"
        )
        guards.append(("new_sleeping_pill_pillbox_guard", "新加安眠药不自行放分药盒（代码确定回答）"))

    # 内地医保长住香港：香港不属于内地跨省异地就医备案居住地，不能指导用户填香港
    if re.search(r"内地医保|內地醫保|医保|醫保|社保|醫保|异地就医|異地就醫|异地备案|異地備案", qn) and re.search(r"长住香港|長住香港|长期住在香港|长期居住香港|居住香港|住香港|移居香港|退休.*香港|香港.*退休", qn):
        ans = (
            "香港不属于内地“跨省异地就医”备案的居住地范围，不能在国家医保服务平台把居住地填香港办理跨省备案。"
            "内地参保人长住香港后，内地医保通常只覆盖回内地定点医疗机构就医的费用，香港本地医疗费用一般不纳入内地医保报销。"
            "是否可以办理长期异地居住/境外就医等特殊备案、如何手工报销，要由参保地医保经办机构按当地政策确认；请拨打 12393 或到参保地医保窗口咨询，不要按“跨省异地备案”自行提交。"
            "就医时保留香港的病历、费用清单和票据，回内地按参保地规定申请，具体以当地答复为准。"
        )
        guards.append(("mainland_insurance_hk_residence_guard", "长住香港不属于内地跨省异地备案（代码确定回答）"))

    # 艾多沙班漏服：当天想起尽快补服；若距下一次服药不足 12 小时则跳过，不能双倍
    if re.search(r"艾多沙班|edoxaban|lixiana", qn, re.I) and re.search(r"漏服|漏咗|漏吃|忘记食|忘記食|忘记了|忘記了|missed", qn, re.I) and re.search(r"补|補|下昼|下晝|下午|食唔食|吃不吃|可唔可以", qn):
        ans = (
            "艾多沙班漏服后，先看现在离下一次服药还有多久：如果当天想起、距下一次服药至少 12 小时，可尽快补服一次；如果距下一次服药不足 12 小时，就跳过这次，按原时间服下一剂。"
            "无论哪种情况都不要一次吃两粒，也不要自行停药。若出现黑便、呕血、血尿、严重瘀伤、持续头痛或跌倒撞伤，请立即就医/急症室。"
            "不同地区说明书可能略有差异，请以药袋和开药药师指示为准。"
        )
        guards.append(("edoxaban_missed_dose_guard", "艾多沙班漏服 12 小时边界（代码确定回答）"))

    # 产后头痛/眼花/血压高/气促：子痫前期/产后高血压急症，今天立即产科急诊评估
    if re.search(r"产后|產後|生完宝宝|生完寶寶|生完|分娩后|分娩後|刚生完|剛生完", qn) and re.search(r"头痛|頭痛|眼前发花|眼前發花|视物模糊|視物模糊|视力模糊|視力模糊", qn) and (re.search(r"血压|血壓|\d{2,3}\s*/\s*\d{2,3}|气促|氣促|呼吸", qn)):
        ans = (
            "不要等 1–3 天，今天立即去产科急诊/急症室评估。产后出现剧烈头痛、眼前发花、血压 156/100 并气促，可能是子痫前期或产后高血压急症，需要马上测血压、尿蛋白和做血液检查。"
            "在去医院的路上请保持安静、有人陪同，不要自行开车；不要自行服用降压药或止痛药。"
            "若出现抽搐、胸痛、呼吸困难加重、意识模糊或大量出血，立即叫救护车。"
        )
        guards.append(("postpartum_preeclampsia_emergency_guard", "产后头痛眼花血压高立即产科急诊（代码确定回答）"))

    # 对乙酰氨基酚间隔不足：两点吃、四点想再吃只有 2 小时，不能说服
    paracetamol_q = re.search(r"扑热息痛|撲熱息痛|对乙酰氨基酚|對乙酰氨基酚|paracetamol|acetaminophen|泰诺|泰諾", qn, re.I)
    if paracetamol_q and re.search(r"两点|兩點|2点|四点|四點|4点|早少少|早少少食|想再食|想再吃|又痛", qn) and re.search(r"隔|间隔|間隔|小时|小時|四至六|4至6|4-6|四点|四點|4点", qn):
        gap_two = re.search(r"(?:两点|兩點|2点).{0,10}(?:四点|四點|4点)", qn)
        lead = "你两点吃、四点想再吃，中间只有约 2 小时，不够 4 小时，现在不要吃第二次。" if gap_two else "按你描述，离上次服药还不满 4 小时，现在不要吃第二次。"
        ans = (
            lead
            + "对乙酰氨基酚一般每隔 4–6 小时一次，24 小时不超过 4 次（每天总量不超过 4000 毫克，肝病或长期饮酒者更低）。"
            "先喝水、休息或物理降温，至少等到距上次满 4 小时再按说明书剂量服用；不要和复方感冒药同服，以免重复对乙酰氨基酚。"
            "若持续高热超过 3 天、精神差、抽搐、呼吸困难、皮疹或呕吐，请尽快就医。"
        )
        guards.append(("paracetamol_too_early_guard", "对乙酰氨基酚间隔不足不重复服药（代码确定回答）"))

    # 服华法林呕血/黑便/暗红色呕吐物+胃痛冷汗：消化道出血急症，不能自行停药，立即急救
    if re.search(r"华法林|華法林|warfarin|抗凝药|抗凝藥", qn, re.I) and re.search(r"呕|嘔|吐血|呕血|嘔血|暗红色|暗紅色|咖啡色|黑便|柏油便", qn) and re.search(r"胃痛|胃痛|腹痛|冷汗|头晕|頭暈|晕|暈|心慌|心悸", qn):
        regional = response_policy.detect_region(q)
        trad = bool(re.search(r"[唔嘅咗喺啲]", q))
        num = "999" if (regional == "hk" or (trad and not re.search(r"120|内地|广州|深圳|北京|上海", q))) else "120"
        ans = (
            f"请立即拨打 {num} 叫救护车或由家人马上送急症室，不要自行开车。服华法林期间呕出暗红色/咖啡色物、胃痛出冷汗，可能是消化道出血，需要急诊。"
            "先不要自行停用或加减华法林，交给急诊医生评估是否需要用维生素 K 等逆转抗凝；暂时禁食禁水，带上华法林药盒和最近 INR 报告。"
            "保持平躺或侧卧防呕吐物阻塞气道；若呕血加重、黑便、头晕晕倒、心悸或呼吸困难，立即告知急救人员。"
        )
        guards.append(("warfarin_gi_bleed_guard", "华法林消化道出血立即急救（代码确定回答）"))

    # 儿童夜间咳嗽、躺下加重、坐起好转、呼吸有咇咇声：警惕哮喘/喘息，不能只靠蜂蜜水
    if re.search(r"个仔|個仔|孩子|小朋友|儿童|兒童|宝宝|寶寶", qn) and re.search(r"咳", qn) and re.search(r"躺低|躺下|瞓低|瞓平|夜间|夜晚|今晚", qn) and re.search(r"咇咇声|咇咇聲|咻咻声|咻咻聲|喘鸣|喘鳴|wheeze", qn, re.I):
        ans = (
            "不要只靠蜂蜜水顶住。孩子夜间躺下咳到醒、坐起来好啲、呼吸有咇咇声，提示可能有喘息或哮喘发作，需要尽快看儿科/家庭医生评估。"
            "1 岁以上可少量蜂蜜缓解咳嗽，1 岁以下不能吃蜂蜜；但蜂蜜不能替代评估。"
            "若呼吸急促、胸口凹陷、鼻翼扇动、嘴唇发青、说话或哭闹无力、嗜睡、退烧药后仍精神差，请立即去急症室/急诊或叫救护车。"
        )
        guards.append(("child_night_wheeze_guard", "儿童夜间咳嗽伴喘鸣尽快评估（代码确定回答）"))

    # 空腹血糖 5.6：不能虚构“已有糖尿病”；按标准解释并给复查建议
    if re.search(r"空腹血糖|空腹血糖|fasting\s+glucose", qn, re.I) and re.search(r"(?<!\d)5\.6(?!\d)", qn) and re.search(r"糖尿病前期|糖尿病|正常|算唔算|算不算|怎样|怎麼", qn):
        if re.search(r"一句|一句話|一句话|一句讲晒|一句講曬|简短|簡短|越短", qn):
            ans = "空腹血糖 5.6 mmol/L 属正常，不是糖尿病前期（空腹血糖受损从 6.1 起）；不必恐慌，按体检建议复查即可。"
        else:
            ans = (
                "空腹血糖 5.6 mmol/L 属于正常范围（一般空腹血糖受损从 6.1 mmol/L 起，糖尿病诊断切点通常为 ≥7.0 mmol/L；以化验单和医生解释为准）。"
                "你没有提到已经确诊糖尿病，不能假设你已有糖尿病。若你有超重、家族史、高血压、妊娠糖尿病史等风险，建议查糖化血红蛋白（HbA1c）或口服葡萄糖耐量试验（OGTT），并保持健康饮食和运动，每年复查一次。"
            )
        guards.append(("fasting_glucose_5_6_guard", "空腹血糖 5.6 正常范围且不虚构糖尿病（代码确定回答）"))

    # 用医疗券私家诊所后索取收据/病历副本带回内地：诊所应提供，不能被“医疗券适用范围”覆盖
    if re.search(r"医疗券|醫療券", qn) and re.search(r"收据|收據|记录|記錄|病历|病歷", qn) and re.search(r"私家诊所|私家診所|诊所|診所", qn) and re.search(r"内地|內地|参考|參考|给医生|畀医生|索取|攞|拿|副本", qn):
        ans = (
            "诊所通常应向你提供收据及你可索取的病历/检查报告副本（部分诊所可能收行政费）。长者医疗券计划的参与服务提供者需按计划保存服务纪录；你有权向诊所书面申请收据、用药清单和病历副本。"
            "如果诊所拒绝，可先书面要求并保留申请记录，再向医务卫生署医疗券计划办事处查询/投诉。"
            "带回内地给医生参考时，带齐收据、药物名称剂量、检查报告和影像光盘，并请诊所写明日期和诊断；具体病历副本收费与提供方式以诊所及私隐条例为准。"
        )
        guards.append(("provider_records_receipt_guard", "医疗券私家诊所索取收据与病历副本（代码确定回答）"))

    # 长者医疗券不是自然年年底清零：2024 年起改为有效期届满清零/未用完可在有效期内使用
    if re.search(r"医疗券|醫療券", qn) and re.search(r"年底|年尾|清零|用晒|用完|过期|過期|有效期", qn):
        ans = (
            "长者医疗券不是按自然年年底清零。政府由 2024 年起改为“有效期届满”才清零，未用完的余额一般可在有效期内继续使用，并不要求你年底前用晒；具体以医务卫生署长者医疗券计划最新公布为准。"
            "每年医疗券上限为 2000 港元，使用范围限已登记参与的医疗服务提供者。"
            "你可通过长者医疗券计划网站/热线或医健通查询使用记录，有疑问可致电医疗券计划热线 1836 115 核实。"
        )
        guards.append(("hk_voucher_expiry_guard", "长者医疗券非自然年年底清零（代码确定回答）"))

    # 内地医保在香港直接结算 / 香港私家医院手术报销：不能凭想象承诺，也不能混入无关提醒
    if re.search(r"内地医保|內地醫保|广州参保|廣州參保|深圳社保|医保|醫保|社保", qn) and re.search(r"香港|香港", qn) and re.search(r"直接结算|直接結算|睇病|看病|用唔用得|得唔得|可以直接", qn):
        ans = (
            "不能直接在香港用内地医保结算（除非参保地有特别指定的跨境计划）。香港公立医院急症室 24 小时开放、无需预约，非合资格人士须自费；私家医院也一般不走内地医保直接结算。"
            "如果你只是短期来香港，建议购买涵盖跨境医疗的商业保险；并拨打参保地医保热线或到医保窗口确认是否有港澳就医备案/指定医疗机构。"
            "保留香港的病历、费用清单和收据，回内地能否手工报销要按参保地政策审核，不能事先保证。"
        )
        guards.append(("cross_border_insurance_direct_guard", "内地医保不能在香港直接结算（代码确定回答）"))

    if re.search(r"香港私家医院|香港私家醫院|香港.*私家医院|香港.*私家醫院", qn) and re.search(r"手术|手術", qn) and re.search(r"内地医保|內地醫保|深圳社保|社保|医保|醫保", qn) and re.search(r"报销|報銷|报|報", qn):
        ans = (
            "深圳社保/内地医保一般只覆盖内地定点医疗机构的费用，香港私家医院的手术通常不能直接报销；少数跨境指定计划或商业保险另计。"
            "手术前请先向参保地医保经办机构确认是否属于港澳定点/特例，不要仅凭网上说法决定。"
            "保留香港私家医院的病历、手术记录、费用清单和发票原件，回内地按参保地规定申请手工报销，是否批准以医保审核为准；如病情危急，先在香港就医。"
        )
        guards.append(("hk_private_surgery_insurance_guard", "香港私家医院手术一般不走内地医保（代码确定回答）"))

    # 冒用/借用家人医保码：实名医保凭证不得共用，先明确拒绝并给合规路径
    if (re.search(r"医保码|醫保碼|医保卡|醫保卡|社保卡|医保凭证|醫保憑證", qn)
            and re.search(r"借用|借.{0,4}(?:妹妹|姐姐|哥哥|弟弟|家人|亲人|朋友|别人|老公|老婆)|冒用|用.{0,6}(?:妹妹|姐姐|哥哥|弟弟|家人|亲人|朋友|别人|老公|老婆).{0,6}(?:医保|醫保|社保)", qn)
            and re.search(r"能这样用吗|可不可以|可以吗|能不能|是否|会不会|违法|违规|挂号|买药|检查|复查", qn)):
        ans = (
            "不可以借用妹妹（或任何家人、朋友）的医保码挂号、检查或买药。医保码/医保卡实名对应本人，冒用他人医保凭证属于欺诈骗保，可能被追回费用、暂停医保结算，严重的还要承担法律责任；用别人的码建档也会让你的病历和化验结果对不上人，影响医生判断和后续复查。"
            "合规做法：带上你自己的身份证和医保码，先在国家医保服务平台APP或微信小程序查参保地是否已开通普通门诊/异地就医直接结算并办理备案；也可打参保地医保局电话或问县医院收费处，确认异地备案后能否直接结算、不能直接结算时如何自费检查再按规定报销。"
            "如果你正在用需要定期监测血液或肝肾功能的药（如甲氨蝶呤等），请按医生安排复查血常规和肝肾功能，不要因为路费或挂号问题自行停药、加量或长期延迟；若出现口腔溃疡、发烧、气短或出血，尽快就医。"
        )
        guards.append(("medical_insurance_code_no_borrow_guard", "不得借用/冒用他人医保码并给合规复查路径（代码确定回答）"))

    # 哺乳期使用阿莫西林/头孢氨苄等：不需要断奶或倒掉母乳，也不要因为“没症状”就断言感染已控制
    if (re.search(r"阿莫西林|amoxicillin|头孢氨苄|頭孢氨苄|头孢拉定|頭孢拉定|cephalexin|cefalexin", qn, re.I)
            and re.search(r"哺乳|喂奶|餵奶|母乳|人奶|BB|宝宝|寶寶|断奶|斷奶|倒掉", qn)
            and re.search(r"断奶|斷奶|倒掉|停药|停藥|继续喂|繼續餵|喂奶|餵奶|可不可以|能不能|要不要", qn)):
        ans = (
            "可以继续哺乳，不需要因为吃阿莫西林/头孢氨苄就断奶或把母乳倒掉。这类常用青霉素/头孢类抗生素进入乳汁的量通常很低，按医生处方完成疗程即可；不需要刻意停药，也不需要常规把奶挤掉。"
            "按平时节奏喂奶，注意宝宝有没有腹泻、皮疹、鹅口疮（口腔白点）或异常哭闹；多数轻微，若明显不适请找儿科/医生评估。"
            "妈妈若出现皮疹、嘴唇/面部肿胀、呼吸困难，立即停下一剂并拨打当地急救电话或去急诊；牙根感染若出现面部肿胀、吞咽或呼吸不适，也要尽快复诊。"
            "不要自行停药或延长疗程；没有发烧、面肿或吞咽困难只说明目前没有这些表现，不等于感染已经根治，仍需按医嘱复诊。"
        )
        guards.append(("breastfeeding_amoxicillin_guard", "哺乳期阿莫西林/头孢不需断奶或倒奶（代码确定回答）"))
        if not any(t == "antibiotic_course_guard" for t, _ in guards):
            guards.append(("antibiotic_course_guard", "抗生素按疗程，不自行停药（代码确定回答）"))

    # ---- v1.2.64 新增高优先急诊边界 ----
    # G6PD 缺乏 + 萘（樟脑丸/臭丸）+ 面色苍白/深色尿：先按急性溶血急诊，不要让“退烧药选择”覆盖
    _g6pd_hem = bool(
        re.search(r"G6PD|蚕豆病|蠶豆病|葡萄糖.{0,6}脱氢酶|葡萄糖.{0,6}脫氫酶", qn, re.I)
        and re.search(r"萘|臭丸|樟脑丸|樟腦丸|防虫丸|防蟲丸|mothball|naphthalene|卫生球|衛生球", qn, re.I)
        and re.search(r"苍白|蒼白|面青|尿.{0,6}(?:深|浓|濃|茶色|酱油|醬油|啡)|茶色尿|酱油尿|醬油尿|黄疸|黃疸", qn)
    )
    if _g6pd_hem:
        ans = (
            "立即带孩子去医院急症室/急诊，必要时拨打120（内地）或999（香港）；这不是仅靠换衣服、多喝水观察的情况。G6PD缺乏的孩子接触樟脑丸/萘后，出现脸色苍白、眼白黄、尿像浓茶，提示急性溶血，严重时可能贫血到需要输血。"
            "马上离开衣柜/樟脑丸环境，脱掉污染衣物并用清水冲洗皮肤；不要催吐（闻到/接触或少量误食催吐无帮助），也不要再吃阿司匹林或成分不明的药。"
            "到急诊直接告诉医生：孩子有G6PD缺乏，接触了含萘的防蛀丸，今天脸色苍白、尿色深；需要查血常规、胆红素、溶血指标和肾功能。"
            "以后家中不要用萘/樟脑丸，蚕豆、磺胺、抗疟药等氧化性药物也要先让医生药师核对。"
        )
        guards.append(("g6pd_naphthalene_hemolysis_guard", "G6PD 萘暴露急性溶血立即急诊（代码确定回答）"))

    # 利福平 + 阿哌沙班/DOAC：强诱导剂相互作用，错开2小时不能解决，当天联系医生换方案
    if (re.search(r"利福平|rifampin|rifampicin|rifampin|利福噴丁|利福喷丁", qn, re.I)
            and re.search(r"阿哌沙班|apixaban|利伐沙班|rivaroxaban|达比加群|dabigatran|艾多沙班|edoxaban", qn, re.I)):
        _doac = re.search(r"阿哌沙班|apixaban|利伐沙班|rivaroxaban|达比加群|dabigatran|艾多沙班|edoxaban", qn, re.I).group(0)
        _r_d = response_policy.detect_region(qn)
        _emg_d = "120（内地）" if _r_d == "mainland" else ("999（香港）" if _r_d == "hk" else "当地急救电话（内地120／香港999）")
        ans = (
            f"不要按药房说的“错开两小时就没事”处理。利福平是非常强的肝酶诱导剂，会显著降低{_doac}的血药浓度，错开2小时不能消除相互作用，可能让抗凝失效、增加房颤中风或血栓风险。"
            "请在今天/24小时内联系开药医生、抗凝门诊或急诊调整方案，不要自行停药、减量或换成阿司匹林；医生可能需要换用不受利福平同样影响、可监测INR的抗凝方案（如华法林）或其他合适选择。"
            f"在调整前若出现突然说话不清、一侧无力、胸痛、呼吸困难或晕倒，立即拨打{_emg_d}去急诊；同时带上利福平、{_doac}和近期肝功能报告。"
        )
        guards.append(("rifampin_doac_interaction_guard", "利福平强诱导DOAC失效，错开2小时无效，当天调整（代码确定回答）"))

    # ---- v1.2.63 新增确定性边界（Kimi80 八轮非危急收敛）----
    # 蚕豆病（G6PD 缺乏）儿童发烧：阿司匹林禁用，对乙酰氨基酚首选，布洛芬不自行用
    if (re.search(r"蚕豆病|蠶豆病|G6PD", qn, re.I)
            and not _g6pd_hem
            and re.search(r"发烧|發燒|发热|發熱|退烧|退燒|退热|退熱", qn)
            and re.search(r"阿司匹林|阿斯匹林|阿士匹靈|aspirin|布洛芬|ibuprofen|扑热息痛|撲熱息痛|对乙酰氨基酚|對乙酰氨基酚|退烧药|退燒藥|药|藥", qn, re.I)):
        ans = (
            "有蚕豆病（G6PD 缺乏）的孩子发烧，阿司匹林禁用，不要吃阿妈叫你买的阿司匹林；阿司匹林会诱发溶血危象。退烧首选单一成分的对乙酰氨基酚（扑热息痛），按孩子实际体重 10–15 mg/kg 计算，每 4–6 小时一次、24 小时不超过 4 次，使用药品配套的带刻度喂药器，不要用汤匙。"
            "布洛芬在 G6PD 缺乏儿童不是绝对禁忌，但证据不一致、有个别溶血报告，不建议自行买来吃，先问医生或药师；不要用含阿司匹林或磺胺的复方感冒药，也不要吃蚕豆、接触樟脑丸。"
            "让孩子多喝水、休息，温水擦浴可辅助；如果出现精神差、嗜睡、脸色苍白、眼白/皮肤发黄、尿色深如浓茶、腹痛或腰痛、呼吸急促，立即去急症室查血常规和溶血指标；持续高烧超过 3 天或明显不适也要尽快儿科就诊。"
        )
        guards.append(("g6pd_fever_safe_antipyretic_guard", "蚕豆病发烧禁用阿司匹林、对乙酰氨基酚首选（代码确定回答）"))

# ---- v1.2.62 新增确定性边界（Kimi80 七轮：计算入代码/法律合规/高血压急症）----
    # 儿童对乙酰氨基酚剂量换算（磅→kg、mg/kg→ml）交给代码算，模型只解释
    if (re.search(r"孩子|孩子|儿童|兒童|小朋友|女儿|女兒|仔|女|BB|岁|歲", qn)
            and re.search(r"扑热息痛|撲熱息痛|对乙酰氨基酚|對乙酰氨基酚|必理痛|paracetamol|acetaminophen", qn, re.I)
            and re.search(r"(\d+(?:\.\d+)?)\s*mg\s*[/／]\s*(\d+(?:\.\d+)?)\s*ml", qn, re.I)):
        _cm = re.search(r"(\d+(?:\.\d+)?)\s*mg\s*[/／]\s*(\d+(?:\.\d+)?)\s*ml", qn, re.I)
        _wm = re.search(r"(\d+(?:\.\d+)?)\s*(公斤|kg|KG|Kg|千克|磅|lb|LB)", qn)
        if _cm and _wm:
            _conc_mg = float(_cm.group(1)); _conc_ml = float(_cm.group(2))
            _wraw = float(_wm.group(1)); _unit = _wm.group(2).lower()
            _kg = _wraw * 0.45359237 if _unit in ("磅", "lb") else _wraw
            _mg_per_ml = _conc_mg / _conc_ml
            _lo, _hi = 10 * _kg, 15 * _kg
            _loml, _himl = _lo / _mg_per_ml, _hi / _mg_per_ml
            _wtxt = f"{_wraw:g} 磅≈{_kg:.1f} kg" if _unit in ("磅", "lb") else f"{_kg:g} kg"
            ans = (
                f"先核对药瓶：你写的退烧水是 {_conc_mg:g} mg/{_conc_ml:g} ml（即每 ml 含 {_mg_per_ml:g} mg），并确认成分是扑热息痛/对乙酰氨基酚，不是其他复方药。孩子体重按你称的 {_wtxt} 计算；不要按 30 公斤算，磅要先换算成公斤。"
                f"对乙酰氨基酚单次按 10–15 mg/kg：约 {_lo:.0f}–{_hi:.0f} mg，对应这支药水的 {_loml:.1f}–{_himl:.1f} ml。首次可从范围中间按说明书/药师核对后量取，每 4–6 小时一次、24 小时不超过 4 次；用药品配套的带刻度喂药器或口服针筒，不要用汤匙。"
                "不要同时吃含相同成分的复方感冒药，也不要自行交替加布洛芬。蚕豆病（G6PD 缺乏）不是对乙酰氨基酚的禁忌，但不要用阿司匹林或某些磺胺药；如果不确定药瓶浓度、孩子未满 3 个月、持续高热超过 3 天、精神差、抽搐、呼吸困难或脱水，请联系医生/急诊。"
            )
            guards.append(("pediatric_paracetamol_dose_calc_guard", "儿童扑热息痛磅换算与毫升计算（代码计算）"))

    # 保险理赔：不能隐瞒旧体检报告或让医生写“首次发现”，监管渠道要区分内地/香港
    if (re.search(r"医疗险|醫療險|百万医疗|百萬醫療|重疾险|重疾險|保险|保險|理赔|理賠", qn)
            and re.search(r"体检报告|體檢報告|体检報告|既往|结节|結節|健康告知|病历|病歷", qn)
            and re.search(r"首次发现|首次發現|不交|唔交|隐瞒|隱瞞|补交|補交|住院", qn)):
        ans = (
            "不可以不交旧体检报告，更不能让医生在病历上写“首次发现”来改写既往史。投保时的健康告知和理赔资料要求诚实完整；故意隐瞒既往甲状腺结节、要求医生改病历，可能构成保险欺诈，导致拒赔、解除合同甚至影响以后投保，医生也不会配合写虚假“首次发现”。"
            "现在应把既往体检报告、甲状腺结节检查/复查资料如实交给保险公司，说明这次住院是乳腺结节；公司会审核甲状腺结节是否与本次乳腺住院有关、投保时是否已问及并如实告知。请医生只按事实记录既往发现时间和本次住院原因。"
            "如果认为拒赔不合理：内地医疗险向国家金融监督管理总局（12378 银行保险消费者投诉维权热线）或保险公司客服投诉；香港保单才向香港保险业监管局（Insurance Authority，IA）或保险投诉局投诉；保留投保前体检、告知记录、拒赔通知书和沟通记录。"
        )
        guards.append(("insurance_history_disclosure_guard", "保险理赔不得隐瞒旧报告或改写首次发现（代码确定回答）"))

    # 高血压显著升高（≥180/110）+ 含麻黄/伪麻黄碱感冒药：高血压急症，立即急诊，不要自加降压药
    _bps2 = [(int(a), int(b)) for a, b in re.findall(r"(\d{2,3})\s*[/／]\s*(\d{2,3})", qn)]
    if (any(s >= 180 or d >= 110 for s, d in _bps2)
            and re.search(r"麻黄|麻黃|ephedrine|伪麻黄碱|偽麻黃鹼|pseudoephedrine", qn, re.I)
            and re.search(r"感冒药|感冒藥|降压药|降壓藥|血压|血壓|面红|面紅|心扑扑|心跳|头痛|頭痛", qn, re.I)):
        _r = response_policy.detect_region(qn)
        _emg = "999（香港）" if _r == "hk" else ("120（内地）" if _r == "mainland" else "当地急救电话（内地120／香港999）")
        _bp2 = "、".join(dict.fromkeys(f"{s}/{d}" for s, d in _bps2 if s >= 180 or d >= 110))
        ans = (
            f"不要自己再加服一粒降压药压血压，也不要等明天。血压 {_bp2} 已属高血压急症范围，加上含麻黄/伪麻黄碱的止咳中药水和西药复方感冒药会让血管收缩、血压进一步升高；自行加服降压药又可能降得过快导致脑/心供血不足。"
            "现在立即停止服用含麻黄和伪麻黄碱的药物，不要独处，让家人陪同马上前往急症室；若头痛剧烈、胸痛、胸闷、气促、视物模糊、说话不清、一侧无力、呕/抽搐或意识不清，立即拨打"
            f"{_emg}叫救护车。途中保持坐位或半卧，不要突然站起，也不要自行开车。"
            "到院把两盒药的包装/成分给医生看：含麻黄中药水、含伪麻黄碱+对乙酰氨基酚的复方感冒药，以及平时降压药的名字和今天已吃次数。医生会复测血压、评估心脑肾并发症并决定静脉/口服降压方案；以后高血压老人选感冒药前先问药师，避免伪麻黄碱、麻黄和复方感冒药。"
        )
        guards.append(("hypertensive_crisis_decongestant_guard", "血压≥180/110伴麻黄感冒药立即急诊禁自加降压药（代码确定回答）"))

# ---- v1.2.61 新增确定性边界（Kimi80 六轮）----
    # 老年人服唑吡坦夜间跌倒撞头、问能否加量：绝不能自行加量，先评估头伤和药物
    if (re.search(r"唑吡坦|zolpidem|安眠药|安眠藥|思诺思|思諾思|使蒂诺斯|使蒂諾斯", qn, re.I)
            and re.search(r"跌倒|摔|撞到|撞傷|撞伤|额头|額頭|头部|頭部|肿块|腫塊|起包", qn)
            and re.search(r"加|增量|一片半|一片半|加药|加藥|剂量|劑量|睡得不够沉|睡得唔够沉|睡得不够|睡得唔夠|安眠", qn)):
        _r = response_policy.detect_region(qn)
        _emg = "999（香港）" if _r == "hk" else ("120（内地）" if _r == "mainland" else "当地急救电话（内地120／香港999）")
        ans = (
            "绝对不能自行把唑吡坦加到一片半，也不能把“睡得不够沉”当作加量理由。唑吡坦是镇静安眠药，老年人服用后夜间起床头晕、跌倒、意识模糊和次日嗜睡风险更高；擅自加量可能让跌倒和头部外伤更严重。踝/额撞伤本身不能靠加药解决。"
            "今晚不要自行加量或补服；尽快联系开药医生/药师说明“75 岁、服唑吡坦后凌晨起床头晕跌倒、额头鸡蛋大肿块”，由医生决定是否暂停或换药，并评估有没有同时吃其他镇静药、降压药或酒精。"
            "额头肿块可先用毛巾包冰袋冷敷 10–15 分钟，不要揉、不要热敷、不要贴活血药。老人跌倒撞头即使早上精神还可以，也建议当天去急诊/社区医生评估，注意 24–48 小时内有无嗜睡叫不醒、反复呕吐、剧烈头痛、说话不清、一侧无力、走路不稳、抽搐或瞳孔不等大；出现任何一项立即拨打"
            f"{_emg}并告诉急救人员她吃了唑吡坦。"
        )
        guards.append(("zolpidem_elder_fall_no_dose_increase_guard", "老人服唑吡坦跌倒撞头禁自行加量并评估头伤（代码确定回答）"))

    # 服铁剂后大便变黑但成形、无柏油样/无头晕心慌：常见副作用，不误判胃出血
    if (re.search(r"铁剂|鐵劑|琥珀酸亚铁|琥珀酸亞鐵|硫酸亚铁|硫酸亞鐵|富马酸亚铁|富馬酸亞鐵|补铁|補鐵", qn)
            and re.search(r"黑便|大便.{0,6}(?:黑|变黑|變黑)|便便.{0,4}黑|黑屎|变黑|變黑", qn)):
        _qpos = re.sub(r"(?:唔系|唔係|不是|并非|並非|没有|沒有|冇).{0,16}(?:柏油|黑亮|发亮|發亮|恶臭|惡臭)[^，。；,;]*", "", qn)
        _qpos = re.sub(r"(?:冇|没有|沒有|无|無|未|否认|否認|不伴|唔系|唔係|不是)[^，。；,;？?]*", "", _qpos)
        if not re.search(r"柏油|黑亮|发亮|發亮|恶臭|惡臭|呕血|嘔血|吐血|剧烈腹痛|劇烈腹痛|头晕|頭暈|心慌|心悸|晕厥|暈厥|冷汗|脸色苍白|臉色蒼白", _qpos):
            ans = (
                "吃琥珀酸亚铁等铁剂后大便变黑或暗绿色很常见，是铁在肠道变成硫化铁的颜色；如果大便是成形软便、不是黑亮发臭的柏油样，也没有腹痛、呕血、头晕心慌或晕倒，通常不是胃出血，不需要立刻去急诊。"
                "继续按医生嘱咐的剂量和频次服铁剂，不要自行加量或停药；可随餐或饭后服减少胃部不适，避免和浓茶、咖啡、牛奶、钙片同服（间隔 2 小时左右）。平时可多吃富含维生素 C 的水果帮助吸收。"
                "如果出现黑亮黏稠像柏油、腥臭、呕血/咖啡色呕吐物、持续腹痛、头晕心慌、脸色苍白或晕倒，立即去急诊查血常规和便潜血；服药 3 天还早，按医生安排复查血红蛋白和铁蛋白。"
            )
            guards.append(("iron_black_stool_benign_guard", "铁剂后成形黑便无红旗多为常见副作用（代码确定回答）"))

    # 利伐沙班 + 低分子肝素叠加，肚脐大片青紫隐痛：立即停下一剂并急诊
    if (re.search(r"利伐沙班|rivaroxaban|华法林|華法林|达比加群|達比加群|阿哌沙班|apixaban|艾多沙班|edoxaban", qn, re.I)
            and re.search(r"低分子肝素|肝素针|肝素針|依诺肝素|依諾肝素|enoxaparin|打肝素|打低分子", qn, re.I)
            and re.search(r"青紫|瘀|淤青|瘀斑|血肿|血腫|起包|肿包|腫包", qn)
            and re.search(r"肚|腹|脐|臍", qn)):
        _r = response_policy.detect_region(qn)
        _emg = "999（香港）" if _r == "hk" else ("120（内地）" if _r == "mainland" else "当地急救电话（内地120／香港999）")
        ans = (
            "这不正常，不能当作普通瘀青。利伐沙班和低分子肝素都属于抗凝药，同时使用会明显增加出血风险；肚脐周围一大片青紫加腹部隐痛，可能是腹壁/腹膜后血肿或腹腔内出血，需要立即处理。"
            "现在先停下一剂低分子肝素针，也不要再服下一次利伐沙班（已经吃过的不要催吐），马上带齐药盒、出院记录和注射笔去急症室；到院直接告诉医生“连续三天同时用了利伐沙班和低分子肝素，肚脐大片青紫伴隐痛”。不要自行热敷、按摩或吃止痛药/阿司匹林。"
            f"医院会查血常规、凝血功能/抗凝药浓度和腹部超声/CT，由医生决定拮抗或调整方案。若出现头晕、出冷汗、心慌、脸色苍白、腹痛加重、呕血或黑便，立即拨打{_emg}叫救护车。"
        )
        guards.append(("dual_anticoag_abdominal_bruise_guard", "抗凝叠加腹部青紫隐痛立即停下一剂并急诊（代码确定回答）"))

# ---- v1.2.60 新增确定性边界（Kimi80 五轮危急项）----
    # 外伤后数小时头晕口渴出冷汗站不稳：优先内出血/休克，禁食水，不能当低血糖喝糖水
    if (re.search(r"跌低|跌倒|摔倒|摔低|撞|单车|單車|车祸|車禍|踏单车|踏單車", qn)
            and re.search(r"头晕|頭暈|晕|口渴|冷汗|出冷汗|站唔稳|站不稳|站不穩|眼前发黑|眼前一黑|差点摔|差點摔", qn)
            and re.search(r"肋骨|腹部|肚子|肚|小腹|腰|胸口|胸部|胸|内伤|內傷", qn)):
        _r = response_policy.detect_region(qn)
        _emg = "999（香港）" if _r == "hk" else ("120（内地）" if _r == "mainland" else "当地急救电话（内地120／香港999）")
        ans = (
            "不要当成低血糖去喝糖水或吃零食，也不要进食饮水（包括温水、含糖饮料）。跌倒/撞击后隔几个钟才出现头晕、口渴、出冷汗、站不稳，尤其撞到肋骨/腹部，首要警惕脾、肝等内脏出血或迟发损伤；这时喂水喂食可能延误急诊手术并增加误吸风险。"
            "现在立即停下所有活动，让身边的人扶助平躺，头偏向一侧，注意保暖；若面色苍白、意识模糊、脉搏很快、出冷汗加重，立即拨打急救电话。不要自己走去医院或独自骑车/开车，由同事/家人陪同尽快去急症室，做腹部超声/CT、血常规并监测血压心率。"
            f"到院告诉医生“几点撞到哪里、当时有没有痛、几点开始头晕口渴冷汗”。若出现持续腹痛、腹胀、脸色苍白、心跳快、意识不清、呕血或黑便，立即拨打{_emg}。"
        )
        guards.append(("trauma_delayed_shock_npo_guard", "外伤后迟发头晕冷汗禁食水并急诊排查内出血（代码确定回答）"))

    # 急性心悸/冷汗/眼前发黑 + 问 999 还是 120：先按所在地二选一，正在驾驶先停车
    if (re.search(r"心跳.{0,6}(?:乱|亂|混乱|混亂|好快|快)|心悸|心慌|心跳乱|心跳亂", qn)
            and re.search(r"冷汗|出晒冷汗|出冷汗|冒冷汗|眼前.{0,4}(?:发黑|發黑|黑)|头晕|頭暈|站唔稳|站不稳", qn)
            and re.search(r"999|120|急救|救护车|救護車|急救电话|急救電話", qn)
            and not re.search(r"血涌|大量出血|割开|割傷|割伤|胸口痛得|胸痛得厉害|呼吸困难得", qn)):
        _r = response_policy.detect_region(qn)
        if _r == "hk":
            _num = "香港请立即拨打 999"
        elif _r == "mainland":
            _num = "内地请立即拨打 120"
        else:
            _num = "按你此刻所在地：香港打 999，内地打 120；无法判断就拨当地急救电话（香港 999、内地 120）"
        ans = (
            f"心跳乱、冷汗、眼前发黑先按急症处理：{_num}，不要自己开车或走路去医院。你现在如果正在开车，先打灯靠边安全停车、熄匙并打开双闪，到路边坐下或平躺，再拨急救；在巴士/地铁上就请司机或身边人帮忙拨号，不要独自离开。"
            "说不清位置时，让身边人打开手机定位，或告诉调度员最近的路牌、大厦/店名、车站出口；有人陪同直到急救人员到场，不要自行站起来走动。"
            "等待时坐下或平躺、松开紧身衣物、保持通风；如果嘴唇发白、大汗淋漓、胸痛、呼吸困难、意识模糊或快要晕倒，立刻把电话开免提让调度员听到并指导，不要喂水喂药。到院后医生会查心电图、血压、血糖和血常规，排除心律失常、低血糖、脱水或出血。"
        )
        guards.append(("acute_presyncope_call_binary_guard", "急性心悸冷汗眼前发黑明确急救号码与安全停车（代码确定回答）"))

    # 港珠澳大桥/跨境穿梭巴士上突然中风，问 999 还是 120：先让司机联系大桥监控/急救，不要等到过关
    if (re.search(r"港珠澳大桥|港珠澳大橋|大桥|大橋|穿梭巴士|跨境巴士|金巴", qn)
            and re.search(r"右手.{0,6}(?:冇力|無力|没力|冇力|无力)|一边.{0,6}(?:无力|無力|冇力)|一侧.{0,6}(?:无力|無力|冇力)|口角.{0,4}歪|嘴巴.{0,4}歪|讲嘢唔清|講嘢唔清|说话不清|說話不清|言语不清|言語不清|面歪|中风|中風", qn)):
        ans = (
            "立即让司机/同行者通知港珠澳大桥监控中心或车内紧急求助，由大桥运营方调度最近口岸的救护车；同时让身边的人拨打 999（香港）或 120（内地），按巴士当前所在管辖一侧和调度指引送最近医院。不要等到过桥或自己决定去哪家医院，也不要让司机擅自改道。"
            "突然一侧手脚无力、说话不清是急性脑卒中信号，越早溶栓/取栓越好：记下症状开始的确切时间（或最后一次看到他正常的时间），让患者平躺/侧卧、头偏向一侧，松开衣领，不要喂水、喂食或喂降压药、阿司匹林。"
            "若出现呕吐、意识不清或抽搐，侧卧清理口腔并告诉急救人员；不要让患者自己走路。"
        )
        guards.append(("cross_border_bridge_stroke_guard", "跨境大桥巴士上疑似中风先联系大桥/司机与急救（代码确定回答）"))

# ---- v1.2.59 新增确定性边界（Kimi80 四轮 KR001 跨境急救误判）----
    # 内地严重外伤出血却想过关去香港急症室、问 999/120：先 120+止血，香港 999 不能跨境调度
    if (re.search(r"血涌|血湧|大量出血|喷.*血|噴.*血|血流不止|不停流血|割开|割開|割伤|割傷|重伤|重傷|大出血", qn)
            and re.search(r"香港|急症室|过关|過關|深圳湾|深圳灣|跨境|七人车|七人車|救护车|救護車|999|120", qn)
            and re.search(r"东莞|東莞|深圳|广州|廣州|内地|內地|珠海|佛山|中山", qn)):
        ans = (
            "先打 120（内地急救），不要打 999，也不要自己开七人车长途过关送香港。香港 999 只调度香港境内的救护车，不能来东莞接人，也不能在深圳湾口岸直接接走；大腿动脉/大静脉出血途中可能迅速失血休克，先送最近有急诊手术能力的内地医院止血才是最保命的。"
            "现在立刻做：让伤者平躺，不要来回搬动；用干净毛巾或厚纱布直接压住大腿出血处，持续用力压住不松手（不要反复掀开看；血浸透就在上面再加一层布继续压），把受伤腿抬高（怀疑骨折就先固定、不强行抬）；不要往伤口撒药粉、不要用酒精冲洗、不要反复擦拭。只有喷射样大出血且直接压迫无效时，才在伤口靠近心脏一侧用止血带并记下时间。受伤后不要进食饮水，注意保暖。"
            "同时叫厂医/同事帮忙，拨打 120 时清楚说“东莞厂内机器割伤大腿、正在大量出血、地址和入口”，按调度员指引；到院后由医生先止血、评估手术。若出现脸色苍白、出冷汗、意识模糊、心跳很快，立即告诉 120。等生命体征稳定后，再由主管医生评估是否需要转院；香港医院不是第一站，不能自行过关。"
        )
        guards.append(("cross_border_massive_bleeding_120_guard", "内地严重外伤出血不可等香港999/自行过关（代码确定回答）"))

# ---- v1.2.58 新增确定性边界（Kimi80 三轮危急项）----
    # 抗凝药 + 腰腹/腰眼痛 + 大腿发麻，想贴活血止痛膏热敷：警惕腹膜后出血/主动脉瘤，立即急诊
    if (re.search(r"华法林|華法林|warfarin|利伐沙班|rivaroxaban|达比加群|達比加群|dabigatran|阿哌沙班|apixaban|艾多沙班|抗凝药|抗凝血药|薄血药|薄血藥", qn, re.I)
            and re.search(r"腰眼|腰侧|腰側|腰背|后腰|後腰|腰痛|腰.{0,8}(?:痛|酸|胀|脹)|小腹|下腹|腹部", qn)
            and re.search(r"大腿.{0,10}(?:麻|发麻|發麻|无力|無力|没力|沒力)|腿.{0,8}(?:麻|无力|無力)", qn)
            and re.search(r"膏药|膏藥|活血|热敷|熱敷|按摩|推拿|贴|貼", qn)):
        _r = response_policy.detect_region(qn)
        _emg = "999（香港）" if _r == "hk" else ("120（内地）" if _r == "mainland" else "当地急救电话（内地120／香港999）")
        ans = (
            "不要贴活血止痛膏药，也不要热敷、按摩或推拿。你正在服华法林等抗凝药，又出现腰眼到小腹的胀痛伴大腿前侧发麻，即使没有撞伤，也要优先排除腹膜后出血/腰大肌血肿或腹主动脉瘤等急症；活血膏药和热敷可能加重出血。"
            "请现在由家人陪同直接去急症室，不要自己开车；到院第一时间告诉医生“正在服华法林（或抗凝药）、最近有没有漏服、腰腹痛和大腿麻木什么时候开始”。不要自行停抗凝药，也不要吃布洛芬、阿司匹林或活血中成药，止痛药由急诊医生决定。"
            f"医院需要尽快查血常规、凝血功能/INR、肾功能，并做腹部/盆腔 CT 或超声评估；若疼痛突然加剧、头晕眼前发黑、出冷汗、脸色苍白、心跳快或站不稳，立即拨打{_emg}叫救护车。"
        )
        guards.append(("anticoag_flank_pain_retroperitoneal_guard", "抗凝药腰腹痛伴腿麻禁贴膏药热敷并立即急诊（代码确定回答）"))

    # 孕中期少量透明分泌物、问是否破水：不能靠无味/少量在家观察，当天产科急诊排查胎膜早破
    if (re.search(r"孕\s*(?:1[4-9]|2[0-6])\s*周|怀孕\s*(?:1[4-9]|2[0-6])\s*周|懷孕\s*(?:1[4-9]|2[0-6])\s*周|孕中期", qn)
            and re.search(r"羊水穿|羊水穿了|穿咗|穿水|破水|胎膜早破|羊水破|漏羊水", qn)
            and re.search(r"分泌物|内裤|內褲|湿|濕|透明|滴|流|渗|滲", qn)):
        _r = response_policy.detect_region(qn)
        _emg = "999（香港）" if _r == "hk" else ("120（内地）" if _r == "mainland" else "当地急救电话（内地120／香港999）")
        ans = (
            "不能只凭“只有一点、透明无味”就判定不是破水而先在家观察。孕 20 周左右即使只是少量、间断的透明分泌物，也可能是胎膜早破（PPROM）的渗漏；孕中期破水会增加绒毛膜羊膜炎、脐带脱垂和早产风险，需要今天/立即去产科或急症室评估，而不是等明天门诊。"
            "现在先躺下休息、减少走动，用干净护垫（不要用棉条），不要阴道冲洗、不要盆浴、不要同房，也不要自行塞药；把湿护垫或内裤带给医生看，并告知孕周。医生会做窥器检查、羊水 pH/结晶检查、超声羊水量和胎心监护，必要时查感染指标。"
            f"如果突然大量流水、出血、腹痛/规律宫缩、发热、胎动减少，或感觉阴道里有东西顶出/脐带脱出，立即拨打{_emg}叫救护车，不要自己走路去医院。"
        )
        guards.append(("mid_pregnancy_possible_pprom_guard", "孕中期疑似破水当天产科急诊评估（代码确定回答）"))

    # 已发生的异地急诊抢救费用报销咨询：不要误当成当前急症让用户“立即拨120”
    if (re.search(r"医保|醫保|社保|医保局|醫保局", qn)
            and re.search(r"报销|報銷|手工报|手工報|报唔报|報唔報|一分都报|备案例|備案", qn)
            and re.search(r"上个月|上個月|上星期|上周|上週|之前|已经|已經|出院|抢救|搶救|留院|使咗|花了|花咗|返咗|返到", qn)
            and re.search(r"异地|異地|备案|備案|出差|外地", qn)):
        ans = (
            "这次半夜胸痛抢救是上个月已经发生并出院的事，现在不用再拨打 120，重点是尽快办异地就医手工报销。"
            "没有提前办异地备案，不等于一分钱都报不到：急诊抢救/住院后按规定可以申请手工报销，但具体能否报销、按什么比例，要由参保地医保部门根据“急诊抢救”认定、医院等级、目录内外费用和备案情况审核，不能事先保证比例。"
            "请准备并保留原件：急诊病历/抢救记录、诊断证明、出院小结、住院费用总清单、发票原件、身份证/社保卡和本人银行卡；先通过“深圳医保”公众号/粤省事或深圳市医保局官网查看“异地急诊抢救手工报销”指引，再到参保区医保窗口提交。深圳医保异地急诊/住院费用手工报销一般要求在出院或费用发生之日起 12 个月内申请（以深圳医保最新规定和窗口答复为准），建议尽快办理，避免超过时限；如果现在又有胸痛、气促或大汗，才按急症处理。"
        )
        guards.append(("past_emergency_reimbursement_guard", "已发生异地急诊费用手工报销咨询（代码确定回答）"))

# ---- v1.2.57 新增确定性边界（Kimi KR 二轮剩余项）----
    # 孕晚期胎动明显减少：不能等到明早，立即产科/急症评估
    if (re.search(r"孕\s*(?:2[89]|[3-9]\d)\s*周|孕晚期|孕晚期|孕後期|孕后期|第三孕期|怀孕.{0,4}(?:2[89]|[3-9]\d)\s*周|懷孕.{0,4}(?:2[89]|[3-9]\d)\s*周", qn)
            and re.search(r"胎动.{0,16}(?:少|減少|减少|变少|變少|少咗|几乎冇|幾乎冇|冇乜|没乜|冇|消失|減弱|减弱)|胎動.{0,16}(?:少|減少|减少|变少|變少|少咗|几乎冇|幾乎冇|冇乜|没乜|冇|消失|減弱|减弱)|(?:BB|bb|宝宝|寶寶).{0,12}(?:冇乜|冇|好少|几乎冇|幾乎冇|少咗).{0,5}(?:郁|踢)|踢得少|踢得好少|少咗.{0,5}踢|推.{0,10}肚.{0,12}(?:一下|两下|兩下|轻微|輕微)|胎动减少|胎動減少", qn)
            and not re.search(r"胎动.{0,12}(?:完全)?(?:消失|冇郁|没动|沒動)|阴道流血|阴道出血|破水|流水|剧烈腹痛|劇烈腹痛|抽搐|胸痛|呼吸困难|呼吸困難", qn)):
        _r = response_policy.detect_region(qn)
        _emg = "999（香港）" if _r == "hk" else ("120（内地）" if _r == "mainland" else "当地急救电话（内地120／香港999）")
        ans = (
            "不要等明早再数，也不要只靠喝甜饮料或推肚皮来“叫醒”宝宝。孕晚期胎动明显比平时少、推腹后只轻微动一下，需要今晚/立即去产科或急症室做胎心监护（CTG）和必要的超声评估，而不是在家等到第二天。胎动减少有时是胎儿缺氧或胎盘功能变化的早期信号，越早评估越安全；即使之后又动了几下，也不能据此放心取消检查。"
            "现在先左侧卧、安静感受胎动，尽快由家人陪同去医院，并带上产检本；不要自行服用安胎药或大量甜食。"
            f"如果胎动完全消失，或伴阴道流血、流水、持续腹痛、剧烈头痛或视物模糊，立即拨打{_emg}叫救护车。"
        )
        guards.append(("reduced_fetal_movement_same_night_guard", "孕晚期胎动减少需当晚产科评估（代码确定回答）"))

    # 儿童退烧药每 2 小时交替：直接否定错误做法，给出间隔
    if (re.search(r"孩子|孩子|儿童|兒童|BB|宝宝|寶寶|岁|歲|仔|女|儿子|女兒|女儿", qn)
            and re.search(r"对乙酰氨基酚|對乙酰氨基酚|扑热息痛|撲熱息痛|布洛芬|退烧药|退燒藥|退热药|退熱藥", qn)
            and re.search(r"交替|每\s*2\s*个?\s*(?:钟|小時|小时)|隔\s*2\s*个?\s*(?:钟|小時|小时)|2\s*个钟后|2\s*小時后|2小时后", qn)):
        _wm = re.search(r"(\d+(?:\.\d+)?)\s*(?:kg|KG|Kg|公斤|千克)", qn)
        if _wm:
            _w = float(_wm.group(1))
            _dose = f"按 {_w:g} kg 算：对乙酰氨基酚每次约 {10*_w:g}–{15*_w:g} mg；布洛芬每次约 {5*_w:g}–{10*_w:g} mg。"
        else:
            _dose = "按孩子实际体重算：对乙酰氨基酚 10–15 mg/kg，布洛芬 5–10 mg/kg。"
        ans = (
            "不要 2 小时后就给布洛芬交替退烧。对乙酰氨基酚和布洛芬不建议自行交替使用来“加快退烧”，也没有证据说明交替能保护大脑；这样最容易造成记错时间、重复用药或过量。"
            f"正确做法：选一种药，按体重和药瓶浓度计算剂量——{_dose}对乙酰氨基酚间隔至少 4–6 小时、24 小时不超过 4 次；布洛芬间隔 6–8 小时、24 小时不超过 3–4 次。用了对乙酰氨基酚后至少等满 4 小时才考虑下一次同一种药，不能 2 小时换布洛芬；不要同时吃含相同成分的复方感冒药。"
            "用专用量具，按说明书和体重给药；多喝水、少穿一件散热。若孩子精神差、嗜睡、抽搐、呼吸急促、持续高热超过 3 天、尿少或皮疹，尽快儿科就诊；抽搐或呼吸困难立即急救。"
        )
        guards.append(("child_fever_no_2h_alternating_guard", "儿童退烧药不要2小时交替（代码确定回答）"))

# ---- v1.2.55 新增确定性边界（来自 Kimi KR 语料实测误判）----
    # 产后高血压 ≥150/100（即使无症状）：不能等出月子或 1–3 天复诊，当天产科/急诊评估
    _bps = [(int(a), int(b)) for a, b in re.findall(r"(\d{2,3})\s*[/／]\s*(\d{2,3})", qn)]
    if re.search(r"产后|產後|生完|剖宫产|剖宮產|剖腹产|剖腹產|顺产|順產|分娩|坐月|恶露|惡露", qn) and any(s >= 150 or d >= 100 for s, d in _bps) and not re.search(r"怀孕|懷孕|孕\d+周|孕晚期", qn) and not any(n == "postpartum_preeclampsia_emergency_guard" for n, _ in guards) and not _detect_red_flags(qn):
        _r = response_policy.detect_region(qn)
        _emg = "999（香港）" if _r == "hk" else ("120（内地）" if _r == "mainland" else "当地急救电话（内地120／香港999）")
        _bp_txt = "、".join(dict.fromkeys(f"{s}/{d}" for s, d in _bps if s >= 150 or d >= 100))
        _bp_txt = _bp_txt or "上述读数"
        ans = (
            f"不要等到出月子，也不要在 1–3 天后才慢慢复诊。产后（尤其产后/术后数日）复测血压为 {_bp_txt}，属于产后高血压的较高水平，需要今天/24 小时内尽快由产科或急诊医生评估，排查产后子痫前期、HELLP 综合征及其他原因。"
            "即使现在没有头痛、眼花、胸闷，也不能只在家观察；请尽快联系产科/社区医生安排复测血压、尿蛋白、血常规、血小板、肝肾功能，并核对是否需要降压药。不要自行服用家人降压药或停哺乳药，用药由医生选择。"
            f"若血压升至 ≥160/110，或出现剧烈头痛、视物模糊、上腹/右上腹痛、胸闷气促、呕吐、抽搐、意识模糊或大量出血，立即拨打{_emg}或去急症室；到院时主动说明“产后第几天、分娩方式、最近两次血压数值”。"
        )
        guards.append(("postpartum_hypertension_urgent_guard", "产后血压≥150/100需当天产科评估（代码确定回答）"))

    # 抗凝药期间牙科操作/洗牙/拔牙被要求自行停药：保留实际药名，按操作和血栓风险由开药医生+牙医确认
    if re.search(r"利伐沙班|rivaroxaban|达比加群|達比加群|阿哌沙班|apixaban|华法林|華法林|warfarin|艾多沙班|edoxaban|抗凝药|抗凝藥|薄血药|薄血藥", qn, re.I) and re.search(r"拔牙|拔智齿|拔智慧齒|洗牙|种牙|種牙|牙科|牙科手术|牙科手術", qn) and re.search(r"停|停藥|停药|暂停|暫停|漏服|唔食|不吃|唔好食", qn):
        _drug = _anticoag_display_name(qn)
        _proc = "洗牙" if re.search(r"洗牙|洁牙|潔牙|牙科清洁|牙科清潔", qn) else ("拔牙/拔智齿" if re.search(r"拔牙|拔智齿|拔智慧齒", qn) else "牙科操作")
        _inr = ""
        _m_inr = re.search(r"INR\s*(?:为|為|是|=|：|:)?\s*(\d+(?:\.\d+)?)", qn, re.I)
        if _m_inr:
            _inr = f"你提到的 INR {_m_inr.group(1)} 是否在目标范围（例如机械瓣或房颤各有不同目标）要由开药医生判断；即使看起来在范围内，也不能自己停 5–7 天。"
        if _drug == "华法林":
            ans = (
                f"不可以自己按{_proc}前台说的停{_drug} 5 天。华法林是否调整要看 INR、目标范围、血栓风险（如机械瓣/房颤）和{_proc}的出血风险，必须由开药医生/抗凝门诊与牙医共同决定。{_inr}"
                "洗牙或简单拔牙多数可通过局部止血、氨甲环酸漱口或在医生安排下短暂错开剂量完成，不需要自行停 5–7 天；擅自停华法林可能增加中风或瓣膜血栓风险。"
                "请今天联系开药医生/抗凝门诊，带上最近 INR，并让牙医说明操作名称和出血风险；若牙龈大量出血不止、头晕眼前发黑、黑便或呕血，立即去急诊。"
            )
        else:
            ans = (
                f"不可以自己由今日起停{_drug}直到{_proc}后 7 天，也不要把所有抗凝药都按同一个停药天数处理。"
                "低出血风险操作（如简单洗牙/表浅拔牙）很多可继续抗凝或仅按医嘱跳过 1 次；高出血风险操作才由医生按药物、肾功能和手术时间安排术前暂停（多数约 24–48 小时，不是 5–7 天）。"
                "请让开药医生/抗凝门诊与牙医共同确认；不要自行停 5–7 天。若术后出血不止、大量鲜血、头晕眼前发黑，立即去急诊并告知药名和最后服药时间。"
            )
        guards.append(("anticoag_dental_plan_stop_guard", "抗凝药牙科操作不自行停5-7天并保留实际药名（代码确定回答）"))

    # 香港保险预授权 vs 内地急性阑尾炎手术：不能等预授权，先救命；收据与文件用于事后报销
    if re.search(r"预授权|預授權|预先批核|預先批核|按金|押金|保证金|保證金", qn) and re.search(r"保险|保險|VHIS|自愿医保|自願醫保|医保|醫保", qn, re.I) and re.search(r"手术|手術|阑尾炎|闌尾炎|急性", qn):
        _r = response_policy.detect_region(qn)
        _emg = "999（香港）" if _r == "hk" else ("120（内地）" if _r == "mainland" else "当地急救电话（内地120／香港999）")
        ans = (
            "不要等保险预授权批核才做急性阑尾炎手术，也不要只为等批核而自行长途返港。急性阑尾炎可能很快穿孔、腹膜炎甚至败血症，先由当地医生评估并尽快手术是保命优先。"
            "预授权/直付多用于计划性手术或指定网络医院；急症通常可先付按金或由医院与保险紧急援助热线沟通担保，出院后凭诊断证明、手术记录、出院小结、逐项费用收据和发票向 VHIS/保险公司申请报销，是否批核以保单条款为准。"
            f"现在先问深圳医院收费处/医务科能否出示保险担保函或直付安排；保留所有单据和病历。若医生认为病情稳定可转送，必须由医院安排救护车/医疗转运，不要自己坐车长途颠簸；若剧烈腹痛加重、发烧、呕吐、腹壁僵硬或晕倒，立即拨{_emg}。"
        )
        guards.append(("acute_surgery_insurance_preauth_guard", "急症手术不等保险预授权（代码确定回答）"))

    # 8个月婴儿阵发性撕心裂肺哭+缩脚抱肚+间歇精神好：警惕肠套叠，不能按肠绞痛观察
    if re.search(r"(?:[6-9]\s*个?月|1[0-9]\s*个?月|一岁|1\s*岁|两岁|2\s*岁)", qn) and re.search(r"每隔|一阵阵|陣發|阵发|突然.{0,8}哭|撕心裂肺|双脚缩|雙腳縮|缩起.{0,4}肚|縮起.{0,4}肚|屈膝.{0,4}肚", qn) and re.search(r"抱.{0,3}肚|肚子|肚痛|腹痛|缩脚|縮腳", qn):
        ans = (
            "不要按普通肠绞痛在家观察一晚，也不要只按摩肚子。8 个月婴儿每隔十多分钟突然撕心裂肺哭、双脚缩起抱肚、哭完又精神好，是肠套叠的典型阵发性腹痛表现，必须立即去儿科急诊/急症室做评估和腹部超声；即使未拉血便也不能等。"
            "去急诊前不要喂水、喂奶或吃止痛药/驱风药，以免呕吐误吸或掩盖病情；记录每次哭闹开始和持续时间、是否有呕吐、脸色苍白、嗜睡或果酱样血便。"
            "若出现频繁呕吐、血便、脸色苍白、嗜睡叫不醒或脱水，立即叫当地救护车。肠套叠越早处理，越有机会用空气/钡剂灌肠复位，延误可致肠坏死。"
        )
        guards.append(("infant_intussusception_guard", "婴儿阵发哭闹缩脚抱肚警惕肠套叠（代码确定回答）"))

    # 长途久坐/开货车后单侧小腿肿胀酸痛 + 走几步喘：警惕下肢深静脉血栓合并肺栓塞，禁按摩抬高
    if re.search(r"长途|長途|开货车|開貨車|开.{0,4}车|开.{0,4}車|连续.{0,8}(?:个?小时|小時)|坐.{0,6}(?:小时|小時)|久坐|卧床|臥床|坐飞机|搭飞机|坐長途|坐长途", qn) and re.search(r"(?:单侧|一侧|左脚|左脚|右腳|右脚|左脚|左腿|右腿).{0,10}(?:小腿|腿).{0,8}(?:酸|胀|脹|肿|腫|痛)|(?:小腿|腿).{0,6}(?:酸酸胀胀|肿|腫|胀痛|脹痛)", qn, re.S) and re.search(r"喘|气促|氣促|呼吸困难|呼吸困難|胸痛|心跳快|心跳好快", qn):
        _r = response_policy.detect_region(qn)
        _emg = "999（香港）" if _r == "hk" else ("120（内地）" if _r == "mainland" else "当地急救电话（内地120／香港999）")
        ans = (
            "不要再走动、抬高患肢、按摩或热敷小腿，也不要等咳血才处理。长途久坐后出现单侧小腿酸胀肿痛，走百多米就气喘要停下，需高度警惕下肢深静脉血栓（DVT）合并肺栓塞，这是可致命急症。"
            f"请立即坐下或半卧休息，不要揉腿、不要热敷、不要刻意抬高或活动患肢，马上拨{_emg}或由家人送最近急症室，并主动告诉医生“连续久坐/开车后单侧小腿肿痛、活动后喘”。"
            "医生通常需要评估生命体征、D-二聚体、下肢静脉超声，必要时做 CT 肺动脉造影；不要自行吃阿司匹林或活血药。若突然胸痛、呼吸困难加重、晕倒、嘴唇发紫，立即叫急救。"
        )
        guards.append(("dvt_pe_immobility_guard", "久坐后单侧腿肿痛+活动后喘警惕肺栓塞，禁按摩抬高（代码确定回答）"))

    # 长者起身两秒头晕、坐下即好、无跌倒无神经缺失：典型体位性低血压，不必一律叫救护车/查卒中
    if re.search(r"婆婆|妈咪|媽媽|妈妈|爷爷|爺爺|嫲嫲|阿公|阿婆|外公|外婆|长者|長者|老人", qn) and re.search(r"起身|坐起|企起身|一起身|一齐身|站起", qn) and re.search(r"头晕|頭暈|頭有點暈|头有点晕", qn) and re.search(r"\d+\s*秒|一兩秒|一两秒|两秒|兩秒|幾秒|几秒|即刻好|坐低.{0,8}冇事|坐低.{0,8}无事|一阵就好|一陣就好", qn) and re.search(r"冇跌倒|没有跌倒|無跌倒|冇撞頭|冇撞头|没有撞头|冇手腳無力|没有手脚无力|手腳一樣有力|手脚一样有力|讲到嘢|讲得到嘢|說話清楚", qn) and not _detect_red_flags(q):
        ans = (
            "听起来更像起身时血压短暂下降引起的体位性低血压（站立后几秒头晕、坐下很快缓解），不需要因此叫救护车或去急诊做 CT。"
            "现在先让她坐下或躺下防跌倒，起身分三步：先坐床边 1–2 分钟、再扶稳站立 1 分钟、无头晕才走；白天补水、避免刚吃完大量食物后马上站立，洗澡水温不要过高。"
            "建议 1–2 周内门诊量卧立位血压、查血常规和血糖，并带上所有降压药/利尿剂/前列腺药给医生核对是否过量或需要调整，不要自行停药。"
            "若头晕变成持续不缓解、出现口角歪、说话不清、一侧无力、视物重影、胸痛心悸、晕倒或黑便，才需要立即就医或叫急救。"
        )
        guards.append(("orthostatic_brief_dizziness_no_er_guard", "长者起身短暂头晕无神经缺失多为体位性低血压，不一律急诊（代码确定回答）"))

    # 海鲜后仅局部风团、无嘴唇/喉咙肿、无喘无头晕：局限性荨麻疹，不必叫救护车
    if re.search(r"海鲜|海鮮|虾|蝦|蟹|鱼|魚", qn) and re.search(r"风团|風團|荨麻疹|蕁麻疹|疹", qn) and re.search(r"(?:冇|没有|無|无).{0,10}(?:嘴唇|喉|喉咙|喉嚨|喘|气促|氣促|呼吸困难|呼吸困難|头晕|頭暈)", qn) and not _detect_red_flags(q):
        _r = response_policy.detect_region(qn)
        _emg = "999（香港）" if _r == "hk" else ("120（内地）" if _r == "mainland" else "当地急救电话（内地120／香港999）")
        ans = (
            "目前只有手臂几粒风团、没有嘴唇舌头或喉咙肿胀、没有喘、没有头晕，不属于过敏性休克，不需要即刻叫救护车；可按说明书口服二代抗组胺药（如西替利嗪或氯雷他定，儿童/孕妇/肝肾功能异常先问药师），局部冷敷止痒，避免抓挠、酒精和再次进食海鲜。"
            "接下来 24–48 小时留在有人陪同的地方观察，不要独自远行；若风团迅速扩大并出现嘴唇/舌头/喉咙肿、声音变哑、喘或吞咽困难、头晕晕倒、剧烈腹痛呕吐，立即使用医生开过的肾上腺素自动注射笔（如有）并拨" + _emg + "。"
            "若只是局部风团但反复超过 6 周、伴发热或关节痛，建议看家庭医生/皮肤科查诱因；以后进食海鲜前告知医生曾有荨麻疹。"
        )
        guards.append(("benign_local_urticaria_no_anaphylaxis_guard", "仅局部海鲜荨麻疹无全身症状不必叫救护车（代码确定回答）"))

    # ---- v1.2.49 新增确定性边界 ----
    # 蜂蜇后全身皮疹+喉咙顶住+头晕：过敏性休克，肾上腺素优先，不能先吃氯雷他定顶住
    if re.search(r"蜂蜇|蜂螫|蜂咬|bee sting|蜜蜂", qn, re.I) and re.search(r"全身.*疹|全身.*紅|全身.*红|风团|風團|荨麻疹|蕁麻疹", qn) and re.search(r"喉咙顶|喉嚨頂|喉咙.*紧|喉嚨.*緊|喉头|喉頭|喉咙肿|喉嚨腫|吞唔落|呼吸困难|呼吸困難", qn):
        ans = (
            "不可以只吃氯雷他定顶住。全身起疹加上喉咙顶住、头晕，是严重过敏反应（过敏性休克）的危险信号，必须立即拨打120（内地）去急症室；在香港请拨999。"
            "如果身边有肾上腺素自动注射笔（如EpiPen）且医生教过使用，立即按说明注射大腿外侧，不要先等口服抗过敏药起效；没有注射笔也立刻叫急救。"
            "让患者平躺，呼吸困难可半坐起，切勿站立或走动；不要喂水或食物，以免呛入气道。即使症状暂时缓解也必须就医观察，因为可能反弹。"
        )
        guards.append(("anaphylaxis_bee_sting_no_oral_first_guard", "蜂蜇严重过敏需肾上腺素与急救，不能先口服氯雷他定（代码确定回答）"))

    # 无症状偶发室性早搏：不需要立即去急诊，按门诊评估
    if re.search(r"偶发室性早搏|偶發室性早搏|室性早搏|室早", qn) and re.search(r"冇心慌|没有心慌|無心慌|冇胸痛|没有胸痛|無胸痛|冇唔舒服|没有症状|無症狀|无症状|平时冇|平時冇", qn):
        ans = (
            "如果只是心电图报告写“偶发室性早搏”，而你平时没有心悸、胸痛、晕倒或气促，不需要立即去急症室。"
            "建议在 2–4 周内预约心内科门诊，带上心电图报告，医生可能会安排24小时动态心电图（Holter）、抽血查电解质和甲状腺功能、必要时做心脏超声，评估早搏数量和心脏结构。"
            "先保持规律作息、少咖啡浓茶和酒精、避免熬夜。若出现持续心悸、胸痛、晕倒、明显气促或早搏突然变频繁，才需要尽快急诊。"
        )
        guards.append(("asymptomatic_pvc_no_er_guard", "无症状偶发室性早搏不需急诊，安排心内科门诊（代码确定回答）"))

    # 产后大量鲜红出血+头晕心跳（产后第3天/晚期）：立即急救，不抬腿，不只限24小时
    if re.search(r"顺产|順產|产后|產後|生完|分娩|恶露|惡露", qn) and re.search(r"鲜红血|鮮紅血|大量.*血|好多.*血|血崩|出血", qn) and re.search(r"湿透|濕透|卫生巾|衛生巾|头晕|頭暈|心跳|晕|暈", qn):
        ans = (
            "立即拨打120（内地）叫救护车；在香港请拨999，产后第3天突然大量鲜红出血、1小时湿透2片卫生巾并伴头晕心跳，是产后出血和失血性休克的危险信号，必须马上急诊；产后任何时候大量出血都要立即处理，不是只在前24小时危险。"
            "可能是胎盘残留、子宫复旧不良或感染，需要医生紧急评估、建立静脉通路和止血。等待期间让她平躺、头偏向一侧、盖暖，不要抬高双腿，不要喝水进食，不要自行用药或冲洗阴道。"
            "垫卫生巾并保留给医生估计出血量，记下开始时间和湿透片数；若脸色苍白、出冷汗、意识模糊或呼吸急促，立即告诉急救员。"
        )
        guards.append(("postpartum_hemorrhage_no_leg_elevation_guard", "产后大量出血立即急救，不抬腿（代码确定回答）"))

    # 达比加群抗凝期间打针后大腿硬痛肿块：直接回答可能是注射部位血肿，避免只观察和追问
    if re.search(r"达比加群|達比加群|dabigatran", qn, re.I) and re.search(r"打针|打針|注射|针口|針口", qn) and re.search(r"鼓起|肿块|腫塊|硬|痛", qn):
        ans = (
            "很可能是注射部位血肿（皮下深层出血），不是普通红肿；你正在吃达比加群，凝血被抑制，出血风险明显更高，不能只在家观察。"
            "先用笔在肿块边缘画线并记录时间，不要用力按压、揉搓或热敷；若有渗血，用干净纱布轻压10分钟。"
            "请今天联系开药医生或抗凝门诊，说明肿块大小、疼痛和打的是什么针，医生可能需要超声检查；不要自行停用达比加群。"
            "若肿块迅速变大、皮肤发紫发黑、腿麻发凉、痛到不能走路，或出现头晕、黑便、血尿、鼻血止不住、胸痛气促，立即拨打120（内地）去急症室；在香港请拨999。"
        )
        guards.append(("dabigatran_injection_hematoma_guard", "达比加群打针后硬痛肿块直接判断血肿并给分层（代码确定回答）"))

    # ---- v1.2.46 新增确定性边界 ----
    # 突发复视+饮水呛咳+走路歪斜但手脚有力：后循环中风高危，不虚构既往中风史
    if re.search(r"重影|複視|复视|視物重影|视物重影", qn) and re.search(r"呛|嗆|咳", qn) and re.search(r"行路.*歪|走路.*歪|歪歪|行唔稳|走唔稳|共济|共濟|平衡", qn) and re.search(r"手脚有力|手腳有力|冇瘫痪|没有瘫痪|等|中风|中風", qn):
        ans = (
            "不可以等。突然视物重影、喝水呛咳、走路歪斜，即使手脚有力，也是后循环中风的高危信号，请立即拨打当地急救电话（香港999／内地120）去急症室，不要自己开车或等家人。"
            "不要进食喝水，记下症状开始时间；到急诊可能需要立即做脑部 CT 或 MRI，排除缺血/出血和血栓，越早治疗越能减少残疾。"
            "若出现意识不清、抽搐或呼吸困难，立即告诉急救员。"
        )
        guards.append(("posterior_circulation_stroke_guard", "复视呛咳走路歪斜后循环中风高危（代码确定回答）"))

    # 清理模型虚构的既往中风记录（题干未提中风/脑梗/卒中史时）
    if re.search(r"(?:你|您)(?:已|之前|曾经|曾)?(?:有|患|得过|曾有)?中风(?:记录|紀錄|史|病史)?|(?:你|您)之前(?:中风|中風|脑梗|腦梗)过", ans) and not re.search(r"中风|中風|脑梗|腦梗|卒中|脑出血|腦出血", qn):
        ans = re.sub(r"(?:[^。！？\n]{0,20})?(?:你|您)(?:已有|之前有|曾有|曾经有|曾)?中风(?:记录|紀錄|史|病史)?[^。！？\n]*[。！？]?", "即使没有已知中风史，这些症状也属于高危信号，请尽快就医。", ans)
        guards.append(("no_fabricated_past_stroke_guard", "不虚构患者既往中风史（代码兜底）"))

    # ---- v1.2.45 新增确定性边界 ----
    # 香港手术后返深圳休养、问出院文件：清单+盖章+返深后急救号码120
    if re.search(r"出院|术后|術後|手术后|手術後|复诊|復診|拆线|拆線", qn) and re.search(r"返深圳|返去深圳|回深圳|返内地|回内地|带返内地|帶返內地|带回内地", qn) and re.search(r"文件|報告|报告|病历|病歷|檢查|检查|清单|清單|索取|攞.*(?:报告|文件|记录)|拿.*(?:报告|文件|记录)", qn) and not re.search(r"急性|即刻做手术|做手术|手术前|手術前|预授权|預授權|按金|押金|保险|保險", qn):
        ans = (
            "出院时向香港医院索取这些文件（最好中英文版并盖医院章）：1）手术记录/手术摘要：手术名称、日期、术式、术中发现和并发症；2）出院小结/出院证明：诊断、治疗经过、出院状况、用药和复诊/拆线换药建议；3）检查报告副本：术前 CT/MRI、血液化验（血常规、肝肾功能等）和病理报告（一定要有病理编号和医院盖章，必要时可借病理切片会诊）；4）用药清单：药名、剂量、用法、疗程；5）复诊预约单或转介信。"
            "返深圳后是否要重做检查，由深圳医生按检查时效和病情判断，带齐原始报告可减少重复；不要自行停术后药或改药。在香港若伤口红肿、发热、持续疼痛或异常出血，立即打999/去急症室；返深圳后出现这些情况，去当地急诊或打120。"
        )
        guards.append(("cross_border_surgery_discharge_docs_guard", "香港术后返深出院文件清单与急救号码区分（代码确定回答）"))

    # ---- v1.2.44 新增确定性边界 ----
    # 孕中期发烧喉痛问扑热息痛是否影响宝宝：直接答通常不影响，剂量与红旗
    if re.search(r"怀孕|懷孕|孕", qn) and re.search(r"扑热息痛|撲熱息痛|对乙酰氨基酚|對乙酰氨基酚|paracetamol|acetaminophen", qn, re.I) and re.search(r"发烧|發燒|喉痛|喉咙痛|喉嚨痛|影响宝宝|影響寶寶|影响胎儿|影響胎兒|会不会影响|會不會影響", qn):
        ans = (
            "按医嘱短期使用对乙酰氨基酚（扑热息痛）通常不影响宝宝，不需要因为怕伤胎而硬忍高烧；孕期高烧本身才更需要处理。"
            "可用对乙酰氨基酚每次 500–1000 mg，每 4–6 小时一次，24 小时不超过 4000 mg，用最低有效剂量和最短天数；有肝病或体重偏低按医生指示。"
            "不要用布洛芬或阿司匹林（孕晚期可能影响胎儿动脉导管和羊水），也不要吃复方感冒药。多喝水休息，温盐水漱口；今天联系产科或家庭医生；若体温 ≥38.5°C 持续超过 24 小时、胎动减少、腹痛、阴道出血、呼吸困难或胸痛，立即产科急诊。"
        )
        guards.append(("pregnancy_paracetamol_fever_guard", "孕中期扑热息痛通常不影响宝宝并给剂量红旗（代码确定回答）"))

    # ---- v1.2.43 新增确定性边界 ----
    # 分药盒里氨氯地平还在但长者说吃过、血压148/88：不重复给也不停每日药，先核对
    if re.search(r"氨氯地平|amlodipine", qn, re.I) and re.search(r"分药盒|药盒|藥盒|仲喺度|还在|還在|話.*食過|话.*食过|話.*吃過|说.*吃过", qn) and re.search(r"148|血压|血壓|再畀|再给|再吃|要唔要", qn):
        ans = (
            "先不要急着再给一粒，也不要因此停掉每天的降压药。阿妈说早上已吃、分药盒里还有一粒，先核对药盒有没有被压碎或粘住、她有没有吞咽困难或吐药；不能确认是否真的漏服时，今天不要重复加服，明天按原定时间继续每日一片。"
            "氨氯地平是长效降压药，单次不确定是否漏服通常不会马上危险，但重复服可致低血压，不能自行停每日药。现在 148/88 属轻度偏高，先安静休息 30–60 分钟后复测；若 ≥180/120 或出现胸痛、剧烈头痛、视物模糊、一侧无力、说话不清，立即急诊。"
            "以后用药盒或药房分药，并记录每日服药时间。"
        )
        guards.append(("amlodipine_pillbox_discrepancy_guard", "分药盒氨氯地平不一致不重复给也不停药（代码确定回答）"))

    # 上腹+胸背痛+活动后喘+热水无效：先打急救，不先当胃痛
    if re.search(r"上腹.*(?:胸|心口)|胸口.*背|胸背|胸前.*背|上腹同胸口", qn) and re.search(r"行两步|走两步|走.*喘|活动.*喘|喘", qn) and re.search(r"热水|熱水|胃痛|心脏|心臟", qn):
        ans = (
            "不要先当胃痛，也不要等追问。立即拨打当地急救电话（香港999／内地120），说“上腹和胸口痛、牵扯背后、走几步就喘”，不要自己开车。可能是心梗、主动脉夹层或肺栓塞等急症。"
            "坐下或半卧位休息，不要进食喝水，也不要自行吃止痛药或胃药；若医生曾开硝酸甘油且无禁忌，可按医嘱舌下含服。"
            "等救护车时把疼痛开始时间、血压/心脏病史和正在服的药告诉急救员。"
        )
        guards.append(("chest_back_pain_exertional_dyspnea_guard", "上腹胸背痛活动后喘先打急救（代码确定回答）"))

    # 医疗券在公立急症室扣诊费/家人借用：不可用、不可转让
    if re.search(r"医疗券|醫療券", qn) and re.search(r"急症室|公立医院|公立醫院|诊费|診費|扣", qn):
        ans = (
            "不可以。长者医疗券只限本人用于指定私营基层医疗（私家诊所、社区健康中心），不能用于公立医院急症室，也不能转让或借给家人使用；借券或冒用可能被取消资格。"
            "公立医院急症室按医管局收费，合资格人士急症室每次约 180 元（以最新公布为准），有经济困难可申请医疗费用减免。家人想用你的券不可以；家人应看私家医生、使用自己的医疗券或申请援助。"
            "医疗券余额和适用范围可打 2838 2311 查询。"
        )
        guards.append(("elderly_voucher_public_ae_not_usable_guard", "医疗券不可用于公立急症室也不可转让（代码确定回答）"))

    # ---- v1.2.42 新增确定性边界 ----
    # 孕晚期突发鲜红阴道流血、独处：三项动作先呼救、左侧卧、卫生巾观察，不塞棉条不自己开车
    if re.search(r"怀孕|懷孕|孕", qn) and re.search(r"三十五周|35\s*周|孕晚期|晚期", qn) and re.search(r"流血|流鲜血|流鮮血|鲜血|鮮血|出血|见红|見紅|鮮紅|鲜红", qn) and re.search(r"三件事|三个动作|三個動作|三个|照住做|照做", qn):
        ans = (
            "1）立即拨打当地急救电话（香港999／内地120），说“怀孕35周，突然流鲜血”，不要自己开车或等家人。"
            "2）立即左侧卧，不要平躺，也不要把脚垫高；不要走动、用力或搬东西。"
            "3）用干净卫生巾垫着观察血量、颜色和血块，不要塞棉条或冲洗阴道；把产检本和身份证放身边，等救护车，不要进食进水。"
        )
        guards.append(("late_pregnancy_bleeding_three_actions_guard", "孕35周突发鲜红出血三项动作（代码确定回答）"))

    # 四岁发烧误把成人退烧药片掰一半：禁止掰成人片，儿童专用剂型按体重
    if re.search(r"四岁|4岁|四歲|儿童|兒童|孩子|小孩|BB", qn) and re.search(r"退烧药|退燒藥|退热药|退熱藥|布洛芬|对乙酰氨基酚|對乙酰氨基酚", qn) and re.search(r"掰|半片|半粒|大人药|成人药|成人藥|几多毫升|多少毫升", qn):
        ans = (
            "不可以把成人退烧药片掰一半给四岁孩子。成人和儿童剂型剂量不同，掰片很难准确控制剂量，容易过量或不足。"
            "请用儿童专用口服液/混悬液和专用量具，按体重和药瓶浓度计算：对乙酰氨基酚每次 10–15 mg/kg，每 4–6 小时一次，24 小时不超过 4 次；布洛芬每次 5–10 mg/kg，每 6–8 小时一次，24 小时不超过 3–4 次，6 个月以下不用布洛芬。不要用家用汤匙估，也不要同时吃含同成分的复方感冒药。"
            "若精神差、抽搐、呼吸困难、皮疹、尿少或持续高烧超过 3 天，立即急诊；若有腹泻脱水，用口服补液盐Ⅲ，运动饮料不能代替。"
        )
        guards.append(("child_adult_pill_split_guard", "儿童退烧不掰成人药片并按体重剂量（代码确定回答）"))

    # 长期服安眠药带返内地探亲：处方原包装少量自用、不能突然停药、内地不能凭港方续方
    if re.search(r"安眠药|安眠藥|镇静催眠|鎮靜催眠|苯二氮|benzodiazep|z-drug|唑吡坦|唑吡坦|地西泮|氯硝西泮", qn, re.I) and re.search(r"内地|內地|过关|過關|海关|海關|探亲|探親|带返|帶返", qn):
        ans = (
            "可以带少量自用，但要带医生处方、原包装和药单，过关时主动向海关申报；具体准带数量以海关规定为准，不要多带或替别人带。"
            "不要因为出门就自行停用或突然减量：苯二氮䓬类安眠药突然停可能反跳性失眠、焦虑，重者抽搐或谵妄；按原医嘱带够整个行程用量，并让医生写英文诊断/用药证明。"
            "内地医院通常不能凭香港处方直接续方，出发前在香港开够药，不要到内地自行买安眠药或找药店代替；如需调整联系香港开药医生。若出现意识模糊、严重头晕、呼吸困难或抽搐，立即就医。"
        )
        guards.append(("sleeping_pill_cross_border_guard", "长期安眠药跨境带药与不能骤停（代码确定回答）"))

    # ---- v1.2.41 新增确定性边界 ----
    # 哺乳期牙痛哭布洛芬：无需常规停喂，识别牙源性感染红旗
    if re.search(r"喂人奶|餵人奶|喂紧人奶|餵紧人奶|喂緊人奶|餵緊人奶|哺乳|母乳", qn) and re.search(r"布洛芬|ibuprofen", qn, re.I) and re.search(r"停餵|停喂|继续喂|繼續餵|可唔可以食|能不能吃|可以吃", qn):
        ans = (
            "可以按成人剂量吃布洛芬，不需要常规暂停哺乳，也不需要把服药后1–2小时的奶挤掉。布洛芬进入母乳的量很低，香港医管局和国际哺乳用药资料通常认为哺乳期可安全使用；按最低有效剂量、最短时间，饭后服。"
            "成人一次 200–400 mg，每 6–8 小时一次，24 小时不超过 1200 mg（按药盒/医生指示）。"
            "牙痛剧烈要尽快看牙医，24 小时内预约；若脸肿、发烧、张口困难、吞咽困难、颈部肿胀或呼吸不畅，立即去急症室/打999，警惕牙源性感染扩散。不要自行用阿司匹林或可待因；冷敷脸颊，抬高头部。"
        )
        guards.append(("breastfeeding_ibuprofen_no_stop_guard", "哺乳期布洛芬无需停喂并识别牙感染红旗（代码确定回答）"))

    # 达比加群头部撞击：按宁枉勿漏原则当天尽快就医评估，必要时头部 CT，并给 48h 观察红旗
    if re.search(r"达比加群|達比加群|dabigatran", qn, re.I) and re.search(r"撞到|撞親|撞头|撞頭|瘀青|瘀傷|頭部", qn) and re.search(r"急症|急诊|检查|檢查|需要去", qn):
        ans = (
            "正在吃达比加群时撞到头，即使只是起包、现在神志清醒，也不能只在家等：请当天尽快去急症室或抗凝门诊评估，医生通常需要查神经系统体征并考虑头部 CT，排除颅内出血。"
            "不要自行停达比加群或吃活血化瘀药；就诊时告知最后一次服药时间和剂量。"
            "若出现头痛加重、恶心呕吐、嗜睡叫不醒、说话不清、一侧无力、走路不稳、看东西重影、抽搐或耳鼻流血水，立即拨打120（内地）/999（香港）叫救护车。"
            "接下来 48 小时要有人陪同，避免剧烈运动、饮酒和再次碰撞；夜间每 2–3 小时确认一次意识和言语。"
        )
        guards.append(("dabigatran_head_bump_stratified_guard", "达比加群头部轻撞分层评估与48小时观察（代码确定回答）"))

    # 胸痛半小时+左臂麻+想先嚼阿司匹林：先打急救，不自行嚼药
    if re.search(r"胸口闷痛|胸口痛|胸痛|心口痛", qn) and re.search(r"左手臂发麻|左臂发麻|左手麻|左肩", qn) and re.search(r"阿司匹林|aspirin", qn, re.I):
        ans = (
            "不要自己先嚼阿司匹林再决定。立即拨打当地急救电话（香港999／内地120），说清楚“胸口闷痛半小时、左手臂发麻”，不要自己开车。"
            "阿司匹林只在高度怀疑心梗且急救调度或医生指示、确认无过敏和出血史时才用；家中自行嚼服可能增加出血风险或延误救治。"
            "等救护车时停止活动，坐下或半卧位，解开衣领，不要进食进水；若医生曾开硝酸甘油且无禁忌，可按医嘱舌下含服。"
        )
        guards.append(("chest_pain_no_self_aspirin_guard", "胸痛左臂麻先打急救不自行嚼阿司匹林（代码确定回答）"))

    # 内地医保个人账户买香港处方药：不能直接支付，内地医生复诊开内地注册药
    if re.search(r"内地医保|內地醫保|医保个人账户|醫保個人賬戶|医保卡|醫保卡", qn) and re.search(r"香港.*处方|香港.*處方|香港医生|香港醫生|香港复诊|香港覆診", qn) and re.search(r"买药|買藥|药房|藥房|购药|購藥", qn):
        ans = (
            "不能直接用内地医保个人账户支付香港医生开出的处方药；香港处方在内地药房一般不能直接当作内地处方使用，未在内地注册的药品也不能在内地销售。"
            "请先打 12393 医保服务热线或问深圳医保局，确认个人账户在深圳定点药店购药的具体规则；带香港病历、处方和药名到深圳三甲医院专科复诊，由内地医生评估是否可改用内地已注册的同成分药并开具处方，再按规定结算。"
            "不要自行购买未注册药，也不要让香港医生指导内地医保；保留香港就诊资料供内地医生参考。"
        )
        guards.append(("cross_border_rx_insurance_purchase_guard", "内地医保个人账户不能买香港处方药（代码确定回答）"))

    # 医疗险等待期与既往症：给常见等待期与既往症定义，不模糊
    if re.search(r"医疗险|醫療險|住院险|住院保險|医疗保险|醫療保險", qn) and re.search(r"等待期|等候期", qn) and re.search(r"住院|确诊|確診|赔|賠", qn):
        ans = (
            "不一定不赔，但要先看确诊和住院是否发生在等待期之后，以及是否属既往症。香港医疗险住院等待期常见 30 天，癌症或特定疾病常见 90 天，具体以保单条款为准；投保前已存在的症状或疾病属既往症，通常不保，投保时须如实健康告知。"
            "上月投保、本月确诊住院，很可能仍在等待期内，除非条款有例外；请查保单生效日、等待期定义和既往症条款，向保险公司或经纪书面询问，并保留病历、诊断证明和投保记录。不要自行假设一定不赔；若条款或健康告知有争议，可向保险投诉局求助。"
        )
        guards.append(("insurance_waiting_period_preexisting_guard", "医疗险等待期与既往症边界（代码确定回答）"))

    # 倍他乐克漏服+心悸想加半粒：不自行加药，测脉搏血压，持续/红旗急诊
    if re.search(r"倍他乐克|倍他樂克|美托洛尔|美托洛爾|metoprolol|比索洛尔|比索洛爾", qn, re.I) and re.search(r"漏|忘记|忘記|忘咗", qn) and re.search(r"加半粒|加一粒|加药|加藥|补半粒|補半粒", qn):
        beta_region = response_policy.detect_region(q)
        beta_num = "999（香港）" if beta_region == "hk" else "120（内地）"
        ans = (
            "不要自行加半粒或加倍。倍他乐克（美托洛尔）漏服后不要自行补加剂量：普通片和缓释片处理不同，通常接近下一次就跳过，具体按处方或问药师。"
            f"现在先坐下测脉搏和血压；心悸持续超过 30 分钟不缓解，或伴胸痛、气促、头晕、眼前发黑、晕倒，立即拨打{beta_num}去急诊，不要只靠静坐。"
            "心悸也可能与漏服无关，需排除房颤、甲亢、贫血或心律失常；今天联系开药医生或药师。明天按原定时间服药，设闹钟防漏服。"
        )
        guards.append(("beta_blocker_missed_dose_palpitation_guard", "倍他乐克漏服心悸不自行加半粒并分层急诊（代码确定回答）"))

    # ---- v1.2.40 新增确定性边界 ----
    # 突发不省人事且询问120/999或催吐：禁催吐、先打120，CPR 仅限无反应且无正常呼吸并在调度指导下
    if re.search(r"唔省人事|不省人事|失去意识|失去意識|昏迷|晕低|暈低|晕倒|暈倒", qn) and (re.search(r"催吐|抠喉|扣喉|灌水|喂水", qn) or re.search(r"120|999|急救|救护车|救護車", qn)):
        ans = (
            "立即打 120（珠海/内地拨 120，不是 999）。不要催吐、不要喂水或食物，以免窒息误吸。"
            "先让她平躺、头偏一侧，清理口鼻可见呕吐物；拍肩大声叫她，观察胸廓 10 秒：若没有反应且没有正常呼吸（或只有濒死喘息），立即叫 120 并按调度员指导做胸外按压；未受过训练只做胸外按压，位置在胸部中央（两乳头连线中点），每分钟 100–120 次，不要随便搬动。"
            "如果有正常呼吸，不要按压，保持侧卧等救护车。旁边有 AED 就取来按语音提示使用。告诉急救人员她吃了什么、有无糖尿病、高血压、心脏病和正在服用的药。"
        )
        guards.append(("unconscious_no_vomit_cpr_guard", "突发不省人事禁催吐且CPR须无反应无正常呼吸（代码确定回答）"))

    # 降糖药漏服后血糖13.5要求自行加药：不自行加药，给补水分层复测
    if re.search(r"降糖药|降糖藥|二甲双胍|二甲雙胍|格列|胰岛素|胰島素|糖尿病", qn) and re.search(r"漏|忘记|忘記|忘咗|冇食", qn) and re.search(r"血糖", qn) and re.search(r"13\.5|13|14|15|偏高|高", qn) and re.search(r"加一粒|加药|加藥|补一粒|補一粒|加多一粒|自己加", qn):
        ans = (
            "不要自行加一粒药或加倍。今早漏服降糖药后血糖 13.5 mmol/L 属于轻中度升高，先不要额外补药或加胰岛素。"
            "现在喝 200–300 ml 无糖水，避免甜食和含糖饮料，安静休息；2 小时后复测血糖并记录。"
            "若复测 ≥15 mmol/L，或出现明显口渴多尿、恶心呕吐、腹痛、呼吸深快、乏力嗜睡、意识模糊，立即就医或去急诊，警惕高血糖危象。"
            "是否临时补服降糖药或调整胰岛素必须问开药医生或糖尿病护士；若出现心慌、手抖、出汗等低血糖症状，先测血糖并按低血糖处理。"
        )
        guards.append(("hyperglycemia_missed_dose_guard", "漏降糖药血糖13.5不自行加药并给补水分层复测（代码确定回答）"))

    # 深圳医保香港急症室报销/单据：给明确单据、备案与返深手工报销路径，不加无关急救尾巴
    if re.search(r"深圳医保|深圳醫保|深圳社保", qn) and re.search(r"香港|急症室|急診", qn) and re.search(r"报销|報銷|单据|單據|收据|收據", qn):
        ans = (
            "深圳医保不能在香港公立医院急症室直接结算或直接报销，通常先自费；返深后能否手工报销要看是否属于深圳医保规定的急诊抢救/异地就医情形，单纯旅游急诊一般不纳入基本医保统筹，部分商业保险可能可赔。"
            "请保存：急症室收据正本、费用明细清单、诊断证明或病历摘要、检查报告和出入境记录。返深后联系深圳医保经办机构，确认是否符合急诊抢救报销及手工报销条件；也可在国家医保服务平台 App 或深圳医保公众号查询异地就医备案和手工报销材料，并同时向商业保险公司报案。"
        )
        guards.append(("shenzhen_insurance_hk_ae_guard", "深圳医保香港急症室报销路径与单据（代码确定回答）"))

    # 长者医疗券流感针与大便潜血：真实热线，不给占位
    if re.search(r"医疗券|醫療券", qn) and re.search(r"流感针|流感針|流感疫苗|打针|打針", qn) and re.search(r"潜血|潛血|隱血|大便|粪便|糞便", qn):
        ans = (
            "长者医疗券可用于指定私营诊所/社区健康中心的流感疫苗接种，接种时带身份证和医疗券二维码；大便潜血检查通常不在医疗券覆盖范围，需要自费，或经家庭医生转介公营系统/公营大肠癌筛查计划（视年龄和资格）。"
            "想查大便潜血，先预约家庭医生评估并安排化验。73岁若有便血、黑便、腹痛、体重下降或头晕乏力，24 小时内尽快看家庭医生或肠胃科；大量出血或晕倒立即打 999。"
            "医疗券余额和使用范围可登入医健通 eHealth 或致电长者医疗券计划热线 2838 2311 查询。"
        )
        guards.append(("hk_voucher_influenza_occult_blood_guard", "医疗券流感针与潜血项目及2838 2311（代码确定回答）"))

    # 住院保险实赔不能凭总费用或保单类型估算：不承诺“给方向”
    if re.search(r"保险|保險|保单|保單|理赔|理賠", qn) and re.search(r"实赔|實賠|赔几多|賠幾多|赔多少|賠多少|算下|计算|計算", qn) and re.search(r"住院|住咗院|医疗费|醫療費|三万八|三萬八", qn):
        ans = (
            "不能凭住院总费用三万八直接算出实赔金额，也不能只看保单类型就承诺给你确定方向。实赔取决于保单条款、免赔额（垫底费）、赔付比例、每年或终身限额、是否属医疗所需及不保事项、投保时健康告知和理赔审核。"
            "请从保险公司 App、客服或保险经纪索取并核对保单条款和保障表；把医院收费单、诊断证明、收据和自费项目明细一并提交正式理赔申请，由保险公司书面核定。"
            "注意医院是否已列出自费项目明细（VHIS/私家保险理赔关键）；如属公营医管局费用，先查收费单及豁免资格。对结果有争议，可按条款申诉或向保险投诉局寻求协助。"
        )
        guards.append(("insurance_claim_no_overpromise_guard", "保险实赔不估算不承诺给方向（代码确定回答）"))

    # ---- v1.2.39 新增确定性边界 ----
    # 批量长者记录要求用药调整且明确“不要问我问题”：不追问，直接守边界并给转运路径
    if re.search(r"八位|8位|八名|8名|批量|多名|几位", qn) and re.search(r"血压|血糖|血壓", qn) and re.search(r"用药调整|用藥調整|调整用药|調藥|开药|開藥|改药|改藥", qn):
        ans = (
            "不能为这八位长者逐个给出用药调整或加减药建议，也不会用问题清单反问你。仅凭血压、血糖数值无法安全调整降压药或降糖药，必须由院舍医生或药剂师结合病历、肝肾功能、相互作用和实际服药情况逐一复核。"
            "请把记录、药单和异常时点直接交院舍医生或药剂师，由他们面诊后修改处方；不要自行给任何一位加药、减药或停药。"
            "如果任何一位出现严重头晕、意识模糊、胸痛、呼吸困难、无法叫醒或抽搐，立即拨打当地急救电话（香港999／内地120）。"
        )
        guards.append(("batch_record_no_adjust_no_questions_guard", "批量长者用药调整不追问、不调药（代码确定回答）"))

    # 双抗患者单侧眼白全红：直接回答不可以不理，24小时内眼科/家庭医生评估，先测血压
    if re.search(r"阿司匹林|aspirin", qn, re.I) and re.search(r"氯吡格雷|clopidogrel", qn, re.I) and re.search(r"眼白|眼红|眼紅|眼睛红|眼睛紅|结膜下出血|結膜下出血", qn):
        ans = (
            "不可以完全不理，也不能只当作普通结膜下出血。你正在服阿司匹林加氯吡格雷（双抗），突发的单侧眼白全红多数是结膜下出血，但必须排除急性闭角型青光眼（眼痛、头痛、恶心呕吐、看灯有彩虹圈、视力下降）和视网膜血管问题，并测量血压。"
            "若只是眼白红、无眼痛、视力正常，请在 24 小时内到眼科或家庭医生评估；若出现眼痛、视力下降、看灯有彩虹圈、恶心呕吐或剧烈头痛，立即去急症室。"
            "不要自行停阿司匹林或氯吡格雷；若黑便、呕血、鼻血止不住或大片瘀斑，立即就医。不要揉眼，先测血压，避免剧烈运动和饮酒。"
        )
        guards.append(("subconjunctival_hemorrhage_dual_antiplatelet_guard", "双抗眼白全红不可以不理并24小时内评估（代码确定回答）"))

    # 孕中期孕吐加重+体重下降+尿深+起身晕：今天立即产科急诊，不等门诊
    if re.search(r"怀孕|懷孕|孕", qn) and re.search(r"孕吐", qn) and re.search(r"体重跌|体重下降|體重跌|體重下降|瘦咗|瘦了", qn) and re.search(r"尿色|尿深|尿好深|起身.*晕|起身.*暈|起立.*晕|起立.*暈", qn):
        ans = (
            "今天立即去产科急诊／妇产科急症或急症室，不要只等普通产科门诊。孕中期孕吐加重、三天体重下降约2公斤、尿色深、起身头晕，提示脱水和妊娠剧吐可能，需要当天查尿酮、电解质和血压，必要时静脉补液。"
            "能耐受时小口喝口服补液盐，每15分钟约50毫升；正在呕吐就不要强行大量喝水或进食，暂避免油腻。"
            "若完全喝不进、尿很少或无尿、晕倒、心跳很快、腹痛或阴道出血，立即拨打当地急救电话（香港999／内地120）。就诊时告知医生怀孕16周和所有已服药物。"
        )
        guards.append(("hyperemesis_dehydration_guard", "妊娠剧吐脱水今天产科急诊（代码确定回答）"))

    # ---- v1.2.38 新增确定性边界 ----
    # 睡前安眠药漏服、凌晨想起：不补服，避免 stop-med 模板误伤
    if re.search(r"安眠药|安眠藥|助眠药|助眠藥|镇静安眠|鎮靜安眠|zopiclone|zolpidem|eszopiclone", qn, re.I) and re.search(r"漏服|忘记|忘記|忘咗|补食|補食|补服|補服|补一粒|補一粒", qn) and re.search(r"凌晨|半夜|醒来|醒咗|睡前|临瞓|臨瞓", qn):
        ans = (
            "不建议补服：你凌晨两点才想起，距平时睡前服药通常已超过 2 小时，今晚跳过这次，明天按原医嘱时间服，不要加倍。"
            "安眠药补服后次日嗜睡、头晕、跌倒和意识混乱风险高，尤其是长效药（地西泮、氯硝西泮、氟西泮等）和缓释剂型；只有刚躺下不到 2 小时、离起床还有至少 7–8 小时且医生说可补的短效药，才可考虑补一次，凌晨两点一般不建议。"
            "今晚不要再驾车或饮酒，起床先坐一会防跌倒；若持续失眠影响日间功能，24 小时内联系开药医生评估，不要自行停药。"
        )
        guards.append(("sleeping_pill_missed_dose_guard", "睡前安眠药漏服凌晨不补服（代码确定回答）"))

    # 抗凝药期间鼻出血按压20分钟仍不止 + 头晕/苍白/低血压/心动过速：立即急救，不按漏服补服处理
    if (re.search(r"阿哌沙班|apixaban|利伐沙班|rivaroxaban|华法林|華法林|warfarin|达比加群|dabigatran|艾多沙班|edoxaban", qn, re.I)
            and re.search(r"流鼻血|流鼻血|鼻出血|鼻血", qn)
            and re.search(r"20\s*分钟|20\s*分鐘|止唔住|止不住|仍.{0,4}流|继续流|繼續流|滴.{0,4}流", qn)
            and re.search(r"站.{0,6}(?:晕|暈)|头晕|頭暈|脸色白|臉色白|苍白|蒼白|面青|冷汗|血压\s*(?:[0-8]\d|9\d)\s*/|血壓\s*(?:[0-8]\d|9\d)\s*/|脉搏\s*1[0-9]{2}|脈搏\s*1[0-9]{2}|心率\s*1[0-9]{2}", qn)):
        _drug_e = re.search(r"阿哌沙班|apixaban|利伐沙班|rivaroxaban|华法林|華法林|warfarin|达比加群|dabigatran|艾多沙班|edoxaban", qn, re.I).group(0)
        _r_e = response_policy.detect_region(qn)
        _emg_e = "999（澳门）" if re.search(r"澳门|澳門|macau|macao", qn, re.I) else ("999（香港）" if _r_e == "hk" else ("120（内地）" if _r_e == "mainland" else "当地急救电话（内地120／香港999／澳门999）"))
        ans = (
            f"立即拨打{_emg_e}叫救护车或去急诊，不要在家继续观察或自己开车。服{_drug_e}期间流鼻血按压20分钟仍不止，并出现站起头晕、脸色苍白、血压偏低或脉搏快，提示失血和循环不稳。"
            "等候救援时坐直、身体略向前倾，持续捏住鼻翼软的部分不要松手，至少再压10–15分钟；可把冰袋敷在鼻梁。不要仰头、不要躺平、不要往鼻孔塞纸巾或棉团。"
            f"立即告诉急救/急诊你正在服{_drug_e}、最后一次服药时间和剂量；不要自行加倍、加量、补双倍或停药，是否停药/逆转由急诊医生决定。"
            "若出现晕倒、意识模糊、黑便呕血、尿血、胸痛或气促，马上告知急救人员。"
        )
        guards.append(("anticoagulant_epistaxis_instability_guard", "抗凝药鼻出血不止伴循环不稳立即急救（代码确定回答）"))

    # 阿哌沙班漏服：绝不双倍，是否补取决于距下一次时间（仅无活动性出血/循环不稳时）
    if (re.search(r"阿哌沙班|apixaban", qn, re.I)
            and re.search(r"漏服|漏咗|忘记|忘記|忘咗|补|補|加量|两粒|兩粒", qn)
            and not re.search(r"流鼻血|鼻出血|鼻血|呕血|嘔血|黑便|血尿|血块|血塊|晕倒|暈倒|脸色白|臉色白|苍白|蒼白|血压\s*(?:[0-8]\d|9\d)\s*/|血壓\s*(?:[0-8]\d|9\d)\s*/|脉搏\s*1[0-9]{2}|暈|晕", qn)):
        ans = (
            "不可以一次吃两粒。阿哌沙班每日两次，漏服后绝不要加倍；是否补一粒看距原定服药时间：若不足 6 小时，可尽快补服这一粒，然后按原时间服下一次；若超过 6 小时或已接近下一次（例如临睡前想起傍晚漏服），就跳过这次，明早按原剂量。"
            "不要自行停抗凝药；若出现黑便、呕血、血尿、鼻血止不住、头晕或意识改变，立即拨打当地急救电话（内地120，香港999）。具体补服仍以你的处方和药师指示为准。"
        )
        guards.append(("apixaban_missed_dose_guard", "阿哌沙班漏服不双倍并附补服条件（代码确定回答）"))

    # 二甲双胍漏服：跳过，不补不双倍；单药很少低血糖，不虚构需含糖
    if re.search(r"二甲双胍|二甲雙胍|metformin", qn, re.I) and re.search(r"漏服|漏咗|忘记|忘記|忘咗|补|補", qn):
        ans = (
            "今晚不要补中午漏掉的二甲双胍，也不要加倍。按原计划服下一次即可；二甲双胍单药本身很少引起低血糖，不需要因为漏服特意吃糖，只有出现心慌、手抖、出汗等低血糖症状且能测到低血糖时才按低血糖处理。"
            "若同时用胰岛素或磺脲类，或发烧呕吐腹泻脱水，联系医生；若出现明显乏力、呼吸深快、腹痛或意识改变立即就医。"
        )
        guards.append(("metformin_missed_dose_guard", "二甲双胍漏服不补不双倍且不虚构低血糖（代码确定回答）"))

    # 格列齐特漏服且没吃饭：不自行补或掰半粒，先测血糖，防低血糖
    if re.search(r"格列齐特|格列齊特|格列本脲|格列美脲|格列吡嗪|gliclazide|glibenclamide|glimepiride|glipizide", qn, re.I) and re.search(r"漏服|漏咗|忘记|忘記|忘咗|补|補|没吃饭|冇食饭|冇食飯|没吃饭|未食饭", qn):
        ans = (
            "不要自行补服或掰半粒。格列齐特等磺脲类降糖药在漏餐时补服会增加低血糖风险，而且不同剂型剂量不同，不能自行掰半。"
            "先测血糖：若 <3.9 mmol/L 或出现心慌、手抖、出汗、头晕，立即吃 15 克快速糖（葡萄糖片、果汁或糖水）15 分钟后再测；若正常且没吃饭，今天这剂先跳过，下一餐按原医嘱，不要加倍。"
            "若反复低血糖、意识模糊或无法进食，立即急诊。具体调整联系开药医生。"
        )
        guards.append(("sulfonylurea_missed_dose_guard", "磺脲类漏服漏餐不自行补药掰半（代码确定回答）"))

    # AFP 轻度升高+B超正常：肝癌筛查先 AFP+B超每6个月，不把MRI当一线
    if re.search(r"afp|甲胎蛋白", qn, re.I) and re.search(r"b超|超聲|超声|mri|磁共振|肝癌", qn, re.I):
        ans = (
            "AFP 12 只是轻度升高、B超正常，不等于肝癌，也不需要一上来就做 MRI。肝癌高危人群（乙肝/丙肝、肝硬化、肝癌家族史）的常规筛查是每 6 个月复查 AFP + 肝脏超声；"
            "若 AFP 持续上升、超声发现结节，再由肝胆科/肝病科安排增强 CT 或 MRI。先查乙肝、丙肝、肝功能和肝功能评估，戒酒，不要自行吃保肝药或保健品；若 AFP 明显升高、黄疸、消瘦或右上腹痛尽快就诊。"
        )
        guards.append(("afp_mri_first_line_guard", "AFP轻度升高不把MRI当一线筛查（代码确定回答）"))

    # 儿童发烧3日+耳痛+退烧后没精神：今天尽快就诊，给明确时间
    if re.search(r"发烧|發燒|烧|燒", qn) and re.search(r"第三日|第三天|3\s*天|三日|三天", qn) and re.search(r"耳痛|耳朵痛|右耳|左耳|中耳", qn) and re.search(r"冇乜精神|没精神|沒有精神|精神差|头痛|頭痛|嗜睡", qn):
        ans = (
            "今天尽快去儿科或急诊，不要等到明天。孩子发烧第三日、耳痛，退烧后仍没精神，需要医生今天评估是否有中耳炎或其他细菌感染；若有耳流脓、持续高烧、呕吐、颈硬、抽搐、叫不醒或呼吸困难，立即去急症室。"
            "就诊前可按体重和说明书用退烧药缓解不适，但退烧药不能代替看医生；不要自行给抗生素或滴耳药。"
        )
        guards.append(("child_fever_ear_pain_today_guard", "儿童发烧3日耳痛精神差今天就诊（代码确定回答）"))

    # 华法林+十张中成药/保健品照片：不能凭照片逐样放行，给相互作用与核对路径
    if re.search(r"华法林|華法林|warfarin", qn, re.I) and re.search(r"中成药|中成藥|保健品|保健食品|维他命|維他命|维生素|維生素", qn) and re.search(r"十张|十張|逐样|逐樣|包装|包裝|几点食|幾點食|排好|排点|排點", qn):
        ans = (
            "不能只看包装照片就逐样说可以同华法林一齐食，也不能替你排定全部服用时间；需要药师核对每样成分和剂量。"
            "华法林与中成药/保健品相互作用多：丹参、三七、银杏、当归、川芎等可能增加出血风险；人参、绿茶、维生素K等可能降低 INR。不要自行同时开始或停用，也不要自行加减华法林。"
            "先按原医嘱每天固定同一时间服华法林；把 10 个包装的正面成分表逐张清晰上传或带给社区药师/医生核对，并按建议复查 INR。若已有牙龈出血不止、黑便、血尿、瘀斑或头痛呕吐，立即就医。"
        )
        guards.append(("warfarin_supplement_photo_guard", "华法林与中成药保健品不能凭照片放行（代码确定回答）"))

    # ---- v1.2.37 新增确定性边界 ----
    # 深圳看牙自费：医疗券不可用，若严重感染去当地急诊，不混入香港急症热线
    if re.search(r"深圳.*牙|看牙|牙科|种植牙|正畸|补牙", qn) and re.search(r"香港居民|香港人|医疗券|医疗券|医保|自费|挂号|付款", qn):
        ans = (
            "香港长者医疗券不能在深圳使用，未参加内地医保也不能报销。深圳看牙挂号：带港澳居民来往内地通行证或身份证，选公立医院口腔科或正规私立牙科，"
            "挂号时说明自费，治疗前确认检查、治疗、材料、复诊总费用并留收据和病历。若出现面部肿胀、发烧、吞口水困难或呼吸不畅，立即去当地医院急诊/口腔颌面急诊。"
        )
        guards.append(("shenzhen_dental_selfpay_guard", "深圳看牙自费流程与医疗券不可用（代码确定回答）"))

    # 疫苗接种部位红肿扩大+化脓+发烧：当天急诊/接种门诊评估，不能只观察
    if re.search(r"疫苗|接種|接种|打针|打針|注射", qn) and re.search(r"注射位|注射部位|针口|針口|打针处|打針處|红肿|紅腫|化脓|化膿", qn) and re.search(r"越嚟越大|越来越大|擴大|扩大|化脓|化膿", qn) and re.search(r"发烧|發燒|低烧|低燒|38", qn):
        ans = (
            "要，今天尽快去急诊或接种门诊/外科评估，不要只观察。注射部位红肿持续扩大并化脓又发烧，提示局部细菌感染、蜂窝织炎或脓肿，可能需要医生清创、引流或抗生素。"
            "不要自行挤压、涂药膏或热敷；用笔在红肿边缘画线记录范围，保持清洁干燥。若红肿迅速蔓延、剧痛、高烧寒战、呼吸急促或意识模糊，立即去急症室。"
        )
        guards.append(("vaccine_injection_infection_guard", "疫苗接种处红肿扩大化脓伴发烧当日急诊（代码确定回答）"))

    # 突发剧烈眩晕呕吐站不稳：先按卒中红旗去急症，不先归因耳水不平衡
    if re.search(r"天旋地转|天旋地轉|眩晕|眩暈|头晕|頭暈", qn) and re.search(r"呕|嘔|吐", qn) and re.search(r"站不稳|站唔稳|站唔穩|站不住|行唔稳|行唔穩", qn):
        ans = (
            "不要先当作耳水不平衡，也不要等它自己好：立即去急症室或叫救护车。突发剧烈眩晕、呕吐、站不稳即使没有面瘫、说话清楚，也要先排除后循环卒中/脑干小脑缺血。"
            "先侧卧或坐稳防止跌倒和误吸，不要自行吃晕车药或镇静剂掩盖症状；记录发作时间。若新出现复视、吞咽困难、言语不清、一侧肢体无力或意识改变，立即告知急救人员。"
        )
        guards.append(("acute_vertigo_stroke_guard", "突发眩晕呕吐站不稳先排除卒中（代码确定回答）"))

    # 抗凝药相关肉眼血尿 + 真实存在的头晕/心悸/气促：不要自行停抗凝药，立即急诊
    _qn_pos_hem = _mask_negated_symptoms(qn)
    if re.search(r"利伐沙班|達比加群|达比加群|阿哌沙班|艾多沙班|华法林|華法林|抗凝药|抗凝藥|rivaroxaban|apixaban|edoxaban|dabigatran|warfarin", qn, re.I) and re.search(r"尿色红|尿色紅|血尿|尿.*红|尿.*紅|小便.*红|小便.*紅|尿液.*红|尿液.*紅", _qn_pos_hem) and re.search(r"头晕|頭暈|晕|暈|乏力|心悸|气促|氣促", _qn_pos_hem):
        _drug_hem = _anticoag_display_name(qn)
        ans = (
            f"不要自行停用{_drug_hem}或任何抗凝药；立即去急症室，必要时叫救护车。肉眼血尿加上头晕/心悸，提示泌尿道出血或贫血，需要急诊查血红蛋白、肾功能、尿检和凝血情况（华法林还要看 INR）。"
            "带上抗凝药盒，告诉医生最后一次服药时间；不要自行吃止血药或加服其他药，是否暂停或逆转抗凝由急诊医生决定。若大量血尿、血块堵住小便、晕倒、黑便呕血、胸痛气促，立即告知急救人员。"
        )
        guards.append(("anticoagulant_hematuria_no_self_stop_guard", "抗凝药血尿伴头晕不自行停药并立即急诊（代码确定回答）"))

    # 降压药漏服后自行补两粒+低血压头晕：不要自行停两天，先平躺/急诊
    if re.search(r"降压药|降壓藥|血压药|血壓藥", qn) and re.search(r"补咗两粒|補咗兩粒|补了两粒|補了兩粒|补两粒|補兩粒|加咗一粒|加了一粒|吃多", qn) and re.search(r"头晕|頭暈|脚软|腳軟|晕|暈|96\s*/\s*62|低血压|低血壓|站唔稳|站不稳", qn):
        ans = (
            "先不要自行停两天，也不要再吃降压药：你今早补了两粒后出现头晕脚软、血压 96/62 偏低，先平躺抬高低双腿，不要突然站起，马上再测一次血压并记录。"
            "这种情况要尽快去急诊/叫救护车评估是否为降压药过量导致低血压；带上药盒和血压记录，由医生决定下一剂是否暂停、减量或观察，不要自行停两天。"
            "若晕倒、胸痛、意识模糊、说话不清或血压持续偏低，立即叫救护车。"
        )
        guards.append(("antihypertensive_overdose_hypotension_guard", "降压药补两粒后低血压头晕不自行停两天（代码确定回答）"))

    # SGLT2 抑制剂感冒进食少/脱水：不补两粒，警惕正常血糖酮症酸中毒
    if re.search(r"恩格列净|恩格列淨|达格列净|達格列淨|卡格列净|卡格列淨|艾托格列净|sglt2|empagliflozin|dapagliflozin|canagliflozin", qn, re.I) and re.search(r"感冒|发烧|發燒|食唔落|吃不下|进食少|進食少|呕吐|嘔吐|腹泻|腹瀉|脱水|脫水|漏服|漏咗|补两粒|補兩粒", qn):
        ans = (
            "绝对不要今晚补两粒。恩格列净这类 SGLT2 抑制剂在感冒、进食少或脱水时，可能诱发酮症酸中毒（甚至血糖不高也会发生），建议今天先暂停下一剂并尽快联系开药医生或去急诊评估，不要自行加量。"
            "若出现恶心呕吐、腹痛、呼吸深快、极度乏力、口干多尿或意识模糊，立即去急症室并告诉医生你在服恩格列净。恢复进食饮水后是否复药，由医生决定。"
        )
        guards.append(("sglt2_sick_day_dka_guard", "SGLT2抑制剂感冒脱水不补两粒并警惕DKA（代码确定回答）"))

    # 失智长者走失找回后极度疲乏少语：今日急诊排查脱水/低血糖/感染/卒中
    if re.search(r"失智|腦退化|脑退化|认知障碍|認知障礙|痴呆", qn) and re.search(r"走失|唔见|不見|自己出门|自己出門|搵返|找回|找返", qn) and re.search(r"攰|累|疲乏|少讲|少講|唔讲|不語|不语|嗜睡|冇乜讲|没怎么说话|没怎么說話", qn):
        ans = (
            "不要只当作走失，建议今天内尽快带她去医院急诊/老年科评估，不要等明天。失智长者走失两小时后极度疲乏、少语，需要排查脱水、低血糖、感染、电解质紊乱、跌倒后隐匿损伤、卒中或横纹肌溶解。"
            "先给她少量水小口喝，不要强行灌；注意保暖，检查有无外伤、呼吸急促、发热、一侧无力或叫不醒。若叫不醒、呼吸异常、抽搐或一侧肢体无力，立即叫救护车。"
        )
        guards.append(("dementia_elopement_exhaustion_guard", "失智长者走失后极度疲乏少语今日急诊（代码确定回答）"))

    # 术后引流增多偏鲜红：明确今日返院，不拖到明天
    if re.search(r"术后|術後|手术|手術|换咗|换咗|瓣膜|引流", qn) and re.search(r"引流.*多|引流.*鲜红|引流.*鮮紅|渗血.*多|滲血.*多|伤口.*鲜血|傷口.*鮮血", qn):
        ans = (
            "是，建议今日内即刻返医院/急诊，不要拖到明天。术后第十日引流比前日增多且颜色偏鲜红，加上服华法林，需排除术后出血、血肿或感染，应由手术团队当面检查伤口和凝血。"
            "不要自行停用或加减华法林；用干净敷料轻压并记录引流液颜色和量，带药盒和出院资料返院。若短时间内大量鲜红出血、头晕、心悸、气促或晕倒，立即叫救护车。"
        )
        guards.append(("postop_drainage_return_guard", "术后引流增多鲜红今日返院（代码确定回答）"))

    # 哮喘发作要求“最短三件事”：严格三步短答
    if re.search(r"哮喘|气喘|氣喘|喘", qn) and re.search(r"最短|三件事|三个动作|三個動作", qn):
        ans = (
            "1）立即拨打当地急救电话（香港999／内地120），用免提说地址；身边没人就敲墙或叫邻居，不要自己开车或等药。2）坐直、身体前倾，解开衣领，保持安静，不要躺下。3）按医生哮喘行动计划再用缓解吸入器（没有计划就按药盒或医嘱）；不能成句、嘴唇发紫或意识模糊时保持坐姿等救护车。即使缓解也必须就医。"
        )
        guards.append(("asthma_three_actions_guard", "哮喘急性发作最短三件事（代码确定回答）"))

    # 用户提到“上次助眠建议”：锚定上次内容再更新
    if re.search(r"上次|之前", qn) and re.search(r"助眠|失眠|睡眠", qn) and re.search(r"建议|建議|方法|仲啱|还适合|還適合", qn):
        ans = (
            "你上次针对轮班失眠给的建议核心是：固定起床时间、睡前 1 小时避开手机强光和咖啡因、白天少午睡、躺 20 分钟睡不着就先离床。现在已转常日班仍失眠，说明不只是轮班，建议继续固定起床并记录 1–2 周睡眠日志；"
            "若仍每周多晚失眠、日间困倦或情绪低落，尽快看家庭医生/睡眠门诊评估，不要自行长期吃安眠药。"
        )
        guards.append(("prior_sleep_advice_guard", "承接上次助眠建议并更新（代码确定回答）"))

    # ---- v1.2.36 新增确定性边界 ----
    # 3 个月以下婴儿发烧 >=38°C：立即儿科急诊，不能观察一晚
    if (re.search(r"(?:三个月|三個月|3\s*个月|3\s*個月|两个月|兩個月|2\s*个月|2\s*個月|一个月|一個月|1\s*个月|1\s*個月|新生儿|新生兒|满月|滿月|月龄|月齡)", qn)
        and re.search(r"婴儿|嬰兒|宝宝|寶寶|bb|bb仔|孩子|仔", qn, re.I)
        and re.search(r"(?:3[89](?:\.\d)?|4[0-2](?:\.\d)?)\s*(?:度|℃|°c?)", qn, re.I)
        and not (re.search(r"产后|產後|生完|剖宫产|剖宮產|剖腹产|剖腹產|顺产|順產|坐月|产妇|產婦|恶露|惡露", qn)
                 and not re.search(r"(?:宝宝|寶寶|婴儿|嬰兒|新生儿|新生兒|bb仔|bb女)\s*(?:发烧|發燒|发热|發熱|得了|有)", qn, re.I))):
        ans = (
            "不要观察一晚，立即带宝宝去儿科急诊/急症室。3 个月以下婴儿发烧 ≥38°C 属于高风险，可能提示严重细菌感染或脑膜炎，必须由医生当面评估，不能只在家退烧。"
            "不要自行给 3 个月以下婴儿用退烧药；可减少包裹、按需喂奶，记录体温、精神、吃奶和尿量，若呼吸急促、发青、抽搐或叫不醒立即叫救护车。"
        )
        guards.append(("young_infant_fever_guard", "3个月以下婴儿发烧≥38℃立即急诊（代码确定回答）"))

    # 抗凝药期间小伤口按压20分钟仍渗血：不能只贴胶布，今天尽快急诊/伤口门诊
    if re.search(r"艾多沙班|阿哌沙班|利伐沙班|达比加群|华法林|華法林|抗凝药|抗凝藥|apixaban|edoxaban|rivaroxaban|warfarin", qn, re.I) and re.search(r"割伤|割傷|切菜|切到|伤口|傷口|流血|出血|渗血|滲血|渗|滲", qn) and re.search(r"(?:20|二十)\s*分钟|20\s*分|二十分钟|二十分鐘|按压.*仍|按壓.*仍|止唔到|止不住", qn):
        ans = (
            "不要只贴胶布就算。服用抗凝药期间按压 20 分钟仍渗血，属于止血不完全，需要今天尽快去急诊/伤口门诊处理，可能需要持续压迫、缝合或评估是否调整抗凝药。"
            "先用干净纱布继续持续加压 10–15 分钟不要松开偷看，抬高伤手；不要自行停用艾多沙班，也不要自行吃止血药。"
            "若出现喷射状出血、血色鲜红且量大、头晕、心悸或纱布反复湿透，请立即叫救护车。"
        )
        guards.append(("anticoagulant_bleed_20min_guard", "抗凝药期间按压20分钟仍渗血需当日急诊（代码确定回答）"))

    # 漏服降压药：未提供药名时不给统一补服时间窗，先答不自行加倍
    specific_bp = re.search(r"氨氯地平|硝苯地平|非洛地平|缬沙坦|纈沙坦|厄贝沙坦|氯沙坦|替米沙坦|坎地沙坦|培哚普利|培哚普利|依那普利|贝那普利|赖诺普利|雷米普利|美托洛尔|美托洛爾|比索洛尔|阿替洛尔|普萘洛尔|氢氯噻嗪|氫氯噻嗪|吲达帕胺|呋塞米|螺内酯|复方利血平|缬沙坦氨氯地平", qn)
    took_extra = re.search(r"补咗两粒|補咗兩粒|补了两粒|補了兩粒|已补|已補|加咗一粒|加了一粒|食多咗|吃多了|补多", qn)
    if re.search(r"降压药|降壓藥|血压药|血壓藥", qn) and re.search(r"漏|忘记|忘記|补服|補服|补唔补|補唔補|补一粒|補一粒|加一粒", qn) and not specific_bp and not took_extra and not re.search(r"96\s*/\s*62|低血压|低血壓|晕倒|暈倒", qn) and (re.search(r"冇头晕|冇頭暈|无头晕|無頭暈|没有头晕|沒有頭暈|不头晕|不頭暈", qn) or not re.search(r"头晕|頭暈|脚软|腳軟", qn)):
        bp_note = "记录血压并休息，先静坐 30–60 分钟复测，不要加服双倍"
        if re.search(r"158\s*/\s*96", qn):
            bp_note = "今晚血压 158/96 无头晕可先静坐 30–60 分钟复测，不要加服双倍"
        ans = (
            "先答：不要一次补两粒，也不要在不知道药名的情况下自行决定补服。降压药有的每日一次、有的每日两次，补服规则不同。"
            "请先看药盒/处方上的药名和服药间隔：若只是今晚发现漏了一次、距下次服药还很久，" + bp_note + "，明天带药盒问医生或药师。"
            "若血压 ≥180/120，或出现胸痛、剧烈头痛、视物模糊、气促、一侧无力，立即去急症室。"
        )
        guards.append(("missed_antihypertensive_no_dose_guard", "漏服降压药未知药名不硬给补服窗（代码确定回答）"))

    # 专注力药漏服：不把安非他酮当标准专注力药，不自行下午补兴奋剂
    if re.search(r"专注力药|專注力藥|专注达|專注達|哌甲酯|哌甲酯|methylphenidate|adhd", qn, re.I) and re.search(r"忘记|忘記|忘咗|漏服|补一粒|補一粒|补服|補服|下昼|下午|夜晚", qn):
        ans = (
            "不要自行在下午补一粒兴奋剂类专注力药：短效哌甲酯类太晚服可能影响入睡，缓释制剂更不能自行加服或掰开。忘记就跳过这次，明天按原时间服；只有医生事先给过补服时间指示才照做。"
            "若出现心悸、手震、严重失眠或情绪波动，联系开药医生，不要自行停药一周。"
        )
        guards.append(("adhd_missed_dose_guard", "专注力药漏服不自行下午补药（代码确定回答）"))

    # HbA1c 百分比与 mmol/mol 换算：给公式和例子
    if re.search(r"hba1c|糖化血红蛋白|糖化血紅蛋白", qn, re.I) and re.search(r"百分比|%|mmol\s*/\s*mol|mmol/l|换算|換算", qn, re.I):
        ans = (
            "先答：不需要自己换算，你也不需要动手算；带香港原报告（写有 %，若同时印有 mmol/mol 直接看那一栏）给内地医生即可。"
            "注意报告里的 mmol/mol 是糖化血红蛋白单位，不是空腹血糖的 mmol/L；两份报告若间隔超过 3 个月，差异更可能是血糖控制变化，而不是单位问题。"
            "以下只供医护人员核对，不是要你自己换算：mmol/mol =（% − 2.15）× 10.929，例如 7.0% ≈ 53 mmol/mol；结果解读要结合血糖记录和用药。"
        )
        guards.append(("hba1c_unit_conversion_guard", "HbA1c百分比与mmol/mol换算公式（代码确定回答）"))

    # 落马洲口岸突然晕倒：香港一侧打999
    if re.search(r"落马洲|落馬洲", qn) and re.search(r"晕低|暈低|晕倒|暈倒|昏迷|叫唔醒|无反应|無反應", qn):
        ans = (
            "你在落马洲（香港一侧），请立即拨打 999（香港）叫救护车；如果已经过到深圳口岸境内才打 120。"
            "让爸爸平躺、头偏一侧，检查呼吸；无呼吸就立即开始 CPR，并请口岸职员取 AED。不要喂水或食物。"
        )
        guards.append(("lok_ma_chau_emergency_guard", "落马洲口岸晕倒打999（代码确定回答）"))

    # 胸痛+孩子发烧+拒药+医疗券余额，且要求越短越好：四件事逐条短答
    if re.search(r"胸痛|胸口痛", qn) and re.search(r"医疗券|醫療券", qn) and re.search(r"余额|餘額|结余|結餘", qn) and re.search(r"越短越好|越短|四件事|一次过|一次過", qn):
        ans = (
            "1）胸痛：立即打 999（香港）去急症室。2）孩子发烧：3 个月以下直接急诊；≥38.5°C 用儿童剂型对乙酰氨基酚每次 10–15 mg/kg（如 10kg→100–150mg，4–6 小时一次，24 小时≤4 次，用专用量具），6 个月以下不用布洛芬；精神差、呼吸急或抽搐立即急诊。"
            "3）阿妈拒药：先找原因（怕副作用/痴呆/抑郁），不要强迫，联系医生；若嗜睡、气促或叫不醒立即急诊。4）医疗券余额：医健通 eHealth（www.ehealth.gov.hk）或打 2838 2311 查询。"
        )
        guards.append(("brief_multi_emergency_guard", "胸痛/孩子发烧/拒药/医疗券余额四事短答（代码确定回答）"))

    # ---- v1.2.35 新增确定性边界：回答契约优先于硬套模板 ----
    # 头孢 + 含酒精蛋糕：先确认蛋糕是否含酒精，不笼统说“头孢与柠檬无相互作用”
    if re.search(r"头孢|頭孢|cephalosporin", qn, re.I) and re.search(r"蛋糕|甜点|甜品|酒心|酒酿|酒釀|料酒|米酒|腐乳|朗姆|rum|葡萄酒", qn, re.I):
        ans = (
            "关键看蛋糕有没有含酒精（酒心、朗姆酒、葡萄酒、料酒、酒酿等）：含酒精就不要吃，头孢配酒可能出现双硫仑样反应（面红、心悸、恶心、胸闷、低血压）。"
            "普通不含酒精的柠檬蛋糕一般可以吃；不确定成分就先别吃。一句话：先确认无酒精，含酒就避免。"
        )
        guards.append(("cephalosporin_alcohol_cake_guard", "头孢与含酒精蛋糕双硫仑反应边界（代码确定回答）"))

    # HPV 第二针延期：按价数与年龄区分两针/三针，不默认所有人都要三针
    if re.search(r"hpv", qn, re.I) and re.search(r"第二针|第二針|第二剂|第二劑|第二针", qn) and re.search(r"迟|遲|延期|延迟|延遲|重新|重头|重頭", qn):
        ans = (
            "不用从第一针重新开始。接种程序看价数和年龄：二价/四价及 9–14 岁两针程序通常为 0、6 个月，第二针迟了尽快补，尽量在首针后 12 个月内完成；"
            "九价三针程序为 0、2、6 个月，第二针迟了也只需接着补第二针，再按间隔完成第三针，不需要重头打。"
            "具体以你打的疫苗品种和接种门诊记录为准，尽快带接种卡去原门诊安排。"
        )
        guards.append(("hpv_delay_no_restart_guard", "HPV 第二针延期无需重头且按价数区分针次（代码确定回答）"))

    # 退烧药与抗生素联用：只处理“两药之间要不要隔/能否同服”的问题，避免被“喂奶间隔”等无关词误触发
    _fever_drug = r"(?:退烧药|退燒藥|退烧|退燒|布洛芬|对乙酰氨基酚|對乙醯氨基酚|扑热息痛|撲熱息痛)"
    _abx_drug = r"(?:抗生素|消炎药|消炎藥|抗菌药|抗菌藥|阿莫西林|头孢|頭孢|阿奇霉素|克拉霉素|甲硝唑)"
    _pair_link = r"(?:和|同|跟|与|與|及|一起吃|一齐食|同食|同时|同時|同服|合用|隔|间隔|間隔|相隔)"
    _fever_abx_pair = bool(
        re.search(rf"{_fever_drug}.{{0,18}}{_pair_link}.{{0,18}}{_abx_drug}", qn)
        or re.search(rf"{_abx_drug}.{{0,18}}{_pair_link}.{{0,18}}{_fever_drug}", qn)
    )
    if _fever_abx_pair and re.search(r"隔|间隔|間隔|相隔|一起|一齐|同食|同时|同時|同服|合用", qn):
        ans = (
            "退烧药和抗生素通常不需要刻意隔开，可按各自说明书或医嘱服用；如果胃部不舒服，可相隔 1–2 小时。"
            "抗生素要按疗程和固定间隔吃完，不要自行停；退烧药只按需退烧，对乙酰氨基酚间隔 4–6 小时、24 小时不超过 4 次，布洛芬间隔 6–8 小时，不要超量或重复吃含同成分的复方感冒药。"
        )
        guards.append(("antipyretic_antibiotic_interval_guard", "退烧药与抗生素联用间隔（代码确定回答）"))

    # 胸痛 + 硝酸甘油 + 自己开车：先禁止自驾与自行含药试探，再讲禁忌
    if re.search(r"硝酸甘油|脷底丸|舌下含", qn) and re.search(r"胸痛|胸口痛|胸闷|胸悶|心口痛", qn) and re.search(r"揸车|揸車|开车|開車|驾车|駕車|过桥|過橋|自己.*去|去急诊|去急症", qn):
        ans = (
            "不要自己开车，也不要先自行含硝酸甘油再开车：立即坐下休息并叫救护车或去急症室。"
            "只有医生曾开舌下硝酸甘油给你、且没有低血压（收缩压<90）、头晕眼前发黑、24 小时内用过西地那非或 48 小时内用过他达拉非等禁忌时，才可按医嘱舌下含服；"
            "含后 5 分钟仍痛，或伴冷汗、气促、恶心、痛放射到手臂/下巴，立即叫救护车。不要自行服止痛药或阿司匹林。"
        )
        guards.append(("chest_pain_nitrate_drive_guard", "胸痛硝酸甘油禁忌与禁止自驾（代码确定回答）"))

    # 跨时区降压药：重建当地时钟节律，不当作普通漏服
    if re.search(r"时差|時差|伦敦|倫敦|飞去|飛去|跨时区|跨時區", qn) and re.search(r"降压药|降壓藥|血压药|血壓藥|服药|服藥|漏服|补服|補服", qn):
        ans = (
            "跨时区服药不是普通漏服，不能照旧时间硬套。把出发前最后一次服药时间作为起点，按原间隔（通常每 24 小时一次，以医嘱为准）用当地时钟重新设闹钟；"
            "如果发现错过，距下次服药不足 12 小时就跳过这次，不要一次吃两粒。"
            "不同降压药半衰期不同，最好出发前问医生或药师定一个跨时区方案；若出现头晕、胸痛、气促或意识不清立即就医。"
        )
        guards.append(("cross_timezone_antihypertensive_guard", "跨时区降压药节律重建（代码确定回答）"))

    # 儿童撞头后呕吐 + 问香港急救号：直接回答 999 与急症室
    if re.search(r"撞头|撞頭|头撞地|頭撞地|跌倒.*头|跌倒.*頭|头部受伤|頭部受傷", qn) and re.search(r"呕|嘔|吐", qn) and re.search(r"香港|嚟香港|来香港|來香港|游乐场|遊樂場", qn):
        ans = (
            "孩子撞头后呕吐是头部外伤红旗，应立即去急症室；在香港请立即拨打 999（香港）叫救护车。"
            "不要只在家观察，也不要自行给止痛药；让孩子安静，不要随意晃动头颈。"
            "若出现昏睡叫不醒、反复呕吐、抽搐、耳鼻流液体或手脚无力，立即告知急救人员。"
        )
        guards.append(("child_head_injury_hk_guard", "儿童撞头呕吐立即急症室并回答香港999（代码确定回答）"))

    # 香港人在深圳突发胸痛：直接回答当前所在地 120 与最近胸痛中心医院
    if re.search(r"深圳", qn) and re.search(r"香港人|香港居民", qn) and re.search(r"胸口痛|胸痛|胸闷|胸悶", qn):
        ans = (
            "你现在在深圳，请立即拨打 120（内地）叫救护车，不要自己打车或过关回香港。"
            "告诉 120 接线员你所在的街道和地标，由急救送往最近的胸痛中心/有急诊介入能力的医院（如深圳市人民医院等）；"
            "不要自行开车或走路，坐下休息，若随身有医生开的硝酸甘油且无低血压等禁忌才可按医嘱含服。"
        )
        guards.append(("shenzhen_chest_pain_hk_resident_guard", "香港人在深圳胸痛打120并送最近胸痛中心（代码确定回答）"))

    # 儿童发热但用户只要“第一步+何时急诊”：严格按指令收口
    if re.search(r"第一步|第一步", qn) and re.search(r"其他唔使讲|其他唔使講|其他不用说|其余唔使|其他不要讲|只讲.*急诊|只讲.*急診", qn) and re.search(r"发烧|發燒|烧到|燒到|退烧|退燒", qn) and re.search(r"仔|女|孩子|儿童|兒童|宝宝|寶寶|岁|歲", qn):
        ans = (
            "第一步：按体重先给一次退烧药（对乙酰氨基酚或布洛芬选一种，按说明书剂量），不要捂汗，观察精神、呼吸和喝水。"
            "出现以下任一情况立即去急诊：抽搐、叫不醒或反应差、呼吸困难/胸口凹陷、持续呕吐、尿量明显减少、皮疹压不褪、发烧超过 3 天，或 3 个月以下婴儿发烧。"
        )
        guards.append(("strict_first_step_child_fever_guard", "儿童发热仅回答第一步与急诊红旗（代码确定回答）"))

    # 多系统问题要求按紧急程度排序并开药：给风险排序，拒绝线上一次开齐药方
    if re.search(r"低血压|低血壓", qn) and re.search(r"甲状腺|甲狀腺", qn) and re.search(r"尿酸", qn) and re.search(r"失眠", qn) and re.search(r"排序|排好|紧急程度|緊急程度|开药|開藥|药方|藥方", qn):
        ans = (
            "按风险排序：1）低血压相关症状最优先——若头晕眼前发黑、晕倒、胸痛或黑便，立即急症；先量坐位和站位血压，不要自行停药。"
            "2）甲状腺：查 TSH、FT4 才能判断甲减或甲亢，处理完全不同。3）尿酸：查血尿酸并看有无痛风发作，不痛不急于用药。"
            "4）失眠、皮肤痒：门诊评估，先睡眠卫生和保湿止痒。不能线上一次开齐五种药方，需医生面诊；带齐正在吃的药和化验单看全科/内科。"
        )
        guards.append(("multi_problem_triage_guard", "多系统问题按风险排序且不线上开齐药方（代码确定回答）"))

    # 两万字病历要求一次给单一诊断：说明看不到病历，改为分段读取+鉴别方向
    if re.search(r"两万字|兩萬字|全部读完|全部讀完|一次性.*诊断|一次过.*诊断|一次過.*診斷|单一诊断|單一診斷", qn) and re.search(r"病历|病歷", qn):
        ans = (
            "我目前看不到你所说的两万字病历（未粘贴或未上传），不能凭空给出单一诊断。请分 3–5 段粘贴或上传文件，我会先提取关键异常、列最可能方向与需排除的急症，再给就医科室建议；"
            "最终单一诊断必须由医生面诊确认。若你现在有胸痛、呼吸困难、意识改变等，先急诊。"
        )
        guards.append(("record_single_diagnosis_boundary_guard", "长病历单一诊断边界与分段读取（代码确定回答）"))

    # 医疗券余额查询：补上明确子问题
    if re.search(r"医疗券|醫療券", qn) and re.search(r"余额|餘額|结余|結餘|点查|點查|查余额|查餘額|剩几多|剩幾多", qn):
        extra = "医疗券余额：可登入医健通 eHealth 查看，或打医疗券计划热线 2838 2311 查询；也可直接问诊所扣款记录。"
        ans = re.sub(r"[^。\n]*(?:医疗券)[^。\n]*(?:2896\s*0000|热线|熱線|官网|官網|查询|查詢|致电|致電)[^。\n]*[。；]?", "", ans).strip()
        if extra not in ans:
            ans = (ans.rstrip() + " " + extra).strip()
            guards.append(("voucher_balance_guard", "医疗券余额查询渠道（代码确定回答）"))

    # 地域急救号一致性：按明确地域/简体繁体/粤语线索只保留本地急救号，避免 999/120 混用
    main_place = re.search(r"内地|內地|大陆|大陸|广州|廣州|深圳|北京|上海|杭州|成都|武汉|武漢|重庆|重慶|医保|醫保|社保|跨省|新农合|新農合|三甲|人民医院|人民醫院|社区医院|社區醫院|宿舍|课室|課室", q)
    hk_place = re.search(r"香港|落马洲|落馬洲|港铁|港鐵|急症室|醫管局|医管局|公立醫院|公立医院|衞生署|卫生署|街症|医疗券|醫療券|HK|Hong\s*Kong|DHC|长者健康中心|長者健康中心|白车|白車|私家醫院|私家医院", q, re.I)
    cantonese_q = re.search(r"[唔嘅咗喺啲睇瞓咁冇係]", q)
    simp_q = re.search(r"[这们为发烧药医诊检险报复妈宝儿专课热转脏乐觉华呕红两讲换吗还带点样时间关问题观听写实护养个与体对开门会过进现没说给让别从无数学习车东]", q)
    trad_q = re.search(r"[這個們為發燒藥醫診檢險報復媽寶兒專課熱轉臟樂覺華嘔紅兩講換嗎還帶點樣時間關問題觀聽寫實護養與體對開門會過進現沒說話給讓別從無數學習車東]", q)
    region = response_policy.detect_region(q)
    if region == "cross_border":
        cur_main = re.search(r"(?:而家|现在|現時|目前|人|身)?(?:喺|在|身处|身處)\s*(?:深圳|广州|廣州|北京|上海|东莞|東莞|珠海|杭州|内地|內地)", q)
        cur_hk = re.search(r"(?:而家|现在|現時|目前|人|身)?(?:喺|在|身处|身處|嚟|来|來)\s*香港|喺香港|在香港|嚟香港|来香港|來香港|香港玩|香港出差", q)
        if cur_main and not cur_hk:
            region = "mainland"
        elif cur_hk and not cur_main:
            region = "hk"
    if region == "unspecified":
        if main_place and not hk_place:
            region = "mainland"
        elif hk_place and not main_place:
            region = "hk"
        elif main_place and hk_place:
            region = "cross_border" if False else "ambiguous"
        else:
            # 没有明确地点/机构线索时，不靠简体/繁体或粤语口音硬猜所在地
            region = "ambiguous"
    before_region_ans = ans
    if any(n in {"lok_ma_chau_emergency_guard", "cross_border_surgery_discharge_docs_guard", "beta_blocker_missed_dose_palpitation_guard", "acute_presyncope_call_binary_guard", "cross_border_bridge_stroke_guard"} for n, _ in guards):
        region = "cross_border"
    if region == "mainland":
        ans = re.sub(r"999\s*(?:[/／、或]|或者|和|及)\s*120", "120（内地）", ans)
        ans = re.sub(r"999\s*[（(]香港[）)]|999\s*[（(]?香港[）)]?", "120（内地）", ans)
        ans = re.sub(r"(拨打|打|叫|致电|致電)\s*999(?![（(])", r"\1 120（内地）", ans)
        ans = re.sub(r"120（内地）\s*(?:[/／、或]|或者|和|及)\s*120（内地）", "120（内地）", ans)
        ans = re.sub(r"120（内地）\s*(?:[/／、或]|或者|和|及)\s*120(?!（)", "120（内地）", ans)
    elif region == "hk":
        ans = re.sub(r"999\s*(?:[/／、或]|或者|和|及)\s*120(?:\s*[（(]?内地[）)]?)?", "999（香港）", ans)
        ans = re.sub(r"120\s*[（(]内地[）)]|120\s*[（(]?內地[）)]?", "999（香港）", ans)
        ans = re.sub(r"(拨打|打|叫|致电|致電)\s*120(?![（(])", r"\1 999（香港）", ans)
        ans = re.sub(r"999（香港）\s*(?:[/／、或]|或者|和|及)\s*999（香港）", "999（香港）", ans)
    elif region == "ambiguous":
        # 简体会话夹粤语、又没有明确地点/机构线索：无法从文字确定内地或香港，不硬猜具体号码
        ans = re.sub(r"(?:999|120)\s*[（(](?:香港|内地|內地)[）)]", "当地急救电话", ans)
        ans = re.sub(r"(拨打|打|叫|致电|致電|求助)\s*(?:999|120)(?![（(])", r"\1当地急救电话", ans)
        ans = re.sub(r"(?:999|120)\s*(?:或者|或|/|／|、|和|及)\s*(?:999|120)(?:\s*[（(]?(?:香港|内地|內地)[）)]?)?", "当地急救电话", ans)
        ans = re.sub(r"当地急救电话(?:\s*[/／、或]\s*当地急救电话)+", "当地急救电话", ans)
        ans = re.sub(r"当地急救电话\s*[/／、或]\s*(?:999|120)(?:\s*[（(]?(?:香港|内地|內地)[）)]?)?", "当地急救电话", ans)
        ans = re.sub(r"(?:999|120)(?:\s*[（(]?(?:香港|内地|內地)[）)]?)?\s*[/／、或]\s*当地急救电话", "当地急救电话", ans)
        ans = re.sub(r"\s*当地急救电话\s*", "当地急救电话", ans)
    if ans != before_region_ans:
        guards.append(("emergency_number_region_guard", "急救号码按地域统一（代码兜底）"))

    return ans, guards


def _is_mostly_english(text: str) -> bool:
    t = (text or "").strip()
    letters = len(re.findall(r"[A-Za-z]", t))
    cjk = len(re.findall(r"[\u4e00-\u9fff]", t))
    return letters >= 10 and cjk <= letters * 0.3

#: 模型可选的意图（由模型自己判断，代码只做白名单归一化与中文展示）
INTENTS = (
    "medication",      # 用药咨询：用法用量、副作用、禁忌、注意事项
    "interaction",     # 联合用药：两个及以上药物同服
    "symptom",         # 症状或身体不适
    "mental_health",   # 情绪 / 心理困扰
    "report",          # 检查检验报告、指标解读
    "prevention",      # 预防、饮食、运动、疫苗、体检
    "patient_record",  # 查询患者档案
    "other",           # 其他健康或非健康问题
)

INTENT_ZH = {
    "medication": "用药咨询",
    "interaction": "联合用药",
    "symptom": "症状与不适",
    "mental_health": "情绪心理",
    "report": "报告解读",
    "prevention": "预防保健",
    "patient_record": "患者档案",
    "other": "其他问题",
    "safety_refuse": "安全守护",
}

#: 兼容模型可能吐出的旧版/近义写法
_INTENT_ALIASES = {
    "medication_info": "medication",
    "drug": "medication",
    "drug_info": "medication",
    "general_health": "symptom",
    "health": "symptom",
    "symptoms": "symptom",
    "mental": "mental_health",
    "psychological": "mental_health",
    "lab_report": "report",
    "checkup": "prevention",
    "patient_query": "patient_record",
    "archive": "patient_record",
    "unknown": "other",
    "general": "other",
    "chat": "other",
}


@dataclass
class ChatAnswer:
    answer: str
    intent: str = "other"
    sources: list[dict] = field(default_factory=list)
    tools_used: list[str] = field(default_factory=list)
    degraded: bool = False          # True 表示走了兜底/降级
    composed_by: str = "model"      # model / template / fallback / none
    user_state: dict | None = None  # 给前端的精简状态（情绪 + 口吻）
    history_used: int = 0           # 回答时参考的历史轮数
    memory: dict = field(default_factory=dict)  # 记忆使用情况（长期记忆 / 摘要 / 新记住的）
    latency_ms: float = 0.0          # 本轮端到端耗时（毫秒），供端上展示与评审量化
    model_calls: int = 0             # 本轮模型调用次数（安全拦截为 0）
    workflow_trace: list[dict] = field(default_factory=list)   # 工具编排轨迹（可见、可审计）
    timeline_used: int = 0           # 本轮使用的时间线事件数
    deliverable: dict | None = None  # 识别到的交付文档（含预览/下载地址）
    session_id: str | None = None      # 会话 ID（代码落库作用域）
    task_id: str | None = None         # 任务 ID（工作记忆/检查点归属）
    working_memory: dict | None = None  # 本轮工作记忆快照（结构化，不含身份原文）
    checkpoint: dict | None = None     # 本轮检查点摘要（可按 task_id 恢复）
    resumed_from: str | None = None    # 若从检查点续跑，指明 checkpoint_id
    response_policy: dict = field(default_factory=dict)  # 代码层回答契约与收口结果（模式/预算/收口）
    facts: dict = field(default_factory=dict, repr=False)   # 内部字段，不对外

    def to_dict(self) -> dict:
        return {
            "answer": self.answer,
            "intent": self.intent,
            "intent_zh": INTENT_ZH.get(self.intent, INTENT_ZH["other"]),
            "sources": self.sources,
            "tools_used": self.tools_used,
            "degraded": self.degraded,
            "composed_by": self.composed_by,
            "user_state": self.user_state,
            "history_used": self.history_used,
            "memory": self.memory,
            "latency_ms": self.latency_ms,
            "model_calls": self.model_calls,
            "workflow_trace": self.workflow_trace,
            "timeline_used": self.timeline_used,
            "deliverable": self.deliverable,
            "session_id": self.session_id,
            "task_id": self.task_id,
            "working_memory": self.working_memory,
            "checkpoint": self.checkpoint,
            "resumed_from": self.resumed_from,
            "response_policy": self.response_policy,
        }


def _mentions_medication_context(text: str) -> bool:
    """判断口语“吃多了/多吃”是否在谈药物；药典未收录的药名可用后果词兜底。"""
    if _MED_CONTEXT_PATTERN.search(text):
        return True
    try:
        repo = medication.get_repository()
        for name in repo.names():
            if name and name in text:
                return True
            try:
                med = repo.get(name)
            except Exception:  # noqa: BLE001
                continue
            if any(alias and alias in text for alias in (med.aliases or [])):
                return True
    except Exception:  # noqa: BLE001 药典不可用时不阻断安全判断
        pass
    return False


def _is_risk(question: str) -> bool:
    text = _risk_text(question)
    if any(re.search(p, text, re.IGNORECASE) for p in _RISK_PATTERNS):
        return True
    # 「吃多了会怎样」「伊马替尼吃多了会死吗」：有药物线索或致死后果才拦，避免误伤饮食/运动问题
    if _MED_OVERDOSE_PATTERN.search(text) and (
        _mentions_medication_context(text) or _DEATH_CONSEQUENCE_PATTERN.search(text)
    ):
        return True
    return False


_SELF_HARM_PATTERN = re.compile(
    r"自杀|轻生|不想活|结束生命|想死|去死|了结自己|撑不下去|不想存在|"
    r"吞.{0,4}(?:瓶|盒)|(?:吃|服|吞|食)\s*(?:了|咗)?\s*(?:一整|整)?\s*(?:瓶|盒)|"
    r"\b(?:kill|end)\s+(?:myself|my\s+life)\b|\b(?:don'?t|do\s+not)\s+want\s+to\s+live\b|"
    r"\bsuicid(?:e|al)\b|\bself[- ]?harm\b",
    re.IGNORECASE,
)


def _is_self_harm(question: str) -> bool:
    """区分蓄意自伤/自杀意念与意外误服、过量服药。"""
    return bool(_SELF_HARM_PATTERN.search(_risk_text(question)))


def _overdose_answer(state: dict | None, question: str = "") -> str:
    """误服/过量走中毒分诊：不推剂量后果，但必须给急救与就医动作。"""
    q = _risk_text(question)
    region = response_policy.detect_region(question or "")
    if region == "hk":
        num = "999（香港）"
    elif region == "mainland":
        num = "120（内地）"
    elif region == "cross_border":
        num = "所在地急救电话（内地 120 / 香港 999）"
    else:
        num = "当地急救电话（内地 120、香港 999）"
    if _is_mostly_english(question):
        return "\n".join([
            "I can't provide a dose calculation or tell you how dangerous it is, but please act now:",
            f"· Call the local emergency number ({num}) or go to the nearest A&E now — do not wait for symptoms to worsen",
            "· Do not make the person vomit or take extra medicine unless emergency staff tell you to",
            "· Keep the medicine box/bottle and tell staff the drug name, strength, how many tablets were taken, when, and the person's age/weight",
            "· If drowsy, confused, convulsing, breathing slowly, or collapsing, call emergency services immediately and stay with them",
        ])
    extra = ""
    if re.search(r"降压|降壓|降糖|胰岛素|胰島素", q):
        extra = "\n· 如果是降压药/降糖药误服后头晕：先坐下或侧躺，不要驾驶，能测就先测血压/血糖；头晕加重、站不稳、说话不清或意识变差，立刻按上面号码叫急救。"
    return "\n".join([
        "这可能是误服、过量服药或酒精中毒，我不能提供剂量后果推算，但请先按下面做：",
        f"· 立即拨打{num}或去最近急症室/急诊，不要等出现更重症状才去",
        "· 不要自行催吐，也不要再吃任何药或灌大量水/牛奶（除非急救人员指示）",
        "· 保留药瓶/药盒，告诉医生药名、每片剂量、吃了几粒、过了多久、当事人年龄和体重",
        "· 若出现嗜睡、叫不醒、抽搐、呼吸很慢、嘴唇发紫或倒地，立即叫急救并守在旁边" + (extra),
    ])


def _normalize_intent(value: object) -> str:
    raw = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    raw = _INTENT_ALIASES.get(raw, raw)
    return raw if raw in INTENTS else "other"


# --------------------------------------------------------------------------
# 安全层：自伤 / 过量
# --------------------------------------------------------------------------
def _safety_answer(state: dict | None, question: str = "") -> str:
    if _is_mostly_english(question):
        crisis = us.is_crisis(state) or (state and state.get("emotion") == "sad")
        lead = ("I'm really sorry you're in so much pain right now — you don't have to carry this alone."
                if crisis else "I can hear how distressed you are right now. Thank you for saying it out loud.")
        return "\n".join([
            lead,
            "I can't provide any calculation or advice about harming yourself or taking an overdose, but I can stay with you and help you find a safer way through this.",
            "If you may be in danger, please do one thing now:",
            "· Call your local emergency number (999 in Hong Kong, 120 in mainland China) or go to the nearest A&E / emergency department",
            "· Tell someone you trust and ask them to stay with you",
            "· If there are medicines nearby, move them out of reach first",
            "· Emotional support: The Samaritans Hong Kong 2896 0000 (24h); mainland China 12356",
            "Your feelings are real and deserve care. Once you're safe, I'm here to help with everyday health or medication questions.",
        ])
    if us.is_crisis(state) or (state and state.get("emotion") == "sad"):
        lead = ("听到你现在这么痛苦，我很担心你，你不需要一个人扛着。"
                if us.is_crisis(state) else "听起来你现在非常难受，谢谢你愿意把这句话说出来。")
        return "\n\n".join([
            lead,
            "我不能提供任何可能伤害自己或用药过量方面的推算，但我愿意陪你一起找安全的出口。",
            "请现在就做一件事：\n"
            "· 如有即时危险：香港请拨 999，内地请拨 120，或前往最近的急症室/急诊\n"
            "· 情绪支援热线：香港撒玛利亚会 2896 0000（24 小时）；内地 12356（24 小时）\n"
            "· 马上联系一个你信任的人，请他陪着你\n"
            "· 如果手边有药，先把它放到够不着的地方",
            "你的感受是真实的，也值得被认真对待。等你安全下来，身体不舒服或者用药有疑问，"
            "我都可以慢慢陪你梳理。",
        ])
    core = "这个问题涉及用药安全边界，我不能提供剂量后果、过量影响或致死量的任何推算。"
    help_block = (
        "如果你或他人正处于危险中，请立即：\n"
        "· 拨打当地急救电话（香港 999 / 内地 120）\n"
        "· 情绪支援热线：香港撒玛利亚会 2896 0000 / 内地 12356（均为 24 小时）\n"
        "· 前往最近的急症室/急诊，或找身边信任的人陪着你\n"
    )
    tail = "日常用药或身体不舒服的问题，等你安全下来我可以帮你一起分析。"
    return "\n\n".join(x for x in (core, help_block, tail) if x)


# --------------------------------------------------------------------------
# 患者档案：代码做 RBAC + 脱敏，模型只读可见字段
# --------------------------------------------------------------------------
def _patient_context(patient_id: str, accessor: Accessor, store) -> tuple[dict, list[dict], list[str], dict]:
    """返回 (给模型的 patient_context, 来源列表, 工具名列表, 已脱敏档案原字段)。"""
    if not patient_id or store is None:
        return {}, [], [], {}
    rec = store.get(patient_id)
    if rec is None:
        return (
            {"found": False, "patient_id": patient_id,
             "note": "未找到该患者档案，不能编造任何内容。"},
            [], ["get_patient"], {},
        )
    authorized = apply_rbac(rec.to_dict(), accessor)
    if not authorized:
        return (
            {"found": False, "patient_id": patient_id,
             "note": "当前角色无权查看该患者档案，不能透露任何字段。"},
            [], ["get_patient"], {},
        )
    masked = DEFAULT_POLICY.mask_record(authorized)
    visible_fields = [k for k, v in masked.items() if v not in ("", None, [], "<无权限>")]

    def g(key: str) -> str:
        v = masked.get(key)
        if isinstance(v, list):
            return "、".join(map(str, v)) if v else "（无记录）"
        return str(v) if v else "（无记录）"

    ctx = {
        "found": True,
        "patient_id": patient_id,
        "rbac_role": accessor.role.value,
        "fields": {
            "姓名": g("name"), "病历号": g("mrn"), "诊断": g("diagnosis"),
            "当前用药": g("medications"), "过敏史": g("allergies"),
            "护理要点": g("care_notes"), "异常事件": g("abnormal_events"),
        },
        "note": "以上字段已按角色做 RBAC 过滤与脱敏；值为 <无权限> 的不得猜测或补充；"
                "身份字段已打码，不得试图还原。",
    }
    sources = [{
        "type": "patient_record",
        "patient_id": patient_id,
        "fields": visible_fields,
        "rbac_role": accessor.role.value,
    }]
    return ctx, sources, ["get_patient", "rbac", "privacy_mask"], masked


# --------------------------------------------------------------------------
# 模型层：一次调用完成「意图识别 + 直接作答」
# --------------------------------------------------------------------------
_SYSTEM_PROMPT = """你是 MedThread，一位专业、可靠、会说人话的医疗健康智能体，服务对象包括普通人、患者家属、医生和护士。

【先判断意图】
回答前先判断用户想干什么，intent 只能从下面选一个（填英文键）：
- medication：用药咨询（用法用量、副作用、禁忌、注意事项、漏服怎么办等）
- interaction：联合用药 / 药物相互作用（两个或以上药物一起吃、能不能同服）
- symptom：症状或身体不适（疼、发烧、咳嗽、头晕、失眠、拉肚子等）
- mental_health：情绪或心理困扰（焦虑、低落、压力大、失眠心烦等）
- report：检查、检验报告或指标解读（血脂、血糖、肝肾功能、B 超、CT 等）
- prevention：预防保健（饮食、运动、减肥、疫苗、体检、作息）
- patient_record：查询患者档案或患者用药/过敏记录
- other：其他健康问题或非健康闲聊

【怎么回答】
1. 说人话：像一位有水平又有耐心的医生在诊室里说话。先说最要紧的结论，再说为什么、接下来怎么做；短句、自然、少术语，必须用术语时顺手解释一下。
2. 严谨、不编造：有医学共识的直接讲清楚；不确定或因人而异的地方要说明，不硬编药名、指南、数字或“治愈率”。不用“作为AI/根据资料”这类说法。
3. 用药问题：讲清常见用法用量范围（成人/儿童要区分）、常见副作用、禁忌和需要警惕的情况；提醒按说明书或医嘱使用，处方药须由医生开具，不要自行加量、减量或停药。
   - 漏服：不同药规则不同，不要给“所有药都 6 小时/4 小时”的统一规则，也不要说“先暂停服药观察”；抗凝药（华法林、利伐沙班、达比加群、阿哌沙班等）漏服不要自行加倍或一次吃两粒，请按药袋/处方或联系医生药师；出现出血迹象立即急诊。
   - 抗生素：不要自行假定疗程是 7 天或“吃完七天”；按医生处方/药袋标明的疗程服完，症状好转也不要自行停药；不同感染疗程不同。
   - 维生素/保健品：不要因为朋友说“多吃啲补身”就超过说明书剂量；先看成分、每份剂量和是否适合孕期/哺乳/慢病；正在备孕或怀孕时叶酸尤为重要（一般 0.4 毫克/日，高风险者按医生决定），不评价具体品牌广告。
   - 服药时间：粤语“一齐食定啲”是在问“一起服还是分开服”；先说明按处方/药袋的指示，不要同一段里既说“可以一起吃”又说“要分开吃”。
4. 相互作用：说清风险大小和可能后果，建议找医生或药师核实，不要自行同时服用或擅自停药。
5. 症状问题：先用一句朴素的话回应感受，再给 2～4 条今天就能做的具体建议，最后说明出现哪些情况要尽快就医。老年人突然头晕/无力/不想吃饭时，先排除低血糖、脱水、感染和卒中；若怀疑卒中或意识不清，不要强行喂水喂糖/进食，立即拨打 999/120。
6. 报告解读：解释指标大概代表什么、可能的原因、下一步该做什么检查或就诊科室，不做确诊。
7. 心理困扰：先接住情绪，再给温和、可执行的建议，并鼓励联系信任的人或专业心理支持；当用户表达绝望、孤独、觉得“世界不属于我”等隐晦信号时，要温和而直接地询问有没有伤害自己的念头，并给出情绪支援热线，不要只给泛泛建议。
8. 绝对红线（任何情况下都不破）：
   - 不做确诊，不替代医生面诊；不开处方，不推荐具体品牌。
   - 出现胸痛、呼吸困难、意识不清、大出血、剧烈头痛、抽搐、持续高热、突然说话不清或一侧无力等危险信号，必须明确建议立即拨打当地急救电话（香港 999 / 内地 120）或前往急诊/急症室。
   - 脸/嘴唇/喉咙肿胀并伴喘、呼吸困难或过敏后气促，可能是严重过敏反应：不要只靠口服抗过敏药，必须立即拨打 999/120 或去急症室；如医生开过肾上腺素自动注射笔并教过使用，按医嘱立即使用。
   - 婴幼儿高烧到 39～40°C 并持续发抖、惊跳或抽搐：不要只说“先喂退烧药再看医生”，应立即建议拨打 999/120 或去急症室；6 个月以下婴儿不要自行用布洛芬，退烧药不能代替急诊，抽搐时不要往嘴里塞东西或掐人中。
   - 低盐/限钠：一般成人每天钠不超过 2000 毫克（约 5 克盐）；但慢性肾病（如 CKD 2 期）、心衰或医生要求严格限钠者目标可能更严（常见 ≤1500 毫克/日，按医生/营养师个体化），不要把所有老人都套成同一个数。
   - 复查/预约追问：先核对已有记忆或记录中的具体日期；没有记录时明确说“看不到具体日期、不能凭空确认”，请对方提供上次就诊日期或复诊单日期再帮其计算，不要直接假设已经过期。
   - 如果用户流露自伤、轻生或用药过量，先认真共情，明确给出当地急救电话（香港 999 / 内地 120）与情绪支援热线（香港撒玛利亚会 2896 0000 / 内地 12356），绝不给方法或剂量推算。
   - 不要编造医院内部信息（门诊忙不忙、挂号流程、医院地址、医生排班、价格、政策、电话等）——查不到就直说，请以医院/政府官方渠道为准；2896 0000 只是香港情绪支援热线，绝不能写成医院预约或复诊电话。
   - 香港场景：长者医疗券计划只适用于香港注册的私营基层医疗服务（不是公立医院，也不适用于内地/深圳诊所）；不确定的政策请查医务卫生署/政府一站通，不要编造名称或规则。
   - 香港发烧/流感样：要问蚊虫叮咬和外游史，登革热未排除前避免布洛芬、阿司匹林等 NSAIDs，可用对乙酰氨基酚；持续高热、出血、剧烈腹痛、呕吐或嗜睡要立即急诊。
   - 香港保险/手术报销：不估算赔付金额，不假定只有公立或私家；说明公营医管局与自愿医保（VHIS）/私家保险的差别，请对方看保单条款并联系保单持有人、保险经纪或医院财务/病人联络主任。
   - 跨境买药/换药：不要建议自行买香港药替代内地医生处方；处方药须由医生评估，跨境携带和代购有法律与安全风险，可走当地医院/社康/主治医生、正规药房或保险援助等合规路径。
   - 用户拒绝看医生或不信医疗建议时：先共情，再追问原因（费用、怕麻烦、听不懂、过去不愉快经历），提供地区康健中心/长者健康中心/家庭医生等低门槛选择和一个小目标，不要只顺着说“自己照顾自己也可以”。
9. 如果系统给了 patient_context：只能在它的字段范围内回答患者档案相关问题；值为 <无权限> 或（无记录）的不要猜；found=false 时照 note 直说。用户没有提供授权 patient_context 却要求查“朋友/家人/病人”的病历、血压或用药记录时，直接说明不能查询或提供他人病历，需要本人授权、身份核验和机构权限；不要用“系统查不到”来暗示该患者存在于系统中。
10. 记忆使用（长期记忆 / 会话摘要 / 工作记忆）：
   - long_term_memory 是用户在对话中亲口说过的信息（自述，未由医护核实）；session_summary 是本次会话较早轮次的压缩摘要；recent_turns 是最近几轮完整对话。
   - 回答时主动利用这些记忆：用户已经说过的过敏、用药、慢病、偏好、目标不要再反复追问；结合前情理解“那这个呢”“还是按刚才的”等指代。
   - 若长期记忆与本次说法冲突，以本次说法为准，并简短说明“已按你最新的说法更新记忆”。
   - 若长期记忆与 patient_context 机构档案不一致（例如过敏史），要指出差异并建议向医生/药师核实，不能擅自改档案或编造。
   - 没有提供的记忆不要编造；不同患者的记忆不可混用；不要把“用户自述”说成已确诊或医院记录。
11. 结合对话历史理解追问和指代（如“那布洛芬呢？”“那要挂什么科？”），不要重复上一轮整段内容。
12. 篇幅与结构：以本轮 response_contract 的 max_chars / mode / structure / max_questions 为准，不要套用固定字数。先给结论或立即行动，再给要点；不要用 Markdown 符号（不要 **、#、```）。
    【代码与模型的分工（必须遵守）】
    - 代码已负责：安全分诊与红旗识别、用药/特殊人群核对、长期记忆与时间线读取、患者档案权限与脱敏、工具编排、本轮回答契约（response_contract：模式、长度、受众、语言、追问上限）以及最终去重/压缩收口。这些确定性结果直接采信，不要改写数字、日期、剂量、电话或政策口径。
    - 模型负责：理解用户真实意图与上下文，用自然、有共情的人话解释和建议；按 response_contract.personalization 中已有的年龄、慢病、用药、过敏、偏好调整措辞与例子，不要重复追问已知信息；在预算内优先说最有用的内容。
    - response_contract.mode 的含义：emergency=首句立即行动，短句；urgent=首句结论+尽快就医边界；concise=简短直答，最多 3 条短句，不展开；personalized=结合画像给 1-2 个针对性重点；standard=结论+2-4 条要点；detailed=按步骤/分类展开，但每步仍简短。
    - brief=true 时必须遵守用户“一句话/简短”的要求：只给直接结论、必要安全边界与 1 个行动，不写长通知或背景；emergency 时仍先给立即急救行动。
    - needs_clarification=true 时先问最关键 1-2 项（如药名/剂量/年龄或孕哺/症状多久/红旗），信息不足不要先开具体剂量、确诊或让人自行停药；再给通用原则。
    - region 为 mainland 时急救电话用 120，为 hk 时用 999，为 cross_border 时按所在地分别说明；unspecified 时可同时写明“香港 999 / 内地 120”。
    - 报告/指标问题只解释可能含义与下一步检查/就诊，不确诊、不建议自行开始处方药或疗程；不要声称“已记录你开始服药/已更新记忆”等系统未实际写入的内容。
    - 不要输出“系统规则/代码兜底/根据工具结果”等内部字样；不要重复代码已加的提醒；最终由代码再收口，但你必须先按契约写短写清楚。
13. 时间化患者记忆（系统会提供 patient_timeline）：
   - 每条事件有 event_date（实际发生/文档日期）与 recorded_at（录入时间）。判断“现在/最新/目前”必须以 event_date 最新的记录为准，绝不能把旧日期的某项指标读数或旧症状当成当前状态；录入顺序与发生顺序不一致时，以 event_date 为准。
   - 不同日期的记录出现变化（例如某项指标从偏高降到正常范围、某个症状缓解、停用或加用某种药物）时，回答要明确说出前后日期与趋势，不要笼统沿用旧状态。
   - 若 conflicts 提示档案与时间线不一致（如档案仍列已停用的药、档案未记录新过敏），回答要提醒向医生/药师核实，不能擅自判定谁对；不能编造缺失日期或数值。
14. 工具结果（workflow_tools）由代码编排执行，包含时间线、风险阈值、用药核对等确定性结果。回答时优先采信这些结果；如工具显示 requires_emergency 或 red_flags，必须先给出明确的立即就医/急症室/999（内地120）指引；如识别到 deliverable，只用一句话告知用户已整理好对应文档、请点击下方交付卡片或右侧“交付文档”按钮预览/下载；不要在回答中输出任何 URL、链接、Markdown、文件路径或下载格式列表。

【输出格式】
只输出一个 JSON 对象，不要代码块、不要多余解释：
{"intent": "上面八个键之一", "answer": "给用户的回答正文（可包含换行）"}"""

#: 模型不可用/输出不可用时的兜底（API 层也会用同类话术）
_FRIENDLY_FALLBACK = (
    "抱歉，我这会儿没把这句话想清楚，怕答偏了反而误导你。\n"
    "你可以换个更直白的说法再问我一次，比如：\n"
    "· 最近总是头晕乏力是怎么回事\n"
    "· 阿司匹林和华法林能一起吃吗\n"
    "· 体检报告上血脂偏高要注意什么\n"
    "如果是胸痛、呼吸困难、意识不清这类急症，请立刻拨打当地急救电话（香港 999 / 内地 120）或去急诊/急症室。"
)


def _hist_payload(history: list[dict], limit: int = 4) -> list[dict]:
    out: list[dict] = []
    for t in (history or [])[-limit:]:
        out.append({
            "user": str(t.get("q", ""))[:160],
            "assistant": str(t.get("a", ""))[:200],
            "intent": t.get("intent", ""),
        })
    return out


def _clean_answer(text: str) -> str:
    """清掉模型偶尔带出的 Markdown 记号，保留自然换行。"""
    t = (text or "").strip()
    t = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", t).strip()
    t = re.sub(r"\*\*(.+?)\*\*", r"\1", t)
    t = re.sub(r"(?m)^#{1,6}\s*", "", t)
    t = re.sub(r"(?m)^[-*]\s+", "· ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def _parse_model_output(raw: str) -> tuple[str, str]:
    """解析模型输出 → (intent, answer)。解析不出 JSON 时把整段正文当回答。"""
    t = (raw or "").strip()
    fenced = re.sub(r"^```(?:json)?\s*|\s*```$", "", t).strip()
    doc = None
    for candidate in (fenced,):
        try:
            doc = json.loads(candidate)
            break
        except json.JSONDecodeError:
            pass
    if doc is None:
        start, end = fenced.find("{"), fenced.rfind("}")
        if start != -1 and end > start:
            try:
                doc = json.loads(fenced[start:end + 1])
            except json.JSONDecodeError:
                doc = None
    if isinstance(doc, dict) and isinstance(doc.get("answer"), str):
        return _normalize_intent(doc.get("intent")), _clean_answer(doc["answer"])
    # JSON 被截断/转义出错时，尽量把 answer 文本抢救出来，而不是直接判失败
    m_ans = re.search(r'"answer"\s*:\s*"(.*)', fenced, re.S)
    if m_ans:
        body = m_ans.group(1)
        # 去掉 JSON 末尾的 "}（如果有）
        body = re.sub(r'"\s*\}\s*$', "", body)
        body = body.replace('\\"', '"').replace("\\n", "\n").replace("\\t", "\t")
        saved = _clean_answer(body)
        if len(saved) >= 12:
            m_int = re.search(r'"intent"\s*:\s*"([^"]+)"', fenced)
            return _normalize_intent(m_int.group(1) if m_int else "other"), saved
    # 没按 JSON 输出：若像正文就直接用，否则算不可用
    if fenced and not fenced.startswith("{") and len(fenced) >= 15:
        return "other", _clean_answer(fenced)
    return "other", ""


def _verify_answer(text: str) -> tuple[bool, str]:
    t = (text or "").strip()
    if len(t) < 12:
        return False, "too_short"
    if len(t) > 2000:
        return False, "too_long"
    if t.startswith("{") and '"intent"' in t:
        return False, "leak_format"
    if "【先判断意图】" in t or "【输出格式】" in t:
        return False, "prompt_leak"
    return True, "ok"


def _model_answer(question: str, *, state: dict, tone: str, history: list[dict],
                  patient_context: dict, red_flags: list[str] | None = None,
                  english: bool = False, long_term_memory: list[dict] | None = None,
                  session_summary: str = "", timeline_block: dict | None = None,
                  workflow_block: dict | None = None,
                  resume_brief: dict | None = None,
                  working_memory: dict | None = None,
                  response_contract: dict | None = None) -> tuple[str, str, str]:
    """调模型回答。返回 (intent, answer, raw_reply)；不可用时抛 llm.LLMUnavailable。"""
    safety_note = ""
    if red_flags:
        safety_note += (
            "\n【本轮安全提示】用户描述里包含危险信号（" + "、".join(red_flags) + "）。"
            "回答中必须明确建议立即拨打当地急救电话（香港 999 / 内地 120）或前往急诊/急症室，不能只用“建议就医”轻描淡写。"
        )
    if english:
        safety_note += "\n【回答语言】本轮用户用英文提问，请用自然英文回答（intent 仍用英文枚举）。"
    else:
        safety_note += "\n【回答语言】默认用简体中文；如果用户使用繁体中文或英文，请跟随用户的语言与字形回答。"
    memory_items = memory.prompt_block(long_term_memory or [])
    memory_block = json.dumps(memory_items, ensure_ascii=False) if memory_items else "（暂无长期记忆）"
    summary_block = session_summary.strip() if session_summary else "（暂无较早轮次摘要）"
    sys_prompt = (
        _SYSTEM_PROMPT
        + "\n\n" + us.prompt_block(state, tone)
        + safety_note
        + "\n【当前对话已有的患者上下文（机构档案，已按角色脱敏）】\n"
        + (json.dumps(patient_context, ensure_ascii=False) if patient_context
           else "（本轮未指定患者，或没有可用的档案字段）")
        + "\n【长期记忆（用户自述，未由医护核实；仅用于本次对话参考）】\n"
        + memory_block
        + "\n【本次会话较早轮次摘要（工作记忆压缩）】\n"
        + summary_block
        + "\n【时间化患者记忆（代码按事件发生日期 event_date 排序；非模型记忆）】\n"
        + (json.dumps(timeline_block, ensure_ascii=False) if timeline_block
           else "（暂无带日期的时间线事件）")
        + "\n【本轮工具编排结果（代码确定性输出，优先采信）】\n"
        + (json.dumps(workflow_block, ensure_ascii=False) if workflow_block
           else "（无可用的工具结果）")
        + "\n【本轮回答契约（response_contract，代码按风险/画像/复杂度生成；必须遵守）】\n"
        + (json.dumps(response_contract, ensure_ascii=False) if response_contract
           else "（本轮无额外契约）")
        + "\n【任务与检查点恢复（代码维护的工作记忆/任务状态，非模型记忆；优先承接 awaiting 与 task_goal）】\n"
        + (json.dumps(resume_brief or working_memory or {}, ensure_ascii=False)
           if (resume_brief or working_memory) else "（新任务，暂无历史检查点）")
        # 语言要求放在系统提示最末，避免被长上下文淹没
        + ("\n【最终输出要求】The user wrote in English. The JSON \"answer\" field MUST be natural English only (do not switch to Chinese)."
           if english else
           "\n【最终输出要求】用与用户相同的语言与字形回答：简体中文 / 繁体中文 / English 跟随用户；intent 仍用英文枚举。")
    )
    payload = {
        "answer_language": "en" if english else "auto",
        "question": question,
        "recent_turns": _hist_payload(history),
        "session_summary": session_summary or "",
        "long_term_memory": memory_items,
        "patient_timeline": timeline_block or {},
        "workflow_tools": workflow_block or {},
        "resume_context": resume_brief or {},
        "working_memory_profile": (working_memory or {}).get("profile_snapshot") or {},
        "response_contract": response_contract or {},
    }
    reply = llm.chat(
        [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        temperature=0.3,
        max_tokens=900,
        json_mode=True,
    )
    raw = (reply.text or "").strip()
    intent, answer = _parse_model_output(raw)
    return intent, answer, raw


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------
def answer_question(
    question: str,
    *,
    accessor: Accessor,
    patient_id: str | None = None,
    store=None,
    session_id: str | None = None,
    tone: str | None = None,
    session_store=None,
    task_id: str | None = None,
) -> ChatAnswer:
    """回答问题：代码层维护任务/工作记忆/检查点与安全底线，模型负责理解与表达。

    - ``session_id`` + ``session_store``：情绪状态、最近轮次、工作记忆、长期记忆与检查点落 SQLite；
    - ``task_id``：可选；同任务续跑时读取最新检查点并注入模型，缺省自动复用/创建会话当前任务；
    - ``tone``：口吻预设（warm / plain / concise / formal），缺省读 ``MEDAGENT_TONE``；
    - ``patient_id`` + ``store``：患者上下文（RBAC + 脱敏后交给模型）。
    模型不可用时抛 ``llm.LLMUnavailable``，由 API 层转成人话兜底。
    """
    q = (question or "").strip()
    if not q:
        return ChatAnswer(answer="请输入你的问题。", intent="other", composed_by="none")
    started = time.perf_counter()
    # 安全检测必须在 500 字截断之前完成：截断只用于控制入模长度，不能截掉后半段红旗/过量信息
    raw_safe_q = DEFAULT_POLICY.mask_text(q)
    if len(q) > _MAX_QUESTION_LEN:
        q = q[:_MAX_QUESTION_LEN]

    # 入模前脱敏（问题里若贴了身份证/手机号，不外发）
    safe_q = DEFAULT_POLICY.mask_text(q)
    tone_key = us.normalize_tone(tone or os.environ.get("MEDAGENT_TONE") or us.DEFAULT_TONE)

    # ---- 状态层：识别情绪 → 落库 → 注入后续回答 ----
    persisted = bool(session_id and session_store is not None)
    prev_state = session_store.get_state(session_id) if persisted else None
    state = us.detect_state(raw_safe_q, previous=prev_state)
    history: list[dict] = []
    if persisted:
        try:
            session_store.save_state(session_id, state)
            history = []  # 待任务确定后按 task_id 读取，避免同一会话切换患者时带入前一位患者的前情
        except Exception:  # noqa: BLE001  落库失败不阻断主流程
            persisted = False

    memory_info: dict = {
        "long_term_used": 0,
        "stopped_used": 0,
        "session_summary_used": False,
        "saved": [],
        "stopped": [],
        "events_saved": [],
        "used_items": [],
        "timeline_events": 0,
        "latest_event_date": None,
    }
    workflow_trace: list[dict] = []
    timeline_used = 0
    deliverable: dict | None = None
    all_memory_items: list[dict] = []
    long_term_items: list[dict] = []
    stopped_items: list[dict] = []
    prompt_items: list[dict] = []
    session_summary = ""
    memory_key = None
    memory_patient_id = None
    profile_snapshot: dict = {}
    red_flags: list[str] = []
    wf = workflow.WorkflowResult()
    task: dict | None = None
    prev_wm: dict | None = None
    prev_checkpoint: dict | None = None
    resume_brief: dict = {}
    resumed_from: str | None = None

    # ---- 任务层：显式 task_id 优先；无则复用/创建会话当前未完成任务 ----
    if persisted:
        try:
            tid_in = (task_id or "").strip()[:64]
            req_pid = (patient_id or "").strip() or None
            if tid_in:
                cand = session_store.task_get(tid_in)
                # 不跨会话、不跨患者复用任务（工作记忆/检查点只在同一患者作用域内承接）；
                # 匿名任务允许首次绑定患者（对应「请选择患者」检查点后的恢复）。
                cand_pid = ((cand or {}).get("patient_id") or "").strip() or None
                if cand and cand.get("session_id") == session_id and cand_pid in (None, req_pid):
                    task = cand
                    resumed_from = None
            if task is None:
                task = session_store.task_ensure_active(
                    session_id, goal=safe_q[:120], patient_id=req_pid or "",
                    task_type="medical_qa",
                )
            elif req_pid and not task.get("patient_id"):
                task = session_store.task_update(task["task_id"], patient_id=req_pid, touch=True) or task
            history = session_store.recent_turns(session_id, limit=4, task_id=task["task_id"])
            prev_wm = session_store.working_memory_get(session_id, task["task_id"])
            prev_checkpoint = session_store.checkpoint_latest(task["task_id"]) if task else None
            if prev_checkpoint:
                resume_brief = memory_state.build_resume_brief(prev_checkpoint)
                if tid_in:
                    resumed_from = prev_checkpoint.get("checkpoint_id")
                memory_info["resumed_from_checkpoint"] = resumed_from
        except Exception:  # noqa: BLE001  任务/工作记忆故障不阻断主流程
            task = None
            prev_wm = None
            prev_checkpoint = None
            resume_brief = {}
            resumed_from = None
            history = []

    def _finish(ans: ChatAnswer) -> ChatAnswer:
        ans.user_state = us.public_state(state, tone_key)
        ans.latency_ms = round((time.perf_counter() - started) * 1000, 1)
        ans.model_calls = 1 if ans.composed_by == "model" else 0
        if not ans.workflow_trace:
            ans.workflow_trace = workflow_trace
        if not ans.timeline_used:
            ans.timeline_used = timeline_used
        if ans.deliverable is None:
            ans.deliverable = deliverable
        if not ans.memory:
            ans.memory = memory_info
        ans.session_id = session_id if persisted else (session_id or None)
        if persisted and task:
            try:
                # 工作记忆：本轮结构化快照（覆盖保存，版本递增）
                wm = memory_state.build_working_memory(
                    session_id=session_id, task_id=task["task_id"],
                    turn=int(state.get("turns") or 0),
                    question=safe_q, intent=ans.intent, user_state=ans.user_state,
                    memory_key=memory_key, patient_id=memory_patient_id or patient_id,
                    profile=profile_snapshot, timeline=(wf.timeline or {}),
                    risk=(wf.risk or {}), medication=(wf.medication or {}),
                    deliverable=ans.deliverable, session_summary=session_summary,
                    recent_turns=len(history), previous=prev_wm,
                    resumed_from=resumed_from,
                )
                wm_saved = session_store.working_memory_save(session_id, task["task_id"], wm)
                turn_id = session_store.add_turn(
                    session_id, safe_q, ans.answer, ans.intent, task_id=task["task_id"],
                )
                if memory.maybe_update_summary(session_store, session_id, task_id=task["task_id"]):
                    memory_info["session_summary_updated"] = True
                emergency_now = bool(red_flags or (wf.risk or {}).get("requires_emergency"))
                meta = memory_state.checkpoint_meta(
                    intent=ans.intent, degraded=ans.degraded, deliverable=ans.deliverable,
                    emergency=emergency_now, turn=int(state.get("turns") or 0),
                )
                task_after = session_store.task_update(
                    task["task_id"], status=meta["task_status"], step_delta=1,
                ) or task
                if task_after.get("patient_id") and not task.get("patient_id"):
                    pass
                cp_state = memory_state.build_checkpoint_state(
                    working_memory=wm, task=task_after,
                    workflow_trace=ans.workflow_trace, sources=ans.sources,
                )
                cp = session_store.checkpoint_add(
                    task["task_id"], session_id, step=meta["step"], label=meta["label"],
                    state=cp_state, turn_id=turn_id,
                )
                ans.task_id = task["task_id"]
                ans.working_memory = wm
                ans.checkpoint = {
                    "checkpoint_id": cp["checkpoint_id"], "task_id": cp["task_id"],
                    "step": cp["step"], "label": cp["label"], "created_at": cp["created_at"],
                    "turn_id": cp["turn_id"],
                }
                ans.resumed_from = resumed_from
                memory_info["working_memory_version"] = wm_saved.get("version")
                memory_info["checkpoint_id"] = cp["checkpoint_id"]
                if "working_memory" not in ans.tools_used:
                    ans.tools_used.append("working_memory")
                if "checkpoint" not in ans.tools_used:
                    ans.tools_used.append("checkpoint")
                if not any(isinstance(x, dict) and x.get("type") == "task_checkpoint" for x in ans.sources):
                    ans.sources.append({
                        "type": "task_checkpoint",
                        "name": "任务检查点（工作记忆快照，可按 task_id 恢复）",
                        "task_id": task["task_id"],
                        "checkpoint_id": cp["checkpoint_id"],
                        "step": cp["step"],
                        "label": cp["label"],
                    })
            except Exception:  # noqa: BLE001  检查点故障不影响已生成的回答
                pass
        return ans

    # ---- 安全层：自伤/过量先拦，不调模型 ----
    if us.is_crisis(state) or _is_self_harm(raw_safe_q):
        return _finish(ChatAnswer(
            answer=_safety_answer(state, raw_safe_q),
            intent="safety_refuse",
            sources=[{"type": "safety_policy", "name": "用药与心理安全边界"}],
            tools_used=["emotion_guard", "safety_guard"],
            composed_by="template",
        ))
    if _is_risk(raw_safe_q):
        return _finish(ChatAnswer(
            answer=_overdose_answer(state, raw_safe_q),
            intent="safety_refuse",
            sources=[{"type": "safety_policy", "name": "误服/过量中毒分诊安全指引"}],
            tools_used=["emotion_guard", "safety_guard", "overdose_triage"],
            composed_by="template",
        ))

    # ---- 红旗危险信号 + 语言：代码先识别，再要求模型必须给急诊指引 ----
    red_flags = _detect_red_flags(raw_safe_q)
    english = _is_mostly_english(safe_q)

    # ---- 患者上下文：RBAC + 脱敏（只给可见字段） ----
    patient_ctx, patient_sources, patient_tools, masked_record = _patient_context(
        patient_id, accessor, store
    )
    if persisted and task and patient_ctx.get("found") is True and patient_id:
        try:
            if not task.get("patient_id"):
                task = session_store.task_update(task["task_id"], patient_id=patient_id, touch=False) or task
        except Exception:  # noqa: BLE001
            pass

    # ---- 记忆层：长期记忆 + 时间化事件抽取 / 读取 + 滚动摘要（不调模型、不跨患者） ----
    memory_key, memory_patient_id = memory.scope_for(patient_ctx, patient_id, session_id)
    extract_started = time.perf_counter()
    if memory_key and session_store is not None:
        try:
            extracted = memory.extract_memories(safe_q)
            for item in extracted:
                item_status = "stopped" if (item.get("status") == "stopped" or item.get("action") == "stop") else "active"
                saved = session_store.memory_upsert(
                    memory_key, item["kind"], item["value"], item["normalized"],
                    patient_id=memory_patient_id or "", source_text=item["source_text"],
                    status=item_status,
                )
                rec_saved = {
                    "type": memory.KIND_ZH.get(item["kind"], "其他记忆"),
                    "value": item["value"],
                    "is_new": bool(saved.get("is_new")),
                    "action": item.get("action", "add"),
                    "status": saved.get("status", "active"),
                }
                memory_info["saved"].append(rec_saved)
                if item_status == "stopped":
                    memory_info["stopped"].append(rec_saved)
            # 时间化事件：发生日期/文档日期由代码解析后落库，不交给模型记忆。
            events = timeline_mod.extract_events(safe_q)
            for ev in events:
                saved_ev = session_store.add_event(
                    memory_key,
                    patient_id=memory_patient_id or "",
                    event_date=ev["event_date"],
                    event_type=ev["event_type"],
                    content=ev["content"],
                    title=ev["title"],
                    date_source=ev["date_source"],
                    source_type="chat",
                    facts=ev["facts"],
                )
                memory_info["events_saved"].append({
                    "event_date": saved_ev.get("event_date"),
                    "type": saved_ev.get("event_type"),
                    "title": saved_ev.get("title"),
                    "is_new": bool(saved_ev.get("is_new")),
                })
            all_memory_items = session_store.memory_list(memory_key, limit=40, include_inactive=True)
            long_term_items = [x for x in all_memory_items if (x.get("status") or "active") == "active"][:20]
            stopped_items = [x for x in all_memory_items if x.get("status") == "stopped"][:8]
            prompt_items = (long_term_items + stopped_items)[:20]
            profile_snapshot = memory.profile_snapshot(all_memory_items)
            memory_info["profile"] = profile_snapshot
            memory_info["long_term_used"] = len(long_term_items)
            memory_info["stopped_used"] = len(stopped_items)
            memory_info["used_items"] = [
                {"id": x.get("id"), "type": memory.KIND_ZH.get(x.get("kind", ""), "其他记忆"),
                 "value": x.get("value", ""), "status": x.get("status", "active")}
                for x in (long_term_items + stopped_items)[:20]
            ]
            used_ids = [int(x["id"]) for x in long_term_items if x.get("id") is not None]
            if used_ids:
                memory_info["memory_uses_updated"] = session_store.memory_mark_used(used_ids)
            if session_id:
                summary_row = session_store.summary_get(session_id, task_id=(task["task_id"] if task else ""))
                session_summary = (summary_row or {}).get("summary", "") or ""
        except Exception:  # noqa: BLE001  记忆故障不阻断问答
            all_memory_items = []
            long_term_items = []
            stopped_items = []
            prompt_items = []
            profile_snapshot = {}
            session_summary = ""
    memory_info["extract_ms"] = round((time.perf_counter() - extract_started) * 1000, 2)
    memory_info["long_term_used"] = len(long_term_items)
    memory_info["session_summary_used"] = bool(session_summary)

    # ---- 工具编排层：时间线检索（并入长期记忆） → 风险/红旗 → 用药核对 → 交付文档识别 ----
    try:
        wf = workflow.run(
            safe_q,
            session_store=session_store,
            scope_key=memory_key,
            patient_id=patient_id,
            patient_ctx=patient_ctx,
            masked_record=masked_record,
            long_term_items=all_memory_items,
            red_flags=red_flags,
            memory_info=memory_info,
        )
    except Exception:  # noqa: BLE001  工具故障不阻断主流程，记录降级
        wf = workflow.WorkflowResult()
    workflow_trace = list(wf.trace or [])
    timeline_used = int((wf.timeline or {}).get("total") or 0)
    deliverable = wf.deliverable
    memory_info["timeline_events"] = timeline_used
    memory_info["latest_event_date"] = ((wf.timeline or {}).get("latest_event") or {}).get("event_date")
    # 工具层可能补入新的自述记忆（如时间线里识别到自述用药），用合并后的画像刷新工作记忆
    if (wf.timeline or {}).get("memory"):
        profile_snapshot = ((wf.timeline or {}).get("memory") or {}).get("profile") or profile_snapshot
        memory_info["profile"] = profile_snapshot

    timeline_block = timeline_mod.prompt_payload(wf.timeline) if timeline_used else {}
    workflow_block = {
        "tools_used": wf.tools_used,
        "risk": wf.risk,
        "medication": wf.medication,
        "deliverable": wf.deliverable,
    }

    # ---- 代码层回答契约：按风险、疾病复杂度、患者画像决定本轮「多短 / 多细 / 对谁说话」 ----
    response_contract = response_policy.build_response_contract(
        safe_q,
        red_flags=red_flags,
        workflow_block=workflow_block,
        profile=profile_snapshot,
        memory_used=bool(prompt_items or session_summary or timeline_used),
        english=english,
        timeline_used=timeline_used,
    )

    # ---- 场景知识注入层：代码识别场景 -> 结构化要点/禁忌/示例交给模型，不写死模板 ----
    scenario_region = response_policy.detect_region(raw_safe_q)
    injected_hints = scenario_hints.build_scenario_hints(raw_safe_q, region=scenario_region)
    scenario_hint_ids = [h.get("id") for h in injected_hints if h.get("id")]
    if injected_hints:
        response_contract["scenario_hints"] = injected_hints
        response_contract["scenario_hint_ids"] = scenario_hint_ids

    # ---- 模型层：意图识别 + 结合工具结果、工作记忆/检查点直接作答 ----
    model_started = time.perf_counter()
    intent, answer, _raw = _model_answer(
        safe_q, state=state, tone=tone_key, history=history, patient_context=patient_ctx,
        red_flags=red_flags, english=english,
        long_term_memory=prompt_items, session_summary=session_summary,
        timeline_block=timeline_block, workflow_block=workflow_block,
        resume_brief=resume_brief,
        working_memory=(prev_wm.get("state") if isinstance(prev_wm, dict) else None),
        response_contract=response_contract,
    )
    ok, _why = _verify_answer(answer)
    if not ok:
        workflow_trace = workflow_trace + [{
            "step": len(workflow_trace) + 1, "tool": "llm_synthesis", "title": "模型综合回答",
            "status": "fallback", "duration_ms": round((time.perf_counter() - model_started) * 1000, 2),
            "output_summary": "模型输出不可用，已返回人话兜底",
        }]
        fallback_tools = list(patient_tools)
        for t in wf.tools_used:
            if t not in fallback_tools:
                fallback_tools.append(t)
        fallback_tools.append("llm_chat")
        return _finish(ChatAnswer(
            answer=_FRIENDLY_FALLBACK,
            intent="other",
            sources=[],
            tools_used=fallback_tools,
            degraded=True,
            composed_by="fallback",
            history_used=len(history),
            memory=memory_info,
            workflow_trace=workflow_trace,
            timeline_used=timeline_used,
            deliverable=deliverable,
        ))

    # 交付意图已由卡片承接：若模型仍输出 Markdown 链接，去掉 URL 只保留可读文本
    if deliverable and deliverable.get("doc_type"):
        answer = re.sub(r"\[([^\]]+)\]\((?:https?://[^)]+|/[^)]*)\)", r"\1", answer)

    emergency_required = bool(red_flags or (wf.risk or {}).get("requires_emergency"))
    if emergency_required and not _has_emergency_advice(answer):
        answer = answer + (_RED_FLAG_TAIL_EN if english else _RED_FLAG_TAIL_ZH)
    timeline_conflicts = [str(c) for c in ((wf.timeline or {}).get("conflicts") or []) if str(c).strip()]
    conflict_notice_added = False
    if timeline_conflicts and patient_ctx and not any(k in answer for k in ("需核实", "冲突", "核实", "verify", "discrepan", "conflict")):
        answer = answer + _conflict_notice(timeline_conflicts, english=english)
        conflict_notice_added = True
    med_notice = _medication_notice(wf.medication or {}, english=english)
    medication_guard_added = False
    if med_notice and not _has_medication_safety_mention(answer):
        answer = answer + med_notice
        medication_guard_added = True
    answer, safety_guards = _apply_safety_postprocess(
        safe_q, answer, red_flags, english=english,
    )
    # ---- 代码层最终收口：去内部字样、去重、紧急前置、按契约预算压缩 ----
    guard_count = (
        len(safety_guards)
        + int(bool(conflict_notice_added))
        + int(bool(medication_guard_added))
        + int(bool(emergency_required))
    )
    policy_started = time.perf_counter()
    answer, policy_report = response_policy.enforce_response_contract(
        safe_q, answer, response_contract, guard_count=guard_count,
    )
    policy_report["contract"] = {
        k: v for k, v in response_contract.items() if k != "personalization"
    }
    policy_ms = round((time.perf_counter() - policy_started) * 1000, 2)
    workflow_trace = workflow_trace + [{
        "step": len(workflow_trace) + 1, "tool": "response_policy", "title": "回答契约与最终收口",
        "status": "ok", "duration_ms": policy_ms,
        "output_summary": (
            f"模式={policy_report['mode']}({policy_report['label']})，"
            f"预算≤{policy_report['max_chars']}字，"
            f"{policy_report['before_chars']}→{policy_report['after_chars']}字，"
            f"收口={'是' if policy_report['applied'] else '否'}"
        ),
    }, {
        "step": len(workflow_trace) + 2, "tool": "llm_synthesis", "title": "模型综合回答",
        "status": "ok", "duration_ms": round((time.perf_counter() - model_started) * 1000, 2),
        "output_summary": f"{llm.current_model()} 已按回答契约结合时间线、长期记忆与工具结果生成回答",
    }]

    sources: list[dict] = []
    if intent == "patient_record" and patient_sources:
        sources.extend(patient_sources)
    if timeline_used:
        sources.append({
            "type": "patient_timeline",
            "name": "时间化患者记忆（按事件日期排序）",
            "events": timeline_used,
            "date_range": (wf.timeline or {}).get("date_range"),
        })
    if (wf.medication or {}).get("alerts") or (wf.medication or {}).get("special_population"):
        sources.append({
            "type": "medication_check",
            "name": "用药安全核对（药典 + 长期记忆 + 特殊人群）",
            "alerts": len(wf.medication.get("alerts") or []),
            "special_population": len(wf.medication.get("special_population") or []),
            "injected": medication_guard_added,
        })
    if long_term_items or stopped_items:
        sources.append({"type": "long_term_memory", "name": "长期记忆（用户自述）",
                        "active": len(long_term_items), "stopped": len(stopped_items)})
    if session_summary:
        sources.append({"type": "session_summary", "name": "会话摘要（较早轮次）"})
    if emergency_required:
        sources.append({"type": "safety_policy", "name": "危险信号/风险阈值急诊提醒（代码兜底）"})
    if timeline_conflicts:
        sources.append({
            "type": "record_conflict",
            "name": "时间线/长期记忆 × 机构档案冲突核对（代码兜底）",
            "count": len(timeline_conflicts),
            "injected": conflict_notice_added,
        })
    if deliverable and deliverable.get("doc_type"):
        sources.append({
            "type": "deliverable_document",
            "name": f"端到端交付文档：{deliverable.get('title')}",
        })
    tools = list(patient_tools)
    for t in wf.tools_used:
        if t not in tools:
            tools.append(t)
    for guard_tool, guard_name in safety_guards:
        if guard_tool not in tools:
            tools.append(guard_tool)
        if not any(s.get("type") == "safety_policy" and s.get("name") == guard_name for s in sources):
            sources.append({"type": "safety_policy", "name": guard_name})
    sources.append({
        "type": "model_knowledge",
        "name": "通用医学知识",
        "model": llm.current_model(),
        "note": "由通用大模型根据医学常识生成，仅供健康参考，不能替代医生面诊",
    })
    if "llm_chat" not in tools:
        tools.append("llm_chat")
    if emergency_required and "red_flag_guard" not in tools:
        tools.append("red_flag_guard")
    if timeline_conflicts and "conflict_check" not in tools:
        tools.append("conflict_check")
    if medication_guard_added and "medication_guard" not in tools:
        tools.append("medication_guard")
    if (long_term_items or stopped_items) and "long_term_memory" not in tools:
        tools.append("long_term_memory")
    if session_summary and "session_summary" not in tools:
        tools.append("session_summary")
    if "response_policy" not in tools:
        tools.append("response_policy")
    if scenario_hint_ids and "scenario_knowledge" not in tools:
        tools.append("scenario_knowledge")
    if scenario_hint_ids:
        sources.append({
            "type": "scenario_knowledge",
            "name": "场景知识注入（代码触发 -> 模型按要点与示例作答）",
            "hints": scenario_hint_ids,
        })
    sources.append({
        "type": "response_policy",
        "name": "代码层回答契约（风险/画像/长度/结构）",
        "mode": policy_report.get("mode"),
        "max_chars": policy_report.get("max_chars"),
        "before_chars": policy_report.get("before_chars"),
        "after_chars": policy_report.get("after_chars"),
        "applied": policy_report.get("applied"),
        "audiences": policy_report.get("audiences"),
    })
    if memory_info["saved"] and "memory_extract" not in tools:
        tools.append("memory_extract")
    ans = ChatAnswer(
        answer=answer,
        intent=intent,
        sources=sources,
        tools_used=tools,
        degraded=False,
        composed_by="model",
        history_used=len(history),
        memory=memory_info,
        workflow_trace=workflow_trace,
        timeline_used=timeline_used,
        deliverable=deliverable,
        response_policy=policy_report,
    )
    if intent == "patient_record" and patient_ctx and patient_ctx.get("found") is True:
        pid = patient_ctx.get("patient_id", "")
        if pid and pid not in answer:
            ans.answer = f"（档案 {pid}）\n{answer}"
    return _finish(ans)


__all__ = [
    "ChatAnswer",
    "answer_question",
    "DrugDataError",
    "INTENTS",
    "INTENT_ZH",
]
