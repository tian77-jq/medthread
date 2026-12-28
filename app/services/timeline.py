"""时间化患者记忆：发生日期、文档日期、状态变化与冲突检测（纯代码）。

为什么必须由代码管理时间
------------------------
患者在不同日期上传/口述的血压、症状、用药、过敏会变化。通用大模型不会
可靠地记住“哪条是哪一天”“哪条更新”，更不能把 12 月 10 日的 150/95 当成
12 月 24 日的当前状态。因此本模块负责：
1. 从自然语言/文档文本中解析**事件发生日期**（绝对日期、相对日期或文档日期）；
2. 抽取结构化事实（血压、血糖、体重、体温、心率、血氧、症状、用药增减、过敏、慢病）；
3. 存入 SQLite（按患者/会话隔离），按 event_date 排序形成时间线；
4. 比较相邻事件，输出变化（如血压下降、症状缓解、停药/加药）与需核实冲突；
5. 把带日期的事实、最新状态与变化交给模型，由模型负责解释和表达。

边界：本模块只做确定性整理，不做诊断或处方。
"""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from typing import Any

# ---------------------------------------------------------------------------
# 日期解析
# ---------------------------------------------------------------------------
_FULL_DATE = re.compile(r"(?P<y>20\d{2})\s*[年\-/.]\s*(?P<m>\d{1,2})\s*[月\-/.]\s*(?P<d>\d{1,2})\s*(?:日|号)?")
_CN_MD = re.compile(r"(?P<m>\d{1,2})\s*月\s*(?P<d>\d{1,2})\s*(?:日|号)")
_CN_MD_NUM = re.compile(r"(?P<m>[一二三四五六七八九十]{1,2})\s*月\s*(?P<d>[一二三四五六七八九十]{1,3})\s*(?:日|号)")
_CN_NUM = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
_EN_MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9, "oct": 10,
    "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_MON_WORD = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_EN_MDY = re.compile(rf"\b(?P<mon>{_MON_WORD})\.?\s+(?P<d>\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s*(?P<y>20\d{{2}}))?\b", re.I)
_EN_DMY = re.compile(rf"\b(?P<d>\d{{1,2}})(?:st|nd|rd|th)?\s+(?P<mon>{_MON_WORD})\.?(?:,?\s*(?P<y>20\d{{2}}))?\b", re.I)
_WEEKDAY = {"一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "日": 6, "天": 6}
_REL_DATE_PAT = re.compile(
    r"大前天|前天|昨天|昨日|昨晚|昨夜|今天|今日|今早|今晨|刚才|刚刚|"
    r"(?:上上|上|本|这)?(?:周|星期|礼拜)[一二三四五六日天]|"
    r"上上周|上上个星期|上上星期|上上礼拜|本周|这周|本星期|这星期|"
    r"上周|上个星期|上星期|上礼拜|上个月|上上月|上上个月|本月初|这个月初|月初|"
    r"本月中旬|这个月中旬|月中旬|本月底|这个月底|月底|半年前|去年|"
    r"(?:\d+|[一二两三四五六七八九十]+)\s*(?:天|周|星期|个月?)前"
)


def _month_last_day(year: int, month: int) -> date:
    if month == 12:
        return date(year, 12, 31)
    return date(year, month + 1, 1) - timedelta(days=1)


def _weekday_in_week(ref: date, weekday: int, week_offset: int) -> date:
    """以周一为一周起点，返回相对 ref 所在周偏移 week_offset 周的指定星期。"""
    monday = ref - timedelta(days=ref.weekday())
    return monday + timedelta(weeks=week_offset, days=weekday)


def _parse_cn_md_num(raw: str) -> tuple[int, int] | None:
    m = _CN_MD_NUM.search(raw or "")
    if not m:
        return None
    mo, dy = _cn_to_int(m.group("m")), _cn_to_int(m.group("d"))
    if 1 <= mo <= 12 and 1 <= dy <= 31:
        return mo, dy
    return None


def _parse_en_date(raw: str) -> tuple[int, int, int | None] | None:
    for pat in (_EN_MDY, _EN_DMY):
        m = pat.search(raw or "")
        if m:
            mo = _EN_MONTHS.get(m.group("mon").lower())
            dy = int(m.group("d"))
            yr = int(m.group("y")) if m.group("y") else None
            if mo and 1 <= dy <= 31:
                return mo, dy, yr
    return None


def _date_mentions(text: str, ref: date | None = None) -> list[tuple[int, int, str]]:
    """找出文本中所有可解析的日期/相对日期片段（重叠时长者优先）。"""
    raw = text or ""
    hits: list[tuple[int, int, str]] = []
    for m in _FULL_DATE.finditer(raw):
        hits.append((m.start(), m.end(), "explicit"))
    for m in _CN_MD.finditer(raw):
        hits.append((m.start(), m.end(), "explicit"))
    for m in _CN_MD_NUM.finditer(raw):
        if _cn_to_int(m.group("m")) and _cn_to_int(m.group("d")):
            hits.append((m.start(), m.end(), "explicit"))
    for pat in (_EN_MDY, _EN_DMY):
        for m in pat.finditer(raw):
            if _EN_MONTHS.get(m.group("mon").lower()):
                hits.append((m.start(), m.end(), "explicit"))
    for m in _REL_DATE_PAT.finditer(raw):
        hits.append((m.start(), m.end(), "relative"))
    # 移除被更长片段完全包含的匹配（如“上周三”里的“上周”）
    hits.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    kept: list[tuple[int, int, str]] = []
    for h in hits:
        if any(k[0] <= h[0] and h[1] <= k[1] for k in kept):
            continue
        kept.append(h)
    return kept


def _cn_to_int(raw: str) -> int:
    s = (raw or "").strip()
    if s.isdigit():
        return int(s)
    if s in _CN_NUM:
        return _CN_NUM[s]
    if "十" in s:
        head, _, tail = s.partition("十")
        tens = _CN_NUM.get(head, 1) if head else 1
        ones = _CN_NUM.get(tail, 0) if tail else 0
        return tens * 10 + ones
    return 0


def _as_date(value: date | datetime | str | None) -> date:
    if value is None:
        return datetime.now().astimezone().date()
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    s = str(value).strip()
    m = _FULL_DATE.search(s) or re.search(r"(?P<y>20\d{2})-(\d{1,2})-(\d{1,2})", s)
    if m:
        return date(int(m.group("y")), int(m.group("m")), int(m.group("d")))
    m = _CN_MD.search(s)
    if m:
        return date(2026, int(m.group("m")), int(m.group("d")))
    return datetime.now().astimezone().date()


def parse_event_date(text: str, *, reference_date: date | datetime | str | None = None,
                     default_date: date | str | None = None,
                     default_source: str = "recorded") -> tuple[str, str]:
    """解析事件发生日期，返回 (YYYY-MM-DD, date_source)。

    date_source 取值：explicit（明确日期）/ relative（相对日期）/ document（文档日期）/ recorded（未注明，按录入日）。
    支持：2026-12-10、2026年12月10日、十二月十日、12月24日、Dec 10 2026、昨天/昨晚、
    上周三/本周五/N天前/上个月/月初/月底 等中英文表达。
    """
    ref = _as_date(reference_date)
    raw = text or ""

    m = _FULL_DATE.search(raw)
    if m:
        try:
            return date(int(m.group("y")), int(m.group("m")), int(m.group("d"))).isoformat(), "explicit"
        except ValueError:
            pass

    cn_num = _parse_cn_md_num(raw)
    if cn_num:
        try:
            d = date(ref.year, cn_num[0], cn_num[1])
            if d > ref + timedelta(days=7):
                d = date(ref.year - 1, cn_num[0], cn_num[1])
            return d.isoformat(), "explicit"
        except ValueError:
            pass

    en = _parse_en_date(raw)
    if en:
        try:
            yr = en[2] if en[2] else ref.year
            d = date(yr, en[0], en[1])
            if en[2] is None and d > ref + timedelta(days=7):
                d = date(yr - 1, en[0], en[1])
            return d.isoformat(), "explicit"
        except ValueError:
            pass

    m = _CN_MD.search(raw)
    if m:
        try:
            d = date(ref.year, int(m.group("m")), int(m.group("d")))
            if d > ref + timedelta(days=7):
                d = date(ref.year - 1, int(m.group("m")), int(m.group("d")))
            return d.isoformat(), "explicit"
        except ValueError:
            pass

    # 相对日期（先长后短，避免“大前天”被“前天”抢先）
    if re.search(r"大前天", raw):
        return (ref - timedelta(days=3)).isoformat(), "relative"
    if re.search(r"前天", raw):
        return (ref - timedelta(days=2)).isoformat(), "relative"
    if re.search(r"昨天|昨日|昨晚|昨夜", raw):
        return (ref - timedelta(days=1)).isoformat(), "relative"
    if re.search(r"今天|今日|今早|今晨|刚才|刚刚", raw):
        return ref.isoformat(), "relative"

    m = re.search(r"(\d+|[一二两三四五六七八九十]+)\s*天前", raw)
    if m:
        n = _cn_to_int(m.group(1))
        if n > 0:
            return (ref - timedelta(days=n)).isoformat(), "relative"

    # 带星期的相对表达：上周三 / 本周五 / 周三 / 上上周一
    m = re.search(r"(上上|上|本|这)?\s*(?:周|星期|礼拜)\s*([一二三四五六日天])", raw)
    if m:
        prefix = m.group(1) or ""
        wd = _WEEKDAY.get(m.group(2), 0)
        if prefix == "上上":
            return _weekday_in_week(ref, wd, -2).isoformat(), "relative"
        if prefix == "上":
            return _weekday_in_week(ref, wd, -1).isoformat(), "relative"
        if prefix in ("本", "这"):
            return _weekday_in_week(ref, wd, 0).isoformat(), "relative"
        # 裸“周三”：取不晚于参考日期的最近一次该星期
        cand = _weekday_in_week(ref, wd, 0)
        if cand > ref:
            cand -= timedelta(days=7)
        return cand.isoformat(), "relative"

    if re.search(r"上上周|上上个星期|上上星期|上上礼拜", raw):
        return (ref - timedelta(days=14)).isoformat(), "relative"
    if re.search(r"上周|上个星期|上星期|上礼拜", raw):
        return (ref - timedelta(days=7)).isoformat(), "relative"
    if re.search(r"本周|这周|本星期|这星期", raw):
        return ref.isoformat(), "relative"

    m = re.search(r"(\d+|[一二两三四五六七八九十]+)\s*(?:周|星期)前", raw)
    if m:
        n = _cn_to_int(m.group(1))
        if n > 0:
            return (ref - timedelta(days=7 * n)).isoformat(), "relative"

    if re.search(r"半年前", raw):
        return (ref - timedelta(days=182)).isoformat(), "relative"

    m = re.search(r"(\d+|[一二两三四五六七八九十]+)\s*个月?前", raw)
    if m:
        n = _cn_to_int(m.group(1))
        if n > 0:
            return (ref - timedelta(days=30 * n)).isoformat(), "relative"

    if re.search(r"本月初|这个月初|月初", raw):
        return date(ref.year, ref.month, 1).isoformat(), "relative"
    if re.search(r"本月中旬|这个月中旬|月中旬", raw):
        return date(ref.year, ref.month, 15).isoformat(), "relative"
    if re.search(r"本月底|这个月底|月底", raw):
        return _month_last_day(ref.year, ref.month).isoformat(), "relative"
    if re.search(r"上上个月|上上月", raw):
        return (ref - timedelta(days=60)).isoformat(), "relative"
    if re.search(r"上个月|上月", raw):
        return (ref - timedelta(days=30)).isoformat(), "relative"
    if re.search(r"去年", raw):
        return (ref - timedelta(days=365)).isoformat(), "relative"

    if default_date:
        try:
            return _as_date(default_date).isoformat(), default_source
        except Exception:
            pass
    return ref.isoformat(), default_source


def has_explicit_date(text: str, *, reference_date: date | datetime | str | None = None) -> bool:
    """文本是否包含可解析的发生日期（用于判断是否应记为历史事件）。"""
    return bool(_date_mentions(text, reference_date))


# ---------------------------------------------------------------------------
# 事实抽取
# ---------------------------------------------------------------------------
_VITAL_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("血压", re.compile(
        r"(?:血压|血壓|BP|blood\s*pressure)[^\d]{0,10}(\d{2,3})\s*[/／]\s*(\d{2,3})"
        r"|(\d{2,3})\s*[/／]\s*(\d{2,3})\s*(?:mmHg|毫米汞柱|mmHg\.?)",
        re.IGNORECASE,
    )),
    ("血糖", re.compile(
        r"(?:空腹血糖|餐后血糖|血糖|blood\s*sugar|glucose)\s*(?:仪|儀|机|機)?\s*"
        r"(?:(?:测|測|量|验|驗)(?:到|得|出|咗|了)?|值|读数|讀數|结果|結果|水平|指数|指數)?\s*"
        r"(?:是|为|為|有|约|約|：|:)?\s*(\d+(?:\.\d+)?)\s*(?:mmol/L|mmol/l)?",
        re.IGNORECASE,
    )),
    ("糖化血红蛋白", re.compile(
        r"(?:糖化血红蛋白|糖化血紅蛋白|HbA1c)\s*(?:值|结果|結果)?\s*(?:是|为|為|有|约|約|：|:)?\s*(\d+(?:\.\d+)?)\s*%?",
        re.IGNORECASE,
    )),
    ("体重", re.compile(
        r"体重[^\d]{0,4}(\d+(?:\.\d+)?)\s*(kg|KG|公斤|斤)", re.IGNORECASE,
    )),
    ("体温", re.compile(
        r"(?:体温|temperature)[^\d]{0,4}(3[5-9](?:\.\d)?|4[0-2](?:\.\d)?)", re.IGNORECASE,
    )),
    ("心率", re.compile(
        r"(?:心率|heart\s*rate|pulse)[^\d]{0,6}(\d{2,3})", re.IGNORECASE,
    )),
    ("血氧", re.compile(
        r"(?:血氧|SpO2|oxygen\s*saturation)[^\d]{0,6}(\d{2,3})\s*%?", re.IGNORECASE,
    )),
]
_VITAL_KEYS = tuple(k for k, _ in _VITAL_RULES)

_SYMPTOMS = (
    "头晕", "眩晕", "头痛", "头疼", "乏力", "疲劳", "失眠", "睡不着", "咳嗽", "发烧", "发热",
    "胸闷", "胸痛", "心慌", "心悸", "气促", "气短", "呼吸困难", "喘不上气", "恶心", "呕吐",
    "腹痛", "肚子痛", "腹泻", "便秘", "胃痛", "关节痛", "腰疼", "背痛", "耳鸣", "视物模糊",
    "水肿", "肿胀", "麻木", "皮疹", "瘙痒", "盗汗", "出汗", "口渴", "多尿", "体重下降",
    "食欲不振", "咽痛", "鼻塞", "咳痰",
)
_SYMPTOM_RE = "|".join(sorted([re.escape(x) for x in _SYMPTOMS], key=len, reverse=True))
_EN_SYMPTOMS = {
    "dizziness": "头晕", "headache": "头痛", "chest pain": "胸痛", "shortness of breath": "气短",
    "fatigue": "乏力", "fever": "发热", "cough": "咳嗽", "nausea": "恶心", "vomiting": "呕吐",
    "abdominal pain": "腹痛", "diarrhea": "腹泻", "constipation": "便秘", "insomnia": "失眠",
    "palpitations": "心悸", "swelling": "水肿", "numbness": "麻木", "rash": "皮疹",
}
_SYMPTOM_NEG = re.compile(
    rf"(?:无|沒有|没有|没|沒|冇|未见|未見|不伴|否认|否認|不再有|已无|已無|没有明显|沒有明顯|没再|沒再|不再)\s*({_SYMPTOM_RE})"
    rf"|({_SYMPTOM_RE})\s*(?:已缓解|已緩解|缓解了|緩解了|好转|好轉|明显好转|明顯好轉|消失|没有了|沒有了|不明显|不明顯|减轻|減輕|缓解|緩解)"
)
_SYMPTOM_CONTRAST = re.compile(r"但|但是|不过|不過|却|卻|反而|其实|其實")
_NO_SYMPTOM_ALL = re.compile(r"无不适|无特殊不适|没有不舒服|症状消失|症状全部缓解|ninety|no symptoms", re.IGNORECASE)

_MED_LEXICON = (
    "阿司匹林", "华法林", "氯吡格雷", "替格瑞洛", "布洛芬", "对乙酰氨基酚", "扑热息痛",
    "二甲双胍", "格列美脲", "格列齐特", "阿卡波糖", "胰岛素", "恩格列净", "达格列净",
    "氨氯地平", "硝苯地平", "非洛地平", "缬沙坦", "氯沙坦", "厄贝沙坦", "替米沙坦",
    "依那普利", "培哚普利", "雷米普利", "美托洛尔", "比索洛尔", "阿替洛尔", "普萘洛尔",
    "阿托伐他汀", "瑞舒伐他汀", "辛伐他汀", "依折麦布", "螺内酯", "呋塞米", "氢氯噻嗪",
    "奥美拉唑", "雷贝拉唑", "泮托拉唑", "法莫替丁", "左甲状腺素", "甲巯咪唑", "碳酸钙",
    "维生素D", "甲钴胺", "叶酸", "别嘌醇", "非布司他", "苯溴马隆", "头孢氨苄", "阿莫西林",
    "左氧氟沙星", "阿奇霉素", "克拉霉素", "甲硝唑", "氟西汀", "舍曲林", "艾司西酞普兰",
    "地西泮", "艾司唑仑", "氯硝西泮", "沙丁胺醇", "布地奈德", "孟鲁司特", "氯雷他定",
    "西替利嗪", "泼尼松", "地塞米松", "利伐沙班", "达比加群", "胺碘酮", "地高辛",
    "万古霉素", "呋喃妥因", "硝酸甘油", "单硝酸异山梨酯", "沙库巴曲缬沙坦",
)
_MED_LEXICON_SORTED = tuple(sorted(_MED_LEXICON, key=len, reverse=True))
_STOP_VERB = re.compile(r"停用|停了|停止|已停|不再吃|不再服用|停掉|停了药|停掉了|停服")
_START_VERB = re.compile(
    r"开始吃|开始服用|开始用|加用|新开|新增|改吃|换成|目前在吃|目前在服用|现在吃|"
    r"正在吃|正在服用|在吃|长期吃|长期服用|服用|吃了|吃"
)
_GENERIC_MEDS = {"药", "吃药", "降压药", "降糖药", "止痛药", "退烧药", "抗生素", "感冒药", "维生素", "药物"}

_CONDITIONS = (
    "高血压", "糖尿病", "冠心病", "高血脂", "高胆固醇", "哮喘", "慢阻肺", "甲亢", "甲减",
    "甲状腺结节", "慢性肾病", "痛风", "贫血", "抑郁症", "焦虑症", "乙肝", "丙肝", "肿瘤",
    "癌症", "心律失常", "房颤", "脑梗", "中风", "骨质疏松", "关节炎", "胃溃疡",
    "胃食管反流", "脂肪肝", "肥胖", "心力衰竭", "心衰",
)
_CONDITION_RE = "|".join(sorted([re.escape(x) for x in _CONDITIONS], key=len, reverse=True))


def _clauses(text: str) -> list[str]:
    return [c.strip() for c in re.split(r"[，,。；;！!？?\n]+", text or "") if c.strip()]


def _extract_vitals(text: str) -> dict:
    out: dict[str, dict] = {}
    for key, pat in _VITAL_RULES:
        m = pat.search(text or "")
        if not m:
            continue
        if key == "血压":
            sys_raw, dia_raw = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
            sys_v, dia_v = int(sys_raw), int(dia_raw)
            if 70 <= sys_v <= 260 and 40 <= dia_v <= 160 and sys_v > dia_v:
                out[key] = {"raw": f"{sys_v}/{dia_v} mmHg", "systolic": sys_v, "diastolic": dia_v}
        elif key == "血糖":
            v = float(m.group(1))
            if 1.0 <= v <= 40:
                out[key] = {"raw": f"{v:g} mmol/L", "value": v}
        elif key == "糖化血红蛋白":
            v = float(m.group(1))
            if 3.0 <= v <= 20:
                out[key] = {"raw": f"{v:g}%", "value": v}
        elif key == "体重":
            v = float(m.group(1))
            unit = m.group(2).lower()
            kg = v / 2 if unit == "斤" else v
            if 10 <= kg <= 400:
                out[key] = {"raw": m.group(0).strip(), "value": kg, "unit": "kg"}
        elif key == "体温":
            v = float(m.group(1))
            if 35 <= v <= 42:
                out[key] = {"raw": f"{v:g}°C", "value": v, "unit": "°C"}
        elif key == "心率":
            v = int(m.group(1))
            if 30 <= v <= 220:
                out[key] = {"raw": f"{v} bpm", "value": v, "unit": "bpm"}
        elif key == "血氧":
            v = int(m.group(1))
            if 50 <= v <= 100:
                out[key] = {"raw": f"{v}%", "value": v, "unit": "%"}
    return out


def _extract_symptoms(text: str) -> tuple[list[str], list[str]]:
    present: list[str] = []
    resolved: list[str] = []
    t = text or ""
    # 按小句处理，但保留顿号（、）作为同一列举的一部分：
    # “没发烧、面肿或吞咽困难”“无胸痛、呼吸困难、晕厥”中的否定会覆盖后面的并列症状。
    pieces = re.split(r"([，,；;。！？!?\n])", t)
    masked_parts: list[str] = []
    report_cue = re.compile(
        r"^(?:又|也|还|還)?(?:我)?(?:家里|家人|朋友|有人|别人|別人|网上|網上|群组|群組|同事|药房|藥房|医生|醫生|护士|護士|中医|中醫).{0,3}(?:说|說)|^(?:听|聽)说"
    )
    for piece in pieces:
        if not piece or piece in "，,；;。！？!?\n":
            masked_parts.append(piece)
            continue
        if report_cue.search(piece.strip()):
            # 转述家人/网友/药房的“说法”不是患者当前症状（如“家里人说胸痛就是心梗”）
            masked_parts.append(" " * len(piece))
            continue
        spans: list[tuple[int, int]] = []
        for m in re.finditer(_SYMPTOM_RE, piece):
            name = m.group(0)
            prefix = piece[:m.start()]
            negs = list(re.finditer(r"冇|沒有|没有|沒|没|無|无|未见|未見|未出现|未出現|未发现|未發現|否认|否認|排除|不伴|不再有|已无|已無|没有明显|沒有明顯|没再|沒再|不再", prefix))
            resolved_suffix = re.match(r"\s*(?:已缓解|已緩解|缓解了|緩解了|好转|好轉|明显好转|明顯好轉|消失|没有了|沒有了|不明显|不明顯|减轻|減輕|缓解|緩解)", piece[m.end():])
            negated = False
            if negs:
                last_neg = negs[-1].start()
                contrasts = list(_SYMPTOM_CONTRAST.finditer(prefix))
                if not (contrasts and contrasts[-1].start() > last_neg):
                    negated = True
            if negated or resolved_suffix:
                if name in _SYMPTOMS and name not in resolved:
                    resolved.append(name)
                spans.append((m.start(), m.end()))
        if spans:
            chars = list(piece)
            for a, b in spans:
                for i in range(a, b):
                    chars[i] = " "
            masked_parts.append("".join(chars))
        else:
            masked_parts.append(piece)
    masked = "".join(masked_parts)
    for m in re.finditer(_SYMPTOM_RE, masked):
        name = m.group(0)
        if name not in present and name not in resolved:
            present.append(name)
    for eng, zh in _EN_SYMPTOMS.items():
        if re.search(rf"\b{re.escape(eng)}\b", t, re.IGNORECASE):
            if re.search(rf"\b(?:no|without|no more|resolved|denies)\s+{re.escape(eng)}\b", t, re.IGNORECASE):
                if zh not in resolved:
                    resolved.append(zh)
            elif zh not in present and zh not in resolved:
                present.append(zh)
    # 同一症状既说“无”又说“有”时，否定优先（例如“无头晕，但头痛”）
    present = [x for x in present if x not in resolved]
    return present, resolved


def _known_meds(text: str) -> list[str]:
    found: list[str] = []
    for med in _MED_LEXICON_SORTED:
        if med in (text or "") and med not in found:
            found.append(med)
    return found


def _clean_med_name(raw: str) -> str:
    s = (raw or "").strip(" ：:，,。；;的了呢吧啊")
    s = re.sub(r"^(我|患者|本人|目前|现在|已经|把|在|正在|长期|开始|停用|停了|停止|已停|不再|改吃|换成)+", "", s)
    s = re.split(r"每天|一日|一次|一片|两片|半片|\d|毫克|mg", s)[0].strip(" ：:，,。；;的了呢吧啊")
    return s[:24]


#: 仅把“像药名”的片段记成用药事实，避免把「吃虾后脸肿」「吃海鲜」误记为药物。
#: 先认剂型/常见药名结尾，已知药名仍由 _MED_LEXICON 兜底，避免漏记。
_MED_NAME_SUFFIX = re.compile(
    r"(?:药|片|胶囊|颗粒|冲剂|口服液|丸|散|膏|贴|喷雾|吸入剂|注射液|针|滴眼液|软膏|乳膏|凝胶|栓|膜|剂|"
    r"林|平|尔|汀|坦|利|嗪|唑|芬|洛|雷|韦|酯|酸|素|糖|钙|铁|锌|镁|钾|钠|碘|胺|酮|醇|肽|酶|菌|苗|胍|脲|"
    r"明|隆|帕|尼|昔|辛|啶|喹|嘧|啡|因|松|龙|布|他汀|单抗|胰岛素|维生素|保健品)$"
)
_MED_TEXT_STOP = re.compile(r"后|之后|完|出现|导致|引起|不舒服|脸肿|咳|喘|痛|晕|吐|泻|红|肿|发热|发烧")


def _looks_like_med_name(name: str) -> bool:
    """保守判断片段是否可能是药名，防止把食物/症状/句子误记成用药。"""
    s = (name or "").strip()
    if len(s) < 2 or len(s) > 24 or s in _GENERIC_MEDS:
        return False
    if _MED_TEXT_STOP.search(s):
        return False
    return bool(_MED_NAME_SUFFIX.search(s))


def _extract_med_changes(clause: str) -> tuple[list[str], list[str], list[str]]:
    """返回 (started, stopped, mentioned)。"""
    started: list[str] = []
    stopped: list[str] = []
    mentioned: list[str] = []
    c = clause or ""
    known = _known_meds(c)
    mentioned.extend(known)
    has_stop = bool(_STOP_VERB.search(c))
    # “阿司匹林和华法林能一起吃吗/可以同时吃吗”这类咨询句里的“吃”不是开始服用记录
    q_med = re.search(
        r"(能不能|能|可不可以|可以|要不要|该不该|适合|能否).{0,12}(一起吃|同时吃|一起吃吗|合用|同服|吃|服用|用)"
        r"|(一起吃|同时吃|合用|同服).{0,6}(吗|呢|行不行|可以吗|安全吗)",
        c,
    )
    has_start = bool(_START_VERB.search(c)) and not q_med

    if has_stop:
        meds = known[:]
        if not meds:
            m = re.search(r"(?:停用|停了|停止|已停|不再吃|不再服用|停掉|停了药|停掉了|停服)\s*([A-Za-z\u4e00-\u9fff·\-]{2,18})", c)
            if m:
                meds = [_clean_med_name(m.group(1))]
            else:
                m = re.search(r"([A-Za-z\u4e00-\u9fff·\-]{2,18})\s*(?:已停|停了|停用|停掉了|不再吃了?)", c)
                if m:
                    meds = [_clean_med_name(m.group(1))]
        for med in meds:
            if med and med not in _GENERIC_MEDS and med not in stopped:
                stopped.append(med)

    if has_start and not has_stop:
        meds = known[:]
        if not meds:
            m = re.search(
                r"(?:开始吃|开始服用|开始用|加用|新开|新增|改吃|换成|目前在吃|目前在服用|现在吃|"
                r"正在吃|正在服用|在吃|长期吃|长期服用|服用|吃了|吃)\s*([A-Za-z\u4e00-\u9fff·\-]{2,18}?)"
                r"(?=$|每天|一日|一次|一片|两片|半片|\d|毫克|mg|[，,。；;])",
                c,
            )
            if m:
                for part in re.split(r"和|、|及|与|/", m.group(1)):
                    name = _clean_med_name(part)
                    if _looks_like_med_name(name):
                        meds.append(name)
        for med in meds:
            if med and med not in _GENERIC_MEDS and med not in started:
                started.append(med)
    return started, stopped, mentioned


def _extract_allergies(text: str) -> list[str]:
    out: list[str] = []
    # 「抗过敏药」「过敏药」「过敏性鼻炎」等是药名/疾病名，不是过敏原；先从匹配文本中剔除。
    cleaned = re.sub(r"抗?过敏(?:药|史|体质|反应|性(?:鼻炎|哮喘|休克)?|原)", " ", text or "")
    for clause in _clauses(cleaned):
        if re.search(r"不过敏|没有过敏|无过敏|否认.*过敏|不再过敏", clause):
            continue
        for m in re.finditer(r"(?:对|有)?\s*([A-Za-z\u4e00-\u9fff·\-]{1,14}?)\s*过敏", clause):
            val = m.group(1).strip(" ：:，,。；;的")
            val = re.sub(r"^(?:(?:我|本人|患者|明确|曾经|以前|之前)\s*)*(?:对|有)?\s*", "", val)
            val = val.strip(" ：:，,。；;的")
            # 过滤动词/代词/药名碎片，避免把「能自己吞个抗」当成过敏原
            if re.search(r"[能可以吞吃服自己就抗药个没会是要想先再看问说给让把被无不很都也还]", val):
                continue
            if len(val) < 1 or len(val) > 10:
                continue
            if val and val not in ("是否", "不", "会", "容易", "皮肤", "药物", "食物") and val not in out:
                out.append(val)
        for m in re.finditer(r"\ballergic\s+to\s+([A-Za-z][A-Za-z0-9\- ]{1,24})", clause, re.I):
            val = m.group(1).strip()
            if val and val not in out:
                out.append(val)
    return out


def _extract_conditions(text: str) -> list[str]:
    out: list[str] = []
    if re.search(r"没有|无|否认|排除", text or ""):
        # 只在否定词紧邻病名时跳过该病名
        pass
    for m in re.finditer(_CONDITION_RE, text or ""):
        name = m.group(0)
        before = (text or "")[max(0, m.start() - 4):m.start()]
        if re.search(r"没有|无|否认|排除|不是", before):
            continue
        if name not in out:
            out.append(name)
    return out


def _auto_title(event_type: str, facts: dict, text: str) -> str:
    parts: list[str] = []
    vitals = facts.get("vitals") or {}
    for k in _VITAL_KEYS:
        if k in vitals:
            parts.append(f"{k} {vitals[k]['raw']}")
    syms = facts.get("symptoms") or []
    if syms:
        parts.append("、".join(syms[:3]))
    resolved = facts.get("symptoms_resolved") or []
    if resolved and not syms:
        # 否定/已缓解都写成“无 X”，避免把“没发烧”生成“发烧缓解”这种不存在的病史
        parts.append("无" + "、".join(resolved[:3]))
    meds = facts.get("medications") or {}
    if meds.get("stopped"):
        parts.append("停用" + "、".join(meds["stopped"][:2]))
    if meds.get("started"):
        parts.append("开始服用" + "、".join(meds["started"][:2]))
    if not parts and facts.get("allergies"):
        parts.append("过敏：" + "、".join(facts["allergies"][:2]))
    if not parts and facts.get("conditions"):
        parts.append("、".join(facts["conditions"][:2]))
    if not parts:
        parts.append((text or "健康记录").strip()[:26])
    return "；".join(parts)[:48]


def extract_event(
    text: str,
    *,
    reference_date: date | datetime | str | None = None,
    event_date: date | str | None = None,
    date_source: str | None = None,
    force: bool = False,
) -> dict | None:
    """从文本中抽取一条时间线事件；没有临床事实且非强制时返回 None。"""
    raw = (text or "").strip()
    if not raw:
        return None
    ref = _as_date(reference_date)
    if event_date is not None:
        ed, src = _as_date(event_date).isoformat(), (date_source or "explicit")
    else:
        ed, src = parse_event_date(raw, reference_date=ref, default_source="recorded")

    vitals: dict = {}
    symptoms: list[str] = []
    resolved: list[str] = []
    started: list[str] = []
    stopped: list[str] = []
    mentioned: list[str] = []
    for clause in _clauses(raw):
        v = _extract_vitals(clause)
        for k, val in v.items():
            vitals.setdefault(k, val)
        p, r = _extract_symptoms(clause)
        for x in p:
            if x not in symptoms:
                symptoms.append(x)
        for x in r:
            if x not in resolved:
                resolved.append(x)
        s, t, m = _extract_med_changes(clause)
        for x in s:
            if x not in started:
                started.append(x)
        for x in t:
            if x not in stopped:
                stopped.append(x)
        for x in m:
            if x not in mentioned:
                mentioned.append(x)
    # 跨子句的“无不适/症状消失”
    if _NO_SYMPTOM_ALL.search(raw):
        for x in list(symptoms):
            if x not in resolved:
                resolved.append(x)
        symptoms = []

    allergies = _extract_allergies(raw)
    conditions = _extract_conditions(raw)

    facts: dict[str, Any] = {}
    if vitals:
        facts["vitals"] = vitals
    if symptoms:
        facts["symptoms"] = symptoms
    if resolved:
        facts["symptoms_resolved"] = resolved
    if started or stopped:
        facts["medications"] = {"started": started, "stopped": stopped, "mentioned": mentioned}
    if allergies:
        facts["allergies"] = allergies
    if conditions:
        facts["conditions"] = conditions

    if not facts and not force:
        return None

    # 纯咨询问句不落时间线（即使句子里提到症状），避免把“头晕怎么办”当成一次病情记录
    has_real_fact = bool(vitals or started or stopped or allergies or conditions)
    asks_advice = re.search(
        r"怎么办|怎么治|如何|什么原因|为什么|要不要|该不该|正常吗|严重吗|请问|能不能|可以吗"
        r"|能.{0,12}吗|可以.{0,12}吗|怎么回事|咋回事|啥原因|怎么调理|该怎么办|一起吃|同时吃|同服|合用|相互作用|副作用|忌口|需要注意什么|挂什么科|[?？]|[吗嘛]$",
        raw,
    )
    if asks_advice and not has_real_fact and not has_explicit_date(raw, reference_date=ref):
        return None
    if asks_advice and not has_real_fact and not event_date and not force:
        return None

    if vitals:
        event_type = "vitals"
    elif stopped or started:
        event_type = "medication"
    elif allergies:
        event_type = "allergy"
    elif symptoms or resolved:
        event_type = "symptom"
    elif conditions:
        event_type = "condition"
    else:
        event_type = "note"

    return {
        "event_date": ed,
        "date_source": src,
        "event_type": event_type,
        "title": _auto_title(event_type, facts, raw),
        "content": raw[:600],
        "facts": facts,
    }


def extract_events(
    text: str,
    *,
    reference_date: date | datetime | str | None = None,
    force: bool = False,
) -> list[dict]:
    """从一段可能包含多个日期的文本/文档中抽取多条时间线事件。

    单日期文本返回 0 或 1 条（与 extract_event 行为一致）；包含多个不同日期时，
    以每个日期为分段起点，分别抽取该日期下的体征、症状与用药变化。例如
    “12月10日血压150/95开始氨氯地平，12月24日复查128/82停阿司匹林”会落成
    两条事件，而不是全部挤到第一条日期上。无法识别任何临床事实的片段会被忽略。
    """
    raw = (text or "").strip()
    if not raw:
        return []
    ref = _as_date(reference_date)
    mentions = _date_mentions(raw)
    distinct_starts: list[int] = []
    for start, _end, _src in mentions:
        if not distinct_starts or start > distinct_starts[-1]:
            distinct_starts.append(start)
    if len(distinct_starts) <= 1:
        ev = extract_event(raw, reference_date=ref, force=force)
        return [ev] if ev else []

    segments: list[str] = []
    for i, start in enumerate(distinct_starts):
        seg_start = 0 if i == 0 else start
        seg_end = distinct_starts[i + 1] if i + 1 < len(distinct_starts) else len(raw)
        seg = raw[seg_start:seg_end].strip(" \t\r\n，,。；;")
        if seg:
            segments.append(seg)

    events: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for seg in segments:
        ev = extract_event(seg, reference_date=ref, force=force)
        if not ev:
            continue
        key = (ev["event_date"], ev["title"])
        if key in seen:
            continue
        seen.add(key)
        events.append(ev)
    return events


# ---------------------------------------------------------------------------
# 时间线构建与变化检测
# ---------------------------------------------------------------------------
def _vital_raw_text(metric: str, item: Any) -> str:
    """历史事件可能只存了数值字段、没有 raw，统一生成可读文本。"""
    if isinstance(item, dict):
        if item.get("raw"):
            return str(item["raw"])
        if item.get("systolic") is not None and item.get("diastolic") is not None:
            return f"{item['systolic']}/{item['diastolic']} mmHg"
        if item.get("value") is not None:
            return str(item["value"])
    return str(item if item is not None else "")


def _num_from_vital(metric: str, item: dict) -> float | None:
    if metric == "血压":
        v = item.get("systolic")
        return float(v) if v is not None else None
    v = item.get("value")
    return float(v) if v is not None else None


def _split_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(x).strip() for x in value if str(x).strip()]
    s = str(value or "").strip()
    if not s or s in ("（无记录）", "未记录", "<无权限>", "无"):
        return []
    return [x.strip() for x in re.split(r"[、,，;；/]", s) if x.strip()]


def build_timeline(events: list[dict] | None, record: dict | None = None,
                   *, as_of: str | None = None) -> dict:
    """把事件按发生日期排序，并计算最新状态、变化和冲突。"""
    rec = record or {}
    ordered = sorted(
        [dict(e) for e in (events or [])],
        key=lambda e: (str(e.get("event_date") or ""), float(e.get("recorded_at") or 0), int(e.get("id") or 0)),
    )
    for e in ordered:
        if isinstance(e.get("facts"), str):
            try:
                import json as _json
                e["facts"] = _json.loads(e.get("facts") or "{}")
            except Exception:
                e["facts"] = {}

    rec_meds = _split_list(rec.get("medications"))
    rec_allergies = _split_list(rec.get("allergies"))
    rec_diag = str(rec.get("diagnosis") or "").strip()
    rec_conditions = [x for x in re.split(r"[、,，;；/]", rec_diag) if x and x not in ("（无记录）", "<无权限>")]

    # 生命体征：按事件日期推进，比较前后变化
    latest_vitals: dict[str, dict] = {}
    vital_changes: list[dict] = []
    for e in ordered:
        for metric, val in ((e.get("facts") or {}).get("vitals") or {}).items():
            if not isinstance(val, dict):
                val = {"value": val}
            val = {**val, "raw": _vital_raw_text(metric, val)}
            prev = latest_vitals.get(metric)
            cur = {
                **{k: v for k, v in val.items()},
                "metric": metric, "event_date": e.get("event_date"),
                "source_type": e.get("source_type", "chat"), "event_id": e.get("id"),
            }
            if prev is not None:
                cur["previous_value"] = prev.get("raw")
                cur["previous_date"] = prev.get("event_date")
                cur_n, prev_n = _num_from_vital(metric, val), _num_from_vital(metric, prev)
                if cur_n is not None and prev_n is not None:
                    delta = round(cur_n - prev_n, 1)
                    cur["delta"] = delta
                    if abs(delta) < 1e-6:
                        direction = "稳定"
                    elif delta < 0:
                        direction = "下降"
                    else:
                        direction = "上升"
                    cur["direction"] = direction
                    if metric == "血压":
                        sys_v, dia_v = val.get("systolic"), val.get("diastolic")
                        p_sys, p_dia = prev.get("systolic"), prev.get("diastolic")
                        text = (
                            f"血压：{prev.get('event_date')} 的 {prev.get('raw')} → "
                            f"{e.get('event_date')} 的 {val.get('raw')}（收缩压{direction}）"
                        )
                        if p_sys is not None and sys_v is not None:
                            if p_sys >= 140 and sys_v < 140 and (dia_v is None or dia_v < 90):
                                text += "，读数已降至 140/90 以下；是否达标及是否调整用药请医生判断"
                            elif p_sys < 140 and sys_v >= 140:
                                text += "，读数升至 140/90 以上范围，请医生评估"
                        vital_changes.append({
                            "kind": "vitals", "metric": "血压", "from": prev.get("raw"),
                            "to": val.get("raw"), "previous_date": prev.get("event_date"),
                            "latest_date": e.get("event_date"), "direction": direction, "text": text,
                        })
                    else:
                        vital_changes.append({
                            "kind": "vitals", "metric": metric, "from": prev.get("raw"),
                            "to": val.get("raw"), "previous_date": prev.get("event_date"),
                            "latest_date": e.get("event_date"), "direction": direction,
                            "text": (
                                f"{metric}：{prev.get('event_date')} 的 {prev.get('raw')} → "
                                f"{e.get('event_date')} 的 {val.get('raw')}（{direction}）"
                            ),
                        })
            latest_vitals[metric] = cur

    # 症状：维护当前仍存在的症状，并记录新出现/缓解
    active_symptoms: list[str] = []
    last_symptom_date: str | None = None
    symptom_changes: list[dict] = []
    for e in ordered:
        facts = e.get("facts") or {}
        present = list(facts.get("symptoms") or [])
        resolved = list(facts.get("symptoms_resolved") or [])
        if not present and not resolved:
            continue
        ed = str(e.get("event_date") or "")
        newly_resolved = [s for s in resolved if s in active_symptoms]
        for s in newly_resolved:
            if s not in present:
                symptom_changes.append({
                    "kind": "symptom", "direction": "缓解", "symptom": s,
                    "previous_date": last_symptom_date, "latest_date": ed,
                    "text": f"症状缓解：{s}（{ed} 记录好转/已无）",
                })
                if s in active_symptoms:
                    active_symptoms.remove(s)
        for s in present:
            if s not in active_symptoms:
                active_symptoms.append(s)
                symptom_changes.append({
                    "kind": "symptom", "direction": "新出现/记录", "symptom": s,
                    "previous_date": last_symptom_date, "latest_date": ed,
                    "text": f"症状记录：{s}（{ed} 出现或仍存在）",
                })
                last_symptom_date = ed
        last_symptom_date = ed

    # 用药：以机构档案为起点，按事件回放“开始/停用”
    current_meds = list(rec_meds)
    med_changes: list[dict] = []
    started_all: list[str] = []
    stopped_all: list[str] = []
    conflicts: list[str] = []
    for e in ordered:
        meds = ((e.get("facts") or {}).get("medications") or {})
        ed = str(e.get("event_date") or "")
        for drug in meds.get("started") or []:
            if drug not in started_all:
                started_all.append(drug)
            if drug not in current_meds:
                current_meds.append(drug)
            med_changes.append({
                "kind": "medication", "action": "started", "drug": drug, "date": ed,
                "text": f"{ed} 开始服用/加用 {drug}",
            })
            if rec_meds and drug not in rec_meds:
                conflicts.append(f"机构档案未记录「{drug}」，但 {ed} 记录开始服用/加用，请核实是否更新档案")
        for drug in meds.get("stopped") or []:
            if drug not in stopped_all:
                stopped_all.append(drug)
            was = drug in current_meds
            if was:
                current_meds.remove(drug)
            med_changes.append({
                "kind": "medication", "action": "stopped", "drug": drug, "date": ed,
                "text": f"{ed} 停用 {drug}",
            })
            if was and rec_meds and drug in rec_meds:
                conflicts.append(f"机构档案仍列「{drug}」为当前用药，但 {ed} 记录已停用，请核实是否更新档案")

    # 过敏：档案 + 各事件自述合并；新出现且档案未记录时提示核实
    reported_allergies: list[str] = []
    allergy_events: list[dict] = []
    for e in ordered:
        for a in ((e.get("facts") or {}).get("allergies") or []):
            if a not in reported_allergies:
                reported_allergies.append(a)
            allergy_events.append({
                "allergy": a, "date": e.get("event_date"), "event_id": e.get("id"),
                "text": f"{e.get('event_date')} 记录过敏：{a}",
            })
            if a not in rec_allergies and rec_allergies:
                conflicts.append(f"机构档案未记录「{a}」过敏，但 {e.get('event_date')} 记录/自述提及，请向患者核实并考虑更新档案")
            elif a not in rec_allergies and not rec_allergies:
                conflicts.append(f"过敏史：{e.get('event_date')} 记录「{a}」，机构档案未记录，请核实")
    all_allergies = list(rec_allergies)
    for a in reported_allergies:
        if a not in all_allergies:
            all_allergies.append(a)

    # 慢病：档案诊断 + 事件提到
    conditions: list[str] = []
    for x in rec_conditions:
        if x not in conditions:
            conditions.append(x)
    for e in ordered:
        for c in ((e.get("facts") or {}).get("conditions") or []):
            if c not in conditions:
                conditions.append(c)

    changes = vital_changes + symptom_changes + med_changes
    lines: list[str] = []
    for e in ordered:
        src_map = {"chat": "自述/对话", "document": "上传文档", "manual": "手动记录", "clinic": "机构记录"}
        src = src_map.get(str(e.get("source_type") or ""), str(e.get("source_type") or "记录"))
        if e.get("source_ref"):
            src += f"（{e.get('source_ref')}）"
        lines.append(f"{e.get('event_date')}｜{e.get('title') or e.get('content','')[:30]}｜来源：{src}")

    latest_event = ordered[-1] if ordered else None
    summary_parts: list[str] = []
    if latest_event:
        summary_parts.append(f"截至 {latest_event.get('event_date')}（最新事件）：{latest_event.get('title')}")
    if latest_vitals:
        vs = "；".join(f"{k} {_vital_raw_text(k, v)}（{v.get('event_date', '')}）" for k, v in latest_vitals.items())
        summary_parts.append(f"最新生命体征：{vs}")
    if active_symptoms:
        summary_parts.append("目前记录症状：" + "、".join(active_symptoms))
    elif symptom_changes or any((e.get("facts") or {}).get("symptoms_resolved") for e in ordered):
        summary_parts.append("目前记录症状：已缓解/无记录中的不适")
    if current_meds:
        summary_parts.append("当前用药（时间线推导）：" + "、".join(current_meds))
    if all_allergies:
        summary_parts.append("过敏史：" + "、".join(all_allergies))

    # 冲突去重并保持顺序
    seen: set[str] = set()
    conflict_list = [x for x in conflicts if not (x in seen or seen.add(x))]

    return {
        "as_of": as_of or datetime.now().astimezone().date().isoformat(),
        "total": len(ordered),
        "date_range": {
            "start": ordered[0].get("event_date") if ordered else None,
            "end": ordered[-1].get("event_date") if ordered else None,
        },
        "events": ordered,
        "lines": lines,
        "latest_event": latest_event,
        "latest_vitals": latest_vitals,
        "vital_changes": vital_changes,
        "symptom_state": {"active": active_symptoms, "changes": symptom_changes},
        "medications": {
            "record": rec_meds, "current": current_meds,
            "started": started_all, "stopped": stopped_all, "changes": med_changes,
        },
        "allergies": {"record": rec_allergies, "reported": reported_allergies, "all": all_allergies},
        "conditions": conditions,
        "changes": changes,
        "conflicts": conflict_list,
        "latest_summary": "。".join(summary_parts) + ("。" if summary_parts else ""),
    }


def clinical_alerts(tl: dict) -> dict:
    """基于时间线最新读数给出确定性的就医提示（不是诊断，不替代医生）。"""
    alerts: list[dict] = []
    lv = (tl or {}).get("latest_vitals") or {}
    bp = lv.get("血压")
    if bp:
        sys_v, dia_v = bp.get("systolic"), bp.get("diastolic")
        if (sys_v is not None and sys_v >= 180) or (dia_v is not None and dia_v >= 120):
            alerts.append({"level": "emergency", "label": "血压极高",
                           "text": f"{bp.get('event_date')} 血压 {bp.get('raw')} 达到极高水平，建议立即前往急症室/急诊或拨打 999（内地 120）评估"})
        elif (sys_v is not None and sys_v >= 160) or (dia_v is not None and dia_v >= 100):
            alerts.append({"level": "urgent", "label": "血压偏高",
                           "text": f"{bp.get('event_date')} 血压 {bp.get('raw')} 偏高，建议尽快（1-3 天内）由医生评估"})
    spo2 = lv.get("血氧")
    if spo2 and spo2.get("value") is not None:
        if spo2["value"] < 92:
            alerts.append({"level": "emergency", "label": "血氧偏低",
                           "text": f"{spo2.get('event_date')} 血氧 {spo2.get('raw')} 偏低，建议立即就医/急症室评估"})
        elif spo2["value"] <= 94:
            alerts.append({"level": "urgent", "label": "血氧偏低",
                           "text": f"{spo2.get('event_date')} 血氧 {spo2.get('raw')} 偏低，建议尽快就医评估"})
    hr = lv.get("心率")
    if hr and hr.get("value") is not None and (hr["value"] > 120 or hr["value"] < 50):
        alerts.append({"level": "urgent", "label": "心率异常",
                       "text": f"{hr.get('event_date')} 心率 {hr.get('raw')}，建议尽快就医评估"})
    temp = lv.get("体温")
    if temp and temp.get("value") is not None and temp["value"] >= 39.5:
        alerts.append({"level": "urgent", "label": "高热",
                       "text": f"{temp.get('event_date')} 体温 {temp.get('raw')}，建议尽快就医评估"})
    glu = lv.get("血糖")
    if glu and glu.get("value") is not None:
        if glu["value"] < 3.0 or glu["value"] >= 20:
            alerts.append({"level": "emergency", "label": "血糖极高/极低",
                           "text": f"{glu.get('event_date')} 血糖 {glu.get('raw')}，建议立即就医评估"})
        elif glu["value"] >= 11.1:
            alerts.append({"level": "urgent", "label": "血糖偏高",
                           "text": f"{glu.get('event_date')} 血糖 {glu.get('raw')} 偏高，建议尽快复诊评估"})
    active = set(((tl or {}).get("symptom_state") or {}).get("active") or [])
    for sym in ("胸痛", "呼吸困难", "喘不上气"):
        if sym in active:
            alerts.append({"level": "emergency", "label": f"存在{sym}",
                           "text": f"最新记录仍有「{sym}」，如正在发生请立即拨打 999（内地 120）或前往急症室/急诊"})
    big = [a for a in alerts if a["level"] == "emergency"]
    return {
        "alerts": alerts,
        "requires_emergency": bool(big),
        "has_urgent": any(a["level"] == "urgent" for a in alerts),
        "advice": "如出现胸痛、呼吸困难、意识不清、说话不清或一侧无力等，请立即拨打 999（香港）/120（内地）或前往急症室。",
    }


def prompt_payload(tl: dict, *, max_events: int = 12, max_lines: int = 16) -> dict:
    """把时间线压缩成给模型看的结构化上下文（保留日期与来源）。"""
    if not tl or not tl.get("total"):
        return {}
    events = []
    for e in (tl.get("events") or [])[-max_events:]:
        events.append({
            "event_date": e.get("event_date"),
            "date_source": e.get("date_source"),
            "recorded_at": datetime.fromtimestamp(float(e.get("recorded_at") or 0)).strftime("%Y-%m-%d %H:%M")
            if e.get("recorded_at") else "",
            "type": e.get("event_type"),
            "source": e.get("source_type"),
            "source_ref": e.get("source_ref", ""),
            "title": e.get("title", ""),
            "content": str(e.get("content") or "")[:220],
            "facts": e.get("facts") or {},
        })
    latest_vitals = {
        k: {"value": v.get("raw"), "date": v.get("event_date"), "source": v.get("source_type"),
            "direction": v.get("direction"), "previous": v.get("previous_value"),
            "previous_date": v.get("previous_date")}
        for k, v in (tl.get("latest_vitals") or {}).items()
    }
    return {
        "as_of": tl.get("as_of"),
        "total_events": tl.get("total"),
        "date_range": tl.get("date_range"),
        "rule": "event_date 是事件实际发生/文档日期；recorded_at 只是录入时间。判断当前状态必须以 event_date 最新的记录为准，"
                "不能拿旧日期数值当现在；有变化时说明前后日期和趋势；有冲突时提示核实。",
        "latest_summary": tl.get("latest_summary", ""),
        "latest_vitals": latest_vitals,
        "symptoms": tl.get("symptom_state"),
        "medications": tl.get("medications"),
        "allergies": tl.get("allergies"),
        "conditions": tl.get("conditions"),
        "changes": [c.get("text") for c in (tl.get("changes") or [])][-10:],
        "conflicts": tl.get("conflicts") or [],
        "events": events,
        "timeline_lines": (tl.get("lines") or [])[-max_lines:],
    }


__all__ = [
    "parse_event_date", "has_explicit_date", "extract_event", "extract_events",
    "build_timeline", "prompt_payload", "clinical_alerts",
]
