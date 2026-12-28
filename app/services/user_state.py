"""用户状态（情绪/心理）识别 + 回答口吻。

为什么由代码做状态识别，而不是让模型"猜"
------------------------------------------
1. **先于回答、稳定可测**：同一句话每次识别出的状态一致，能写单元测试；
2. **落库留痕**：状态写入 SQLite（见 ``app/db/session_store.py``），
   下一轮对话、审计、模型提示词拿到的是同一份状态，不是模型现编的；
3. **模型只负责措辞**：代码告诉模型"对面现在是什么状态、该用什么口吻、
   怎么回应"，模型据此把工具给的事实讲成人话——不改变任何医学事实。

识别方式（规则层，零成本、零延迟、离线可用）
- 关键词词典 + 命中次数打分，取最高分情绪；危机词（想死/不想活/自杀…）
  直接判为 ``crisis`` 并给最高强度，不参与打分。
- 状态里带 ``care_hint``（给模型的回应指令）与 ``tone``（口吻）。
"""
from __future__ import annotations

import re
import time

#: 口吻预设：用户/医院可在请求里传 tone，或设环境变量 MEDAGENT_TONE 改默认
TONE_PRESETS: dict[str, dict] = {
    "warm": {
        "zh": "温暖体贴",
        "desc": "像一位有耐心、有温度的医生或药师：先接住对方的情绪，再慢慢把事讲清楚，"
                "语气平和，不冷冰冰，也不油腻。",
    },
    "plain": {
        "zh": "通俗大白话",
        "desc": "少用术语，用日常说话的方式讲明白；必要的话打个比方，句子短，别端着。",
    },
    "concise": {
        "zh": "专业简洁",
        "desc": "像资深药师：直给重点，分条说明，不寒暄，但依然礼貌、有人情味。",
    },
    "formal": {
        "zh": "严谨书面",
        "desc": "书面、规范、谨慎，适合写进病历或告知书，但避免堆砌官话。",
    },
}
DEFAULT_TONE = "warm"


def normalize_tone(tone: str | None) -> str:
    key = (tone or "").strip().lower()
    return key if key in TONE_PRESETS else DEFAULT_TONE


def tone_info(tone: str | None) -> dict:
    key = normalize_tone(tone)
    return {"key": key, "zh": TONE_PRESETS[key]["zh"], "desc": TONE_PRESETS[key]["desc"]}


#: 危机状态词：命中即判 crisis（最高优先级）
_CRISIS_WORDS = [
    "自杀", "轻生", "不想活", "活不下去", "活着没意思", "活着没意义", "结束生命",
    "想死", "去死", "了结自己", "撑不下去", "不想存在",
]

#: 情绪词典。顺序即同分时的优先级。
_EMOTION_LEXICON: list[tuple[str, str, str, list[str], str]] = [
    (
        "anxious", "焦虑担忧", "着急、担心、心里没底",
        ["担心", "害怕", "很怕", "好怕", "怕会", "怕吃", "着急", "急死", "焦虑", "紧张",
         "心慌慌", "慌", "会不会", "严重吗", "要紧吗", "危险吗", "有问题吗", "会不会出事",
         "吓人", "不安", "忐忑", "怎么办呀", "有没有事"],
        "先安抚情绪（这是正常的担心），再给最关键的结论和明确下一步；不要用吓人的词，"
        "也不要说“没事”这种没依据的安慰。",
    ),
    (
        "pain", "疼痛不适", "身体正难受",
        ["疼", "痛", "难受", "不舒服", "发烧", "发热", "头晕", "头疼", "头痛", "恶心", "呕吐",
         "喘不上气", "胸闷", "胸痛", "心慌", "出血", "肿", "拉肚子", "腹泻", "失眠", "睡不着",
         "咳嗽", "喘", "乏力", "没力气", "浑身"],
        "先简短表达理解（别夸张），再尽量把回答说得清楚、可执行；句子别太长，方便难受的人看懂。",
    ),
    (
        "sad", "低落悲伤", "情绪低落或难过",
        ["难过", "伤心", "想哭", "哭了", "崩溃", "绝望", "心累", "好累", "孤单", "委屈", "失落",
         "没意思", "疲惫", "无助", "压力"],
        "先接住情绪，语气放软、放慢，不急着讲道理或列清单；给一点具体的陪伴式建议，"
        "并提醒可以找信任的人或专业心理支持聊聊。",
    ),
    (
        "angry", "生气不满", "有火气或觉得被敷衍",
        ["生气", "气愤", "火大", "气死", "投诉", "骗人", "垃圾", "什么破", "烦死", "无语", "坑人"],
        "先承认对方的感受（不辩解、不呛回去），然后直接给事实和解决办法，语气克制、简短。",
    ),
]

#: 状态 -> 强度（按命中词数 1 个=1，2 个=2，3 个及以上=3）
_LEAD_BY_EMOTION = {
    "anxious": "别太担心，我们一条条看。",
    "pain": "听起来你现在不太舒服，先别慌。",
    "sad": "听起来你现在心情很不好，谢谢你愿意说出来。",
    "angry": "理解你现在的火气，我直接说重点。",
}


def _count_hits(text: str, words: list[str]) -> list[str]:
    return [w for w in words if w in text]


def detect_state(text: str, previous: dict | None = None) -> dict:
    """识别用户当前状态。``previous`` 为同一会话上次落库的状态（用于累计轮次）。

    返回 dict：``emotion`` / ``emotion_zh`` / ``summary`` / ``intensity`` /
    ``matched`` / ``care_hint`` / ``leaf`` / ``turns`` / ``updated_at``。
    """
    t = (text or "").strip()
    # 「痛到想死 / 累到想死」是口语夸张，不等于自杀意念
    import re as _re
    t_crisis = _re.sub(r"(?:痛|疼|痒|癢|累|辛苦|难受|難受|烦|煩|热|熱|饿|餓|闷|悶)到(?:真系|真係|真的)?想死", "非常辛苦", t)
    turns = int((previous or {}).get("turns") or 0) + 1
    now = time.time()

    crisis_hits = _count_hits(t_crisis, _CRISIS_WORDS)
    if crisis_hits:
        state = {
            "emotion": "crisis",
            "emotion_zh": "危机/极度痛苦",
            "summary": "可能处于自伤或极度痛苦状态",
            "intensity": 3,
            "matched": crisis_hits,
            "care_hint": "用户可能正处在自伤或极度痛苦中：先认真、温和地回应感受（不评判、不说教），"
                         "明确表达关心，并马上给出求助渠道（香港 999 / 内地 120 急救，香港撒玛利亚会 2896 0000 / 内地 12356 心理援助热线），"
                         "鼓励联系身边信任的人；不要用冷冰冰的条款开头。",
        }
    else:
        scored: list[tuple[int, int, str, list[str]]] = []
        for idx, (key, _zh, _sum, words, _hint) in enumerate(_EMOTION_LEXICON):
            hits = _count_hits(t, words)
            if hits:
                scored.append((len(hits), -idx, key, hits))
        if scored:
            scored.sort(reverse=True)
            n, _negidx, key, hits = scored[0]
            meta = next(x for x in _EMOTION_LEXICON if x[0] == key)
            state = {
                "emotion": key,
                "emotion_zh": meta[1],
                "summary": meta[2],
                "intensity": min(3, n),
                "matched": hits[:5],
                "care_hint": meta[4],
            }
        else:
            state = {
                "emotion": "calm",
                "emotion_zh": "平静",
                "summary": "没有明显情绪信号",
                "intensity": 0,
                "matched": [],
                "care_hint": "正常、平和地回答即可；保持温度，但不要硬加安慰套话。",
            }

    state.update({"turns": turns, "updated_at": now})
    return state


def state_lead(state: dict | None, tone: str | None) -> str:
    """模型不可用时的模板回答开头：按状态加一句人话，不改变事实。"""
    if not state or normalize_tone(tone) == "concise":
        return ""
    return _LEAD_BY_EMOTION.get(state.get("emotion") or "", "")


def public_state(state: dict | None, tone: str | None) -> dict:
    """返回给前端的精简状态（不暴露内部提示词）。"""
    s = state or {}
    t = tone_info(tone)
    return {
        "emotion": s.get("emotion") or "calm",
        "emotion_zh": s.get("emotion_zh") or "平静",
        "intensity": int(s.get("intensity") or 0),
        "tone": t["key"],
        "tone_zh": t["zh"],
        "turns": int(s.get("turns") or 0),
    }


#: 给模型的"状态 + 口吻"提示块
def prompt_block(state: dict | None, tone: str | None) -> str:
    s = state or {}
    t = tone_info(tone)
    matched = "、".join(s.get("matched") or []) or "无"
    return (
        "【说话对象此刻的状态】\n"
        f"- 情绪：{s.get('emotion_zh') or '平静'}（强度 {int(s.get('intensity') or 0)}/3；线索词：{matched}）\n"
        f"- 必须照做的回应方式：{s.get('care_hint') or ''}\n"
        f"- 这是你们第 {int(s.get('turns') or 1)} 次对话，不要把上一轮的情绪生硬套用。\n"
        "【口吻】\n"
        f"- {t['zh']}：{t['desc']}\n"
    )


def is_crisis(state: dict | None) -> bool:
    return bool(state and state.get("emotion") == "crisis")


_SAFE_ID = re.compile(r"[^A-Za-z0-9_\-]")