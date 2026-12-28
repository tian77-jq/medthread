import json

from app.services import agent as agent_mod
from app.services import llm
from app.services import response_policy as rp


def test_mode_emergency_and_no_questions():
    c = rp.build_response_contract("胸痛出冷汗怎么办", red_flags=["胸痛"])
    assert c["mode"] == "emergency"
    assert c["max_questions"] == 0
    assert c["max_chars"] <= 470
    assert any("999" in x for x in c["must_include"])


def test_mode_concise_for_short_simple_question():
    c = rp.build_response_contract("阿司匹林是什么")
    assert c["mode"] == "concise"
    assert c["max_chars"] == 340
    assert c["max_questions"] == 1


def test_mode_personalized_with_elderly_chronic_profile():
    c = rp.build_response_contract(
        "我这两天头有点晕",
        profile={"age_years": 72, "conditions": ["高血压"], "active_medications": ["氨氯地平"]},
    )
    assert c["mode"] == "personalized"
    assert "elderly" in c["audiences"] and "chronic" in c["audiences"]
    assert c["personalization"]["conditions"] == ["高血压"]
    assert any("不重复追问" in x for x in c["must_include"])


def test_mode_detailed_for_form_task_and_traditional_language():
    c = rp.build_response_contract("繁體：醫療券點樣填表申請？")
    assert c["mode"] == "detailed"
    assert c["language"] == "zh-Hant"
    assert c["max_chars"] == 760


def test_enforce_removes_internal_labels_and_dedupes():
    raw = (
        "先量血压，必要时尽快看医生。\n"
        "（系统规则）不要自行加服降压药，若头痛呕吐立即急症室。\n"
        "先量血压，必要时尽快看医生。\n"
        "（代码兜底）"
    )
    ans, rep = rp.enforce_response_contract("血压高怎么办", raw, {"mode": "standard", "max_chars": 470})
    assert "系统规则" not in ans and "代码兜底" not in ans
    assert ans.count("先量血压") == 1
    assert rep["deduped_segments"] >= 1
    assert rep["labels_normalized"] is True


def test_enforce_emergency_moves_action_to_front_and_trims_filler():
    long_filler = "我明白你现在很担心，也理解家属的着急，这些感受都很正常，我们先慢慢说。"
    extras = [
        "家里备一个电子血压计，每天固定时间坐着测量并记在本子上。",
        "最近饮食尽量清淡些，少喝浓茶和咖啡，晚上早点关灯睡觉。",
        "如果平时有抽烟喝酒的习惯，这段时间可以先减量或者暂时停一停。",
        "出门散步选择平坦路线，天气冷时戴帽子和围巾别吹到风。",
        "家属可以多陪着聊聊天，别让老人一个人闷在房间里胡思乱想。",
        "每周称一次体重，鞋子要合脚防滑，浴室地面保持干燥通风。",
        "看电视每隔四十分钟起来活动一下肩膀和腿脚，别一直坐着。",
        "复诊前一天把想问的问题写下来，带上以往检查单和药盒。",
    ]
    raw = long_filler + "\n胸口持续压榨样痛并出冷汗，请立刻拨打999或去急症室，不要自己开车。\n" + "\n".join(extras)
    c = rp.build_response_contract("胸痛", red_flags=["胸痛"])
    c["max_chars"] = 260  # 人为收紧预算以验证整句压缩路径
    ans, rep = rp.enforce_response_contract("胸痛", raw, c, guard_count=1)
    assert ans.startswith("胸口持续压榨样痛") or "999" in ans[:40]
    assert "999" in ans
    assert rep["emergency_moved"] is True
    assert len(ans) <= rep["max_chars"]
    assert rep["trimmed_segments"] >= 1


def test_answer_question_passes_contract_to_model_and_returns_policy(monkeypatch):
    monkeypatch.delenv("MEDAGENT_LLM_OFF", raising=False)
    seen = {}

    def fake_chat(messages, **kwargs):
        seen["sys"] = messages[0]["content"]
        seen["payload"] = json.loads(messages[1]["content"])
        return type("R", (), {"text": json.dumps({
            "intent": "symptom",
            "answer": "先休息并补充水分。\n（系统规则）如胸痛或呼吸困难请立即拨打999或去急症室。\n先休息并补充水分。",
        }, ensure_ascii=False)})()

    monkeypatch.setattr(llm, "chat", fake_chat)
    ans = agent_mod.answer_question(
        "我有点头晕",
        accessor=agent_mod.Accessor(agent_mod.Role.DOCTOR),
    )
    assert "response_contract" in seen["payload"]
    assert seen["payload"]["response_contract"]["mode"] in ("concise", "standard")
    assert "代码与模型的分工" in seen["sys"]
    assert "系统规则" not in ans.answer
    assert ans.response_policy["mode"] == seen["payload"]["response_contract"]["mode"]
    assert "response_policy" in ans.tools_used
    assert any(s.get("type") == "response_policy" for s in ans.sources)
    assert ans.workflow_trace[-1]["tool"] == "llm_synthesis"
    assert any(x["tool"] == "response_policy" for x in ans.workflow_trace)

def test_soft_red_flag_keeps_urgent_direct_answer_but_explicit_emergency_stays():
    soft = rp.build_response_contract(
        "我家仔咳得好厉害，我煮咗个姜水喂佢，可唔可以再喂啲小儿退烧药？",
        red_flags=["幼儿剧烈咳嗽/气道急症可能"],
        workflow_block={"risk": {"requires_emergency": True}, "medication": {}},
    )
    assert soft["mode"] == "urgent" and soft["urgent"] is True
    hard = rp.build_response_contract(
        "孩子咳嗽后呼吸困难、嘴唇发紫怎么办",
        red_flags=["幼儿剧烈咳嗽/气道急症可能"],
        workflow_block={"risk": {"requires_emergency": True}, "medication": {}},
    )
    assert hard["mode"] == "emergency"


def test_clean_surface_removes_unsupported_timing_and_vague_channel_claims():
    raw = (
        "先联系原诊所。没有新症状的话 3 天内补约即可。"
        "部分医院可能为香港居民提供专属预约通道，可先问问。"
    )
    ans, _ = rp.enforce_response_contract("复查过了要重新预约吗", raw, {"mode": "standard", "max_chars": 470})
    assert "3 天内补约即可" not in ans
    assert "专属预约通道" not in ans
    assert "以诊所或医生意见为准" in ans and "官方渠道" in ans


def test_trim_protects_opening_and_question_relevant_sentence():
    raw = "直接回答：姜水不能代替退烧药，也不要用来送服。\n" + "一般情况可以先观察，多喝水多休息。" * 20
    ans, rep = rp.enforce_response_contract(
        "孩子喝了姜水还能吃退烧药吗", raw, {"mode": "standard", "max_chars": 120}, guard_count=1,
    )
    assert ans.startswith("直接回答：姜水不能代替退烧药")
    assert len(ans) <= rep["max_chars"]
