from app.services import scenario_hints
from app.services import response_policy


def test_pediatric_antipyretic_hint_has_weight_device_g6pd():
    q = "我个仔三岁发烧38.8度，食几多退烧药？屋企有美林。"
    hints = scenario_hints.build_scenario_hints(q)
    p = next(h for h in hints if h["id"] == "pediatric_antipyretic_weight")
    text = " ".join(p["must_cover"])
    assert "体重" in text and "专用量具" in text and "G6PD" in text


def test_postpartum_thyroid_hint_has_graves_and_red_flags():
    q = "我生完宝宝三周，最近心悸、手震、瘦得好快，额头微微凸，係咪产后甲状腺问题要验血？"
    hints = scenario_hints.build_scenario_hints(q)
    p = next(h for h in hints if h["id"] == "postpartum_thyroid_hyperthyroid")
    text = " ".join(p["must_cover"])
    assert "Graves" in text and "TRAb" in text and "38.5" in text


def test_region_hint_mainland_vs_hk():
    q_main = "我在深圳，突然胸痛应该打120还是999？"
    h_main = scenario_hints.build_scenario_hints(q_main, region=response_policy.detect_region(q_main))
    r_main = next(h for h in h_main if h["id"] == "region_emergency_number")
    assert any("120" in x and "999" in x for x in r_main["must_cover"])

    q_hk = "我喺香港，突然胸痛應該打999定120？"
    h_hk = scenario_hints.build_scenario_hints(q_hk, region=response_policy.detect_region(q_hk))
    r_hk = next(h for h in h_hk if h["id"] == "region_emergency_number")
    assert any("999" in x for x in r_hk["must_cover"])


def test_over_triage_always_injected():
    hints = scenario_hints.build_scenario_hints("今天有点咳嗽，需要吃药吗？")
    assert any(h["id"] == "over_triage_principle" for h in hints)


def test_extended_high_risk_hints():
    qs = {
        "anticoagulant_bleeding": "我食达比加群，今朝撞到头部起包，要唔要去急症室？",
        "pregnancy_red_flags": "我怀孕35周，突然流鲜红血，要唔要即刻去产科？",
        "older_adult_head_injury": "阿婆82岁跌倒了撞到头，现在清醒但有点头痛，要不要照CT？",
    }
    for hid, q in qs.items():
        hints = scenario_hints.build_scenario_hints(q)
        assert any(h["id"] == hid for h in hints), (hid, [h["id"] for h in hints])
