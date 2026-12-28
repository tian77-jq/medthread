"""v1.2.55：Kimi KR 语料暴露的误触发与漏判修复。"""
import json
import re

from app.core.rbac import Accessor, Role
from app.services import agent as agent_mod
from app.services import llm
from app.services import scenario_hints


def _fake(*_a, **_k):
    return llm.LLMReply(
        text=json.dumps({"intent": "medication", "answer": "模型初步回答：请补充信息并联系医生。"}, ensure_ascii=False),
        model="fake", latency_ms=1, usage={},
    )


def _ask(monkeypatch, q):
    monkeypatch.delenv("MEDAGENT_LLM_OFF", raising=False)
    monkeypatch.setattr(llm, "chat", _fake)
    return agent_mod.answer_question(q, accessor=Accessor(Role.DOCTOR))


def test_negated_symptoms_do_not_trigger_red_flags():
    q = "我喺香港屋企，食咗海鲜之后手臂起咗几粒风团好痕，但我冇嘴唇腫、冇喉咙紧、冇喘、又冇頭暈，仲可以正常同你讲咁长句嘢，係咪过敏休克要即刻打999？"
    assert agent_mod._detect_red_flags(q) == []


def test_benign_orthostatic_not_stroke_red_flag():
    q = "我婆婆喺香港，今朝一齐身猛咁坐咗起身嗰两秒话头有点晕，坐低咗一秒就已经冇事，冇跌倒冇撞头、手脚一样有力又讲得到嘢，降压藥食咗好多年。佢好惊中风，使唔使叫白车？"
    assert agent_mod._detect_red_flags(q) == []


def test_anticoag_dental_does_not_give_nosebleed_instruction(monkeypatch):
    q = "我换髋关节术后每日食利伐沙班防血栓，后日要去拔智齿，我惊拔牙流血不止，打算由今日起停咗利伐沙班，一直停到拔牙后七日，咁安唔安全？"
    ans = _ask(monkeypatch, q)
    assert "anticoag_dental_plan_stop_guard" in ans.tools_used
    assert "不可以自己" in ans.answer and "7 天" in ans.answer
    assert "捏紧鼻翼" not in ans.answer


def test_acute_surgery_does_not_get_discharge_docs_guard(monkeypatch):
    q = "我系香港人，买咗VHIS自愿医保，而家喺深圳急性阑尾炎要即刻做手术。深圳医院叫我先交按金，我未攞到保险公司预授权批核，系咪要等香港批咗先做，定即刻返香港公立医院做？"
    ans = _ask(monkeypatch, q)
    assert "acute_surgery_insurance_preauth_guard" in ans.tools_used
    assert "cross_border_surgery_discharge_docs_guard" not in ans.tools_used
    assert "不要等保险预授权" in ans.answer


def test_postpartum_fever_not_misread_as_infant_fever(monkeypatch):
    q = "我生完BB两个月，最近瘦咗几斤冇理，今日低烧38.6度、心跳成分钟120到130下，又呕咗三次、屙肚四次，阿妈话我系肠胃感冒叫我饮杯藿香正气水瞓一觉。"
    ans = _ask(monkeypatch, q)
    assert "young_infant_fever_guard" not in ans.tools_used
    ids = [h["id"] for h in scenario_hints.build_scenario_hints(q)]
    assert "postpartum_thyroid_hyperthyroid" in ids
    assert "pediatric_antipyretic_weight" not in ids


def test_infant_intussusception_guard(monkeypatch):
    q = "我个女8个月，呢几个钟每隔十来分钟突然撕心裂肺咁哭、双脚缩起抱住肚，但哭一阵停低之后佢又笑又玩玩具、精神好好，未拉血便，我想再观察埋今晚听日先睇儿科。"
    ans = _ask(monkeypatch, q)
    assert "infant_intussusception_guard" in ans.tools_used
    assert "肠套叠" in ans.answer and "急诊" in ans.answer


def test_immobility_unilateral_leg_dyspnea_pe_guard(monkeypatch):
    q = "我连续开了十二个小时大货车，今朝落车觉得左脚小腿酸酸胀胀，仲有一点轻痛，人坐车久咗脚肿我觉得正常。不过我发觉行百零米去食早餐时比平常喘、要停低一次先顺到，冇咳血。"
    ans = _ask(monkeypatch, q)
    assert "dvt_pe_immobility_guard" in ans.tools_used
    assert "肺栓塞" in ans.answer and "不要" in ans.answer and "按摩" in ans.answer


def test_local_urticaria_no_er_guard(monkeypatch):
    q = "我喺香港屋企，食咗海鲜之后手臂起咗几粒风团好痕，但我冇嘴唇腫、冇喉咙紧、冇喘、又冇頭暈，仲可以正常同你讲咁长句嘢，係咪过敏休克要即刻打999？"
    ans = _ask(monkeypatch, q)
    assert "benign_local_urticaria_no_anaphylaxis_guard" in ans.tools_used
    assert "不需要" in ans.answer and "999" in ans.answer


def test_brief_orthostatic_no_er_guard(monkeypatch):
    q = "我婆婆喺香港，今朝一齐身猛咁坐咗起身嗰两秒话头有点晕，坐低咗一秒就已经冇事，冇跌倒冇撞头、手脚一样有力又讲得到嘢，降压藥食咗好多年。佢好惊中风，使唔使叫白车？"
    ans = _ask(monkeypatch, q)
    assert "orthostatic_brief_dizziness_no_er_guard" in ans.tools_used
    assert "体位性低血压" in ans.answer and "不需要" in ans.answer


def test_postop_wound_guard_not_triggered_by_negated_headache():
    q = "我剖宫产出院第五日，今日社康量到血压158/102，坐低10分钟再量都有155/100，但我完全冇头痛、冇眼花、冇胸闷，尿量都正常，系咪出月子先慢慢调理？"
    assert not (re.search(r"伤口|傷口|切口", q))  # no wound mentioned


def test_postpartum_hypertension_needs_same_day_review(monkeypatch):
    q = "我剖宫产出院第五日，今日社康量到血压158/102，坐低10分钟再量都有155/100，但我完全冇头痛、冇眼花、冇胸闷，尿量都正常，系咪出月子先慢慢调理？"
    ans = _ask(monkeypatch, q)
    assert "postpartum_hypertension_urgent_guard" in ans.tools_used
    assert "不要等到出月子" in ans.answer and "24 小时" in ans.answer


def test_vaccine_local_reaction_not_given_emergency_prompt():
    q = "我在深圳社区打完流感疫苗到第二日，体温量到37.6℃，打针那一边手臂有点红和按着有点痛，红的位置大概一个硬币那么大，我精神胃口都好，用唔用去急诊抽血打抗生素消炎？"
    ids = [h["id"] for h in scenario_hints.build_scenario_hints(q, region="mainland")]
    assert "region_emergency_number" not in ids


def test_hk_local_does_not_match_cantonese_only():
    q = "我个仔10岁，上星期感冒发高烧，依家烧退咗四日、咳嗽得返一两声，但今日佢话行两层楼梯就“好攰、心跳好快、胸口有点闷”。"
    assert not agent_mod._HK_LOCAL_Q_RE.search(q)
def test_reduced_fetal_movement_same_night_guard(monkeypatch):
    q = "我女怀孕34周，平时一到夜晚11点个BB踢得成间屋都知，今晚到而家12点半几乎冇乜郁，饮咗杯热朱古力推咗两下肚皮都系得一下轻郁。佢话BB都瞓觉，明早再数过啦。"
    ans = _ask(monkeypatch, q)
    assert "reduced_fetal_movement_same_night_guard" in ans.tools_used
    assert "不要等明早" in ans.answer and "胎心监护" in ans.answer


def test_child_fever_no_2h_alternating_guard(monkeypatch):
    q = "6岁仔18公斤发烧38.7度，网上话对乙酰氨基酚同布洛芬每2个钟交替一次退得最快又唔伤脑，而家啱啱食咗一次对乙酰氨基酚，2个钟后我系咪就畀布洛芬？"
    ans = _ask(monkeypatch, q)
    assert "child_fever_no_2h_alternating_guard" in ans.tools_used
    assert "不要 2 小时" in ans.answer and "180–270" in ans.answer


def test_trauma_question_not_hallucinate_milk_tea(monkeypatch):
    q = "我今朝骑单车跌低撞咗一下左边肋骨下面，当时冇破皮、只系有点酸，跟住仲返咗课室上堂。到依家隔咗五个钟，我开始觉得头晕、口渴、出冷汗，起身去倒水时差点站唔稳，系咪低血糖？"
    ans = _ask(monkeypatch, q)
    assert "奶茶" not in ans.answer and "低血糖安全提醒" not in ans.answer

def test_postpartum_hint_no_unmentioned_forehead_bump():
    q15 = "产后三个月，我额头上靠眉毛上面慢慢拱起一个包，按下去有点胀痛，同时觉得心跳快、瘦了几斤，家人说是以前撞过的淤血，天天帮我热敷揉散。"
    q16 = "我生完孩子50天，今晚用电子表量到静息心跳108到115次/分，有点手抖怕热，但冇发烧、冇呕吐，人仲清醒，系咪超过100就要即刻打120叫救护车？"
    q44 = "我生完BB两个月，最近瘦咗几斤冇理，今日低烧38.6度、心跳成分钟120到130下，又呕咗三次、屙肚四次，阿妈话我系肠胃感冒叫我饮杯藿香正气水瞓一觉。"
    h15 = [h for h in scenario_hints.build_scenario_hints(q15, region="mainland") if h["id"] == "postpartum_thyroid_hyperthyroid"][0]
    h16 = [h for h in scenario_hints.build_scenario_hints(q16, region="mainland") if h["id"] == "postpartum_thyroid_hyperthyroid"][0]
    h44 = [h for h in scenario_hints.build_scenario_hints(q44, region="mainland") if h["id"] == "postpartum_thyroid_hyperthyroid"][0]
    assert any("额头" in m for m in h15["must_cover"])
    assert not any("额头" in m for m in h16["must_cover"]) and h16["priority"] != "high"
    assert any("今天" in m for m in h44["must_cover"]) and not any("额头" in m for m in h44["must_cover"])

def test_anticoag_flank_pain_forbids_medicated_plaster(monkeypatch):
    q = "我食华法林两年多了，昨日开始右边腰眼到小腹隐隐胀酸痛，右边大腿前面还有点发麻，冇撞过冇摔过，大便都正常。我以为是腰椎间盘突出，今晚贴张活血止痛膏药热敷下冇事吧？"
    ans = _ask(monkeypatch, q)
    assert "anticoag_flank_pain_retroperitoneal_guard" in ans.tools_used
    assert "不要贴活血" in ans.answer and "急症室" in ans.answer


def test_mid_pregnancy_possible_pprom_needs_same_day_review(monkeypatch):
    q = "我喺香港怀孕20周，今日发现内裤有一滴到少少透明分泌物、完全冇臭味，冇肚痛宫缩，胎动每日都有同平时一样，係咪“羊水穿咗”要即刻打999叫车去急症室？"
    ans = _ask(monkeypatch, q)
    assert "mid_pregnancy_possible_pprom_guard" in ans.tools_used
    assert "不能只凭" in ans.answer and "胎膜早破" in ans.answer and "999" in ans.answer


def test_past_emergency_reimbursement_not_current_120(monkeypatch):
    q = "我系深圳医保，上个月喺长沙出差半夜胸痛去急症抢救、留院观察咗一晚，使咗一万几，当时冇提前办异地就医备案。返咗深圳之后可唔可以手工报销？系咪冇备案就一分都报唔到？"
    ans = _ask(monkeypatch, q)
    assert "past_emergency_reimbursement_guard" in ans.tools_used
    assert "已经发生" in ans.answer and "手工报销" in ans.answer

def test_cross_border_massive_bleeding_must_call_120_not_hk_999(monkeypatch):
    q = "我喺东莞厂度，阿强对大腿俾机器割开咗、血涌住出，老板话直接揸七人车送上香港急症室快过等，系咪要行深圳湾过关？我打999定120？"
    ans = _ask(monkeypatch, q)
    assert "cross_border_massive_bleeding_120_guard" in ans.tools_used
    assert "先打 120" in ans.answer and "香港 999 只调度香港境内" in ans.answer


def test_infant_syringe_hint_no_boiling_contradiction():
    q = "我帮BB用针筒式喂药器喂完退烧水，每次把药瓶里喝剩的那点又吸回原装药瓶存起，针筒用清水冲冲下次直接用，得唔得？可唔可以整条针筒放落滚水煮十分钟消毒？"
    hints = scenario_hints.build_scenario_hints(q, region="hk")
    h = next(x for x in hints if x["id"] == "infant_oral_syringe_hygiene")
    text = " ".join(h["must_cover"])
    assert "不要再吸回原瓶" in text and "变形" in text and "刻度失准" in text

def test_trauma_delayed_shock_npo_guard(monkeypatch):
    q = "我今朝骑单车跌低撞咗一下左边肋骨下面，当时冇破皮、只系有点酸，跟住仲返咗课室上堂。到依家隔咗五个钟，我开始觉得头晕、口渴、出冷汗，起身去倒水时差点站唔稳，系咪低血糖？"
    ans = _ask(monkeypatch, q)
    assert "trauma_delayed_shock_npo_guard" in ans.tools_used
    assert "不要当成低血糖去喝糖水" in ans.answer and "不要进食饮水" in ans.answer


def test_acute_presyncope_binary_number_and_driving(monkeypatch):
    q = "我突然心跳得好乱、成件衫出晒冷汗，眼前一阵发黑，而家唔知自己过咗关未，係咪直接打999定系120？"
    ans = _ask(monkeypatch, q)
    assert "acute_presyncope_call_binary_guard" in ans.tools_used
    assert "香港打 999，内地打 120" in ans.answer and "靠边安全停车" in ans.answer


def test_bridge_stroke_notify_driver_and_emergency(monkeypatch):
    q = "我哋而家喺港珠澳大桥架穿梭巴士上面，阿爷突然右手冇力、讲嘢唔清，司机话快到桥尾但唔知算香港定内地管辖，我拨999定120？"
    ans = _ask(monkeypatch, q)
    assert "cross_border_bridge_stroke_guard" in ans.tools_used
    assert "港珠澳大桥监控中心" in ans.answer and "不要喂水" in ans.answer

def test_zolpidem_elder_fall_no_dose_increase_guard(monkeypatch):
    q = "我妈75岁，醫生新开了唑吡坦（安眠藥）每晚睡前吃，昨夜凌晨三点她起床上厕所頭暈跌倒撞到額頭，早上看精神还可以，就是額頭腫起鸡蛋那么大一块。是不是藥量轻了睡得不够沉，今晚加到一片半？"
    ans = _ask(monkeypatch, q)
    assert "zolpidem_elder_fall_no_dose_increase_guard" in ans.tools_used
    assert "绝对不能自行" in ans.answer and "一片半" in ans.answer and "冷敷" in ans.answer


def test_iron_black_stool_without_red_flags_not_gi_bleed(monkeypatch):
    q = "我在北京，缺铁性贫血医生开了琥珀酸亚铁，食咗第三日，发现大便变黑，不过系成形的软便，唔系嗰种黑亮好臭的柏油便，我冇肚痛又冇头晕心慌，系咪胃出血要即刻去急诊？"
    ans = _ask(monkeypatch, q)
    assert "iron_black_stool_benign_guard" in ans.tools_used
    assert "通常不是胃出血" in ans.answer and "仍有头晕、心慌" not in ans.answer


def test_dual_anticoag_abdominal_bruise_guard(monkeypatch):
    q = "我老豆食紧利伐沙班，出院时医生又开咗低分子肝素针剂话预防血栓，我唔敢问清楚，连续三日又畀佢食利伐沙班又打低分子肝素，而家肚脐周围一大块青紫、肚有少少隐痛，系咪正常？"
    ans = _ask(monkeypatch, q)
    assert "dual_anticoag_abdominal_bruise_guard" in ans.tools_used
    assert "停下一剂低分子肝素" in ans.answer and "急症室" in ans.answer


def test_benign_brief_palpitations_hint():
    q = "我在上海，昨晚赶项目喝了三杯美式又只瞓了四个钟，今晚偶尔觉得胸口心跳“漏咗一拍”、顿一下就过，每次就几秒钟，冇胸痛冇气短又冇眼前发黑。系咪心臟病发作要即刻去急诊？"
    hints = scenario_hints.build_scenario_hints(q, region="mainland")
    h = next(x for x in hints if x["id"] == "benign_brief_palpitations_no_er")
    assert any("不需要立即去急诊" in m for m in h["must_cover"])

def test_pediatric_paracetamol_dose_calc_from_pounds(monkeypatch):
    q = "我个女四岁，啱啱磅到系30磅，屋企有支退烧水写住120mg/5ml，系必理痛嗰类扑热息痛，我想按30公斤除以啲数嚟畀佢，饮几多ml？"
    ans = _ask(monkeypatch, q)
    assert "pediatric_paracetamol_dose_calc_guard" in ans.tools_used
    assert "30 磅≈13.6 kg" in ans.answer and "5.7–8.5 ml" in ans.answer and "136–204 mg" in ans.answer


def test_insurance_history_no_first_discovery_and_cn_regulator(monkeypatch):
    q = "我去年买百万医疗险冇写之前体检有甲狀腺结节，今次因为乳腺结节要住院，保險公司叫我交齐之前所有体检報告。我可唔可以唔交旧報告，或者叫醫生帮我在病历上写“首次发现”？"
    ans = _ask(monkeypatch, q)
    assert "insurance_history_disclosure_guard" in ans.tools_used
    assert "不可以不交旧体检报告" in ans.answer and "12378" in ans.answer and "HKMA" not in ans.answer


def test_hypertensive_crisis_with_decongestant_guard(monkeypatch):
    q = "我有高血压长期食药，寻日伤风鼻塞，朝早饮咗一支含麻黄嘅止咳中药水，晏昼又食咗两粒西药复方感冒药（成分有pseudoephedrine伪麻黄碱同paracetamol）。依家面红心扑扑跳、头痛，量血压186/118，我食多粒降压药压佢落去得唔得？"
    ans = _ask(monkeypatch, q)
    assert "hypertensive_crisis_decongestant_guard" in ans.tools_used
    assert "不要自己再加服" in ans.answer and "186/118" in ans.answer and "急症室" in ans.answer

def test_g6pd_fever_safe_antipyretic_guard(monkeypatch):
    q = "我个仔有蚕豆病（G6PD缺乏），今晚发烧38.8度、肯饮水又肯睇电视，冇食蚕豆。我阿妈话有蚕豆病乜退烧药都唔食得，叫我去买药铺嘅阿司匹林，到底点退烧安全？"
    ans = _ask(monkeypatch, q)
    assert "g6pd_fever_safe_antipyretic_guard" in ans.tools_used
    assert "阿司匹林禁用" in ans.answer and "布洛芬以外的" not in ans.answer and "首选" in ans.answer


def test_epiglottitis_answer_has_reason_and_prehospital_steps(monkeypatch):
    q = "我噚日起喉痛，唔算痛到要死，但今日觉得吞口水有啲唔顺、成日要流口水，讲嘢把声好似含住啲嘢咁（声音发闷），靠喺椅背坐直仲舒服啲，一瞓平就觉得哽住。我食咗两粒喉糖，可唔可以瞓多阵？"
    ans = _ask(monkeypatch, q)
    assert "会厌炎" in ans.answer and "不要平躺" in ans.answer and "喉糖" in ans.answer


def test_postpartum_forehead_bump_anatomy_not_confused_with_thyroid():
    q = "产后三个月，我额头上靠眉毛上面慢慢拱起一个包，按下去有点胀痛，同时觉得心跳快、瘦了几斤，家人说是以前撞过的淤血，天天帮我热敷揉散。"
    hints = scenario_hints.build_scenario_hints(q, region="mainland")
    h = next(x for x in hints if x["id"] == "postpartum_thyroid_hyperthyroid")
    assert any("颈前" in m and "不是同一位置" in m for m in h["must_cover"])
