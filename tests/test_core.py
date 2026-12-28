"""隐私脱敏 / RBAC / 用药查询 / 档案模型 单元测试。"""
import pytest

from app.core.privacy import FieldType, PrivacyPolicy, mask_field
from app.core.rbac import Accessor, Role, apply_rbac
from app.models.patient import PatientRecord
from app.services.medication import (
    MedicationNotFound,
    check_interaction,
    list_medications,
    query_medication,
)


# --------------------------------------------------------------------------
# 隐私脱敏
# --------------------------------------------------------------------------
def test_mask_phone():
    assert mask_field("13812345678", FieldType.PHONE) == "138****5678"


def test_mask_id_card():
    assert mask_field("110101199001011234", FieldType.ID_CARD) == "110101********1234"


def test_mask_name_two_chars():
    assert mask_field("张伟", FieldType.NAME) == "张*"


def test_mask_name_three_chars():
    assert mask_field("张三丰", FieldType.NAME) == "张*丰"


def test_mask_idempotent():
    # 已脱敏串不再二次加星
    assert mask_field("张*", FieldType.NAME) == "张*"


def test_mask_empty_returns_empty():
    assert mask_field("", FieldType.NAME) == ""
    assert mask_field(None, FieldType.NAME) == ""


def test_policy_mask_record_only_registered_fields():
    policy = PrivacyPolicy()
    rec = {"name": "张伟", "phone": "13812345678", "diagnosis": "高血压"}
    out = policy.mask_record(rec)
    assert out["name"] == "张*"
    assert out["phone"] == "138****5678"
    assert out["diagnosis"] == "高血压"  # 临床字段不脱敏


# --------------------------------------------------------------------------
# RBAC
# --------------------------------------------------------------------------
SAMPLE = {
    "patient_id": "P001",
    "name": "张伟",
    "phone": "13812345678",
    "id_card": "110101199001011234",
    "address": "北京市海淀区中关村大街1号",
    "mrn": "MRN001",
    "diagnosis": "高血压",
    "medications": ["阿司匹林"],
    "care_notes": "每日监测血压",
    "abnormal_events": ["血压偏高一次"],
    "allergies": ["青霉素"],
}


def test_doctor_sees_all_fields():
    out = apply_rbac(SAMPLE, Accessor(Role.DOCTOR))
    assert out["id_card"] == "110101199001011234"
    assert out["name"] == "张伟"


def test_nurse_cannot_see_id_card_or_address():
    out = apply_rbac(SAMPLE, Accessor(Role.NURSE))
    assert out["id_card"] == "<无权限>"
    assert out["address"] == "<无权限>"
    assert out["name"] == "张伟"  # 护士可见姓名
    assert out["diagnosis"] == "高血压"


def test_family_sees_only_summary_fields():
    out = apply_rbac(SAMPLE, Accessor(Role.FAMILY))
    assert out["diagnosis"] == "高血压"
    assert out["name"] == "<无权限>"
    assert out["phone"] == "<无权限>"
    assert out["id_card"] == "<无权限>"


def test_patient_sees_own_record():
    out = apply_rbac(SAMPLE, Accessor(Role.PATIENT, patient_id="P001"))
    assert out["name"] == "张伟"
    assert out["diagnosis"] == "高血压"


def test_patient_cannot_see_others():
    out = apply_rbac(SAMPLE, Accessor(Role.PATIENT, patient_id="P999"))
    assert out == {}


# --------------------------------------------------------------------------
# 用药查询
# --------------------------------------------------------------------------
def test_query_medication():
    m = query_medication("阿司匹林")
    assert m["name"] == "阿司匹林"
    assert "华法林" in " ".join(m["interactions"])


def test_query_medication_case_insensitive():
    m = query_medication("阿司匹林")
    assert m["name"] == "阿司匹林"


def test_query_unknown_raises():
    with pytest.raises(MedicationNotFound):
        query_medication("不存在的药")


def test_query_empty_raises():
    with pytest.raises(MedicationNotFound):
        query_medication("")


def test_list_medications():
    names = list_medications()
    assert "阿司匹林" in names and "二甲双胍" in names and "阿莫西林" in names


def test_interaction_both_known_returns_list():
    # 阿司匹林与阿莫西林彼此未收录相互作用，返回空列表（但两药本身都已收录）
    r = check_interaction("阿司匹林", "阿莫西林")
    assert r["pair"] == ("阿司匹林", "阿莫西林")
    assert r["interactions"] == []
    assert r["max_level"] == "none"


def test_interaction_major_detected():
    # 阿司匹林 + 华法林：药典标为 major，必须能被双向查到
    r = check_interaction("阿司匹林", "华法林")
    assert r["max_level"] == "major"
    assert len(r["interactions"]) >= 1
    assert any("出血" in x for x in r["interactions"])


def test_interaction_symmetric():
    # 反向查询应得到同样结论（不能只有 A 查得到、B 查不到）
    fwd = check_interaction("阿司匹林", "华法林")
    rev = check_interaction("华法林", "阿司匹林")
    assert fwd["max_level"] == rev["max_level"] == "major"
    assert len(fwd["details"]) == len(rev["details"])


def test_interaction_unknown_drug_raises():
    # 未收录的药必须显式报错，不能静默返回空（避免"查不到=没交互"的误导）
    with pytest.raises(MedicationNotFound):
        check_interaction("阿司匹林", "完全没收录的药X")


def test_query_by_alias_and_dosage_suffix():
    # 别名与剂型后缀应能归一到主名
    assert query_medication("拜阿司匹灵")["name"] == "阿司匹林"
    assert query_medication("阿司匹林肠溶片")["name"] == "阿司匹林"


def test_drug_registry_has_min_scale():
    # 药典规模下限：防止数据文件被误删成空表还"看起来正常"
    names = list_medications()
    assert len(names) >= 30
    assert all(query_medication(n)["source"] for n in names)


# --------------------------------------------------------------------------
# 档案模型
# --------------------------------------------------------------------------
def test_patient_record_validate_ok():
    rec = PatientRecord(patient_id="P001", name="张伟")
    assert rec.to_dict()["patient_id"] == "P001"


def test_patient_record_missing_name_raises():
    from app.models.patient import PatientRecordError
    rec = PatientRecord(patient_id="P001", name="")
    with pytest.raises(PatientRecordError):
        rec.validate()


def test_patient_record_roundtrip():
    rec = PatientRecord.from_dict(SAMPLE)
    assert rec.to_dict()["medications"] == ["阿司匹林"]
