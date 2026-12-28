"""字段级 RBAC 权限模型（医生 / 护士 / 家属 / 患者）。

医疗多端联动的权限语义：不同角色对同一份患者档案能看到的字段不同。

- DOCTOR：全部临床字段 + 全部身份字段
- NURSE：临床字段 + 部分身份字段（姓名/病历号），不可看住址/身份证
- FAMILY：仅允许看"家属可见"字段（病情摘要/用药/护理提示），不可看隐私字段
- PATIENT：本人档案全部字段（含身份），但只能看自己、不能看别人

越权访问（角色不在字段的允许集合里）时，字段值直接脱敏为 ``<无权限>``，
而不是抛出异常——避免通过异常差异泄露"该字段是否存在"。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Role(str, Enum):
    DOCTOR = "doctor"
    NURSE = "nurse"
    FAMILY = "family"
    PATIENT = "patient"


# 字段 -> 允许访问的角色集合
FIELD_ACCESS: dict[str, set[Role]] = {
    # 身份字段
    "name": {Role.DOCTOR, Role.NURSE, Role.PATIENT},
    "phone": {Role.DOCTOR, Role.PATIENT},
    "id_card": {Role.DOCTOR, Role.PATIENT},
    "address": {Role.DOCTOR, Role.PATIENT},
    "mrn": {Role.DOCTOR, Role.NURSE, Role.PATIENT},
    # 临床字段
    "diagnosis": {Role.DOCTOR, Role.NURSE, Role.FAMILY, Role.PATIENT},
    "medications": {Role.DOCTOR, Role.NURSE, Role.FAMILY, Role.PATIENT},
    "care_notes": {Role.DOCTOR, Role.NURSE, Role.FAMILY, Role.PATIENT},
    "abnormal_events": {Role.DOCTOR, Role.NURSE, Role.FAMILY, Role.PATIENT},
    "allergies": {Role.DOCTOR, Role.NURSE, Role.FAMILY, Role.PATIENT},
}

NO_PERMISSION = "<无权限>"


@dataclass(frozen=True)
class Accessor:
    """一个访问者：角色 + 可选的患者 ID 归属（仅 PATIENT 需要）。"""

    role: Role
    patient_id: str | None = None

    def can_access_field(self, field_name: str) -> bool:
        allowed = FIELD_ACCESS.get(field_name)
        return allowed is not None and self.role in allowed

    def can_access_patient(self, target_patient_id: str) -> bool:
        """患者角色只能看自己的档案。"""
        if self.role != Role.PATIENT:
            return True
        return self.patient_id == target_patient_id


def apply_rbac(record: dict, accessor: Accessor) -> dict:
    """对一条患者档案记录做字段级授权。

    规则：
    1. 先判患者归属：PATIENT 且 target_patient_id != accessor.patient_id
       -> 返回空 dict（无任何可见字段）。
    2. 再逐字段判角色：无权字段置 ``NO_PERMISSION``。
    """
    target_id = record.get("patient_id")
    if not accessor.can_access_patient(str(target_id)):
        return {}
    out: dict = {}
    for key, value in record.items():
        if key == "patient_id":
            out[key] = value  # 档案主键始终可见，便于前端定位
            continue
        out[key] = value if accessor.can_access_field(key) else NO_PERMISSION
    return out
