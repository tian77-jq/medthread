"""患者档案数据模型与内存档案库。

MVP 第一期：档案以结构化 dict 存于 SQLite（见 app/db/），本模块提供
纯 Python 模型与校验，便于 API 层与测试直接使用。

字段说明：
- patient_id：档案主键（对外可展示，非身份信息）
- 身份字段（name/phone/id_card/address/mrn）：受 RBAC + 脱敏双重保护
- 临床字段（diagnosis/medications/care_notes/abnormal_events/allergies）：
  按角色可见，多端联动用
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

REQUIRED_FIELDS = {"patient_id", "name"}


class PatientRecordError(ValueError):
    """档案字段缺失或非法。"""


@dataclass
class PatientRecord:
    patient_id: str
    name: str
    phone: str = ""
    id_card: str = ""
    address: str = ""
    mrn: str = ""
    diagnosis: str = ""
    medications: list[str] = field(default_factory=list)
    care_notes: str = ""
    abnormal_events: list[str] = field(default_factory=list)
    allergies: list[str] = field(default_factory=list)

    def validate(self) -> None:
        if not self.patient_id or not self.patient_id.strip():
            raise PatientRecordError("patient_id 不能为空")
        if not self.name or not self.name.strip():
            raise PatientRecordError("name 不能为空")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "patient_id": self.patient_id,
            "name": self.name,
            "phone": self.phone,
            "id_card": self.id_card,
            "address": self.address,
            "mrn": self.mrn,
            "diagnosis": self.diagnosis,
            "medications": list(self.medications),
            "care_notes": self.care_notes,
            "abnormal_events": list(self.abnormal_events),
            "allergies": list(self.allergies),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PatientRecord":
        rec = cls(
            patient_id=str(data.get("patient_id", "")),
            name=str(data.get("name", "")),
            phone=str(data.get("phone", "")),
            id_card=str(data.get("id_card", "")),
            address=str(data.get("address", "")),
            mrn=str(data.get("mrn", "")),
            diagnosis=str(data.get("diagnosis", "")),
            medications=list(data.get("medications", [])),
            care_notes=str(data.get("care_notes", "")),
            abnormal_events=list(data.get("abnormal_events", [])),
            allergies=list(data.get("allergies", [])),
        )
        rec.validate()
        return rec
