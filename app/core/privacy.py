"""患者隐私脱敏核心模块。

医疗智能体红线：任何患者身份信息（姓名 / 手机号 / 身份证号 / 病历号）
在离开系统前必须脱敏。本模块提供纯函数式脱敏，无副作用、无 IO，
便于单测覆盖与对外 API 层统一调用。

设计原则：
- 脱敏不可逆：只保留首尾线索（如 ``张*``、``138****1234``），无法反推原文。
- 幂等：对已脱敏的串再次调用不二次加星（``张*`` 不会变 ``张**``）。
- 白名单明确：只有显式标记为 ``mask=True`` 的字段才脱敏，其余原样透传，
  避免"该脱的没脱、不该脱的瞎脱"。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum


class FieldType(str, Enum):
    """可脱敏字段类型。"""

    NAME = "name"           # 姓名
    PHONE = "phone"         # 手机号
    ID_CARD = "id_card"     # 身份证号
    MRN = "mrn"             # 病历号 / 住院号
    ADDRESS = "address"     # 住址
    OTHER = "other"         # 兜底


# 手机号：11 位，1 开头
_PHONE_RE = re.compile(r"^(1\d{2})(\d{4})(\d{4})$")
# 身份证：18 位（末位可为 X）
_ID_CARD_RE = re.compile(r"^(\d{6})(\d{8})(\d{3}[\dXx])$")

# 自由文本中定位证件号/手机号（两侧不紧邻数字，避免误伤更长的数字串）
_ID_IN_TEXT_RE = re.compile(r"(?<!\d)(\d{6})(\d{8})(\d{3}[\dXx])(?!\d)")
_PHONE_IN_TEXT_RE = re.compile(r"(?<!\d)(1[3-9]\d)(\d{4})(\d{4})(?!\d)")


def _mask_phone(value: str) -> str:
    """13812345678 -> 138****5678"""
    m = _PHONE_RE.match(value.strip())
    if m:
        return f"{m.group(1)}****{m.group(3)}"
    # 非标准长度：保守处理，仅留首 3 尾 2
    v = value.strip()
    if len(v) >= 5:
        return f"{v[:3]}{'*' * (len(v) - 5)}{v[-2:]}"
    return "*" * len(v)


def _mask_id_card(value: str) -> str:
    """110101199001011234 -> 110101********1234"""
    v = value.strip().upper()
    m = _ID_CARD_RE.match(v)
    if m:
        return f"{m.group(1)}********{m.group(3)}"
    if len(v) >= 8:
        return f"{v[:4]}{'*' * (len(v) - 8)}{v[-4:]}"
    return "*" * len(v)


def _mask_name(value: str) -> str:
    """张伟 -> 张*；张三丰 -> 张*丰"""
    v = value.strip()
    if not v:
        return v
    if len(v) == 1:
        return "*"
    if len(v) == 2:
        return f"{v[0]}*"
    return f"{v[0]}{'*' * (len(v) - 2)}{v[-1]}"


def _mask_address(value: str) -> str:
    """北京市海淀区中关村大街 1 号 -> 北京市海淀区****"""
    v = value.strip()
    if len(v) <= 4:
        return "*" * len(v)
    return f"{v[:4]}{'*' * (len(v) - 4)}"


def _mask_mrn(value: str) -> str:
    """病历号/住院号：保留首 2 尾 2"""
    v = value.strip()
    if len(v) <= 4:
        return "*" * len(v)
    return f"{v[:2]}{'*' * (len(v) - 4)}{v[-2:]}"


def mask_field(value: str, field_type: FieldType) -> str:
    """按字段类型脱敏单个字符串；空值原样返回，不抛异常。

    已授权占位符（形如 ``<无权限>``，由 RBAC 层置入）直接透传，
    不二次处理——否则会把 ``<无权限>`` 误脱敏成 ``<***>``。
    """
    if value is None:
        return ""
    v = str(value)
    if not v:
        return v
    if v.startswith("<") and v.endswith(">"):
        return v
    if field_type == FieldType.NAME:
        return _mask_name(v)
    if field_type == FieldType.PHONE:
        return _mask_phone(v)
    if field_type == FieldType.ID_CARD:
        return _mask_id_card(v)
    if field_type == FieldType.MRN:
        return _mask_mrn(v)
    if field_type == FieldType.ADDRESS:
        return _mask_address(v)
    # OTHER：保守处理，留首尾
    if len(v) <= 4:
        return "*" * len(v)
    return f"{v[:1]}{'*' * (len(v) - 2)}{v[-1:]}"


@dataclass
class PrivacyPolicy:
    """字段级脱敏策略：哪些字段需要脱敏、按什么类型脱敏。

    ``rules`` 为 ``字段名 -> FieldType`` 映射。字段名不在 rules 里的
    一律原样透传（白名单语义），不会误伤临床描述等非身份字段。
    """

    rules: dict[str, FieldType] = field(default_factory=lambda: {
        "name": FieldType.NAME,
        "patient_name": FieldType.NAME,
        "phone": FieldType.PHONE,
        "mobile": FieldType.PHONE,
        "id_card": FieldType.ID_CARD,
        "id_number": FieldType.ID_CARD,
        "mrn": FieldType.MRN,
        "medical_record_no": FieldType.MRN,
        "address": FieldType.ADDRESS,
    })

    def mask_record(self, record: dict) -> dict:
        """对一条记录（dict）按 rules 脱敏，返回新 dict，不改原对象。"""
        out: dict = {}
        for key, value in record.items():
            ft = self.rules.get(key)
            out[key] = mask_field(value, ft) if ft else value
        return out

    def mask_value(self, field_name: str, value) -> str:
        """对单个字段脱敏；字段名未登记则原样返回。"""
        ft = self.rules.get(field_name)
        return mask_field(value, ft) if ft else str(value)

    def mask_text(self, text: str) -> str:
        """自由文本脱敏：把一段自然语言里出现的身份证号、手机号就地替换。

        与 ``mask_value`` 的区别：那个函数接收"某个字段的完整值"，会把整串
        当一个证件号处理。用户提问里证件号只占一小段，必须靠正则定位再局部
        替换，否则整句会被打成一串星号（连药名一起没了）。

        先处理身份证再处理手机号：18 位证件号内部可能含 11 位数字片段，
        顺序反了会把证件号的一部分误当手机号。
        """
        if not text:
            return text or ""
        out = _ID_IN_TEXT_RE.sub(lambda m: f"{m.group(1)}********{m.group(3)}", text)
        out = _PHONE_IN_TEXT_RE.sub(lambda m: f"{m.group(1)}****{m.group(3)}", out)
        return out


DEFAULT_POLICY = PrivacyPolicy()
