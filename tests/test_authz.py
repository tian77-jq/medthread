"""服务端权限控制：角色必须由服务端判定，不能听客户端的。

实测发现的两个洞（2026-11-30）：
1. 不传 X-Role 时默认 doctor —— 不声明角色反而拿到最高权限
2. 任何人加 ``X-Role: doctor`` 就能看全部隐私字段 —— 字段级脱敏形同虚设

字段级脱敏本身是对的（family/nurse/doctor 各看各的），错在「你是谁」没在
服务端判定。本文件锁住修复后的语义。
"""
from __future__ import annotations

import os
import tempfile

import pytest
from fastapi.testclient import TestClient

_tmp = tempfile.mkdtemp()
os.environ["MEDAGENT_DB"] = os.path.join(_tmp, "authz.db")
os.environ.setdefault("MEDAGENT_API_TOKEN", "authz-token")

from app import main as main_mod  # noqa: E402
from app.core.rbac import Role  # noqa: E402


def _token() -> str:
    return main_mod._API_TOKEN


def _h(role: str | None = None, patient_id: str = "") -> dict:
    h = {"Authorization": "Bearer " + _token()}
    if role:
        h["X-Role"] = role
    if patient_id:
        h["X-Patient-Id"] = patient_id
    return h


@pytest.fixture()
def client():
    with TestClient(main_mod.app) as c:
        c.put("/api/v1/patients/P001", headers=_h("doctor"), json={
            "patient_id": "P001", "name": "张伟", "phone": "13812345678",
            "id_card": "110101199001011234", "address": "北京市海淀区中关村大街1号",
            "mrn": "MRN001", "diagnosis": "高血压", "medications": ["阿司匹林"],
            "care_notes": "每日监测血压", "abnormal_events": ["血压偏高一次"],
            "allergies": ["青霉素"],
        })
        yield c


def _fields(payload):
    return payload.get("patient") or payload.get("fields") or payload


def test_missing_role_defaults_to_least_privilege(client):
    """不声明角色 => 最小权限，拿不到身份字段（原来是默认 doctor）。"""
    r = client.get("/api/v1/patients/P001", headers=_h())
    assert r.status_code == 200
    f = _fields(r.json())
    assert f.get("phone") == "<无权限>", f
    assert f.get("id_card") == "<无权限>", f


def test_role_header_still_works_in_dev_mode(client):
    """开发模式（未配角色令牌）下，显式声明的角色仍然生效。"""
    doc = _fields(client.get("/api/v1/patients/P001", headers=_h("doctor")).json())
    fam = _fields(client.get("/api/v1/patients/P001", headers=_h("family")).json())
    assert doc.get("phone") != "<无权限>"
    assert fam.get("phone") == "<无权限>"


def test_role_tokens_override_client_header(monkeypatch):
    """配了角色令牌后，角色由 token 决定，X-Role 一律忽略。"""
    tok = _token()
    monkeypatch.setattr(main_mod, "_ROLE_TOKENS", {tok: Role.FAMILY})
    # 客户端自称医生，服务端按 token 判为家属
    assert main_mod._authenticate("Bearer " + tok, "doctor") == Role.FAMILY


def test_unbound_token_is_rejected(monkeypatch):
    """角色令牌已启用但该 token 未绑定角色 -> 403，不是静默放行。"""
    from fastapi import HTTPException

    monkeypatch.setattr(main_mod, "_ROLE_TOKENS", {"other-token": Role.DOCTOR})
    with pytest.raises(HTTPException) as ei:
        main_mod._authenticate("Bearer " + _token(), "doctor")
    assert ei.value.status_code == 403


def test_patient_cannot_read_other_patient(client):
    """患者只能看自己。"""
    client.put("/api/v1/patients/P002", headers=_h("doctor"), json={
        "patient_id": "P002", "name": "李娜", "phone": "13900001111",
        "id_card": "310101199202022222", "address": "上海市", "mrn": "MRN002",
        "diagnosis": "糖尿病", "medications": [], "care_notes": "",
        "abnormal_events": [], "allergies": [],
    })
    r = client.get("/api/v1/patients/P002", headers=_h("patient", "P001"))
    assert r.status_code == 403, r.text


def test_missing_token_is_401(client):
    r = client.get("/api/v1/patients/P001")
    assert r.status_code == 401
