"""视觉二选一：新版落地页与经典工作台并存。

用户 2026-11-30 要求：两版视觉不矛盾，让用户自己选喜欢的结构。

锁定四件事：
1. `/` 仍是新版双语落地页（style.css + app.js）
2. `/workbench` 提供经典工作台（workbench.html，旧版单文件）
3. 两页互相有入口，用户不会掉进死路
4. 两版共用同一批 /api/*，不存在"哪版功能更全"
"""
from __future__ import annotations

import os
import tempfile

import pytest
from fastapi.testclient import TestClient

_tmp = tempfile.mkdtemp()
os.environ["MEDAGENT_DB"] = os.path.join(_tmp, "switch.db")
os.environ["MEDAGENT_API_TOKEN"] = "switch-token"

from app.main import app  # noqa: E402


def _token() -> str:
    """读运行时 token，而不是本模块写死的值。

    同一进程里 test_api.py 会先导入并设 MEDAGENT_API_TOKEN=test-token，
    app.main 在导入时就把 _API_TOKEN 固定了；本模块再改环境变量不起作用。
    """
    from app import main as app_main

    return app_main._API_TOKEN


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


def test_root_is_the_new_landing_page(client):
    r = client.get("/")
    assert r.status_code == 200
    html = r.text
    assert "/style.css" in html and "/app.js" in html
    # 新版落地页要有通往经典版的入口
    assert 'href="/workbench"' in html


def test_workbench_serves_the_classic_console(client):
    r = client.get("/workbench")
    assert r.status_code == 200
    html = r.text
    # 经典版的特征结构（侧栏身份 + 对话区）
    for marker in ('id="role"', 'id="patient-sel"', 'id="chat"', 'id="input"'):
        assert marker in html, marker
    # 经典版要能走回新版，否则用户进去就出不来
    assert 'href="/"' in html


def test_workbench_is_self_contained(client):
    """经典版恢复自单文件版本：不引外部 css/js，避免依赖新版资源被改坏。"""
    html = client.get("/workbench").text
    assert "<style>" in html and "<script>" in html
    assert '/app.js' not in html
    assert '/style.css' not in html


def test_both_versions_share_the_same_api(client):
    """两版调同一批接口：经典版出现的每个 /api/ 路径，新版前端代码里也有。"""
    import re

    pat = re.compile(r"/api/v[0-9]+/[a-z0-9\-/{}]*")
    classic_api = set(pat.findall(client.get("/workbench").text))
    new_frontend = client.get("/").text + client.get("/app.js").text
    assert classic_api, "经典版应当至少调用一个 API"
    for path in classic_api:
        assert path in new_frontend, path
    # 真的发一次请求，证明两版背后是同一个后端
    r = client.post("/api/v1/chat", json={"question": "阿司匹林怎么吃"},
                    headers={"Authorization": f"Bearer {_token()}"})
    assert r.status_code in (200, 503), r.text


def test_landing_does_not_advertise_unbuilt_imaging(client):
    """未完成的影像病灶分析不能作为卖点出现在落地页/定价里。"""
    html = client.get("/").text
    js = client.get("/app.js").text
    assert "病灶分析" not in html
    assert "即将上线" not in html
    assert "影像病灶分析" not in js
    assert "lesion analysis" not in js.lower()


def test_landing_prompt_binds_patient_id(client):
    """点击患者档案快捷问题时，前端应能从问题中的 P001 自动带上 patient_id。"""
    js = client.get("/app.js").text
    assert r"P\d{3}" in js
    assert "patientCtx = pid" in js


def test_workbench_html_is_not_served_as_a_duplicate_of_index(client):
    """`/workbench.html` 因 StaticFiles 也直接可访问，但内容必须是经典版。"""
    a = client.get("/workbench").text
    b = client.get("/workbench.html").text
    assert a == b
    assert a != client.get("/").text
