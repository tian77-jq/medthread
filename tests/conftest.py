"""测试默认离线：不让单元测试打到真实模型。

需要模型的用例自己 monkeypatch.delenv("MEDAGENT_LLM_OFF") 并替换 llm.chat；
真实联网的冒烟验证单独跑脚本，不进 pytest。
"""
import pytest


@pytest.fixture(autouse=True)
def _offline_llm(monkeypatch):
    monkeypatch.setenv("MEDAGENT_LLM_OFF", "1")
