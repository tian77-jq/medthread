"""模型接入层（唯一出网口，统一收敛在这里）。

默认走阿里云百炼的 **通义千问 OpenAI 兼容接口**（``qwen-flash``，便宜、快），
也兼容 DeepSeek / 医院私有化部署（任何 OpenAI 兼容 chat/completions 均可）。

为什么单独一层
--------------
本地部署的软件要能换模型：今天 Qwen，明天 DeepSeek，后天医院私有化模型。
如果把 HTTP 调用散落在业务代码里，换一次要改十几处。因此所有模型调用只走
``chat()`` 一个函数，业务层只依赖它的签名。

安全与诚实
----------
- **key 永不落日志、永不进返回值**：只在进程内存里传给请求头。
- **失败透传真实原因**：HTTP 状态码、超时、DNS 失败分别归类，绝不把
  "402 欠费"说成"解析失败"，也绝不返回编造的回答。
- **不自动重试**：重试会把欠费/鉴权错误拖成超时，让人误判成网络问题。

配置（环境变量，均可缺省）：
- ``MEDAGENT_LLM_KEY``       API key；缺省时按服务商读 ``DASHSCOPE_API_KEY``（千问）
  / ``DEEPSEEK_API_KEY`` / Windows 凭据 ``FinancialAgent/DeepSeek``
- ``MEDAGENT_LLM_BASE``      默认百炼兼容接口 ``https://dashscope.aliyuncs.com/compatible-mode/v1``
  （切 DeepSeek 时设为 ``https://api.deepseek.com``）
- ``MEDAGENT_LLM_MODEL``     默认 ``qwen-flash``（切 DeepSeek 时为 ``deepseek-chat``）
- ``MEDAGENT_LLM_TIMEOUT``   默认 25 秒
- ``MEDAGENT_LLM_OFF=1``     强制关闭模型（离线/测试用），调用即抛 LLMUnavailable
"""
from __future__ import annotations

import json
import os
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

_DEFAULT_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"
_DEFAULT_MODEL = "qwen-flash"
_DEEPSEEK_BASE = "https://api.deepseek.com"
_DEEPSEEK_MODEL = "deepseek-chat"
_WINDOWS_CRED_TARGET = "FinancialAgent/DeepSeek"


class LLMUnavailable(RuntimeError):
    """模型不可用。``reason`` 为机器可读错误码，``status`` 为 HTTP 状态（若有）。"""

    def __init__(self, reason: str, *, status: int | None = None, detail: str = "") -> None:
        super().__init__(detail or reason)
        self.reason = reason
        self.status = status
        self.detail = detail


@dataclass(frozen=True)
class LLMReply:
    text: str
    model: str
    latency_ms: int
    usage: dict


# --------------------------------------------------------------------------
# 凭据
# --------------------------------------------------------------------------
def _read_windows_credential(target: str) -> str:
    """从 Windows 凭据管理器读取（只读、不枚举、不外泄）。非 Windows 返回空串。"""
    if os.name != "nt":
        return ""
    try:
        import ctypes
        from ctypes import wintypes
    except Exception:  # pragma: no cover - 理论不可达
        return ""

    class _Credential(ctypes.Structure):
        _fields_ = [
            ("Flags", wintypes.DWORD),
            ("Type", wintypes.DWORD),
            ("TargetName", wintypes.LPWSTR),
            ("Comment", wintypes.LPWSTR),
            ("LastWritten", wintypes.FILETIME),
            ("CredentialBlobSize", wintypes.DWORD),
            ("CredentialBlob", ctypes.c_void_p),
            ("Persist", wintypes.DWORD),
            ("AttributeCount", wintypes.DWORD),
            ("Attributes", ctypes.c_void_p),
            ("TargetAlias", wintypes.LPWSTR),
            ("UserName", wintypes.LPWSTR),
        ]

    api = ctypes.WinDLL("Advapi32.dll", use_last_error=True)
    api.CredReadW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p)
    ]
    api.CredReadW.restype = wintypes.BOOL
    api.CredFree.argtypes = [ctypes.c_void_p]
    api.CredFree.restype = None

    pointer = ctypes.c_void_p()
    # CRED_TYPE_GENERIC = 1
    if not api.CredReadW(target, 1, 0, ctypes.byref(pointer)):
        return ""
    blob_addr, size = 0, 0
    try:
        item = ctypes.cast(pointer, ctypes.POINTER(_Credential)).contents
        blob_addr, size = item.CredentialBlob, int(item.CredentialBlobSize)
        if item.Type != 1 or not blob_addr or not (0 < size <= 2560) or size % 2:
            return ""
        value = ctypes.wstring_at(blob_addr, size // 2).rstrip("\x00")
        return value
    finally:
        if blob_addr and 0 < size <= 2560:
            ctypes.memset(blob_addr, 0, size)   # 用完即抹，减少内存残留
        api.CredFree(pointer)


def _base() -> str:
    """当前服务商地址（未配置时跟随默认服务商）。"""
    base = (os.environ.get("MEDAGENT_LLM_BASE") or "").strip()
    if base:
        return base
    # 只换了 key（或只设了 DeepSeek 的 key）时给出合理默认
    if (os.environ.get("MEDAGENT_LLM_KEY") or "").strip():
        return _DEFAULT_BASE
    if not (os.environ.get("DASHSCOPE_API_KEY") or "").strip() and (
        (os.environ.get("DEEPSEEK_API_KEY") or "").strip()
        or _read_windows_credential(_WINDOWS_CRED_TARGET).strip()
    ):
        return _DEEPSEEK_BASE
    return _DEFAULT_BASE


def current_provider() -> str:
    base = _base().casefold()
    if "dashscope" in base or "aliyuncs" in base:
        return "qwen"
    if "deepseek" in base:
        return "deepseek"
    return "openai-compatible"


def current_model() -> str:
    m = (os.environ.get("MEDAGENT_LLM_MODEL") or "").strip()
    if m:
        return m
    return _DEEPSEEK_MODEL if current_provider() == "deepseek" else _DEFAULT_MODEL


def _api_key() -> str:
    key = (os.environ.get("MEDAGENT_LLM_KEY") or "").strip()
    if key:
        return key
    provider = current_provider()
    if provider == "qwen":
        key = (os.environ.get("DASHSCOPE_API_KEY") or "").strip()
        if key:
            return key
    if provider == "deepseek":
        key = (os.environ.get("DEEPSEEK_API_KEY") or "").strip()
        if key:
            return key
    return _read_windows_credential(_WINDOWS_CRED_TARGET).strip()


def is_configured() -> bool:
    """模型是否可用（不发起网络请求）。供 /health 与前端提示用。"""
    if os.environ.get("MEDAGENT_LLM_OFF") == "1":
        return False
    return bool(_api_key())


# --------------------------------------------------------------------------
# 调用
# --------------------------------------------------------------------------
def _endpoint() -> str:
    base = _base().rstrip("/")
    return f"{base}/chat/completions"


def _timeout() -> float:
    try:
        return float(os.environ.get("MEDAGENT_LLM_TIMEOUT") or 25)
    except ValueError:
        return 25.0


def chat(
    messages: list[dict],
    *,
    temperature: float = 0.0,
    max_tokens: int = 800,
    json_mode: bool = False,
) -> LLMReply:
    """调用模型并返回回复。

    失败一律抛 ``LLMUnavailable``，``reason`` 取值：
    ``llm_disabled`` / ``credential_missing`` / ``timeout`` / ``network`` /
    ``http_4xx`` / ``http_5xx`` / ``bad_response`` / ``empty_output``。
    """
    if os.environ.get("MEDAGENT_LLM_OFF") == "1":
        raise LLMUnavailable("llm_disabled", detail="已通过 MEDAGENT_LLM_OFF=1 关闭模型")

    key = _api_key()
    if not key:
        raise LLMUnavailable(
            "credential_missing",
            detail="未找到模型 API key（环境变量 MEDAGENT_LLM_KEY 或 Windows 凭据 "
                   f"{_WINDOWS_CRED_TARGET}）",
        )

    model = current_model()
    payload: dict = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        _endpoint(),
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
            "Accept": "application/json",
        },
    )

    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=_timeout()) as resp:
            raw = resp.read(_MAX_BYTES)
    except urllib.error.HTTPError as e:
        # 只读少量响应体用于诊断，且不含 key
        snippet = ""
        try:
            snippet = e.read(400).decode("utf-8", "replace")
        except Exception:
            pass
        status = int(e.code)
        reason = "http_4xx" if 400 <= status < 500 else "http_5xx"
        raise LLMUnavailable(reason, status=status, detail=_short(snippet, status)) from e
    except (TimeoutError, socket.timeout) as e:
        raise LLMUnavailable("timeout", detail=f"模型请求超时（{_timeout():.0f}s）") from e
    except urllib.error.URLError as e:
        raise LLMUnavailable("network", detail=f"网络不可达：{e.reason}") from e
    except OSError as e:
        raise LLMUnavailable("network", detail=f"网络错误：{e}") from e

    latency_ms = int((time.perf_counter() - started) * 1000)

    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise LLMUnavailable("bad_response", detail="模型返回不是合法 JSON") from e

    try:
        choice = doc["choices"][0]
        content = (choice["message"]["content"] or "").strip()
    except (KeyError, IndexError, TypeError) as e:
        raise LLMUnavailable("bad_response", detail="模型返回缺少 choices[0].message.content") from e

    if not content:
        # 区分"没拿到输出"与"拿到了解析不出"：这里属于前者
        finish = ""
        try:
            finish = choice.get("finish_reason") or ""
        except AttributeError:
            pass
        raise LLMUnavailable("empty_output", detail=f"模型返回空内容（finish_reason={finish or 'unknown'}）")

    usage = doc.get("usage") if isinstance(doc.get("usage"), dict) else {}
    return LLMReply(text=content, model=doc.get("model") or model, latency_ms=latency_ms, usage=usage)


_MAX_BYTES = 1024 * 512   # 512KB 上限，防止异常响应耗尽内存


def _short(text: str, status: int) -> str:
    text = (text or "").strip().replace("\n", " ")
    if not text:
        return f"HTTP {status}"
    return f"HTTP {status}: {text[:200]}"
