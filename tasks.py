"""跨平台工程任务入口（机器无 make，用 Python 脚本替代 Makefile）。

用法：
  py -3.12 tasks.py install   # 安装依赖
  py -3.12 tasks.py test      # 跑测试
  py -3.12 tasks.py run       # 启动服务（127.0.0.1:8100）
  py -3.12 tasks.py lint      # ruff 静态检查
  py -3.12 tasks.py doctor    # 环境自检
"""
from __future__ import annotations

import subprocess
import sys


def _sh(cmd: list[str]) -> int:
    print("+", " ".join(cmd))
    return subprocess.run(cmd).returncode


def install() -> int:
    return _sh([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


def test() -> int:
    return _sh([sys.executable, "-m", "pytest", "tests/", "-q"])


def run() -> int:
    return _sh([sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8100"])


def lint() -> int:
    try:
        import ruff  # noqa: F401
    except ImportError:
        print("ruff 未安装，跳过。可执行: pip install ruff")
        return 0
    return _sh([sys.executable, "-m", "ruff", "check", "app", "tests", "--no-cache"])


def doctor() -> int:
    import importlib
    import sys as _sys
    print("python:", _sys.version.split()[0])
    for mod in ["fastapi", "uvicorn", "pydantic", "pytest"]:
        try:
            m = importlib.import_module(mod)
            print(f"{mod}: {getattr(m, '__version__', 'ok')}")
        except ImportError:
            print(f"{mod}: 缺失")
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "doctor"
    fn = {"install": install, "test": test, "run": run, "lint": lint, "doctor": doctor}.get(cmd)
    if fn is None:
        print("未知任务。可用: install/test/run/lint/doctor")
        sys.exit(2)
    sys.exit(fn())
