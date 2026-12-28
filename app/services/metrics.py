"""轻量运行指标：不存患者内容，只记聚合计数与耗时，用于产品自证与评审演示。

进程内统计（重启归零）：请求数、模型调用数、安全拦截数、红旗兜底数、
长期记忆命中数、降级数、平均/P95 响应耗时。无任何患者字段或问题文本。
"""
from __future__ import annotations

import threading
import time
from collections import deque

_LOCK = threading.Lock()
_LATENCIES: deque[float] = deque(maxlen=500)
_STARTED_AT = time.time()
_STATS = {
    "requests": 0,
    "model_calls": 0,
    "safety_interceptions": 0,
    "red_flag_guards": 0,
    "memory_hits": 0,
    "degraded": 0,
}


def record(*, latency_ms: float, model_calls: int = 0, safety: bool = False,
           red_flag: bool = False, memory: bool = False, degraded: bool = False) -> None:
    with _LOCK:
        _STATS["requests"] += 1
        _STATS["model_calls"] += int(model_calls)
        _STATS["safety_interceptions"] += int(bool(safety))
        _STATS["red_flag_guards"] += int(bool(red_flag))
        _STATS["memory_hits"] += int(bool(memory))
        _STATS["degraded"] += int(bool(degraded))
        _LATENCIES.append(max(0.0, float(latency_ms)))


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))
    return ordered[idx]


def snapshot() -> dict:
    with _LOCK:
        stats = dict(_STATS)
        latencies = list(_LATENCIES)
        started = _STARTED_AT
    n = stats["requests"]
    avg = round(sum(latencies) / len(latencies), 1) if latencies else 0.0
    return {
        **stats,
        "sample_size": len(latencies),
        "avg_latency_ms": avg,
        "p95_latency_ms": round(_p95(latencies), 1),
        "memory_hit_rate": round(stats["memory_hits"] / n, 3) if n else 0.0,
        "degraded_rate": round(stats["degraded"] / n, 3) if n else 0.0,
        "uptime_s": round(time.time() - started, 1),
        "note": "进程内聚合统计（重启归零），不含任何患者信息或问题文本。",
    }


def reset() -> None:
    """仅供测试使用。"""
    global _STARTED_AT
    with _LOCK:
        for key in _STATS:
            _STATS[key] = 0
        _LATENCIES.clear()
        _STARTED_AT = time.time()