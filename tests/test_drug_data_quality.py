"""药典数据质量守卫：锁住「同一事实不说两遍」与「每条都能自解释」。

背景（2026-11-30 实测发现）：
- 76 对药里有 32 对被两侧药典各记一遍，展示成「共 2 条」同一件事，计数虚高
- 其中 4 条 effect 写着「同上」「同上，且高钾风险」，脱离上文完全读不懂

这两类都不是排版问题，是会直接误导患者的缺陷。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.services.medication import (
    LEVEL_LABELS,
    DrugDataError,
    DrugRepository,
    reset_repository,
)

DATA = Path(__file__).resolve().parent.parent / "app" / "data" / "drugs.json"


@pytest.fixture(scope="module")
def repo():
    reset_repository()
    yield DrugRepository(str(DATA))
    reset_repository()


@pytest.fixture(scope="module")
def raw():
    return json.loads(DATA.read_text(encoding="utf-8"))


def test_no_dangling_reference_text(raw):
    """禁止「同上」这类依赖上文的表述——单条展示时必须能独立读懂。"""
    offenders = [
        f"{d['name']} → {i['drug']}: {i['effect']}"
        for d in raw["drugs"]
        for i in d.get("interactions") or []
        if "同上" in i.get("effect", "")
    ]
    assert not offenders, "存在脱离上下文就读不懂的条目：\n" + "\n".join(offenders)


def test_every_effect_is_self_explanatory(raw):
    """描述至少 6 个字，且不是「影响有限」这种没有结论的空话。"""
    offenders = []
    for d in raw["drugs"]:
        for i in d.get("interactions") or []:
            ef = (i.get("effect") or "").strip()
            if len(ef) < 6 or ef in {"影响有限", "无", "见说明书"}:
                offenders.append(f"{d['name']} → {i['drug']}: 「{ef}」")
    assert not offenders, "描述过短或为空话：\n" + "\n".join(offenders)


def test_all_levels_are_known(raw):
    known = set(LEVEL_LABELS)
    bad = [
        f"{d['name']} → {i['drug']}: {i['level']}"
        for d in raw["drugs"]
        for i in d.get("interactions") or []
        if i.get("level") not in known
    ]
    assert not bad, "未知级别：\n" + "\n".join(bad)


def test_pair_returns_one_fact_per_level(repo, raw):
    """核心回归：两侧各记一遍的药对，只能展示一次。"""
    # 找出所有双向重复的药对
    canon = {}
    for d in raw["drugs"]:
        canon[d["name"].casefold()] = d["name"]
        for al in d.get("aliases") or []:
            canon[al.casefold()] = d["name"]

    pairs = set()
    for d in raw["drugs"]:
        for i in d.get("interactions") or []:
            other = canon.get((i.get("drug") or "").casefold())
            if other:
                pairs.add(tuple(sorted([d["name"], other])))

    for a, b in sorted(pairs):
        hits = repo.interactions_between(a, b)
        levels = [h.level for h in hits]
        assert len(levels) == len(set(levels)), (
            f"{a} × {b} 同一级别出现多条：{[h.to_text() for h in hits]}"
        )


def test_hits_are_ordered_by_severity(repo):
    hits = repo.interactions_between("阿司匹林", "华法林")
    assert hits, "这对药应当有记录"
    order = [_LEVEL_ORDER[h.level] for h in hits]
    assert order == sorted(order), f"未按严重度排序：{[h.level for h in hits]}"


def test_known_case_has_exactly_one_major(repo):
    """用户实际问过的例子：阿司匹林 × 华法林，只应有一条「严重」。"""
    hits = repo.interactions_between("阿司匹林", "华法林")
    majors = [h for h in hits if h.level == "major"]
    assert len(majors) == 1, [h.to_text() for h in hits]
    # 归并后保留信息最全的那条
    assert "抗血小板" in majors[0].effect, majors[0].effect


def test_alias_input_still_works(repo):
    """归并后不能把别名解析弄坏：阿司匹林肠溶片 × 华法林 应等价。"""
    a = repo.interactions_between("阿司匹林肠溶片", "华法林")
    b = repo.interactions_between("阿司匹林", "华法林")
    assert [h.to_dict() for h in a] == [h.to_dict() for h in b]


_LEVEL_ORDER = {"major": 0, "moderate": 1, "minor": 2}
