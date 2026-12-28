"""用药查询服务（结构化药典库 + 确定性检索）。

数据与代码分离：药典内容存放在 ``app/data/drugs.json``，本模块只负责
加载、索引与查询。这样替换为医院 HIS 药典时只需换数据文件，不动业务代码。

设计原则（与医疗红线一致）：
- **有据可查**：未收录的药一律显式报错，绝不静默返回空，
  避免把"查不到"误导成"没有相互作用"。
- **数据结构化**：相互作用不是一段字符串，而是 ``drug/level/effect``
  三要素，便于按级别过滤与前端分级展示。
- **失败显式**：数据文件缺失或格式错误抛 ``DrugDataError``，
  由 API 层转成 503，而不是拿空表假装正常。

生产替换路径：把 ``drugs.json`` 换成经执业药师复核的药典导出文件，
或实现同签名的 ``DrugRepository``（HIS / 商用药典 API）。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

_DEFAULT_DATA = Path(__file__).resolve().parent.parent / "data" / "drugs.json"

#: 相互作用级别 -> 中文说明（与 drugs.json 的 interaction_levels 保持一致）
LEVEL_LABELS = {
    "major": "严重",
    "moderate": "中等",
    "minor": "轻微",
}

#: 展示排序用：严重在前
_LEVEL_ORDER = {"major": 0, "moderate": 1, "minor": 2}

#: 查询时允许剥离的剂型后缀（"阿司匹林肠溶片" -> "阿司匹林"）
_DOSAGE_SUFFIXES = (
    "肠溶片", "缓释片", "控释片", "分散片", "咀嚼片", "泡腾片", "片",
    "胶囊", "软胶囊", "颗粒", "口服液", "注射液", "注射剂", "滴丸", "喷雾剂",
)


class MedicationNotFound(KeyError):
    """药典中无该药名。"""


class DrugDataError(RuntimeError):
    """药典数据加载失败（文件缺失 / JSON 非法 / 结构不符）。"""


@dataclass(frozen=True)
class Interaction:
    """一条结构化的药物相互作用。"""

    drug: str
    level: str          # major / moderate / minor
    effect: str

    def to_text(self) -> str:
        label = LEVEL_LABELS.get(self.level, self.level)
        return f"与{self.drug}合用（{label}）：{self.effect}"

    def to_dict(self) -> dict:
        return {"drug": self.drug, "level": self.level, "effect": self.effect}


@dataclass(frozen=True)
class Medication:
    name: str
    aliases: list[str] = field(default_factory=list)
    category: str = ""
    usage: str = ""
    contraindications: list[str] = field(default_factory=list)
    interactions: list[Interaction] = field(default_factory=list)
    side_effects: list[str] = field(default_factory=list)
    source: str = ""
    review_status: str = ""

    def to_dict(self) -> dict:
        """对外字典。``interactions`` 保持字符串列表以兼容既有接口，
        另附 ``interaction_details`` 提供结构化版本。"""
        return {
            "name": self.name,
            "aliases": list(self.aliases),
            "category": self.category,
            "usage": self.usage,
            "contraindications": list(self.contraindications),
            "interactions": [i.to_text() for i in self.interactions],
            "interaction_details": [i.to_dict() for i in self.interactions],
            "side_effects": list(self.side_effects),
            "source": self.source,
            "review_status": self.review_status,
        }


# --------------------------------------------------------------------------
# 加载与索引
# --------------------------------------------------------------------------
class DrugRepository:
    """一次性加载药典并建立索引；线程安全（只读，加载后可并发查询）。"""

    def __init__(self, data_path: str | os.PathLike | None = None) -> None:
        self._path = Path(data_path or os.environ.get("MEDAGENT_DRUG_DATA") or _DEFAULT_DATA)
        self._by_name: dict[str, Medication] = {}
        self._alias: dict[str, str] = {}       # 别名/规范化名 -> 主名
        self._meta: dict = {}
        self._load()

    # -- 加载 ------------------------------------------------------------
    def _load(self) -> None:
        try:
            raw = self._path.read_text(encoding="utf-8")
        except FileNotFoundError as e:
            raise DrugDataError(f"药典数据文件不存在：{self._path}") from e
        except OSError as e:
            raise DrugDataError(f"药典数据文件不可读：{self._path}（{e}）") from e

        try:
            doc = json.loads(raw)
        except json.JSONDecodeError as e:
            raise DrugDataError(f"药典数据不是合法 JSON：{self._path} 第 {e.lineno} 行") from e

        if not isinstance(doc, dict) or not isinstance(doc.get("drugs"), list):
            raise DrugDataError("药典数据结构不符：缺少 drugs 数组")
        if not doc["drugs"]:
            raise DrugDataError("药典数据为空：drugs 数组长度为 0")

        self._meta = doc.get("_meta") or {}
        for item in doc["drugs"]:
            med = self._build(item)
            key = med.name.casefold()
            if key in self._by_name:
                raise DrugDataError(f"药典存在重复药名：{med.name}")
            self._by_name[key] = med
            for name in [med.name, *med.aliases]:
                self._alias[name.casefold()] = med.name

    @staticmethod
    def _build(item: dict) -> Medication:
        if not isinstance(item, dict) or not str(item.get("name") or "").strip():
            raise DrugDataError("药典条目缺少 name 字段")
        raw_inter = item.get("interactions") or []
        if not isinstance(raw_inter, list):
            raise DrugDataError(f"{item.get('name')} 的 interactions 必须是数组")
        interactions: list[Interaction] = []
        for it in raw_inter:
            if isinstance(it, str):
                # 兼容纯文本写法：无级别信息，按 moderate 记并保留原文
                interactions.append(Interaction(drug="", level="moderate", effect=it))
                continue
            if not isinstance(it, dict) or not it.get("drug"):
                raise DrugDataError(f"{item.get('name')} 含格式错误的相互作用条目")
            level = str(it.get("level") or "moderate").lower()
            if level not in LEVEL_LABELS:
                raise DrugDataError(f"{item.get('name')} 的相互作用级别非法：{level}")
            interactions.append(
                Interaction(drug=str(it["drug"]), level=level, effect=str(it.get("effect") or ""))
            )
        return Medication(
            name=str(item["name"]).strip(),
            aliases=[str(a) for a in (item.get("aliases") or [])],
            category=str(item.get("category") or ""),
            usage=str(item.get("usage") or ""),
            contraindications=[str(x) for x in (item.get("contraindications") or [])],
            interactions=interactions,
            side_effects=[str(x) for x in (item.get("side_effects") or [])],
            source=str(item.get("source") or ""),
            review_status=str(item.get("review_status") or ""),
        )

    # -- 查询 ------------------------------------------------------------
    @property
    def meta(self) -> dict:
        return dict(self._meta)

    def __len__(self) -> int:
        return len(self._by_name)

    def names(self) -> list[str]:
        """返回主名列表（按中文排序稳定输出）。"""
        return sorted((m.name for m in self._by_name.values()), key=lambda s: s)

    def _resolve(self, name: str) -> Medication | None:
        key = (name or "").strip().casefold()
        if not key:
            return None
        med = self._by_name.get(key)
        if med:
            return med
        main = self._alias.get(key)
        if main:
            return self._by_name.get(main.casefold())
        # 剥离剂型后缀再试一次（"阿司匹林肠溶片" -> "阿司匹林"）
        for suffix in _DOSAGE_SUFFIXES:
            if key.endswith(suffix.casefold()) and len(key) > len(suffix):
                stem = key[: -len(suffix)]
                main = self._alias.get(stem)
                if main:
                    return self._by_name.get(main.casefold())
                med = self._by_name.get(stem)
                if med:
                    return med
        return None

    def get(self, name: str) -> Medication:
        med = self._resolve(name)
        if med is None:
            raise MedicationNotFound(f"药典中未收录：{(name or '').strip()}")
        return med

    def interactions_between(self, a: str, b: str) -> list[Interaction]:
        """双向查找 a、b 之间的相互作用，并归并成「一对药一条事实」。

        为什么必须归并：药典两侧常各自登记同一条相互作用（阿司匹林里写
        「与华法林」，华法林里也写「与阿司匹林」），措辞略有差异。若按
        ``(对方药, 描述)`` 去重，因文本不同而失效，用户会看到「共 2 条」
        却说同一件事——计数虚高、信息注水。

        归并口径：同一级别只保留信息最全（描述最长）的一条；不同级别
        各自保留（同一对药可能同时有严重与轻微两条不同机制的记录）。
        这是启发式，长期正解是数据侧单向登记，已在 CHANGELOG 记为待办。
        """
        med_a = self.get(a)
        med_b = self.get(b)
        b_keys = {med_b.name.casefold(), *(x.casefold() for x in med_b.aliases)}
        a_keys = {med_a.name.casefold(), *(x.casefold() for x in med_a.aliases)}

        best: dict[str, Interaction] = {}
        for inter in med_a.interactions:
            if not inter.drug or inter.drug.casefold() not in b_keys:
                continue
            prev = best.get(inter.level)
            if prev is None or len(inter.effect) > len(prev.effect):
                # 统一用对方药的主名，避免「阿司匹林肠溶片」这类别名外泄
                best[inter.level] = Interaction(
                    drug=med_b.name, level=inter.level, effect=inter.effect
                )
        for inter in med_b.interactions:
            if not inter.drug or inter.drug.casefold() not in a_keys:
                continue
            prev = best.get(inter.level)
            if prev is None or len(inter.effect) > len(prev.effect):
                best[inter.level] = Interaction(
                    drug=med_a.name, level=inter.level, effect=inter.effect
                )
        return [best[k] for k in sorted(best, key=lambda lv: _LEVEL_ORDER.get(lv, 9))]


# --------------------------------------------------------------------------
# 模块级单例（惰性加载；失败抛出 DrugDataError 由上层转 503）
# --------------------------------------------------------------------------
_repo: DrugRepository | None = None


def get_repository() -> DrugRepository:
    """返回药典仓库单例；首次调用时加载，失败抛 DrugDataError。"""
    global _repo
    if _repo is None:
        _repo = DrugRepository()
    return _repo


def reset_repository(data_path: str | os.PathLike | None = None) -> None:
    """测试用：重建单例（可指定数据文件路径）。"""
    global _repo
    _repo = DrugRepository(data_path) if data_path is not None else None


# --------------------------------------------------------------------------
# 对外查询函数（签名与一期保持一致）
# --------------------------------------------------------------------------
def query_medication(name: str) -> dict:
    """按药名/别名精确查询；未命中抛 MedicationNotFound。"""
    return get_repository().get(name).to_dict()


def list_medications() -> list[str]:
    return get_repository().names()


def check_interaction(name_a: str, name_b: str) -> dict:
    """查两药相互作用。任一方未收录即抛 MedicationNotFound。

    返回 ``interactions``（可读文本列表）与 ``details``（结构化），
    并用 ``max_level`` 给出最高风险级别，便于调用方决定是否强提示。
    """
    repo = get_repository()
    a = repo.get(name_a)
    b = repo.get(name_b)
    hits = repo.interactions_between(name_a, name_b)
    order = {"major": 3, "moderate": 2, "minor": 1}
    max_level = max((h.level for h in hits), key=lambda x: order.get(x, 0), default="none")
    return {
        "pair": (a.name, b.name),
        "interactions": [h.to_text() for h in hits],
        "details": [h.to_dict() for h in hits],
        "max_level": max_level,
        "sources": [
            {"drug": a.name, "source": a.source, "review_status": a.review_status},
            {"drug": b.name, "source": b.source, "review_status": b.review_status},
        ],
    }


def drug_meta() -> dict:
    """药典元信息（版本、来源、复核状态、声明），供 /health 与前端展示。"""
    repo = get_repository()
    return {"count": len(repo), **repo.meta}
