"""PAR：目的驱动联想检索（Purpose-driven Associative Retrieval）。

Ariadne 的检索不是「取 top-k 片段」，而是在图上从种子出发、沿类型化关系有界扩展，
扩展时同时考虑三件事：

    1. 跳转轴权重  —— 这条关系值得不该走、朝哪个方向走（jump_axis.py）
    2. 目的收敛    —— 候选是否还在回答「用户这次想问什么」
    3. 寻峰终止    —— 每跳平均得分开始下滑就停，避免为凑数而越扩越远

本模块是可直接嵌入 LivingMemory 的独立实现：不依赖 networkx、不依赖 Ariadne 包，
只吃一个最小的图适配器，方便接到 `graph_nodes` / `graph_edges` 两张表上。

集成位置建议见同目录 INTEGRATION.md。
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Protocol, Sequence, Tuple

try:  # 包内相对导入；单独跑测试时退回绝对导入
    from .jump_axis import coerce_node_type, get_jump_weight
except ImportError:  # pragma: no cover
    from jump_axis import coerce_node_type, get_jump_weight

_YEAR_RE = re.compile(r"(?:19|20)\d{2}")


class GraphView(Protocol):
    """图视图协议。

    LivingMemory 侧用 SQLite 实现，测试用 NetworkX 或字典实现。
    节点属性约定：content(str) / node_type(str) / importance(float) / created_at(float)
    """

    def node(self, node_id: str) -> dict: ...

    def neighbors(self, node_id: str) -> Iterable[tuple]:
        """返回 (neighbor_id, relation_type, is_reverse[, edge_weight])。

        edge_weight 可选，给 graph_edges.weight × confidence 这类边自身强度用；
        省略时按 1.0 处理。
        """
        ...


@dataclass
class ParConfig:
    seed_k: int = 5
    max_hops: int = 5
    beam_width: int = 8
    distance_decay: float = 0.85
    jump_weight_coef: float = 0.5
    purpose_weight_coef: float = 0.5
    peak_tolerance: float = 0.75
    min_hop_mean: float = 0.12
    time_conflict_penalty: float = 0.5
    max_result_nodes: int = 24


@dataclass
class ParResult:
    nodes: List[dict] = field(default_factory=list)
    hops: List[dict] = field(default_factory=list)
    stopped_by: str = "max_hops"
    elapsed_ms: float = 0.0


def _cos(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 0 or nb <= 0:
        return 0.0
    return max(0.0, min(1.0, dot / (na * nb)))


def _token_overlap(a: str, b: str) -> float:
    """字符二元组重合度，中文不需要分词器。"""
    def grams(s: str) -> set:
        s = re.sub(r"\s+", "", s or "")
        return {s[i:i + 2] for i in range(len(s) - 1)} or ({s} if s else set())

    ga, gb = grams(a), grams(b)
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga)


def _years(text: str) -> set:
    return {int(y) for y in _YEAR_RE.findall(text or "")}


def _time_conflict(candidate_text: str, anchor_text: str, penalty: float) -> float:
    """候选与锚点都带明确年份且相差 >1 年时，视为可能跨时期叙事，降权。"""
    cy, ay = _years(candidate_text), _years(anchor_text)
    if not cy or not ay:
        return 1.0
    if min(abs(c - a) for c in cy for a in ay) > 1:
        return penalty
    return 1.0


def _iter_edges(graph: GraphView, node_id: str):
    """兼容 3 元组与 4 元组两种 neighbors 返回。"""
    for item in graph.neighbors(node_id):
        if len(item) >= 4:
            nb, rel, rev, w = item[0], item[1], item[2], item[3]
            yield nb, rel, rev, float(w)
        else:
            nb, rel, rev = item
            yield nb, rel, rev, 1.0


class ParRetriever:
    """目的驱动联想检索器。

    Args:
        graph: 图视图（见 GraphView）。
        embed: 文本 → 向量；为 None 时退化为字符二元组重合度，不依赖任何模型。
        config: 参数。
    """

    def __init__(
        self,
        graph: GraphView,
        embed: Callable[[str], Sequence[float]] | None = None,
        config: ParConfig | None = None,
    ) -> None:
        self.graph = graph
        self.embed = embed
        self.cfg = config or ParConfig()

    # ---- 目的打分 ----
    def purpose_score(self, query: str, text: str, query_vec=None) -> float:
        if self.embed is not None and query_vec is not None:
            vec = self.embed(text)
            return _cos(query_vec, vec)
        return _token_overlap(query, text)

    # ---- 主流程 ----
    def retrieve(self, query: str, seeds: Sequence[str]) -> ParResult:
        t0 = time.perf_counter()
        cfg = self.cfg
        query_vec = self.embed(query) if self.embed is not None else None

        visited: Dict[str, dict] = {}
        frontier: List[Tuple[str, float]] = []

        for sid in list(seeds)[: cfg.seed_k]:
            try:
                nd = self.graph.node(sid)
            except KeyError:
                continue
            score = 1.0
            visited[sid] = self._pack(sid, nd, score, hop=0, from_id=None, relation=None)
            frontier.append((sid, score))

        hops: List[dict] = []
        stopped_by = "max_hops"
        peak = 0.0

        for hop in range(1, cfg.max_hops + 1):
            if not frontier:
                stopped_by = "frontier_empty"
                break

            decay = cfg.distance_decay ** hop
            combined: Dict[str, dict] = {}

            for parent_id, parent_score in frontier:
                parent = self.graph.node(parent_id)
                parent_text = parent.get("content", "")
                for nb_id, relation, is_reverse, edge_w in _iter_edges(self.graph, parent_id):
                    if nb_id in visited:
                        continue
                    w_jump = get_jump_weight(parent.get("node_type"), relation, is_reverse)
                    if w_jump <= 0.0:
                        continue
                    try:
                        nb = self.graph.node(nb_id)
                    except KeyError:
                        continue
                    text = nb.get("content", "")
                    s_purpose = self.purpose_score(query, text, query_vec)
                    s_jump = parent_score * decay * w_jump * edge_w
                    raw = (
                        cfg.jump_weight_coef * s_jump
                        + cfg.purpose_weight_coef * s_purpose
                    )
                    raw *= _time_conflict(text, parent_text, cfg.time_conflict_penalty)

                    prev = combined.get(nb_id)
                    if prev is None or raw > prev["raw"]:
                        combined[nb_id] = {
                            "id": nb_id,
                            "raw": raw,
                            "jump": s_jump,
                            "purpose": s_purpose,
                            "from": parent_id,
                            "relation": relation,
                            "reverse": is_reverse,
                            "node": nb,
                        }

            if not combined:
                stopped_by = "no_candidates"
                break

            ranked = sorted(combined.values(), key=lambda x: x["raw"], reverse=True)
            hop_mean = sum(c["raw"] for c in ranked) / len(ranked)
            top = ranked[: cfg.beam_width]

            hops.append({
                "hop": hop,
                "candidates": len(ranked),
                "mean_score": round(hop_mean, 4),
                "top": [
                    {
                        "id": c["id"],
                        "score": round(c["raw"], 4),
                        "jump": round(c["jump"], 4),
                        "purpose": round(c["purpose"], 4),
                        "relation": str(c["relation"]),
                        "reverse": c["reverse"],
                    }
                    for c in top
                ],
            })

            for c in top:
                visited[c["id"]] = self._pack(
                    c["id"], c["node"], c["raw"], hop=hop,
                    from_id=c["from"], relation=c["relation"],
                )

            frontier = [(c["id"], c["raw"]) for c in top]

            # 寻峰：本跳均值低于峰值容忍区，或低于绝对下限，即停
            peak = max(peak, hop_mean)
            if hop_mean < peak * cfg.peak_tolerance or hop_mean < cfg.min_hop_mean:
                stopped_by = "peak" if hop_mean >= cfg.min_hop_mean else "floor"
                break

        nodes = sorted(visited.values(), key=lambda x: x["score"], reverse=True)
        return ParResult(
            nodes=nodes[: cfg.max_result_nodes],
            hops=hops,
            stopped_by=stopped_by,
            elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    @staticmethod
    def _pack(node_id, node, score, *, hop, from_id, relation) -> dict:
        return {
            "id": node_id,
            "content": node.get("content", ""),
            "node_type": str(coerce_node_type(node.get("node_type"))),
            "importance": float(node.get("importance", 0.5) or 0.5),
            "score": round(float(score), 4),
            "hop": hop,
            "from": from_id,
            "relation": str(relation) if relation is not None else None,
        }

    # ---- 路径回溯：给叙事合成用的因果链 ----
    _SEMANTIC_RELATIONS = frozenset(
        {"causal", "sequence", "temporal", "preference", "social", "attribute"}
    )

    @staticmethod
    def build_paths(result: ParResult, limit: int = 3) -> List[List[dict]]:
        """回溯出若干条联想链，优先「长且带语义关系」的路径。

        只按叶子得分排序会把「强但短」的边全排在前面（比如 person→preference），
        真正有叙述价值的因果链反而进不来，所以这里额外给语义边、链长加分，
        并对互为子集的链去重。
        """
        by_id = {n["id"]: n for n in result.nodes}
        leaves = [n for n in result.nodes if n["hop"] > 0]

        scored: List[tuple[float, List[dict]]] = []
        for leaf in leaves:
            chain, cur, guard = [], leaf, 0
            while cur is not None and guard < 16:
                chain.append(cur)
                pid = cur.get("from")
                cur = by_id.get(pid) if pid else None
                guard += 1
            chain.reverse()
            if len(chain) < 2:
                continue
            semantic = sum(
                1 for step in chain if str(step.get("relation")) in ParRetriever._SEMANTIC_RELATIONS
            )
            quality = sum(step.get("score", 0.0) for step in chain) + 0.25 * semantic + 0.1 * len(chain)
            scored.append((quality, chain))

        scored.sort(key=lambda x: x[0], reverse=True)
        paths: List[List[dict]] = []
        seen: List[set] = []
        for _, chain in scored:
            ids = {s["id"] for s in chain}
            if any(ids <= s or s <= ids for s in seen):
                continue
            seen.append(ids)
            paths.append(chain)
            if len(paths) >= limit:
                break
        return paths


class DictGraph:
    """测试/离线用的最小图实现。"""

    def __init__(self) -> None:
        self._nodes: Dict[str, dict] = {}
        self._out: Dict[str, List[Tuple[str, str]]] = {}
        self._in: Dict[str, List[Tuple[str, str]]] = {}

    def add_node(self, node_id: str, content: str, node_type: str = "unknown", importance: float = 0.5):
        self._nodes[node_id] = {
            "content": content,
            "node_type": node_type,
            "importance": importance,
            "created_at": time.time(),
        }
        self._out.setdefault(node_id, [])
        self._in.setdefault(node_id, [])
        return self

    def add_edge(self, src: str, dst: str, relation: str):
        self._out.setdefault(src, []).append((dst, relation))
        self._in.setdefault(dst, []).append((src, relation))
        return self

    def node(self, node_id: str) -> dict:
        return self._nodes[node_id]

    def neighbors(self, node_id: str) -> Iterable[Tuple[str, str, bool]]:
        for dst, rel in self._out.get(node_id, []):
            yield dst, rel, False
        for src, rel in self._in.get(node_id, []):
            yield src, rel, True
