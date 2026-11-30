"""PAR 联想补充：把多跳联想结果并回 LivingMemory 的召回列表。

设计约束：
- 只读打开 LivingMemory 的 SQLite，不写库、不迁移、不改现有索引；
- 只做「补充」：已召回的文档不重复出现，补充项得分压在原结果之后；
- 失败不抛：调用方用 try/except 包住，任何异常都退化成「没有补充」。
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from typing import List, Sequence

try:  # 包内相对导入；单独 import 时退回绝对导入
    from .par_retriever import ParConfig, ParRetriever
except ImportError:  # pragma: no cover
    from par_retriever import ParConfig, ParRetriever

MAX_SEED_DOCS = 3
MAX_SEED_NODES = 2
ENTRY_CHAR_LIMIT = 240


@dataclass
class ParAugmentResult:
    """一次联想补充的结果，同时承载「为什么没补」的诊断信息。"""

    added: int = 0
    reason: str = ""
    hops: List[int] = field(default_factory=list)


class SqliteGraphView:
    """LivingMemory 图谱的只读视图，满足 ParRetriever 的 GraphView 协议。"""

    def __init__(
        self,
        db_path: str,
        timeout: float = 3.0,
        allowed_scopes: Sequence[str] | None = None,
    ) -> None:
        self.conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=timeout)
        self.conn.row_factory = sqlite3.Row
        self._nodes: dict[str, dict] = {}
        self._edges: dict[str, list] = {}
        self._scopes: dict[int, set[str]] = {}
        self.allowed_scopes = {str(s) for s in (allowed_scopes or []) if s}

    def close(self) -> None:
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @staticmethod
    def _as_int(value) -> int | None:
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    def node(self, node_id: str) -> dict:
        key = str(node_id)
        if key in self._nodes:
            return self._nodes[key]
        nid = self._as_int(node_id)
        if nid is None:
            raise KeyError(node_id)
        row = self.conn.execute(
            "SELECT node_type, canonical_value FROM graph_nodes WHERE id = ?", (nid,)
        ).fetchone()
        if row is None:
            raise KeyError(node_id)
        data = {
            "content": self._entry_text(nid) or row["canonical_value"],
            "node_type": row["node_type"],
            "importance": 0.5,
            "created_at": 0.0,
        }
        self._nodes[key] = data
        return data

    def _entry_text(self, nid: int) -> str:
        row = self.conn.execute(
            "SELECT ge.content FROM graph_entries ge "
            "JOIN graph_entry_nodes gen ON gen.entry_id = ge.id "
            "WHERE gen.node_id = ? ORDER BY ge.id DESC LIMIT 1",
            (nid,),
        ).fetchone()
        return str(row["content"])[:ENTRY_CHAR_LIMIT] if row and row["content"] else ""

    def neighbors(self, node_id: str):
        key = str(node_id)
        if key in self._edges:
            return self._edges[key]
        nid = self._as_int(node_id)
        if nid is None:
            return []
        out: List[tuple] = []
        for sql, reverse in (
            ("SELECT target_node_id AS nb, relation_type, weight, confidence "
             "FROM graph_edges WHERE source_node_id = ? AND status = 'active'", False),
            ("SELECT source_node_id AS nb, relation_type, weight, confidence "
             "FROM graph_edges WHERE target_node_id = ? AND status = 'active'", True),
        ):
            for r in self.conn.execute(sql, (nid,)).fetchall():
                if not self._scope_ok(str(r["nb"])):
                    continue
                strength = max(0.0, min(1.0, float(r["weight"]) * float(r["confidence"])))
                out.append((str(r["nb"]), r["relation_type"], reverse, strength))
        self._edges[key] = out
        return out

    def node_scopes(self, node_id: str) -> set[str]:
        """节点挂在哪些会话上。person 这类全局实体可能横跨多个群。"""
        nid = self._as_int(node_id)
        if nid is None:
            return set()
        cached = self._scopes.get(nid)
        if cached is not None:
            return cached
        rows = self.conn.execute(
            "SELECT DISTINCT ge.session_id AS sid FROM graph_entries ge "
            "JOIN graph_entry_nodes gen ON gen.entry_id = ge.id "
            "WHERE gen.node_id = ? AND ge.session_id IS NOT NULL",
            (nid,),
        ).fetchall()
        scopes = {str(r["sid"]) for r in rows if r["sid"]}
        self._scopes[nid] = scopes
        return scopes

    def _scope_ok(self, node_id: str) -> bool:
        """没有限制时放行；有限制时要求节点至少挂在一个允许的会话上。

        放在扩展阶段而不是事后过滤，是因为跨群候选会先占满 beam 名额，
        把真正同会话的候选挤掉——事后过滤等于白扩。
        """
        if not self.allowed_scopes:
            return True
        scopes = self.node_scopes(node_id)
        return bool(scopes & self.allowed_scopes)

    def seed_nodes_for_docs(self, doc_ids: Sequence[int], limit: int = MAX_SEED_NODES) -> List[str]:
        """选种子节点：优先取 fact，避开 person/topic 这类 hub。

        person 节点动辄挂着几十条边。一旦它进种子就被标成 visited，
        后续 hop 再想「经由它扩到别的记忆」时全部被过滤，多跳退化成单跳。
        """
        ids = [self._as_int(d) for d in doc_ids]
        ids = [d for d in ids if d is not None]
        if not ids:
            return []
        marks = ",".join("?" * len(ids))
        for node_type in ("fact", None):
            where = f" AND gn.node_type = ?" if node_type else ""
            params: list = [*ids]
            if node_type:
                params.append(node_type)
            params.append(limit)
            rows = self.conn.execute(
                f"SELECT DISTINCT gn.id AS nid FROM graph_entries ge "
                f"JOIN graph_entry_nodes gen ON gen.entry_id = ge.id "
                f"JOIN graph_nodes gn ON gn.id = gen.node_id "
                f"WHERE ge.source_memory_id IN ({marks}){where} LIMIT ?",
                params,
            ).fetchall()
            if rows:
                return [str(r["nid"]) for r in rows]
        return []

    def memories_for_node(self, node_id: str, limit: int = 2) -> List[int]:
        nid = self._as_int(node_id)
        if nid is None:
            return []
        rows = self.conn.execute(
            "SELECT DISTINCT ge.source_memory_id AS mid FROM graph_entry_nodes gen "
            "JOIN graph_entries ge ON ge.id = gen.entry_id "
            "WHERE gen.node_id = ? ORDER BY ge.id DESC LIMIT ?",
            (nid, limit),
        ).fetchall()
        return [int(r["mid"]) for r in rows if r["mid"] is not None]

    def document(self, doc_id: int) -> dict | None:
        # documents 的正文列叫 text，不是 content（本地测试库用错过一次）
        row = self.conn.execute(
            "SELECT id, text AS content, metadata FROM documents WHERE id = ?",
            (int(doc_id),),
        ).fetchone()
        if row is None:
            return None
        try:
            metadata = json.loads(row["metadata"]) if row["metadata"] else {}
        except (ValueError, TypeError):
            metadata = {}
        return {"id": int(row["id"]), "content": row["content"] or "", "metadata": metadata}

    def graph_size(self) -> tuple[int, int]:
        nodes = self.conn.execute("SELECT COUNT(*) AS c FROM graph_nodes").fetchone()["c"]
        edges = self.conn.execute("SELECT COUNT(*) AS c FROM graph_edges").fetchone()["c"]
        return int(nodes), int(edges)


def _scope_allowed(metadata: dict, scopes: Sequence[str] | None, persona_id: str | None) -> bool:
    """按 LivingMemory 的召回语义过滤：人格必须一致，会话必须在允许集合内。"""
    if persona_id is not None and metadata.get("persona_id") != persona_id:
        return False
    if scopes:
        stored = metadata.get("session_id")
        if stored is None or stored not in scopes:
            return False
    return True


def augment_memory_list(
    memory_list: List[dict],
    query: str,
    db_path: str,
    *,
    enabled: bool = False,
    max_hops: int = 3,
    beam_width: int = 8,
    distance_decay: float = 0.85,
    min_hop: int = 2,
    max_extra: int = 3,
    min_edges: int = 20,
    session_scopes: Sequence[str] | None = None,
    persona_id: str | None = None,
) -> ParAugmentResult:
    """就地往 memory_list 追加 PAR 联想到的深层记忆，返回追加条数。

    Args:
        memory_list: LivingMemory 已构建好的注入字典列表（就地追加）。
        query: 本轮查询。
        db_path: LivingMemory 的 livingmemory.db 路径。
        enabled: 是否启用（配置项 graph_memory.par_enabled）。
        min_edges: 图谱边数下限，太稀疏直接跳过。
        session_scopes: 允许读取的会话作用域集合；None 表示不过滤。
        persona_id: 只取该人格的记忆；None 表示不过滤。

    作用域过滤不是可选项：记忆正文是第一人称，跨作用域补进来会被模型读成
    「自己的回忆」，等于把别人会话里的事装进当前人格。宁可漏，不可错。
    """
    if not enabled:
        return ParAugmentResult(reason="disabled")
    if not db_path:
        return ParAugmentResult(reason="no_db_path")
    if not memory_list:
        return ParAugmentResult(reason="no_recalled_memory")
    if max_extra <= 0:
        return ParAugmentResult(reason="max_extra_zero")

    with SqliteGraphView(db_path, allowed_scopes=session_scopes) as view:
        _, edges = view.graph_size()
        if edges < min_edges:
            return ParAugmentResult(reason=f"graph_too_small(edges={edges})")

        seen = {m.get("id") for m in memory_list if m.get("id") is not None}
        seeds = view.seed_nodes_for_docs([m["id"] for m in memory_list if m.get("id") is not None])
        if not seeds:
            return ParAugmentResult(reason="no_seed_node")

        retriever = ParRetriever(
            view,
            config=ParConfig(
                seed_k=len(seeds),
                max_hops=max_hops,
                beam_width=beam_width,
                distance_decay=distance_decay,
            ),
        )
        result = retriever.retrieve(query, seeds)
        if not result.nodes:
            return ParAugmentResult(reason="no_candidates")

        floor = min((float(m.get("score", 0.0) or 0.0) for m in memory_list), default=0.5)
        added = 0
        filtered = 0
        candidate_hops = sorted(
            {int(n.get("hop", 0)) for n in result.nodes if int(n.get("hop", 0)) > 0}
        )
        used_hops: List[int] = []
        for node in result.nodes:
            if int(node.get("hop", 0)) < min_hop:
                continue
            for doc_id in view.memories_for_node(node["id"]):
                if doc_id in seen:
                    continue
                doc = view.document(doc_id)
                if not doc or not doc["content"].strip():
                    continue
                if not _scope_allowed(doc["metadata"], session_scopes, persona_id):
                    filtered += 1
                    continue
                memory_list.append({
                    "id": doc_id,
                    "content": doc["content"],
                    "score": round(floor * 0.85 * float(node.get("score", 0.0)), 6),
                    "metadata": doc["metadata"],
                    "timestamp": doc["metadata"].get("create_time"),
                    "par_hop": node.get("hop"),
                    "par_via": node.get("relation"),
                })
                seen.add(doc_id)
                added += 1
                used_hops.append(int(node.get("hop", 0)))
                if added >= max_extra:
                    return ParAugmentResult(added=added, reason="ok", hops=used_hops)
        if added == 0:
            suffix = f",scope_filtered={filtered}" if filtered else ""
            return ParAugmentResult(
                reason=f"no_new_deep(min_hop={min_hop},candidates={candidate_hops}{suffix})"
            )
        return ParAugmentResult(added=added, reason="ok", hops=used_hops)
