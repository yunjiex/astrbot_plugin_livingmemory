"""PAR 联想补充：开关、稀疏图跳过、正常追加与去重。

补充项只应追加到召回列表尾部，且得分必须低于原有结果，
避免把平面召回准确命中的记忆挤出注入预算。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from astrbot_plugin_livingmemory.core.retrieval.par_bridge import (
    augment_memory_list,
)


def _build_db(path: Path, edges: int = 25, doc2_meta: str = "{}") -> Path:
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE documents (id INTEGER PRIMARY KEY, content TEXT, metadata TEXT DEFAULT '{}');
        CREATE TABLE graph_nodes (id INTEGER PRIMARY KEY, node_type TEXT, canonical_value TEXT);
        CREATE TABLE graph_edges (id INTEGER PRIMARY KEY, source_node_id INTEGER,
          target_node_id INTEGER, relation_type TEXT, source_memory_id INTEGER,
          weight REAL DEFAULT 1.0, confidence REAL DEFAULT 0.8, status TEXT DEFAULT 'active');
        CREATE TABLE graph_entries (id INTEGER PRIMARY KEY, source_memory_id INTEGER, content TEXT);
        CREATE TABLE graph_entry_nodes (entry_id INTEGER, node_id INTEGER);
        """
    )
    con.executemany(
        "INSERT INTO documents (id, content, metadata) VALUES (?,?,?)",
        [
            (1, "下周去杭州出差三天", '{"create_time": 100, "importance": 0.7}'),
            (2, "杭州暴雨航班取消改签第二天", doc2_meta),
        ],
    )
    con.executemany(
        "INSERT INTO graph_nodes (id, node_type, canonical_value) VALUES (?,?,?)",
        [(1, "person", "小陈"), (2, "event", "杭州出差"), (3, "event", "暴雨改签")],
    )
    con.executemany(
        "INSERT INTO graph_entries (id, source_memory_id, content) VALUES (?,?,?)",
        [(1, 1, "下周去杭州出差三天"), (2, 2, "杭州暴雨航班取消改签第二天")],
    )
    # 文档 1 只挂到人物节点，扩到「暴雨改签」需要两跳：person → 出差 → 暴雨
    con.executemany(
        "INSERT INTO graph_entry_nodes (entry_id, node_id) VALUES (?,?)", [(1, 1), (2, 3)]
    )
    rows = [(1, 2, "participant", 1, 1.0, 0.9), (2, 3, "causal", 2, 0.9, 0.9)]
    for i in range(max(0, edges - len(rows))):
        rows.append((3, 2, "topic", 2, 1.0, 0.5))
    con.executemany(
        "INSERT INTO graph_edges (source_node_id, target_node_id, relation_type, "
        "source_memory_id, weight, confidence, status) VALUES (?,?,?,?,?,?,'active')",
        rows,
    )
    con.commit()
    con.close()
    return path


def _base_list() -> list[dict]:
    return [
        {
            "id": 1,
            "content": "下周去杭州出差三天",
            "score": 0.9,
            "metadata": {"create_time": 100},
            "timestamp": 100,
        }
    ]


def test_disabled_returns_zero(tmp_path: Path) -> None:
    db = _build_db(tmp_path / "lm.db")
    result = augment_memory_list(_base_list(), "出差", str(db), enabled=False)
    assert result.added == 0
    assert result.reason == "disabled"


def test_graph_too_small(tmp_path: Path) -> None:
    db = _build_db(tmp_path / "lm.db", edges=2)
    result = augment_memory_list(_base_list(), "出差", str(db), enabled=True)
    assert result.added == 0
    assert result.reason.startswith("graph_too_small")


def test_empty_recall_list_skips(tmp_path: Path) -> None:
    db = _build_db(tmp_path / "lm.db")
    result = augment_memory_list([], "出差", str(db), enabled=True)
    assert result.added == 0
    assert result.reason == "no_recalled_memory"


def test_augment_appends_deep_memory(tmp_path: Path) -> None:
    db = _build_db(tmp_path / "lm.db")
    memory_list = _base_list()
    result = augment_memory_list(memory_list, "上次出差后来怎样", str(db), enabled=True)

    assert result.added >= 1
    assert result.hops and min(result.hops) >= 2
    added = [m for m in memory_list if m.get("par_hop")]
    assert added, "应追加带跳数标记的记忆"
    assert all(m["id"] != 1 for m in added), "不应重复已有记忆"
    assert all(m["score"] < memory_list[0]["score"] for m in added)
    assert any("暴雨" in m["content"] for m in added)


def test_no_duplicate_when_already_recalled(tmp_path: Path) -> None:
    db = _build_db(tmp_path / "lm.db")
    memory_list = _base_list() + [
        {
            "id": 2,
            "content": "杭州暴雨航班取消改签第二天",
            "score": 0.5,
            "metadata": {},
            "timestamp": None,
        }
    ]
    result = augment_memory_list(memory_list, "上次出差后来怎样", str(db), enabled=True)
    assert result.added == 0
    assert [m["id"] for m in memory_list] == [1, 2]


def test_max_extra_zero(tmp_path: Path) -> None:
    db = _build_db(tmp_path / "lm.db")
    result = augment_memory_list(
        _base_list(), "出差", str(db), enabled=True, max_extra=0
    )
    assert result.added == 0
    assert result.reason == "max_extra_zero"


def test_scope_filter_blocks_other_session(tmp_path: Path) -> None:
    """第一人称记忆不能跨会话串：别的会话的回忆不该补进来。"""
    db = _build_db(
        tmp_path / "lm.db",
        doc2_meta='{"create_time": 200, "session_id": "其他会话"}',
    )
    memory_list = _base_list()
    result = augment_memory_list(
        memory_list,
        "上次出差后来怎样",
        str(db),
        enabled=True,
        session_scopes=["当前会话"],
        persona_id="p1",
    )
    assert result.added == 0
    assert "scope_filtered=" in result.reason or "no_new_deep" in result.reason
    assert [m["id"] for m in memory_list] == [1]


def test_scope_filter_blocks_other_persona(tmp_path: Path) -> None:
    db = _build_db(
        tmp_path / "lm.db",
        doc2_meta='{"create_time": 200, "session_id": "当前会话", "persona_id": "p2"}',
    )
    memory_list = _base_list()
    result = augment_memory_list(
        memory_list,
        "上次出差后来怎样",
        str(db),
        enabled=True,
        session_scopes=["当前会话"],
        persona_id="p1",
    )
    assert result.added == 0


def test_scope_filter_allows_same_scope(tmp_path: Path) -> None:
    db = _build_db(
        tmp_path / "lm.db",
        doc2_meta='{"create_time": 200, "session_id": "当前会话", "persona_id": "p1"}',
    )
    memory_list = _base_list()
    result = augment_memory_list(
        memory_list,
        "上次出差后来怎样",
        str(db),
        enabled=True,
        session_scopes=["当前会话"],
        persona_id="p1",
    )
    assert result.added >= 1
