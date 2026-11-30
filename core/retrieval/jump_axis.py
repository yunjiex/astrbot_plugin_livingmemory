"""跳转轴：把 LivingMemory 的关系类型映射到方向化扩展权重。

LivingMemory 现有的 graph_edges.relation_type 只有 summary / fact / topic /
participant 四种，且节点类型基本只有 person。要做 Ariadne 那种「沿关系有界联想」，
先要有一张「从什么类型的节点出发，沿什么关系、朝哪个方向、扩多少」的权重表。

本模块只依赖标准库，可直接放进
`astrbot_plugin_livingmemory/core/retrieval/jump_axis.py`。

权重语义：
    0.0  该方向不扩展（结构性边、噪声边）
    >0   扩展权重，越大越优先

注意：LM 与 Ariadne 同为 AGPL-3.0，算法思路可互相借鉴；若直接复制对方源码，
整体产物仍需以 AGPL-3.0 分发。
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, Iterable, Tuple


class LMNodeType(str, Enum):
    """节点语义角色。前四个是 LM 已有类型，后两个为扩展预留。"""

    PERSON = "person"
    TOPIC = "topic"
    EVENT = "event"
    THING = "thing"
    PREFERENCE = "preference"
    PLAN = "plan"
    FACT = "fact"          # LM 重建图谱后 fact 节点占绝大多数
    UNKNOWN = "unknown"


class LMRelation(str, Enum):
    """边类型。

    前四个是 LM 现行取值（graph_extractor.py 里硬编码的），
    中间八个是需要抽取器升级后才会出现的语义关系，
    最后三个是 LM 重建图谱时实际写库的边（mentioned_in / describes / co_occurs_with）。
    """

    SUMMARY = "summary"
    FACT = "fact"
    TOPIC = "topic"
    PARTICIPANT = "participant"
    CAUSAL = "causal"
    SEQUENCE = "sequence"
    PREFERENCE = "preference"
    SOCIAL = "social"
    ATTRIBUTE = "attribute"
    TEMPORAL = "temporal"
    TAXONOMIC = "taxonomic"
    # LivingMemory 图重建实际产出的边（graph_extractor 内部命名）
    MENTIONED_IN = "mentioned_in"
    DESCRIBES = "describes"
    CO_OCCURS = "co_occurs_with"


# {节点类型: {关系类型: (正向权重, 反向权重)}}
# 正向 = 沿出边（当前节点 → 边指向的节点）；反向 = 沿入边回溯。
JUMP_AXIS_RULES: Dict[LMNodeType, Dict[LMRelation, Tuple[float, float]]] = {
    LMNodeType.PERSON: {
        LMRelation.SOCIAL: (1.0, 1.0),
        LMRelation.PREFERENCE: (0.9, 0.3),
        LMRelation.ATTRIBUTE: (0.7, 0.5),
        LMRelation.PARTICIPANT: (0.6, 0.8),
        LMRelation.FACT: (0.5, 0.5),
        LMRelation.SUMMARY: (0.3, 0.6),
        LMRelation.TOPIC: (0.6, 0.4),
        LMRelation.CAUSAL: (0.4, 0.5),
        LMRelation.SEQUENCE: (0.3, 0.4),
        LMRelation.TEMPORAL: (0.5, 0.2),
        LMRelation.TAXONOMIC: (0.2, 0.0),  # 反向 0：不会从「被分类物」回溯到人
    },
    LMNodeType.TOPIC: {
        LMRelation.TAXONOMIC: (0.8, 0.5),
        LMRelation.TOPIC: (0.8, 0.8),
        LMRelation.FACT: (0.7, 0.6),
        LMRelation.SUMMARY: (0.6, 0.7),
        LMRelation.CAUSAL: (0.5, 0.6),
        LMRelation.SEQUENCE: (0.4, 0.5),
        LMRelation.ATTRIBUTE: (0.6, 0.4),
        LMRelation.PARTICIPANT: (0.3, 0.5),
        LMRelation.SOCIAL: (0.2, 0.3),
        LMRelation.PREFERENCE: (0.4, 0.2),
        LMRelation.TEMPORAL: (0.4, 0.2),
    },
    LMNodeType.EVENT: {
        LMRelation.CAUSAL: (0.9, 0.8),
        LMRelation.SEQUENCE: (0.9, 0.7),
        LMRelation.TEMPORAL: (0.8, 0.3),
        LMRelation.PARTICIPANT: (0.7, 0.6),
        LMRelation.FACT: (0.6, 0.6),
        LMRelation.SUMMARY: (0.5, 0.7),
        LMRelation.TOPIC: (0.5, 0.5),
        LMRelation.ATTRIBUTE: (0.4, 0.3),
        LMRelation.PREFERENCE: (0.3, 0.2),
        LMRelation.SOCIAL: (0.2, 0.4),
        LMRelation.TAXONOMIC: (0.2, 0.2),
    },
    LMNodeType.THING: {
        LMRelation.ATTRIBUTE: (0.8, 0.7),
        LMRelation.PREFERENCE: (0.7, 0.4),
        LMRelation.TAXONOMIC: (0.6, 0.6),
        LMRelation.FACT: (0.6, 0.6),
        LMRelation.TOPIC: (0.5, 0.5),
        LMRelation.SUMMARY: (0.4, 0.5),
        LMRelation.PARTICIPANT: (0.4, 0.4),
        LMRelation.CAUSAL: (0.2, 0.3),
        LMRelation.SEQUENCE: (0.1, 0.2),
        LMRelation.TEMPORAL: (0.2, 0.1),
        LMRelation.SOCIAL: (0.1, 0.2),
    },
    LMNodeType.PREFERENCE: {
        LMRelation.PREFERENCE: (0.7, 0.7),
        LMRelation.ATTRIBUTE: (0.8, 0.5),
        LMRelation.TOPIC: (0.6, 0.6),
        LMRelation.FACT: (0.5, 0.5),
        LMRelation.SUMMARY: (0.4, 0.5),
        LMRelation.TEMPORAL: (0.3, 0.2),
        LMRelation.CAUSAL: (0.2, 0.3),
        LMRelation.SEQUENCE: (0.1, 0.1),
        LMRelation.SOCIAL: (0.2, 0.2),
        LMRelation.PARTICIPANT: (0.2, 0.3),
        LMRelation.TAXONOMIC: (0.3, 0.4),
    },
    LMNodeType.PLAN: {
        LMRelation.SEQUENCE: (1.0, 0.6),
        LMRelation.CAUSAL: (0.8, 0.6),
        LMRelation.TEMPORAL: (0.9, 0.4),
        LMRelation.ATTRIBUTE: (0.6, 0.4),
        LMRelation.PARTICIPANT: (0.7, 0.5),
        LMRelation.FACT: (0.5, 0.5),
        LMRelation.SUMMARY: (0.4, 0.6),
        LMRelation.TOPIC: (0.5, 0.5),
        LMRelation.PREFERENCE: (0.3, 0.2),
        LMRelation.SOCIAL: (0.2, 0.3),
        LMRelation.TAXONOMIC: (0.2, 0.2),
    },
    LMNodeType.FACT: {
        LMRelation.CAUSAL: (0.9, 0.6),        # 因果，叙事最强
        LMRelation.SEQUENCE: (0.85, 0.5),     # 时序前后
        LMRelation.TEMPORAL: (0.7, 0.3),
        LMRelation.MENTIONED_IN: (0.6, 0.5),  # 说到谁
        LMRelation.DESCRIBES: (0.55, 0.45),
        LMRelation.CO_OCCURS: (0.35, 0.35),
        LMRelation.FACT: (0.5, 0.5),
        LMRelation.TOPIC: (0.45, 0.45),
        LMRelation.SUMMARY: (0.3, 0.3),
        LMRelation.PARTICIPANT: (0.5, 0.5),
        LMRelation.PREFERENCE: (0.4, 0.3),
        LMRelation.SOCIAL: (0.25, 0.25),
        LMRelation.ATTRIBUTE: (0.4, 0.35),
        LMRelation.TAXONOMIC: (0.2, 0.2),
    },
    LMNodeType.UNKNOWN: {
        LMRelation.SUMMARY: (0.5, 0.5),
        LMRelation.FACT: (0.5, 0.5),
        LMRelation.TOPIC: (0.5, 0.5),
        LMRelation.PARTICIPANT: (0.5, 0.5),
        LMRelation.CAUSAL: (0.3, 0.3),
        LMRelation.SEQUENCE: (0.3, 0.3),
        LMRelation.PREFERENCE: (0.3, 0.3),
        LMRelation.SOCIAL: (0.3, 0.3),
        LMRelation.ATTRIBUTE: (0.3, 0.3),
        LMRelation.TEMPORAL: (0.3, 0.3),
        LMRelation.TAXONOMIC: (0.3, 0.3),
    },
}


# LM 重建图谱实际写的是 mentioned_in / describes / co_occurs_with，
# 早先的矩阵里没有它们；这里按语义补默认权重，再对 hub 型节点单独加权。
_EDGE_DEFAULTS: Dict[LMRelation, Tuple[float, float]] = {
    LMRelation.MENTIONED_IN: (0.7, 0.5),   # 记忆 <-> 它提到的实体
    LMRelation.DESCRIBES: (0.8, 0.4),      # 描述关系，正向强
    LMRelation.CO_OCCURS: (0.4, 0.4),      # 共现，弱关系
}

for _node_type, _table in JUMP_AXIS_RULES.items():
    for _rel, _pair in _EDGE_DEFAULTS.items():
        _table.setdefault(_rel, _pair)

# 人是 hub：从人回到「提到他的记忆」比从记忆跳到人更有价值
JUMP_AXIS_RULES[LMNodeType.PERSON][LMRelation.MENTIONED_IN] = (0.6, 0.85)
# 主题节点同理，但弱一些
JUMP_AXIS_RULES[LMNodeType.TOPIC][LMRelation.MENTIONED_IN] = (0.6, 0.7)


def coerce_node_type(raw: object) -> LMNodeType:
    """把库里存的字符串安全转成枚举；未知类型退到 UNKNOWN 而不是抛错。

    LM 的 node_type 是 TEXT 列，历史数据里可能有任意值，一条脏数据不该让整次召回失败。
    """
    if isinstance(raw, LMNodeType):
        return raw
    try:
        return LMNodeType(str(raw).strip().lower())
    except (ValueError, AttributeError):
        return LMNodeType.UNKNOWN


def coerce_relation(raw: object) -> LMRelation:
    """同上，未知关系类型退到 SUMMARY（LM 里最中性的一种）。"""
    if isinstance(raw, LMRelation):
        return raw
    try:
        return LMRelation(str(raw).strip().lower())
    except (ValueError, AttributeError):
        return LMRelation.SUMMARY


def get_jump_weight(
    source_type: object,
    relation: object,
    is_reverse: bool = False,
) -> float:
    """取「从 source_type 出发、沿 relation、正向/反向」的扩展权重。"""
    st = coerce_node_type(source_type)
    rel = coerce_relation(relation)
    fwd, rev = JUMP_AXIS_RULES.get(st, {}).get(rel, (0.0, 0.0))
    return float(rev if is_reverse else fwd)


def expand_weights(
    source_type: object,
    candidates: Dict[str, Tuple[object, bool]],
) -> Dict[str, float]:
    """一次扩展中，给每条候选边打分。

    Args:
        source_type: 当前节点的类型。
        candidates: {edge_id: (relation_type, is_reverse)}。

    Returns:
        {edge_id: weight}，权重为 0 的边不会出现在结果里。
    """
    out: Dict[str, float] = {}
    for edge_id, (rel, is_reverse) in candidates.items():
        w = get_jump_weight(source_type, rel, is_reverse)
        if w > 0.0:
            out[edge_id] = w
    return out


def axis_stats(rules: Iterable[Tuple[LMNodeType, Dict[LMRelation, Tuple[float, float]]]] | None = None):
    """返回 (节点类型数, 关系类型数, 非零方向数)，用于配置页展示。"""
    src = JUMP_AXIS_RULES.items() if rules is None else rules
    nodes = rels = nonzero = 0
    for _, table in src:
        nodes += 1
        for _, pair in table.items():
            rels += 1
            nonzero += int(pair[0] > 0) + int(pair[1] > 0)
    return nodes, len(LMRelation), nonzero
