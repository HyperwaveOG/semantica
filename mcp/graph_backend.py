"""
FalkorDB-backed session graph adapter.

Presents the same narrow interface the in-memory ``ContextGraph`` exposes
to ``mcp/tools/graph.py`` (``add_node``, ``add_edge``, ``find_node``,
``find_nodes``, ``stats``) so the tool handlers stay backend-agnostic,
while the actual storage goes through semantica's own
``semantica.graph_store.falkordb_store.FalkorDBStore``.

FalkorDB relationships are created from *internal* node ids
(``FalkorDBStore.create_relationship``), not from the caller-supplied
string ids used everywhere else in the MCP surface — so every node created
here also gets a ``semantica_id`` property, and ``add_edge``/``find_node``
resolve that property back to an internal id before talking to the store.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

log = logging.getLogger("semantica.mcp.graph_backend")

# Property used to resolve a caller-supplied string node id to FalkorDB's
# internal integer node id. Never exposed as ordinary edge/node metadata.
ID_PROPERTY = "semantica_id"

# Cypher/FalkorDB properties must be primitives or arrays of primitives —
# nested dicts (e.g. the "metadata" property every add_entity/add_relationship
# call carries) are not. Non-primitive values are JSON-encoded on write and
# decoded back on read; JSON_KEYS_PROPERTY records which keys need decoding.
JSON_KEYS_PROPERTY = "__json_keys"


def _is_primitive(value: Any) -> bool:
    if value is None or isinstance(value, (str, int, float, bool)):
        return True
    if isinstance(value, (list, tuple)):
        return all(isinstance(v, (str, int, float, bool)) for v in value)
    return False


def _encode_properties(properties: Dict[str, Any]) -> Dict[str, Any]:
    """Return a copy of *properties* safe to hand to FalkorDB: any
    non-primitive value (dicts, mixed/nested lists) is JSON-encoded, with
    the affected keys recorded under JSON_KEYS_PROPERTY for decoding."""
    encoded: Dict[str, Any] = {}
    json_keys: List[str] = []
    for key, value in properties.items():
        if _is_primitive(value):
            encoded[key] = value
        else:
            encoded[key] = json.dumps(value, ensure_ascii=False)
            json_keys.append(key)
    if json_keys:
        encoded[JSON_KEYS_PROPERTY] = json_keys
    return encoded


def _decode_properties(properties: Dict[str, Any]) -> Dict[str, Any]:
    """Inverse of _encode_properties: restore JSON-encoded values back to
    their original (dict/list) shape."""
    props = dict(properties)
    json_keys = props.pop(JSON_KEYS_PROPERTY, None) or []
    for key in json_keys:
        raw = props.get(key)
        if isinstance(raw, str):
            try:
                props[key] = json.loads(raw)
            except (TypeError, ValueError):
                log.warning(
                    "Could not JSON-decode property %r; leaving as raw string", key
                )
    return props


class FalkorDBSessionGraph:
    """Adapts a connected ``FalkorDBStore`` to the ContextGraph-like interface."""

    def __init__(self, store: Any, graph_name: str):
        self._store = store
        self.graph_name = graph_name

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------
    def _resolve_internal_id(self, node_id: str) -> Optional[int]:
        result = self._store.execute_query(
            f"MATCH (n) WHERE n.{ID_PROPERTY} = $node_id RETURN id(n) LIMIT 1",
            {"node_id": node_id},
        )
        records = result.get("records") or []
        if not records or not records[0]:
            return None
        return records[0][0]

    @staticmethod
    def _node_to_dict(
        node_id: str, raw_props: Dict[str, Any], labels: Optional[List[str]]
    ) -> Dict[str, Any]:
        props = _decode_properties(raw_props)
        node_type = (labels[0] if labels else props.get("type")) or "Entity"
        metadata = {k: v for k, v in props.items() if k not in (ID_PROPERTY, "content")}
        return {
            "id": node_id,
            "type": node_type,
            "content": props.get("content", node_id),
            "metadata": metadata,
        }

    # ------------------------------------------------------------------
    # public interface — mirrors semantica.context.ContextGraph
    # ------------------------------------------------------------------
    def add_node(
        self, node_id: str, node_type: str, content: Optional[str] = None, **properties
    ) -> bool:
        properties = dict(properties)
        properties.pop("valid_from", None)
        properties.pop("valid_until", None)
        properties[ID_PROPERTY] = node_id
        properties["content"] = content or node_id
        properties = _encode_properties(properties)

        existing_id = self._resolve_internal_id(node_id)
        if existing_id is not None:
            self._store.update_node(existing_id, properties, merge=True)
        else:
            self._store.create_node([node_type or "Entity"], properties)
        return True

    def add_edge(
        self,
        source_id: str,
        target_id: str,
        edge_type: str = "related_to",
        weight: float = 1.0,
        **properties,
    ) -> bool:
        properties = dict(properties)
        properties.pop("valid_from", None)
        properties.pop("valid_until", None)

        source_internal = self._resolve_internal_id(source_id)
        target_internal = self._resolve_internal_id(target_id)
        missing = [
            label
            for label, internal_id in (
                (source_id, source_internal),
                (target_id, target_internal),
            )
            if internal_id is None
        ]
        if missing:
            raise ValueError(
                f"node(s) not found in graph '{self.graph_name}': {', '.join(missing)}"
            )

        properties["weight"] = weight
        properties = _encode_properties(properties)
        self._store.create_relationship(
            source_internal, target_internal, edge_type, properties
        )
        return True

    def find_node(self, node_id: str) -> Optional[Dict[str, Any]]:
        # Reuse FalkorDBStore.get_nodes() (property filter) rather than a raw
        # query, so we get its already-exercised Node->dict conversion.
        matches = self._store.get_nodes(properties={ID_PROPERTY: node_id}, limit=1)
        if not matches:
            return None
        row = matches[0]
        props = row.get("properties", {}) or {}
        return self._node_to_dict(node_id, props, row.get("labels"))

    def find_nodes(
        self,
        node_type: Optional[str] = None,
        skip: int = 0,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        fetch_limit = (limit + skip) if limit is not None else 10_000
        raw_nodes = self._store.get_nodes(
            labels=[node_type] if node_type else None,
            limit=fetch_limit,
        )
        out = []
        for row in raw_nodes:
            props = row.get("properties", {}) or {}
            node_id = props.get(ID_PROPERTY, row.get("id"))
            out.append(self._node_to_dict(node_id, props, row.get("labels")))
        return out[skip : skip + limit] if limit is not None else out[skip:]

    def stats(self) -> Dict[str, Any]:
        raw = self._store.get_stats()
        return {
            "node_count": raw.get("node_count", 0),
            "edge_count": raw.get("relationship_count", 0),
            "node_types": raw.get("label_counts", {}),
            "edge_types": raw.get("relationship_type_counts", {}),
            "graph_name": self.graph_name,
        }

    def close(self) -> None:
        try:
            self._store.close()
        except Exception:  # pragma: no cover - best-effort cleanup
            log.exception("Error closing FalkorDB store connection")
