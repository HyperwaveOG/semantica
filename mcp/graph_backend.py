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

The extra narrow interface beyond the ContextGraph shape —
``find_live_edges`` / ``close_live_edges`` — backs the supersession bridge
(specs/kg/supersession-spec.md): ``mcp/tools/graph.py:handle_add_relationship``
calls them to auto-supersede single-valued edge types and to detect
contradiction candidates on every other declared type. The in-memory
ContextGraph backend gets the same capability without touching semantica's
core class — handle_add_relationship mutates its public ``.edges`` list of
``ContextEdge`` objects directly for that path (both are `mcp/` files; see
that module's docstring for the split).
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from semantica.graph_store.query_sanitize import sanitize_identifier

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
        # Unlike add_node() (which deliberately mirrors ContextGraph's node
        # behaviour of NOT exposing valid_from/valid_until via find_node()),
        # ContextGraph's own find_edges() DOES expose them as first-class
        # per-edge fields (semantica/context/context_graph.py) — and the
        # supersession bridge (specs/kg/supersession-spec.md) both reads and
        # writes them here. Store them as real (primitive-string) edge
        # properties when given; omit the key entirely rather than writing
        # an explicit null when not, so every pre-existing caller that never
        # passes them sees byte-identical edges to before this change.
        valid_from = properties.pop("valid_from", None)
        valid_until = properties.pop("valid_until", None)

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
        if valid_from is not None:
            properties["valid_from"] = valid_from
        if valid_until is not None:
            properties["valid_until"] = valid_until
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

    # ------------------------------------------------------------------
    # decisions family adapter. record_decision WRITES a decision straight
    # into FalkorDB as a decision-typed node (+ involves / belongs_to /
    # made_by edges), mirroring ContextGraph.record_decision and its
    # _add_decision_to_graph (semantica/context/context_graph.py) but WITHOUT
    # the in-memory self._decisions index — this backend is stateless, so the
    # read side (find_similar_decisions, below) goes back over the persisted
    # decision NODES via find_nodes() instead. find_similar_decisions is the
    # method mcp/tools/decisions.py's query_decisions / find_precedents call;
    # it uses the same narrow interface every backend-agnostic handler in
    # mcp/tools/*.py already uses.
    # ------------------------------------------------------------------
    def record_decision(
        self,
        category: str,
        scenario: str,
        reasoning: str,
        outcome: str,
        confidence: float,
        entities: Optional[List[str]] = None,
        decision_maker: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        valid_from: Optional[Any] = None,
        valid_until: Optional[Any] = None,
        **kwargs: Any,
    ) -> str:
        """Persist a decision as a decision-typed node plus its links.

        Faithful mirror of ContextGraph.record_decision's validation and
        _add_decision_to_graph's writes (semantica/context/context_graph.py),
        minus the in-memory index the stateless FalkorDB backend does not
        keep. Returns the new decision id.
        """
        import uuid
        from datetime import datetime

        def _req(name: str, value: Any, cap: int) -> str:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
            text = value.strip()
            if len(text) > cap:
                raise ValueError(f"{name} must be {cap} characters or less")
            return text

        category = _req("Category", category, 100)
        scenario = _req("Scenario", scenario, 5000)
        reasoning = _req("Reasoning", reasoning, 10000)
        outcome = _req("Outcome", outcome, 1000)
        if not isinstance(confidence, (int, float)):
            raise ValueError("Confidence must be a number")
        confidence = float(confidence)
        if not (0.0 <= confidence <= 1.0):
            raise ValueError("Confidence must be between 0.0 and 1.0")
        if entities is not None and not isinstance(entities, list):
            raise ValueError("Entities must be a list of strings")
        clean_entities = [
            e.strip() for e in (entities or []) if isinstance(e, str) and e.strip()
        ]
        maker = (
            decision_maker.strip()
            if isinstance(decision_maker, str) and decision_maker.strip()
            else None
        )
        safe_metadata = {
            k: v
            for k, v in (metadata or {}).items()
            if k
            not in {
                "category", "scenario", "reasoning", "outcome",
                "confidence", "timestamp", "decision_maker",
            }
        }

        decision_id = str(uuid.uuid4())
        timestamp = datetime.now().timestamp()

        # decision node
        self.add_node(
            decision_id,
            "decision",
            content=scenario,
            valid_from=valid_from,
            valid_until=valid_until,
            category=category,
            outcome=outcome,
            confidence=confidence,
            timestamp=timestamp,
            recorded_at=datetime.utcnow().isoformat(),
            scenario=scenario,
            decision_maker=maker or "",
            reasoning=reasoning,
            **safe_metadata,
            **kwargs,
        )

        # entity nodes + involves edges
        for entity in clean_entities:
            if not self.find_node(entity):
                self.add_node(entity, "entity", name=entity)
            self.add_edge(decision_id, entity, "involves", confidence=confidence)

        # category node + belongs_to edge
        category_id = f"category_{category}"
        if not self.find_node(category_id):
            self.add_node(category_id, "category", name=category)
        self.add_edge(decision_id, category_id, "belongs_to")

        # decision-maker node + made_by edge
        if maker:
            maker_id = f"maker_{maker}"
            if not self.find_node(maker_id):
                self.add_node(maker_id, "decision_maker", name=maker)
            self.add_edge(decision_id, maker_id, "made_by")

        log.info("recorded decision %s in category %s", decision_id, category)
        return decision_id

    def find_similar_decisions(
        self,
        scenario: str,
        category: Optional[str] = None,
        max_results: int = 10,
        min_similarity: float = 0.3,
    ) -> List[Dict[str, Any]]:
        """Content-similarity search over decision-typed nodes.

        Mirrors ContextGraph.find_precedents_by_scenario's word-overlap
        (Jaccard) content scoring (_calculate_decision_content_similarity)
        so results are shaped identically on both backends: a list of
        ``{"decision": {...}, "similarity": float, "content_similarity":
        float, "structural_similarity": float}`` dicts, sorted by
        similarity descending. ``structural_similarity`` is always 0.0 here
        — this backend has no graph-traversal similarity pass (ContextGraph
        only computes one when its own advanced_analytics is enabled).
        """
        scenario_words = set(scenario.lower().split())
        candidates: List[Dict[str, Any]] = []
        for node in self.find_nodes(node_type="decision"):
            meta = node.get("metadata") or {}
            if category and meta.get("category") != category:
                continue
            decision_scenario = meta.get("scenario") or node.get("content", "")
            reasoning = meta.get("reasoning", "")
            entities = meta.get("entities") or []
            entities_text = " ".join(entities) if isinstance(entities, list) else str(entities)
            decision_text = f"{decision_scenario} {reasoning} {entities_text}"
            decision_words = set(decision_text.lower().split())
            union = scenario_words | decision_words
            similarity = len(scenario_words & decision_words) / len(union) if union else 0.0
            if similarity < min_similarity:
                continue
            decision = {
                "id": node.get("id"),
                "category": meta.get("category"),
                "scenario": decision_scenario,
                "reasoning": reasoning,
                "outcome": meta.get("outcome"),
                "confidence": meta.get("confidence"),
                "entities": entities,
                "decision_maker": meta.get("decision_maker"),
            }
            candidates.append({
                "decision": decision,
                "similarity": similarity,
                "content_similarity": similarity,
                "structural_similarity": 0.0,
            })

        candidates.sort(key=lambda c: c["similarity"], reverse=True)
        return candidates[:max_results]

    # ------------------------------------------------------------------
    # supersession bridge (specs/kg/supersession-spec.md) — used by
    # mcp/tools/graph.py:handle_add_relationship, never called directly by
    # tool schemas. "Live" == no valid_until property set.
    # ------------------------------------------------------------------
    def find_live_edges(self, source_id: str, edge_type: str) -> List[Dict[str, Any]]:
        """Return every live (``valid_until IS NULL``) *edge_type* edge out of
        *source_id*, each as ``{"target": <caller id>, "properties": {...}}``.

        Used to find the edge(s) a new same-(source, type) edge would close
        (rule 1, single-valued types) or conflict with (rule 2, contradiction
        candidates on every other declared type). Returns ``[]`` when
        *source_id* itself is unknown — an absent source has no live edges to
        report, not an error here (the caller's own add_edge() raises on a
        genuinely missing endpoint).
        """
        source_internal = self._resolve_internal_id(source_id)
        if source_internal is None:
            return []
        safe_type = sanitize_identifier(edge_type, "relationship type")
        result = self._store.execute_query(
            f"""
            MATCH (a)-[r:{safe_type}]->(b)
            WHERE id(a) = $source_internal AND r.valid_until IS NULL
            RETURN b.{ID_PROPERTY} as target, r
            """,
            {"source_internal": source_internal},
        )
        out: List[Dict[str, Any]] = []
        for row in result.get("records") or []:
            target, raw_props = row[0], row[1]
            # The falkordb client returns an Edge OBJECT here — it is not
            # iterable, so the old `dict(raw) if hasattr(raw, "__iter__")`
            # guard silently produced {} for every real result. Its
            # properties live on `.properties`.
            if hasattr(raw_props, "properties"):
                props = dict(raw_props.properties)
            elif hasattr(raw_props, "__iter__"):
                props = dict(raw_props)
            else:
                props = {}
            out.append({"target": target, "properties": _decode_properties(props)})
        return out

    def close_live_edges(
        self,
        source_id: str,
        edge_type: str,
        closing_ts: str,
        superseded_by: str,
        source_stamp: str,
    ) -> int:
        """Atomically stamp every live *edge_type* edge out of *source_id*
        closed: ``valid_until``/``superseded_at`` = *closing_ts*,
        ``superseded_by`` = *superseded_by*, ``source`` = *source_stamp*.

        One Cypher statement — FalkorDB executes a single query as one
        server-side operation, so every currently-live matching edge closes
        together, not one-at-a-time. Returns the count closed (0 when there
        was nothing live to close, e.g. the type's first-ever edge from this
        source).
        """
        source_internal = self._resolve_internal_id(source_id)
        if source_internal is None:
            return 0
        safe_type = sanitize_identifier(edge_type, "relationship type")
        result = self._store.execute_query(
            f"""
            MATCH (a)-[r:{safe_type}]->(b)
            WHERE id(a) = $source_internal AND r.valid_until IS NULL
            SET r.valid_until = $closing_ts, r.superseded_at = $closing_ts,
                r.superseded_by = $superseded_by, r.source = $source_stamp
            RETURN id(r) as rel_id
            """,
            {
                "source_internal": source_internal,
                "closing_ts": closing_ts,
                "superseded_by": superseded_by,
                "source_stamp": source_stamp,
            },
        )
        return len(result.get("records") or [])

    def edges_of(self, node_id: str, live_only: bool = True) -> List[Dict[str, Any]]:
        """Every edge touching *node_id*, both directions, with decoded properties — the
        edge-level provenance surface (FROM_SOURCE targets + each claim's anchor/source_file/
        stamps live in edge properties on this backend). ``live_only`` filters on
        ``valid_until IS NULL`` (the supersession convention); pass False for full history.
        Returns [] for an unknown node (same absent-source semantics as find_live_edges)."""
        internal = self._resolve_internal_id(node_id)
        if internal is None:
            return []
        live_clause = "WHERE r.valid_until IS NULL" if live_only else ""
        out: List[Dict[str, Any]] = []
        for pattern, direction in (("(n)-[r]->(m)", "out"), ("(n)<-[r]-(m)", "in")):
            result = self._store.execute_query(
                f"MATCH {pattern} WITH n, r, m WHERE id(n) = $i "
                + ("AND r.valid_until IS NULL " if live_only else "")
                + f"RETURN type(r), m.{ID_PROPERTY}, m.label, r",
                {"i": internal},
            )
            for row in result.get("records") or []:
                raw_props = row[3]
                if hasattr(raw_props, "properties"):
                    props = dict(raw_props.properties)
                elif hasattr(raw_props, "__iter__"):
                    props = dict(raw_props)
                else:
                    props = {}
                out.append({
                    "type": row[0], "direction": direction,
                    "other_id": row[1], "other_label": row[2],
                    "properties": _decode_properties(props),
                })
        return out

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
