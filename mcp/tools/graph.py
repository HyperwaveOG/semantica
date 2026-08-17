"""
Graph tools — add entities/relationships, search, analytics, summary.
"""

from __future__ import annotations

import logging
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from mcp.ontology import OntologyValidationError
from mcp.schemas import ADD_ENTITY, ADD_RELATIONSHIP, EMPTY, GET_ANALYTICS, SEARCH_GRAPH
from mcp.session import (
    add_contradiction_candidate,
    get_contradiction_candidates,
    get_edge_count,
    get_graph,
    get_ontology,
)

log = logging.getLogger("semantica.mcp.tools.graph")

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _slugify(text: str) -> str:
    slug = _SLUG_RE.sub("-", text.strip().lower()).strip("-")
    return slug


def _generate_entity_id(label: str) -> str:
    """Auto-generate a stable node id when the caller omits one.

    Slugified from ``label`` (with a short random suffix to avoid
    collisions) when a usable label is given, otherwise a plain random id.
    """
    label = (label or "").strip()
    slug = _slugify(label) if label else ""
    suffix = uuid.uuid4().hex[:8]
    return f"{slug}-{suffix}" if slug else f"entity-{uuid.uuid4().hex}"


def _now_iso() -> str:
    """UTC now, ISO 8601 with a trailing 'Z' — matches the format already used
    by the ontology fixtures/tests (e.g. '2026-08-15T00:00:00Z') and
    semantica.kg.temporal_model.serialize_temporal_value's own convention."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _find_live_edges(graph: Any, source_id: str, edge_type: str) -> List[Dict[str, Any]]:
    """Backend-agnostic: every live (no ``valid_until``) *edge_type* edge out
    of *source_id*, as ``[{"target": ..., "properties": {...}}, ...]``.

    FalkorDBSessionGraph implements this directly (mcp/graph_backend.py — one
    Cypher query). The in-memory ContextGraph has no such method, so this
    falls back to its public ``find_edges()`` read API, which already returns
    ``valid_until`` per edge.
    """
    find_live = getattr(graph, "find_live_edges", None)
    if callable(find_live):
        return find_live(source_id, edge_type)
    live = []
    for e in graph.find_edges(edge_type=edge_type):
        if e.get("source") == source_id and not e.get("valid_until"):
            live.append({"target": e.get("target"), "properties": dict(e.get("metadata") or {})})
    return live


def _close_live_edges(
    graph: Any,
    source_id: str,
    edge_type: str,
    closing_ts: str,
    superseded_by: str,
    source_stamp: str,
) -> int:
    """Backend-agnostic: atomically stamp every live *edge_type* edge out of
    *source_id* closed (supersession-spec.md rules 1 + 3). Returns the count
    closed.

    FalkorDBSessionGraph implements this directly (one Cypher SET across every
    matching live edge). The in-memory ContextGraph has no edge-update method,
    so this mutates its public ``.edges`` list of ``ContextEdge`` dataclass
    instances in place — ``edge_id``/``family_id`` are identity (computed only
    at construction, in ``ContextEdge.__post_init__``) and are deliberately
    left untouched; only the validity window and provenance metadata change,
    which is exactly "close", not "replace".
    """
    close_live = getattr(graph, "close_live_edges", None)
    if callable(close_live):
        return close_live(source_id, edge_type, closing_ts, superseded_by, source_stamp)
    closed = 0
    for edge in getattr(graph, "edges", []):
        if edge.source_id == source_id and edge.edge_type == edge_type and not edge.valid_until:
            edge.valid_until = closing_ts
            edge.metadata["superseded_at"] = closing_ts
            edge.metadata["superseded_by"] = superseded_by
            edge.metadata["source"] = source_stamp
            closed += 1
    return closed


def _supersession_descriptor(rel_type: str, source: str, target: str, ts: str) -> str:
    """A self-describing, backend-independent pointer to "the edge that would
    result from (source, rel_type, target) landing at ts" — supersession-
    spec.md rule 3's `superseded_by` pointer. No lookup/ID round-trip needed
    on either backend: with these four values the exact edge is re-findable
    (ContextGraph's own edge_id is a deterministic hash of this same tuple;
    FalkorDB can MATCH on the same four properties)."""
    return f"{rel_type}:{source}->{target}@{ts}"


def handle_add_entity(args: dict) -> dict:
    """Add a node/entity to the Semantica knowledge graph.

    ``id`` is optional: when omitted (or blank), a stable id is
    auto-generated — slugified from ``label`` when given, else random —
    and returned in the response as ``id`` with ``id_generated: true``.
    Explicit-id behaviour is unchanged.
    """
    raw_id = args.get("id")
    node_id = str(raw_id).strip() if raw_id is not None else ""
    id_generated = False
    if not node_id:
        node_id = _generate_entity_id(str(args.get("label", "")))
        id_generated = True
    try:
        graph = get_graph()
        graph.add_node(
            node_id=node_id,
            label=args.get("label", node_id),
            node_type=args.get("type", "Entity"),
            metadata=args.get("metadata", {}),
        )
        result = {"status": "added", "id": node_id, "type": args.get("type", "Entity")}
        if id_generated:
            result["id_generated"] = True
        return result
    except Exception as exc:
        log.exception("add_entity failed")
        return {"error": str(exc)}


def handle_add_relationship(args: dict) -> dict:
    """Add a directed relationship (edge) between two entities.

    When SEMANTICA_ONTOLOGY is configured (see mcp/ontology.py), the
    relationship is validated against the declared vocabulary before being
    written: unknown types are rejected outright; for properties whose
    metadata.enforced is true, domain/range are checked (when the
    endpoints carry a resolvable type) and metadata.required_properties
    keys must be present. No ontology configured == unchanged permissive
    behaviour.

    Supersession bridge (specs/kg/supersession-spec.md), gated on the SAME
    "ontology configured" condition — no ontology means no declared
    single_valued flag exists to read, so behaviour stays fully permissive:

      * rule 1 — when the declared property carries ``single_valued: true``
        (first citizen: UNDER), every existing live same-(source, type) edge
        is closed ATOMICALLY (``valid_until``/``superseded_at`` = the new
        edge's ``valid_from``, plus ``superseded_by`` + ``source``) the
        moment the new edge is accepted. Reported back as ``superseded``.
      * rule 2 — for every other declared type, an arriving edge that smells
        like a replacement (same source+type, different target — or the
        type is literally ``CONTRADICTS``) is accepted AND a contradiction
        candidate is staged (mcp/session.py; read via the
        ``list_contradiction_candidates`` tool). Never auto-closed.
    """
    source = args.get("source", "").strip()
    target = args.get("target", "").strip()
    if not source or not target:
        return {"error": "source and target are required"}
    rel_type = args.get("type", "RELATED_TO")
    metadata = dict(args.get("metadata", {}) or {})
    try:
        graph = get_graph()
        ontology = get_ontology()
        if ontology is not None:
            find_node = getattr(graph, "find_node", None)
            source_node = find_node(source) if callable(find_node) else None
            target_node = find_node(target) if callable(find_node) else None
            try:
                ontology.validate_relationship(rel_type, metadata, source_node, target_node)
            except OntologyValidationError as exc:
                return {"error": str(exc), "ontology": ontology.name}

        result: Dict[str, Any] = {}

        if ontology is not None and ontology.is_single_valued(rel_type):
            # Rule 1: single-valued types auto-supersede. The closing instant
            # is shared by both the old edge's valid_until and the new edge's
            # valid_from — honour a caller-supplied valid_from as that shared
            # instant when given, else mint "now" once and use it for both.
            ts = metadata.get("valid_from") or _now_iso()
            metadata["valid_from"] = ts
            superseded_by = _supersession_descriptor(rel_type, source, target, ts)
            source_stamp = metadata.get("source") or "mcp:add_relationship(auto-supersede)"
            closed = _close_live_edges(graph, source, rel_type, ts, superseded_by, source_stamp)
            if closed:
                result["superseded"] = {
                    "count": closed,
                    "valid_until": ts,
                    "superseded_at": ts,
                    "superseded_by": superseded_by,
                    "source": source_stamp,
                }
        elif ontology is not None:
            # Rule 2: every other declared type — surface, never auto-close.
            live = _find_live_edges(graph, source, rel_type)
            conflicting = [e["target"] for e in live if e.get("target") not in (None, target)]
            if conflicting or rel_type == "CONTRADICTS":
                reason = (
                    "explicit CONTRADICTS edge type"
                    if rel_type == "CONTRADICTS" and not conflicting
                    else "same (source, type) with a different target already live"
                )
                candidate = add_contradiction_candidate({
                    "id": f"cc-{uuid.uuid4().hex[:12]}",
                    "source": source,
                    "type": rel_type,
                    "new_target": target,
                    "conflicts_with_targets": conflicting,
                    "detected_at": _now_iso(),
                    "ontology": ontology.name,
                    "reason": reason,
                    "status": "open",
                })
                result["contradiction_candidate"] = candidate

        # Both backends accept metadata=<the whole submitted dict> as ONE
        # wrapper property (existing, tested behaviour — "nested metadata
        # must round-trip through FalkorDB"). valid_from/valid_until are
        # bi-temporal FIELDS, not opaque metadata, on both ContextEdge and
        # FalkorDBSessionGraph — passed as their own top-level kwargs so
        # add_edge() actually reads them (its own **properties.pop(...)),
        # rather than leaving them buried one level down inside the nested
        # "metadata" blob where no caller ever looks for a live/closed edge.
        temporal_kwargs = {
            k: metadata[k] for k in ("valid_from", "valid_until") if k in metadata
        }
        graph.add_edge(
            source_id=source,
            target_id=target,
            edge_type=rel_type,
            metadata=metadata,
            **temporal_kwargs,
        )
        result.update({"status": "added", "source": source, "target": target, "type": rel_type})
        return result
    except Exception as exc:
        log.exception("add_relationship failed")
        return {"error": str(exc)}


def handle_search_graph(args: dict) -> dict:
    """Search nodes in the knowledge graph by label or metadata."""
    query = args.get("query", "").strip()
    if not query:
        return {"error": "query is required", "results": []}
    node_type = args.get("node_type", "").strip() or None
    limit = int(args.get("limit", 20))
    try:
        graph = get_graph()
        if node_type:
            nodes = list(graph.find_nodes(node_type=node_type))
        else:
            nodes = list(graph.find_nodes())
        q = query.lower()
        matched = [
            n for n in nodes
            if q in str(n.get("label", "")).lower()
            or q in str(n.get("id", "")).lower()
            # FalkorDB-backed nodes carry label INSIDE metadata (_node_to_dict shape) — without
            # this leg, search silently degraded to id-substring matching on that backend.
            or q in str((n.get("metadata") or {}).get("label", "")).lower()
        ][:limit]
        return {"results": matched, "count": len(matched), "query": query}
    except Exception as exc:
        log.exception("search_graph failed")
        return {"error": str(exc), "results": []}


def handle_list_contradiction_candidates(args: dict) -> dict:  # noqa: ARG001
    """List staged contradiction candidates (supersession-spec.md rule 2).

    Read-only — never closes a candidate. Populated by handle_add_relationship
    when a declared-but-not-single-valued relationship type receives a same-
    (source, type) edge with a different target (or an explicit CONTRADICTS
    type). "Semi-automatic means the candidate queue is automatic; the
    closing is not" — closing a candidate is a human/decision-log action,
    out of scope for this tool by design.
    """
    try:
        candidates = get_contradiction_candidates()
        return {"candidates": candidates, "count": len(candidates)}
    except Exception as exc:
        log.exception("list_contradiction_candidates failed")
        return {"error": str(exc), "candidates": [], "count": 0}


def handle_get_graph_summary(args: dict) -> dict:  # noqa: ARG001
    """Return a high-level summary of the current knowledge graph."""
    try:
        graph = get_graph()
        all_nodes = list(graph.find_nodes())
        decisions = [n for n in all_nodes if n.get("type") in ("decision", "Decision")]
        node_types: dict[str, int] = {}
        for n in all_nodes:
            t = str(n.get("type", "Unknown"))
            node_types[t] = node_types.get(t, 0) + 1
        edge_count = get_edge_count(graph)
        return {
            "node_count": len(all_nodes),
            "edge_count": edge_count,
            "decision_count": len(decisions),
            "node_types": node_types,
            "graph_ready": True,
        }
    except Exception as exc:
        log.exception("get_graph_summary failed")
        return {"error": str(exc), "graph_ready": False}


def handle_get_graph_analytics(args: dict) -> dict:
    """Compute centrality, community detection, and other graph metrics."""
    requested = args.get("metrics", ["all"])
    top_n = int(args.get("top_n", 10))
    compute_all = "all" in requested
    result: dict = {}
    try:
        graph = get_graph()
        from semantica.kg import CentralityCalculator, CommunityDetector

        if compute_all or "pagerank" in requested:
            try:
                pr = CentralityCalculator().calculate_pagerank(graph)
                # calculate_pagerank returns {"centrality": {node_id: score},
                # "rankings": [...]}, not a flat {node_id: score} mapping —
                # read the "centrality" sub-dict (a bare pr.items() yields
                # ("centrality", {...}) / ("rankings", [...]) pairs, and
                # sorting those by x[1] compares a dict against a list).
                centrality = pr.get("centrality", {}) if isinstance(pr, dict) else {}
                items = centrality.items() if hasattr(centrality, "items") else []
                result["pagerank"] = sorted(items, key=lambda x: x[1], reverse=True)[:top_n]
            except Exception as exc:
                result["pagerank_error"] = str(exc)

        if compute_all or "betweenness" in requested:
            try:
                bc = CentralityCalculator().calculate_betweenness_centrality(graph)
                # Same return shape as calculate_pagerank -- {"centrality": {...},
                # "rankings": [...]} -- not a flat {node_id: score} mapping. Read
                # the "centrality" sub-dict (see the pagerank leg's comment above
                # for why a bare bc.items() crashes sorted()).
                centrality = bc.get("centrality", {}) if isinstance(bc, dict) else {}
                items = centrality.items() if hasattr(centrality, "items") else []
                result["betweenness"] = sorted(items, key=lambda x: x[1], reverse=True)[:top_n]
            except Exception as exc:
                result["betweenness_error"] = str(exc)

        if compute_all or "communities" in requested:
            try:
                comms = CommunityDetector().detect_communities(graph)
                result["community_count"] = len(comms) if isinstance(comms, (list, dict)) else 0
                result["communities"] = comms if isinstance(comms, list) else []
            except Exception as exc:
                result["communities_error"] = str(exc)

        if compute_all or "degree" in requested:
            try:
                deg = CentralityCalculator().calculate_degree_centrality(graph)
                # Same return shape as calculate_pagerank -- {"centrality": {...},
                # "rankings": [...]} -- not a flat {node_id: score} mapping. Read
                # the "centrality" sub-dict (see the pagerank leg's comment above
                # for why a bare deg.items() crashes sorted()).
                centrality = deg.get("centrality", {}) if isinstance(deg, dict) else {}
                items = centrality.items() if hasattr(centrality, "items") else []
                result["degree"] = sorted(items, key=lambda x: x[1], reverse=True)[:top_n]
            except Exception as exc:
                result["degree_error"] = str(exc)

        return result
    except Exception as exc:
        log.exception("get_graph_analytics failed")
        return {"error": str(exc)}


GRAPH_TOOLS = [
    {
        "name": "add_entity",
        "description": "Add a node or entity (person, place, concept, organisation) to the knowledge graph.",
        "inputSchema": ADD_ENTITY,
        "_handler": handle_add_entity,
    },
    {
        "name": "add_relationship",
        "description": "Add a directed relationship (edge) between two entities in the knowledge graph.",
        "inputSchema": ADD_RELATIONSHIP,
        "_handler": handle_add_relationship,
    },
    {
        "name": "search_graph",
        "description": "Search nodes in the knowledge graph by label or ID substring.",
        "inputSchema": SEARCH_GRAPH,
        "_handler": handle_search_graph,
    },
    {
        "name": "get_graph_summary",
        "description": "Return a high-level summary of the knowledge graph: node count, edge count, decision count, node type breakdown.",
        "inputSchema": EMPTY,
        "_handler": handle_get_graph_summary,
    },
    {
        "name": "get_graph_analytics",
        "description": "Compute PageRank centrality, betweenness centrality, degree centrality, and community detection over the knowledge graph.",
        "inputSchema": GET_ANALYTICS,
        "_handler": handle_get_graph_analytics,
    },
    {
        "name": "list_contradiction_candidates",
        "description": (
            "List staged contradiction candidates: multi-valued relationship types where an "
            "arriving edge conflicted with an already-live same-(source, type) edge to a "
            "different target. Read-only — candidates are never auto-closed."
        ),
        "inputSchema": EMPTY,
        "_handler": handle_list_contradiction_candidates,
    },
]
