"""
Shared graph session — lazy singleton across all tool handlers.

The graph is initialised once on first access and shared for the
lifetime of the MCP server process.  Set SEMANTICA_KG_PATH to
automatically load a persisted graph on start (in-memory backend only).

Backend selection:
    SEMANTICA_GRAPH_BACKEND unset/anything but "falkordb"
        -> in-memory ContextGraph (default, unchanged behaviour).
    SEMANTICA_GRAPH_BACKEND=falkordb
        -> graph operations (add_entity/add_relationship/search_graph/
           get_graph_summary) bind to semantica's own FalkorDBStore.
           Requires SEMANTICA_GRAPH_HOST, SEMANTICA_GRAPH_PORT, and
           SEMANTICA_GRAPH_NAME to all be set — the binding refuses to
           start otherwise. SEMANTICA_GRAPH_NAME is never defaulted:
           FalkorDBStore's own default graph name ("default") can collide
           with a live graph on a shared server.

Ontology gating (ontology-before-ingest):
    SEMANTICA_ONTOLOGY, when set, names a semantica-format ontology JSON
    file. It is loaded once (lazily, on first access — see get_ontology())
    and used by mcp/tools/graph.py to validate every add_relationship
    call. Unset -> no ontology, current permissive behaviour, unchanged.

Contradiction-candidate staging (specs/kg/supersession-spec.md rule 2,
"semi-automatic means the candidate queue is automatic; the closing is
not"): a session-scoped list, populated by mcp/tools/graph.py's
handle_add_relationship when a declared-but-not-single-valued relationship
type receives a same-(source, type) edge with a different target (or an
explicit CONTRADICTS type). Never auto-closed here or anywhere in this
module — read via get_contradiction_candidates() / the list_contradiction_
candidates MCP tool, closed only by a human/decision-log action elsewhere.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

log = logging.getLogger("semantica.mcp.session")

_graph: Optional[Any] = None

_ontology: Optional[Any] = None
_ontology_loaded: bool = False

# Contradiction-candidate staging list (supersession-spec.md rule 2). Session-
# scoped, same lifetime as _graph — cleared by reset_graph() for test isolation.
_contradiction_candidates: list = []


def get_graph() -> Any:
    """
    Return the shared graph session object, creating it on first call.

    Backed by an in-memory ContextGraph (advanced_analytics=True) unless
    SEMANTICA_GRAPH_BACKEND=falkordb is set, in which case it is backed by
    semantica's own FalkorDBStore via the FalkorDBSessionGraph adapter.
    """
    global _graph
    if _graph is None:
        backend = os.environ.get("SEMANTICA_GRAPH_BACKEND", "").strip().lower()
        if backend == "falkordb":
            _graph = _init_falkordb_graph()
        else:
            from semantica.context import ContextGraph

            _graph = ContextGraph(advanced_analytics=True)

            kg_path = os.environ.get("SEMANTICA_KG_PATH", "").strip()
            if kg_path and os.path.exists(kg_path):
                try:
                    _graph.load(kg_path)
                    log.info("Graph loaded from %s", kg_path)
                except Exception as exc:
                    log.warning("Could not load graph from %s: %s", kg_path, exc)

    return _graph


def _init_falkordb_graph() -> Any:
    """Build a FalkorDBSessionGraph from SEMANTICA_GRAPH_* env vars.

    Refuses to start (raises RuntimeError) if host/port/graph name are not
    ALL explicitly set — graph_name in particular must never fall back to
    FalkorDBStore's own default ("default"), which may already be a live
    graph on a shared server.
    """
    from mcp.graph_backend import FalkorDBSessionGraph
    from semantica.graph_store.falkordb_store import FalkorDBStore

    host = os.environ.get("SEMANTICA_GRAPH_HOST", "").strip()
    port_raw = os.environ.get("SEMANTICA_GRAPH_PORT", "").strip()
    graph_name = os.environ.get("SEMANTICA_GRAPH_NAME", "").strip()

    missing = [
        name
        for name, value in (
            ("SEMANTICA_GRAPH_HOST", host),
            ("SEMANTICA_GRAPH_PORT", port_raw),
            ("SEMANTICA_GRAPH_NAME", graph_name),
        )
        if not value
    ]
    if missing:
        raise RuntimeError(
            "SEMANTICA_GRAPH_BACKEND=falkordb requires "
            + ", ".join(missing)
            + " to all be set (SEMANTICA_GRAPH_NAME is never defaulted: "
            "FalkorDBStore's default graph name 'default' may collide "
            "with a live graph on a shared server)"
        )

    try:
        port = int(port_raw)
    except ValueError as exc:
        raise RuntimeError(
            f"SEMANTICA_GRAPH_PORT must be an integer, got {port_raw!r}"
        ) from exc

    store = FalkorDBStore(host=host, port=port, graph_name=graph_name)
    store.connect()
    store.select_graph(graph_name)
    log.info("Graph session bound to FalkorDB %s:%s graph=%s", host, port, graph_name)
    return FalkorDBSessionGraph(store, graph_name)


def get_edge_count(graph: Any) -> int:
    """Return the number of edges in *graph*, whatever the backend.

    Prefers ``graph.stats()['edge_count']`` (the source of truth on
    ContextGraph and on FalkorDBSessionGraph), falls back to an
    ``edge_count`` attribute/method if present, then to counting
    ``find_edges()``. Returns 0 if none of those are available, but never
    raises — callers treat this as best-effort reporting.
    """
    try:
        if hasattr(graph, "stats"):
            stats = graph.stats()
            if isinstance(stats, dict) and "edge_count" in stats:
                return int(stats["edge_count"])
        if hasattr(graph, "edge_count"):
            ec = graph.edge_count
            return int(ec() if callable(ec) else ec)
        if hasattr(graph, "find_edges"):
            return len(list(graph.find_edges()))
    except Exception:
        log.exception("Unable to compute edge_count for graph backend %r", type(graph).__name__)
    return 0


def get_ontology() -> Optional[Any]:
    """Return the shared OntologyValidator, loading it on first call.

    Reads SEMANTICA_ONTOLOGY once; returns None (permissive, unchanged
    behaviour) when the env var is unset. A set-but-unloadable path logs a
    warning and also returns None rather than crashing the caller — the
    caller (server initialize) surfaces that loudly via logging, but a
    bad ontology file must not take the whole MCP server down.
    """
    global _ontology, _ontology_loaded
    if not _ontology_loaded:
        env_path = os.environ.get("SEMANTICA_ONTOLOGY", "").strip()
        if env_path:
            from mcp.ontology import OntologyValidator

            try:
                _ontology = OntologyValidator.load(env_path)
                log.info(
                    "Ontology loaded from %s: '%s' (%d declared properties)",
                    env_path, _ontology.name, len(_ontology.properties),
                )
            except Exception:
                log.exception(
                    "Failed to load SEMANTICA_ONTOLOGY=%s; ontology gating disabled",
                    env_path,
                )
                _ontology = None
        _ontology_loaded = True
    return _ontology


def get_contradiction_candidates() -> list:
    """Return a shallow copy of the staged contradiction candidates.

    Never auto-closed — this list only grows (via add_contradiction_candidate)
    until a human/decision-log action resolves an entry elsewhere. Copy is
    returned so callers cannot mutate the live list out from under later
    writers.
    """
    return list(_contradiction_candidates)


def add_contradiction_candidate(record: dict) -> dict:
    """Append *record* to the staging list and return it unchanged."""
    _contradiction_candidates.append(record)
    return record


def reset_graph() -> None:
    """Reset the singletons (mainly useful in tests)."""
    global _graph, _ontology, _ontology_loaded
    if _graph is not None and hasattr(_graph, "close"):
        try:
            _graph.close()
        except Exception:
            log.exception("Error closing graph backend during reset")
    _graph = None
    _ontology = None
    _ontology_loaded = False
    _contradiction_candidates.clear()
