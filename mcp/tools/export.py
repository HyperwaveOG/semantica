"""
Export tools — graph export (JSON/RDF/CSV/GraphML/Parquet) and provenance.
"""

from __future__ import annotations

import logging

from mcp.schemas import EXPORT_GRAPH, GET_PROVENANCE
from mcp.session import get_graph

log = logging.getLogger("semantica.mcp.tools.export")

_FORMAT_ALIASES: dict[str, str] = {
    "ttl": "turtle",
    "turtle": "turtle",
    "nt": "nt",
    "xml": "xml",
    "json-ld": "json-ld",
    "jsonld": "json-ld",
}


def handle_export_graph(args: dict) -> dict:
    """Export the knowledge graph to a structured format."""
    fmt = str(args.get("format", "json")).lower().strip()
    include_metadata = bool(args.get("include_metadata", True))
    try:
        graph = get_graph()

        if fmt == "json":
            nodes = list(graph.find_nodes())
            edges: list = []
            if hasattr(graph, "find_edges"):
                try:
                    edges = list(graph.find_edges())
                except Exception as exc:
                    log.debug("Failed to collect edges during JSON export; continuing with empty edges: %s", exc)
            elif hasattr(graph, "edges_of"):
                # FalkorDBSessionGraph (mcp/graph_backend.py) has no bulk
                # find_edges() -- only edges_of(node_id), the same per-node
                # surface handle_get_provenance already reads. Walk every
                # exported node's OUTBOUND edges only (edges_of reports each
                # edge from both endpoints, 'out' at the source / 'in' at the
                # target) and flatten to the same flat {source, target, type,
                # metadata} shape ContextGraph.find_edges() returns.
                try:
                    for n in nodes:
                        node_id = n.get("id") if isinstance(n, dict) else None
                        if not node_id:
                            continue
                        for e in graph.edges_of(node_id, live_only=False):
                            if e.get("direction") != "out":
                                continue
                            props = e.get("properties") or {}
                            edges.append({
                                "source": node_id,
                                "target": e.get("other_id"),
                                "type": e.get("type"),
                                "weight": props.get("weight", 1.0),
                                "metadata": props.get("metadata", {}) or {},
                                "valid_from": props.get("valid_from"),
                                "valid_until": props.get("valid_until"),
                            })
                except Exception as exc:
                    log.debug("Failed to collect edges via edges_of during JSON export; continuing with empty edges: %s", exc)
            payload: dict = {"nodes": nodes, "edges": edges}
            if include_metadata:
                payload["meta"] = {
                    "node_count": len(nodes),
                    "edge_count": len(edges),
                    "format": "json",
                }
            return {"format": "json", "data": payload}

        if fmt in ("csv",):
            nodes = list(graph.find_nodes())
            rows = []
            for n in nodes:
                rows.append(",".join([
                    str(n.get("id", "")),
                    str(n.get("label", "")),
                    str(n.get("type", "")),
                ]))
            header = "id,label,type"
            return {"format": "csv", "data": header + "\n" + "\n".join(rows)}

        if fmt in ("graphml",):
            try:
                from semantica.export import GraphMLExporter
                exporter = GraphMLExporter()
                data = exporter.export(graph)
                return {"format": "graphml", "data": data}
            except Exception as exc:
                return {"error": f"GraphML export failed: {exc}"}

        if fmt in ("parquet",):
            try:
                from semantica.export import ParquetExporter
                exporter = ParquetExporter()
                data = exporter.export(graph, include_metadata)
                return {"format": "parquet", "data": str(data)}
            except Exception as exc:
                return {"error": f"Parquet export failed: {exc}"}

        # RDF formats
        rdf_fmt = _FORMAT_ALIASES.get(fmt)
        if rdf_fmt:
            try:
                from semantica.export import RDFExporter
                rdf_str = RDFExporter().export_to_rdf(graph, format=rdf_fmt)
                return {"format": rdf_fmt, "data": rdf_str}
            except Exception as exc:
                return {"error": f"RDF export failed: {exc}"}

        return {"error": f"Unsupported format '{fmt}'. Supported: json, csv, graphml, parquet, turtle, nt, xml, json-ld"}

    except Exception as exc:
        log.exception("export_graph failed")
        return {"error": str(exc)}


def handle_get_provenance(args: dict) -> dict:
    """Retrieve the provenance / audit history for a node."""
    node_id = args.get("node_id", "").strip()
    if not node_id:
        return {"error": "node_id is required", "provenance": []}
    include_metadata = bool(args.get("include_metadata", True))
    try:
        graph = get_graph()

        # Try ProvenanceTracker first
        try:
            from semantica.kg import ProvenanceTracker
            tracker = ProvenanceTracker()
            records = tracker.get_provenance(node_id)
            result = records if isinstance(records, list) else list(records)
        except (ImportError, AttributeError):
            result = []

        # EDGE-LEVEL provenance (the FalkorDB-backed convention): each claim's anchor,
        # source_file, and stamps live in edge properties, and FROM_SOURCE edges point at
        # Source nodes. The in-memory ProvenanceTracker knows nothing about them, so an
        # empty tracker answer on a backend that CAN report edges is not "no provenance".
        if not result and hasattr(graph, "edges_of"):
            for e in graph.edges_of(node_id):
                props = e.get("properties") or {}
                meta = props.get("metadata") if isinstance(props.get("metadata"), dict) else {}
                record = {
                    "claim": f"{e['type']} {'->' if e['direction'] == 'out' else '<-'} "
                             f"{e.get('other_label') or e.get('other_id')}",
                    "source": meta.get("source_file") or meta.get("source")
                              or props.get("source_file") or props.get("source") or "",
                    "anchor": meta.get("anchor") or props.get("anchor") or "",
                    "ingested_at": meta.get("ingested_at") or props.get("ingested_at") or "",
                }
                result.append(record)

        if not result:
            # Last resort: provenance-ish fields on the node itself.
            node = graph.find_node(node_id) if hasattr(graph, "find_node") else None
            if node:
                prov = node.get("provenance") or node.get("source") or node.get("metadata", {})
                result = [prov] if prov else []

        payload: dict = {"node_id": node_id, "provenance": result, "count": len(result)}
        if include_metadata and result:
            payload["sources"] = list({
                str(r.get("source", r.get("origin", "")))
                for r in result
                if isinstance(r, dict)
            })
        return payload
    except Exception as exc:
        log.exception("get_provenance failed")
        return {"error": str(exc), "provenance": []}


EXPORT_TOOLS = [
    {
        "name": "export_graph",
        "description": (
            "Export the Semantica knowledge graph to JSON, CSV, GraphML, Parquet, "
            "Turtle (RDF), N-Triples, RDF/XML, or JSON-LD."
        ),
        "inputSchema": EXPORT_GRAPH,
        "_handler": handle_export_graph,
    },
    {
        "name": "get_provenance",
        "description": "Retrieve the provenance and audit history for a specific node in the knowledge graph.",
        "inputSchema": GET_PROVENANCE,
        "_handler": handle_get_provenance,
    },
]
