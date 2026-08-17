"""
Regression test — elevated bug #3 (fork-elevated-bugs-brief.md): export_graph mis-maps
node/edge properties on the FalkorDB backend.

Root cause: mcp/tools/export.py:handle_export_graph's default ("json") branch collects
edges via ``if hasattr(graph, "find_edges"): edges = list(graph.find_edges())`` — but
FalkorDBSessionGraph (mcp/graph_backend.py) has no ``find_edges`` bulk method at all (only
``edges_of(node_id)``, the same per-node edge-provenance surface get_provenance already reads
— see mcp/tools/export.py:handle_get_provenance). So ``hasattr(graph, "find_edges")`` is
False, and the exported "edges" list is always empty on this backend, however many real edges
the graph holds. Node export was already correct (find_nodes() was fixed by the earlier
.properties/_node_props commit family, e78f6bd/6e5e7b1/bbcdd56) — only the edge side needed
the same "walk edges_of() rather than assume a bulk method" pattern.

Uses a dedicated scratch graph name (never a canonical key) per the fork's write-path test
convention (see tests/test_mcp_falkordb_graph_backend.py's docstring).
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import unittest

import pytest

from mcp.session import get_graph, reset_graph

_HOST = os.environ.get("SEMANTICA_TEST_FALKORDB_HOST", "localhost")
_PORT = int(os.environ.get("SEMANTICA_TEST_FALKORDB_PORT", "6379"))
_GRAPH_NAME = "test_elevated_bugs_scratch"


def _falkordb_reachable() -> bool:
    try:
        from falkordb import FalkorDB

        FalkorDB(host=_HOST, port=_PORT).list_graphs()
        return True
    except Exception:
        return False


@pytest.mark.integration
@unittest.skipUnless(
    _falkordb_reachable(),
    "no reachable FalkorDB/Redis server for the falkordb backend test",
)
class TestMCPExportGraphFalkorDB(unittest.TestCase):
    def setUp(self):
        reset_graph()
        for key in (
            "SEMANTICA_GRAPH_BACKEND",
            "SEMANTICA_GRAPH_HOST",
            "SEMANTICA_GRAPH_PORT",
            "SEMANTICA_GRAPH_NAME",
        ):
            os.environ.pop(key, None)
        self._drop_test_graph()

    def tearDown(self):
        self._drop_test_graph()
        reset_graph()
        for key in (
            "SEMANTICA_GRAPH_BACKEND",
            "SEMANTICA_GRAPH_HOST",
            "SEMANTICA_GRAPH_PORT",
            "SEMANTICA_GRAPH_NAME",
        ):
            os.environ.pop(key, None)

    def _drop_test_graph(self):
        from semantica.graph_store.falkordb_store import FalkorDBStore

        store = FalkorDBStore(host=_HOST, port=_PORT, graph_name=_GRAPH_NAME)
        try:
            store.connect()
            store.delete_graph(_GRAPH_NAME)
        except Exception:
            try:
                from falkordb import FalkorDB

                FalkorDB(host=_HOST, port=_PORT).connection.delete(_GRAPH_NAME)
            except Exception:
                pass
        finally:
            store.close()

    def _bind_env(self):
        os.environ["SEMANTICA_GRAPH_BACKEND"] = "falkordb"
        os.environ["SEMANTICA_GRAPH_HOST"] = _HOST
        os.environ["SEMANTICA_GRAPH_PORT"] = str(_PORT)
        os.environ["SEMANTICA_GRAPH_NAME"] = _GRAPH_NAME

    def test_export_graph_json_includes_real_edges(self):
        from mcp.tools.export import handle_export_graph

        self._bind_env()
        graph = get_graph()
        graph.add_node(node_id="exp-a", node_type="Entity", content="A")
        graph.add_node(node_id="exp-b", node_type="Entity", content="B")
        graph.add_edge(
            source_id="exp-a",
            target_id="exp-b",
            edge_type="RELATED_TO",
            metadata={"note": "export must round-trip this"},
        )

        result = handle_export_graph({"format": "json"})

        self.assertEqual(result.get("format"), "json")
        data = result["data"]
        self.assertEqual(data["meta"]["node_count"], 2)
        self.assertEqual(len(data["nodes"]), 2)

        edges = data["edges"]
        self.assertEqual(len(edges), 1, edges)
        self.assertEqual(data["meta"]["edge_count"], 1)
        edge = edges[0]
        self.assertEqual(edge["source"], "exp-a")
        self.assertEqual(edge["target"], "exp-b")
        self.assertEqual(edge["type"], "RELATED_TO")
        self.assertEqual(edge["metadata"].get("note"), "export must round-trip this")

    def test_export_graph_json_no_duplicate_edges_across_node_iteration(self):
        """edges_of() reports each edge from both endpoints (direction 'out' at the
        source, 'in' at the target) -- the fix must not double-count when walking
        every node's outbound edges."""
        from mcp.tools.export import handle_export_graph

        self._bind_env()
        graph = get_graph()
        graph.add_node(node_id="dup-a", node_type="Entity", content="A")
        graph.add_node(node_id="dup-b", node_type="Entity", content="B")
        graph.add_node(node_id="dup-c", node_type="Entity", content="C")
        graph.add_edge(source_id="dup-a", target_id="dup-b", edge_type="RELATED_TO")
        graph.add_edge(source_id="dup-b", target_id="dup-c", edge_type="RELATED_TO")

        result = handle_export_graph({"format": "json"})
        edges = result["data"]["edges"]
        self.assertEqual(len(edges), 2, edges)


if __name__ == "__main__":
    unittest.main()
