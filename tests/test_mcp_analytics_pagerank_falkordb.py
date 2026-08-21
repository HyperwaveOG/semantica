"""
Regression test — elevated bug #4 (fork-elevated-bugs-brief.md): get_graph_analytics'
pagerank leg rejects/mis-filters on the FalkorDB backend.

Root cause: CentralityCalculator.calculate_pagerank() delegates node discovery to
``_filter_nodes_by_labels`` (semantica/kg/centrality_calculator.py:749), which only knows
how to read a networkx-style graph — ``list(graph.nodes())`` gated behind
``hasattr(graph, 'nodes')``. ``FalkorDBSessionGraph`` (mcp/graph_backend.py) has no ``.nodes``
attribute at all (it exposes ``find_nodes()`` instead, the same narrow interface
ContextGraph and every other mcp/tools/*.py handler already uses backend-agnostically), so
``_filter_nodes_by_labels`` silently returns ``[]`` and ``calculate_pagerank`` raises
``ValueError("No nodes found matching the specified criteria")`` — wrapped by the outer
try/except into ``RuntimeError: PageRank calculation failed: No nodes found matching the
specified criteria`` — for every FalkorDB-backed graph, however many real nodes it holds.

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
class TestMCPAnalyticsPagerankFalkorDB(unittest.TestCase):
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
        """Best-effort delete of ONLY the scratch test graph — see
        test_mcp_falkordb_graph_backend.py's _drop_test_graph for why the raw-key
        fallback exists (interrupted GRAPH.DELETE under parallel test runs)."""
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

    def test_calculate_pagerank_runs_on_falkordb_backend(self):
        from semantica.kg import CentralityCalculator

        self._bind_env()
        graph = get_graph()
        graph.add_node(node_id="pr-a", node_type="Entity", content="A")
        graph.add_node(node_id="pr-b", node_type="Entity", content="B")
        graph.add_node(node_id="pr-c", node_type="Entity", content="C")
        graph.add_edge(source_id="pr-a", target_id="pr-b", edge_type="RELATED_TO")
        graph.add_edge(source_id="pr-b", target_id="pr-c", edge_type="RELATED_TO")

        result = CentralityCalculator().calculate_pagerank(graph)

        self.assertIn("centrality", result)
        self.assertEqual(set(result["centrality"].keys()), {"pr-a", "pr-b", "pr-c"})
        self.assertTrue(all(v > 0 for v in result["centrality"].values()))

    def test_handle_get_graph_analytics_pagerank_leg_succeeds(self):
        from mcp.tools.graph import handle_add_entity, handle_add_relationship, handle_get_graph_analytics

        self._bind_env()
        handle_add_entity({"id": "pr2-a", "label": "A", "type": "Entity"})
        handle_add_entity({"id": "pr2-b", "label": "B", "type": "Entity"})
        handle_add_relationship({"source": "pr2-a", "target": "pr2-b", "type": "RELATED_TO"})

        result = handle_get_graph_analytics({"metrics": ["pagerank"]})

        self.assertNotIn("pagerank_error", result, result)
        self.assertIn("pagerank", result)
        ranked_ids = {item[0] for item in result["pagerank"]}
        self.assertEqual(ranked_ids, {"pr2-a", "pr2-b"})


if __name__ == "__main__":
    unittest.main()
