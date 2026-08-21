"""Regression test for the get_graph_analytics edge_count bug in
``semantica.mcp_server``.

``_tool_get_graph_analytics`` used to compute
``getattr(graph, "edge_count", lambda: 0)()`` — but ContextGraph
(semantica/context/context_graph.py) has no ``edge_count``
method/attribute, only ``stats()["edge_count"]`` (and ``find_edges()``),
so the getattr default always fired and the tool reported
``edge_count: 0`` no matter how many edges the graph held.  The count now
goes through ``mcp_server._get_edge_count``, which prefers
``stats()["edge_count"]`` with fallbacks.  This mirrors the equivalent
fix in the standalone ``mcp/`` server (mcp/session.py:get_edge_count,
covered by tests/test_mcp_graph_summary_edge_count.py).

The end-to-end test patches CentralityCalculator/CommunityDetector with
benign fakes: calculate_pagerank currently raises on ContextGraph (a
separate, pre-existing issue), and patching isolates the edge_count
regression under test.
"""

import os
import unittest
from unittest import mock

from semantica import mcp_server


class TestMCPServerEdgeCount(unittest.TestCase):
    def setUp(self):
        self._saved_kg_path = os.environ.pop("SEMANTICA_KG_PATH", None)
        mcp_server._graph = None

    def tearDown(self):
        mcp_server._graph = None
        if self._saved_kg_path is not None:
            os.environ["SEMANTICA_KG_PATH"] = self._saved_kg_path

    def _seed_one_edge(self):
        mcp_server._tool_add_entity({"id": "a", "type": "Entity"})
        mcp_server._tool_add_entity({"id": "b", "type": "Entity"})
        rel = mcp_server._tool_add_relationship(
            {"source": "a", "target": "b", "type": "RELATED_TO"}
        )
        self.assertEqual(rel.get("status"), "added", rel)

    # ------------------------------------------------------------------ #
    # _get_edge_count helper
    # ------------------------------------------------------------------ #

    def test_helper_uses_stats_source_of_truth(self):
        class FakeGraph:
            def stats(self):
                return {"node_count": 5, "edge_count": 3}

        self.assertEqual(mcp_server._get_edge_count(FakeGraph()), 3)

    def test_helper_falls_back_to_edge_count_attribute(self):
        class NoStatsGraph:
            def edge_count(self):
                return 7

        self.assertEqual(mcp_server._get_edge_count(NoStatsGraph()), 7)

    def test_helper_falls_back_to_find_edges(self):
        class FindEdgesGraph:
            def find_edges(self):
                return [{"source": "a", "target": "b"}]

        self.assertEqual(mcp_server._get_edge_count(FindEdgesGraph()), 1)

    def test_helper_defaults_to_zero_without_a_source(self):
        class BarebonesGraph:
            pass

        self.assertEqual(mcp_server._get_edge_count(BarebonesGraph()), 0)

    def test_helper_counts_edges_on_a_real_context_graph(self):
        """The regression itself: ContextGraph has no edge_count member, so
        the old getattr expression always returned 0 for it."""
        self._seed_one_edge()
        self.assertEqual(mcp_server._get_edge_count(mcp_server._get_graph()), 1)

    # ------------------------------------------------------------------ #
    # get_graph_analytics end to end
    # ------------------------------------------------------------------ #

    def _analytics_with_fake_algorithms(self):
        class _FakeCentrality:
            def calculate_pagerank(self, graph):
                return {"a": 0.5, "b": 0.5}

        class _FakeCommunity:
            def detect_communities(self, graph):
                return [["a", "b"]]

        with mock.patch("semantica.kg.CentralityCalculator", _FakeCentrality), \
                mock.patch("semantica.kg.CommunityDetector", _FakeCommunity):
            return mcp_server._tool_get_graph_analytics({})

    def test_analytics_edge_count_reflects_added_relationship(self):
        self._seed_one_edge()
        analytics = self._analytics_with_fake_algorithms()
        self.assertNotIn("error", analytics)
        self.assertEqual(analytics["node_count"], 2)
        self.assertEqual(analytics["edge_count"], 1)

    def test_analytics_edge_count_is_zero_before_any_relationship(self):
        mcp_server._tool_add_entity({"id": "solo", "type": "Entity"})
        analytics = self._analytics_with_fake_algorithms()
        self.assertNotIn("error", analytics)
        self.assertEqual(analytics["edge_count"], 0)


if __name__ == "__main__":
    unittest.main()
