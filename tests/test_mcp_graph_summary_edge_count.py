"""
Regression test for the get_graph_summary edge_count bug: after a
successful add_relationship, get_graph_summary kept reporting
edge_count: 0. Root cause was mcp/tools/graph.py (and the identical
duplication in mcp/resources/registry.py) gating the count behind
`hasattr(graph, "edge_count")` — a method ContextGraph
(semantica/context/context_graph.py) never had, only `stats()["edge_count"]`
(and `find_edges()`). The check was therefore always False and the count
silently defaulted to 0. Both call sites now go through the shared
mcp.session.get_edge_count() helper.
"""

import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import unittest

from mcp.resources.registry import handle_resource_read
from mcp.session import get_edge_count, reset_graph
from mcp.tools.graph import (
    handle_add_entity,
    handle_add_relationship,
    handle_get_graph_summary,
)


class TestMCPGraphSummaryEdgeCount(unittest.TestCase):
    def setUp(self):
        reset_graph()

    def tearDown(self):
        reset_graph()

    def _seed_one_edge(self):
        handle_add_entity({"id": "a", "type": "Entity"})
        handle_add_entity({"id": "b", "type": "Entity"})
        rel = handle_add_relationship(
            {"source": "a", "target": "b", "type": "RELATED_TO"}
        )
        self.assertEqual(rel.get("status"), "added", rel)

    def test_edge_count_is_zero_before_any_relationship(self):
        handle_add_entity({"id": "solo", "type": "Entity"})
        summary = handle_get_graph_summary({})
        self.assertEqual(summary["node_count"], 1)
        self.assertEqual(summary["edge_count"], 0)

    def test_edge_count_reflects_added_relationship(self):
        self._seed_one_edge()
        summary = handle_get_graph_summary({})
        self.assertEqual(summary["node_count"], 2)
        self.assertEqual(summary["edge_count"], 1)

    def test_edge_count_increments_across_multiple_relationships(self):
        handle_add_entity({"id": "a", "type": "Entity"})
        handle_add_entity({"id": "b", "type": "Entity"})
        handle_add_entity({"id": "c", "type": "Entity"})
        handle_add_relationship({"source": "a", "target": "b", "type": "RELATED_TO"})
        handle_add_relationship({"source": "b", "target": "c", "type": "RELATED_TO"})
        summary = handle_get_graph_summary({})
        self.assertEqual(summary["edge_count"], 2)

    def test_graph_summary_resource_agrees_with_the_tool(self):
        """semantica://graph/summary shares the same underlying bug/fix."""
        self._seed_one_edge()
        resource = handle_resource_read("semantica://graph/summary")
        data = json.loads(resource["text"])
        self.assertEqual(data["edge_count"], 1)

    def test_get_edge_count_helper_uses_stats_source_of_truth(self):
        class FakeGraph:
            def stats(self):
                return {"node_count": 5, "edge_count": 3}

        self.assertEqual(get_edge_count(FakeGraph()), 3)

    def test_get_edge_count_helper_defaults_to_zero_without_a_source(self):
        class BarebonesGraph:
            pass

        self.assertEqual(get_edge_count(BarebonesGraph()), 0)


if __name__ == "__main__":
    unittest.main()
