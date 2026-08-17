"""
Regression test — betweenness/degree centrality legs of get_graph_analytics on the
FalkorDB backend (Weave task #33, night-pile: "verify + fix the betweenness/degree
centrality handler legs in the semantica fork").

Mirrors tests/test_mcp_analytics_pagerank_falkordb.py's structure and scratch-graph
convention, but covers TWO stacked bugs found while re-verifying the pagerank lead
against calculate_betweenness_centrality / calculate_degree_centrality
(semantica/kg/centrality_calculator.py) and their mcp/tools/graph.py handler legs:

1. CentralityCalculator._build_adjacency (used by calculate_degree_centrality,
   calculate_betweenness_centrality -- and, as a side effect of the shared helper,
   calculate_closeness_centrality/calculate_eigenvector_centrality, though those
   aren't MCP-exposed) only recognises a graph via ``.relationships`` /
   ``.get_relationships()`` / being a plain dict / a non-callable ``.edges`` list
   (the ContextGraph shape). ``FalkorDBSessionGraph`` (mcp/graph_backend.py) has
   NONE of those -- it exposes ``find_nodes()``/``edges_of()`` instead (the same
   narrow interface ``_filter_nodes_by_labels`` was fixed to prefer for pagerank
   in afac4c7). Unlike pagerank's bug, this one does NOT raise: ``relationships``
   silently stays ``[]``, so ``_build_adjacency`` returns an EMPTY adjacency dict
   regardless of how many real nodes/edges the graph holds, and both centrality
   methods report centrality={} / total_nodes=0 for a graph that is not empty.
   Confirmed live against semantica_kg_v1 (3,318 nodes / 11,023 edges):
   ``CentralityCalculator()._build_adjacency(graph)`` returned ``{}``.

2. Once (1) is fixed and the centrality dict is populated,
   mcp/tools/graph.py:handle_get_graph_analytics's betweenness/degree branches
   (like the pre-afac4c7 pagerank branch) call ``.items()`` directly on the outer
   ``{"centrality": {...}, "rankings": [...]}`` return shape instead of reading
   the "centrality" sub-dict, so ``sorted(..., key=lambda x: x[1])`` ends up
   comparing a dict against a list (or a list against an int, depending on dict
   key order) and raises "'<' not supported between instances of ...". Confirmed
   live: betweenness -> "'<' not supported between instances of 'dict' and
   'list'"; degree -> "'<' not supported between instances of 'list' and 'int'".

Uses a dedicated scratch graph name (never a canonical key) per the fork's
write-path test convention (see tests/test_mcp_falkordb_graph_backend.py's
docstring).
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import unittest

import pytest

from mcp.session import get_graph, reset_graph

_HOST = os.environ.get("SEMANTICA_TEST_FALKORDB_HOST", "localhost")
_PORT = int(os.environ.get("SEMANTICA_TEST_FALKORDB_PORT", "6379"))
_GRAPH_NAME = "test_centrality_legs_scratch"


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
class TestMCPAnalyticsBetweennessDegreeFalkorDB(unittest.TestCase):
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

    # -- bug (1): _build_adjacency must actually see FalkorDB-backed edges --

    def test_calculate_betweenness_centrality_sees_real_edges_on_falkordb_backend(self):
        from semantica.kg import CentralityCalculator

        self._bind_env()
        graph = get_graph()
        graph.add_node(node_id="bc-a", node_type="Entity", content="A")
        graph.add_node(node_id="bc-b", node_type="Entity", content="B")
        graph.add_node(node_id="bc-c", node_type="Entity", content="C")
        graph.add_edge(source_id="bc-a", target_id="bc-b", edge_type="RELATED_TO")
        graph.add_edge(source_id="bc-b", target_id="bc-c", edge_type="RELATED_TO")

        result = CentralityCalculator().calculate_betweenness_centrality(graph)

        self.assertIn("centrality", result)
        # bc-b sits between bc-a and bc-c -- it must show up with a non-zero score,
        # not an empty dict from a _build_adjacency that never saw the edges.
        self.assertEqual(set(result["centrality"].keys()), {"bc-a", "bc-b", "bc-c"})
        self.assertGreater(result["centrality"]["bc-b"], 0.0)

    def test_calculate_degree_centrality_sees_real_edges_on_falkordb_backend(self):
        from semantica.kg import CentralityCalculator

        self._bind_env()
        graph = get_graph()
        graph.add_node(node_id="dc-a", node_type="Entity", content="A")
        graph.add_node(node_id="dc-b", node_type="Entity", content="B")
        graph.add_node(node_id="dc-c", node_type="Entity", content="C")
        graph.add_edge(source_id="dc-a", target_id="dc-b", edge_type="RELATED_TO")
        graph.add_edge(source_id="dc-b", target_id="dc-c", edge_type="RELATED_TO")

        result = CentralityCalculator().calculate_degree_centrality(graph)

        self.assertIn("centrality", result)
        self.assertEqual(result.get("total_nodes"), 3)
        self.assertEqual(set(result["centrality"].keys()), {"dc-a", "dc-b", "dc-c"})
        self.assertTrue(all(v > 0 for v in result["centrality"].values()))

    # -- bug (2): the handler leg must read the "centrality" sub-dict, not sort
    #    the outer {"centrality": ..., "rankings": ...} return shape directly --

    def test_handle_get_graph_analytics_betweenness_leg_succeeds(self):
        from mcp.tools.graph import handle_add_entity, handle_add_relationship, handle_get_graph_analytics

        self._bind_env()
        handle_add_entity({"id": "bc2-a", "label": "A", "type": "Entity"})
        handle_add_entity({"id": "bc2-b", "label": "B", "type": "Entity"})
        handle_add_relationship({"source": "bc2-a", "target": "bc2-b", "type": "RELATED_TO"})

        result = handle_get_graph_analytics({"metrics": ["betweenness"]})

        self.assertNotIn("betweenness_error", result, result)
        self.assertIn("betweenness", result)
        ranked_ids = {item[0] for item in result["betweenness"]}
        self.assertEqual(ranked_ids, {"bc2-a", "bc2-b"})

    def test_handle_get_graph_analytics_degree_leg_succeeds(self):
        from mcp.tools.graph import handle_add_entity, handle_add_relationship, handle_get_graph_analytics

        self._bind_env()
        handle_add_entity({"id": "dc2-a", "label": "A", "type": "Entity"})
        handle_add_entity({"id": "dc2-b", "label": "B", "type": "Entity"})
        handle_add_relationship({"source": "dc2-a", "target": "dc2-b", "type": "RELATED_TO"})

        result = handle_get_graph_analytics({"metrics": ["degree"]})

        self.assertNotIn("degree_error", result, result)
        self.assertIn("degree", result)
        ranked_ids = {item[0] for item in result["degree"]}
        self.assertEqual(ranked_ids, {"dc2-a", "dc2-b"})


if __name__ == "__main__":
    unittest.main()
