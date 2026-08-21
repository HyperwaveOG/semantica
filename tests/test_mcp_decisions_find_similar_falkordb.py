"""
Regression test — elevated bug #1 (fork-elevated-bugs-brief.md): find_similar_decisions
adapter gap between the decisions family and the FalkorDB graph backend.

Root cause: mcp/tools/decisions.py's handle_query_decisions (query path) and
handle_find_precedents both call ``graph.find_similar_decisions(...)``. That method exists on
``semantica.context.ContextGraph`` (the decisions family's original home -- content-similarity
search over its in-memory ``self._decisions`` index) but was never implemented on
``FalkorDBSessionGraph`` (mcp/graph_backend.py) at all -- calling it raised
``AttributeError: 'FalkorDBSessionGraph' object has no attribute 'find_similar_decisions'``.
The no-query leg of query_decisions (plain find_nodes(node_type="decision") + local
filtering) already worked on this backend; only the similarity-search leg was missing.

Fix: FalkorDBSessionGraph.find_similar_decisions, built on the same find_nodes() surface
every other backend-agnostic mcp/tools/*.py handler already uses, scoring with the same
word-overlap (Jaccard) content-similarity ContextGraph.find_precedents_by_scenario /
_calculate_decision_content_similarity uses, so results are shaped the same way on both
backends: [{"decision": {...}, "similarity": float, "content_similarity": float,
"structural_similarity": float}, ...].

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
class TestMCPDecisionsFindSimilarFalkorDB(unittest.TestCase):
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

    def _seed_decision(self, graph, node_id, scenario, category, outcome, confidence=0.8):
        graph.add_node(
            node_id=node_id,
            node_type="decision",
            content=scenario,
            category=category,
            scenario=scenario,
            outcome=outcome,
            confidence=confidence,
            reasoning=f"reasoning for {node_id}",
        )

    def test_find_similar_decisions_method_exists_on_falkordb_backend(self):
        self._bind_env()
        graph = get_graph()
        self.assertTrue(hasattr(graph, "find_similar_decisions"))
        self.assertTrue(callable(getattr(graph, "find_similar_decisions")))

    def test_handle_find_precedents_returns_similar_decision(self):
        from mcp.tools.decisions import handle_find_precedents

        self._bind_env()
        graph = get_graph()
        self._seed_decision(
            graph, "dec-credit-1", "approve credit limit increase for platinum customer",
            "credit", "approved",
        )
        self._seed_decision(
            graph, "dec-unrelated-1", "schedule quarterly maintenance window",
            "ops", "completed",
        )

        response = handle_find_precedents(
            {"scenario": "credit limit increase request", "max_results": 5}
        )

        self.assertNotIn("error", response, response)
        self.assertGreaterEqual(response["count"], 1)
        ids = {p["decision"]["id"] for p in response["precedents"]}
        self.assertIn("dec-credit-1", ids)
        self.assertNotIn("dec-unrelated-1", ids)

    def test_handle_query_decisions_with_query_text_succeeds(self):
        from mcp.tools.decisions import handle_query_decisions

        self._bind_env()
        graph = get_graph()
        self._seed_decision(
            graph, "dec-credit-2", "approve credit limit increase for platinum customer",
            "credit", "approved",
        )

        response = handle_query_decisions({"query": "credit limit increase"})

        self.assertNotIn("error", response, response)
        self.assertGreaterEqual(response["count"], 1)


if __name__ == "__main__":
    unittest.main()
