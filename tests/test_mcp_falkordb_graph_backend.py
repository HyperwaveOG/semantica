"""
Integration test for the persistent FalkorDB graph binding
(SEMANTICA_GRAPH_BACKEND=falkordb + SEMANTICA_GRAPH_HOST/PORT/NAME).

Marked `integration` (see pyproject.toml's pytest marker registration —
deselect with `-m "not integration"`) because it requires a reachable
FalkorDB/Redis server; it skips cleanly rather than failing when one
isn't available.

Uses graph name "mcp_upgrade_test" ONLY, and deletes only that graph in
tearDown via FalkorDBStore.delete_graph — never touches any other graph
on the server (in particular: never world_v1, never trading_v1).
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import unittest

import pytest

from mcp.session import get_graph, reset_graph

_HOST = os.environ.get("SEMANTICA_TEST_FALKORDB_HOST", "localhost")
_PORT = int(os.environ.get("SEMANTICA_TEST_FALKORDB_PORT", "6379"))
_GRAPH_NAME = "mcp_upgrade_test"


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
class TestMCPFalkorDBGraphBackend(unittest.TestCase):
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
        """Best-effort delete of ONLY the "mcp_upgrade_test" graph.

        Two fallback layers, because under heavy parallel load (e.g. the
        full suite run via `pytest -n auto`) a FalkorDB operation can be
        interrupted mid-flight and leave the graph registered with an
        "empty key" — GRAPH.DELETE then fails with "Invalid graph
        operation on empty key" even though the graph still shows up in
        GRAPH.LIST. A raw key delete on that exact name clears it.
        """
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
                pass  # graph didn't exist yet, or server unreachable — fine
        finally:
            store.close()

    def _bind_env(self, *, with_graph_name=True):
        os.environ["SEMANTICA_GRAPH_BACKEND"] = "falkordb"
        os.environ["SEMANTICA_GRAPH_HOST"] = _HOST
        os.environ["SEMANTICA_GRAPH_PORT"] = str(_PORT)
        if with_graph_name:
            os.environ["SEMANTICA_GRAPH_NAME"] = _GRAPH_NAME

    # -- refuse-to-start ----------------------------------------------------

    def test_refuses_to_start_without_graph_name(self):
        """SEMANTICA_GRAPH_NAME must never default to FalkorDBStore's own
        'default' graph — it could collide with a live graph on a shared
        server. Binding must refuse to start rather than silently falling
        back."""
        self._bind_env(with_graph_name=False)
        with self.assertRaises(RuntimeError) as ctx:
            get_graph()
        self.assertIn("SEMANTICA_GRAPH_NAME", str(ctx.exception))

    def test_unset_backend_still_uses_in_memory_graph(self):
        graph = get_graph()
        # In-memory ContextGraph has no `graph_name`; FalkorDBSessionGraph does.
        self.assertFalse(hasattr(graph, "graph_name"))

    # -- bound behaviour, end to end -----------------------------------------

    def test_add_entity_and_relationship_persist_through_falkordb(self):
        from mcp.tools.graph import (
            handle_add_entity,
            handle_add_relationship,
            handle_get_graph_summary,
        )

        self._bind_env()

        r1 = handle_add_entity({"id": "weave-fdb", "label": "Weave", "type": "Project"})
        self.assertEqual(r1.get("status"), "added", r1)
        r2 = handle_add_entity(
            {"id": "crypto-fdb", "label": "Crypto Bot", "type": "Project"}
        )
        self.assertEqual(r2.get("status"), "added", r2)

        rel = handle_add_relationship(
            {
                "source": "weave-fdb",
                "target": "crypto-fdb",
                "type": "RELATED_TO",
                "metadata": {
                    "note": "nested metadata must round-trip through FalkorDB"
                },
            }
        )
        self.assertEqual(rel.get("status"), "added", rel)

        summary = handle_get_graph_summary({})
        self.assertEqual(summary["node_count"], 2)
        self.assertEqual(summary["edge_count"], 1)

        # Confirm it actually landed in FalkorDB itself, independent of the
        # adapter, by querying the graph directly through the store.
        from semantica.graph_store.falkordb_store import FalkorDBStore

        verify_store = FalkorDBStore(host=_HOST, port=_PORT, graph_name=_GRAPH_NAME)
        verify_store.connect()
        try:
            result = verify_store.execute_query("MATCH ()-[r]->() RETURN count(r) as c")
            self.assertEqual(result["records"][0][0], 1)
        finally:
            verify_store.close()

    def test_add_relationship_to_unknown_node_raises(self):
        from mcp.tools.graph import handle_add_relationship

        self._bind_env()
        response = handle_add_relationship(
            {"source": "nope-1", "target": "nope-2", "type": "RELATED_TO"}
        )
        self.assertIn("error", response)

    def test_find_live_edges_returns_edge_properties(self):
        """The falkordb client returns Edge objects, which are NOT iterable —
        `dict(raw) if hasattr(raw, "__iter__") else {}` therefore ALWAYS took
        the `{}` branch, silently dropping every live edge's properties
        (stamps, anchors, metadata). Same bug class as update_node's
        dict(row[1]) crash, but failing silent instead of loud. The fix reads
        the client object's `.properties` first."""
        from mcp.tools.graph import handle_add_entity, handle_add_relationship

        self._bind_env()

        handle_add_entity({"id": "fle-src", "label": "Src", "type": "Project"})
        handle_add_entity({"id": "fle-dst", "label": "Dst", "type": "Project"})
        handle_add_relationship(
            {
                "source": "fle-src",
                "target": "fle-dst",
                "type": "RELATED_TO",
                "metadata": {"note": "live-edge properties must survive"},
            }
        )

        graph = get_graph()
        live = graph.find_live_edges("fle-src", "RELATED_TO")
        self.assertEqual(len(live), 1, live)
        props = live[0]["properties"]
        self.assertTrue(props, "live edge came back with EMPTY properties")
        self.assertIn("live-edge properties must survive", str(props))


if __name__ == "__main__":
    unittest.main()
