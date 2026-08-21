"""
Integration test for the supersession bridge (specs/kg/supersession-spec.md)
over the persistent FalkorDB graph binding (SEMANTICA_GRAPH_BACKEND=falkordb).

Marked `integration` (see pyproject.toml's pytest marker registration —
deselect with `-m "not integration"`) because it requires a reachable
FalkorDB/Redis server; it skips cleanly rather than failing when one isn't
available.

Uses graph name "mcp_supersede_test" ONLY, and deletes only that graph in
setUp/tearDown via FalkorDBStore.delete_graph — mirrors
tests/test_mcp_falkordb_graph_backend.py's "mcp_upgrade_test" pattern
exactly; never touches any other graph on the server (in particular: never
world_v1, never trading_v1).
"""

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import unittest

import pytest

from mcp.session import get_ontology, get_graph, reset_graph

_HOST = os.environ.get("SEMANTICA_TEST_FALKORDB_HOST", "localhost")
_PORT = int(os.environ.get("SEMANTICA_TEST_FALKORDB_PORT", "6379"))
_GRAPH_NAME = "mcp_supersede_test"

# Same shape as tests/test_mcp_supersession_rules.py's fixture — kept
# independent (self-contained) rather than shared, per this repo's existing
# convention of each MCP test file carrying its own minimal ontology fixture.
_SAMPLE_ONTOLOGY = {
    "uri": "https://example.invalid/ontology/supersession-falkordb-sample/",
    "name": "MCPSupersessionFalkorDBSampleOntology",
    "version": "1.0",
    "classes": [{"name": "Project"}, {"name": "Partition"}],
    "properties": [
        {
            "name": "UNDER",
            "type": "object",
            "domain": ["Project"],
            "range": ["Partition"],
            "metadata": {"enforced": False, "single_valued": True},
        },
        {
            "name": "MENTIONS",
            "type": "object",
            "domain": ["Project"],
            "range": ["Project"],
            "metadata": {"enforced": False, "single_valued": False},
        },
    ],
}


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
    "no reachable FalkorDB/Redis server for the supersession falkordb test",
)
class TestMCPSupersessionFalkorDB(unittest.TestCase):
    def setUp(self):
        reset_graph()
        for key in (
            "SEMANTICA_GRAPH_BACKEND",
            "SEMANTICA_GRAPH_HOST",
            "SEMANTICA_GRAPH_PORT",
            "SEMANTICA_GRAPH_NAME",
            "SEMANTICA_ONTOLOGY",
        ):
            os.environ.pop(key, None)
        self._drop_test_graph()

        fd, self._ontology_path = tempfile.mkstemp(
            suffix=".json", prefix="mcp_supersession_falkordb_"
        )
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(_SAMPLE_ONTOLOGY, f)

    def tearDown(self):
        self._drop_test_graph()
        reset_graph()
        for key in (
            "SEMANTICA_GRAPH_BACKEND",
            "SEMANTICA_GRAPH_HOST",
            "SEMANTICA_GRAPH_PORT",
            "SEMANTICA_GRAPH_NAME",
            "SEMANTICA_ONTOLOGY",
        ):
            os.environ.pop(key, None)
        try:
            os.remove(self._ontology_path)
        except OSError:
            pass

    def _drop_test_graph(self):
        """Best-effort delete of ONLY the "mcp_supersede_test" graph.

        Two fallback layers, matching test_mcp_falkordb_graph_backend.py:
        under heavy parallel load a FalkorDB operation can be interrupted
        mid-flight and leave the graph registered with an "empty key" —
        GRAPH.DELETE then fails with "Invalid graph operation on empty key"
        even though the graph still shows up in GRAPH.LIST. A raw key
        delete on that exact name clears it.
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

    def _bind_env(self):
        os.environ["SEMANTICA_GRAPH_BACKEND"] = "falkordb"
        os.environ["SEMANTICA_GRAPH_HOST"] = _HOST
        os.environ["SEMANTICA_GRAPH_PORT"] = str(_PORT)
        os.environ["SEMANTICA_GRAPH_NAME"] = _GRAPH_NAME
        os.environ["SEMANTICA_ONTOLOGY"] = self._ontology_path
        reset_graph()  # force get_ontology()/get_graph() to re-read the env

    def _query_under_row(self, source: str, target: str):
        from semantica.graph_store.falkordb_store import FalkorDBStore

        store = FalkorDBStore(host=_HOST, port=_PORT, graph_name=_GRAPH_NAME)
        store.connect()
        try:
            result = store.execute_query(
                "MATCH (a)-[r:UNDER]->(b) WHERE a.semantica_id = $s AND b.semantica_id = $t "
                "RETURN r.valid_from, r.valid_until, r.superseded_at, r.superseded_by, r.source",
                {"s": source, "t": target},
            )
            records = result.get("records") or []
            return records[0] if records else None
        finally:
            store.close()

    # -- rule 1: atomic close, proved directly against FalkorDB --------------

    def test_single_valued_supersession_atomic_close_on_falkordb(self):
        from mcp.tools.graph import handle_add_entity, handle_add_relationship

        self._bind_env()
        self.assertIsNotNone(get_ontology())

        handle_add_entity({"id": "weave-sst", "type": "Project"})
        handle_add_entity({"id": "our-stuff-sst", "type": "Partition"})
        handle_add_entity({"id": "seam-holding-sst", "type": "Partition"})

        r1 = handle_add_relationship(
            {"source": "weave-sst", "target": "our-stuff-sst", "type": "UNDER"}
        )
        self.assertNotIn("error", r1)
        self.assertNotIn("superseded", r1)

        r2 = handle_add_relationship(
            {"source": "weave-sst", "target": "seam-holding-sst", "type": "UNDER"}
        )
        self.assertNotIn("error", r2)
        superseded = r2.get("superseded")
        self.assertIsNotNone(superseded, "the live UNDER edge must have closed")
        self.assertEqual(superseded["count"], 1)
        self.assertTrue(superseded.get("superseded_by"))

        old_row = self._query_under_row("weave-sst", "our-stuff-sst")
        new_row = self._query_under_row("weave-sst", "seam-holding-sst")
        self.assertIsNotNone(old_row)
        self.assertIsNotNone(new_row)
        old_valid_from, old_valid_until, old_superseded_at, old_superseded_by, old_source = old_row
        new_valid_from, new_valid_until, _new_superseded_at, _new_superseded_by, _new_source = new_row

        # THE atomic-close proof, verified directly against FalkorDB (not
        # through the adapter): old edge closed, new edge live, and the
        # closing instant is IDENTICAL to the new edge's opening instant.
        self.assertIsNotNone(old_valid_until, "old edge must be closed")
        self.assertIsNone(new_valid_until, "new edge must be live")
        self.assertEqual(old_valid_until, new_valid_from)
        self.assertEqual(old_valid_until, old_superseded_at)
        self.assertTrue(old_superseded_by)
        self.assertIn("weave-sst", old_superseded_by)
        self.assertIn("seam-holding-sst", old_superseded_by)
        self.assertTrue(old_source)

    def test_third_edge_closes_only_the_currently_live_one_on_falkordb(self):
        from mcp.tools.graph import handle_add_entity, handle_add_relationship

        self._bind_env()
        for nid, ntype in (
            ("weave-sst3", "Project"),
            ("our-stuff-sst3", "Partition"),
            ("seam-holding-sst3", "Partition"),
            ("our-knowable-sst3", "Partition"),
        ):
            handle_add_entity({"id": nid, "type": ntype})

        handle_add_relationship(
            {"source": "weave-sst3", "target": "our-stuff-sst3", "type": "UNDER"}
        )
        handle_add_relationship(
            {"source": "weave-sst3", "target": "seam-holding-sst3", "type": "UNDER"}
        )
        r3 = handle_add_relationship(
            {"source": "weave-sst3", "target": "our-knowable-sst3", "type": "UNDER"}
        )
        self.assertEqual(r3["superseded"]["count"], 1)

        first = self._query_under_row("weave-sst3", "our-stuff-sst3")
        second = self._query_under_row("weave-sst3", "seam-holding-sst3")
        third = self._query_under_row("weave-sst3", "our-knowable-sst3")

        self.assertIsNotNone(first[1], "first edge stays closed")
        self.assertIsNotNone(second[1], "second edge is now closed too")
        self.assertIsNone(third[1], "only the third edge is live")
        # First edge's superseded_by must still name its ORIGINAL successor
        # (seam-holding) — the third supersession must not have re-touched it.
        self.assertIn("seam-holding-sst3", first[3])
        self.assertNotIn("our-knowable-sst3", first[3])

    # -- rule 2: contradiction candidates, never auto-closed ------------------

    def test_multi_valued_contradiction_candidate_on_falkordb(self):
        from mcp.tools.graph import (
            handle_add_entity,
            handle_add_relationship,
            handle_list_contradiction_candidates,
        )

        self._bind_env()
        handle_add_entity({"id": "weave-sstm", "type": "Project"})
        handle_add_entity({"id": "crypto-bot-sstm", "type": "Project"})
        handle_add_entity({"id": "synablunt-sstm", "type": "Project"})

        r1 = handle_add_relationship(
            {"source": "weave-sstm", "target": "crypto-bot-sstm", "type": "MENTIONS"}
        )
        r2 = handle_add_relationship(
            {"source": "weave-sstm", "target": "synablunt-sstm", "type": "MENTIONS"}
        )
        self.assertNotIn("contradiction_candidate", r1)
        candidate = r2.get("contradiction_candidate")
        self.assertIsNotNone(candidate)
        self.assertEqual(candidate["conflicts_with_targets"], ["crypto-bot-sstm"])

        listed = handle_list_contradiction_candidates({})
        self.assertEqual(listed["count"], 1)

        # Never auto-closed — both MENTIONS edges must remain live in FalkorDB.
        from semantica.graph_store.falkordb_store import FalkorDBStore

        store = FalkorDBStore(host=_HOST, port=_PORT, graph_name=_GRAPH_NAME)
        store.connect()
        try:
            result = store.execute_query(
                "MATCH (a)-[r:MENTIONS]->(b) WHERE a.semantica_id = $s "
                "RETURN b.semantica_id, r.valid_until",
                {"s": "weave-sstm"},
            )
            rows = {row[0]: row[1] for row in result.get("records") or []}
        finally:
            store.close()
        self.assertEqual(rows, {"crypto-bot-sstm": None, "synablunt-sstm": None})


if __name__ == "__main__":
    unittest.main()
