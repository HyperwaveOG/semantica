"""
Regression / behaviour test for the supersession bridge
(specs/kg/supersession-spec.md), hermetic leg — in-memory ContextGraph only.

The spec's two rules, both gated on SEMANTICA_ONTOLOGY being configured (no
ontology means no declared `single_valued` flag exists to read, so behaviour
stays fully permissive — unchanged from before this bridge existed):

  Rule 1 (single-valued auto-supersede): when the declared property's
  metadata carries `single_valued: true` (first citizen: UNDER — exactly
  one current parent), an accepted add_relationship for the same
  (source, type) ATOMICALLY closes the existing live edge: `valid_until` /
  `superseded_at` = the new edge's `valid_from` (the SAME instant), plus a
  `superseded_by` pointer and a `source` stamp naming the closing authority.

  Rule 2 (contradiction candidates, never auto-closed): for every other
  declared type, an arriving edge that smells like a replacement (same
  (source, type), different target — or the type is literally CONTRADICTS)
  is accepted AND a contradiction-candidate record is staged
  (mcp/session.py; read via the `list_contradiction_candidates` tool).
  Both edges stay live; nothing is ever auto-closed here.

mcp/tools/graph.py:handle_add_relationship is the enforcement point;
mcp/ontology.py:OntologyValidator.is_single_valued() is the one lookup
helper it calls to pick a branch.
"""

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import unittest

from mcp.ontology import OntologyValidator
from mcp.session import get_contradiction_candidates, get_ontology, get_graph, reset_graph
from mcp.tools.graph import (
    handle_add_entity,
    handle_add_relationship,
    handle_list_contradiction_candidates,
)

# UNDER: single-valued (rule 1). MENTIONS: declared, multi-valued (rule 2).
# CONTRADICTS: declared, multi-valued, no domain/range constraint — exercises
# the "explicit CONTRADICTS type" trigger even with nothing to conflict with.
# NO_FLAG_TYPE: declared but its metadata omits `single_valued` entirely —
# proves the default is rule 2, never a silent rule 1.
_SAMPLE_ONTOLOGY = {
    "uri": "https://example.invalid/ontology/supersession-sample/",
    "name": "MCPSupersessionSampleOntology",
    "version": "1.0",
    "classes": [
        {"name": "Project"},
        {"name": "Partition"},
    ],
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
        {
            "name": "CONTRADICTS",
            "type": "object",
            "domain": None,
            "range": None,
            "metadata": {"enforced": False},
        },
        {
            "name": "NO_FLAG_TYPE",
            "type": "object",
            "domain": None,
            "range": None,
            "metadata": {"enforced": False},
        },
    ],
}


class TestMCPSupersessionRules(unittest.TestCase):
    def setUp(self):
        reset_graph()
        os.environ.pop("SEMANTICA_ONTOLOGY", None)
        fd, self._ontology_path = tempfile.mkstemp(
            suffix=".json", prefix="mcp_supersession_"
        )
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(_SAMPLE_ONTOLOGY, f)

    def tearDown(self):
        os.environ.pop("SEMANTICA_ONTOLOGY", None)
        reset_graph()
        try:
            os.remove(self._ontology_path)
        except OSError:
            pass

    def _enable_ontology(self):
        os.environ["SEMANTICA_ONTOLOGY"] = self._ontology_path
        reset_graph()
        ontology = get_ontology()
        self.assertIsNotNone(ontology, "ontology should have loaded from the fixture file")
        return ontology

    def _live_edge(self, edge_type, source, target):
        for e in get_graph().find_edges(edge_type=edge_type):
            if e["source"] == source and e["target"] == target:
                return e
        return None

    # -- OntologyValidator.is_single_valued() — direct unit coverage ---------

    def test_is_single_valued_true_for_declared_flag(self):
        ontology = OntologyValidator.load(self._ontology_path)
        self.assertTrue(ontology.is_single_valued("UNDER"))

    def test_is_single_valued_false_when_flag_explicitly_false(self):
        ontology = OntologyValidator.load(self._ontology_path)
        self.assertFalse(ontology.is_single_valued("MENTIONS"))

    def test_is_single_valued_false_when_flag_omitted(self):
        ontology = OntologyValidator.load(self._ontology_path)
        self.assertFalse(ontology.is_single_valued("NO_FLAG_TYPE"))

    def test_is_single_valued_false_for_undeclared_type(self):
        ontology = OntologyValidator.load(self._ontology_path)
        self.assertFalse(ontology.is_single_valued("NEVER_DECLARED"))

    # -- Rule 1: single-valued auto-supersede --------------------------------

    def test_first_edge_of_a_single_valued_type_supersedes_nothing(self):
        self._enable_ontology()
        handle_add_entity({"id": "weave", "type": "Project"})
        handle_add_entity({"id": "our-stuff", "type": "Partition"})
        response = handle_add_relationship(
            {"source": "weave", "target": "our-stuff", "type": "UNDER"}
        )
        self.assertNotIn("error", response)
        self.assertNotIn("superseded", response, "nothing live existed to close")
        edge = self._live_edge("UNDER", "weave", "our-stuff")
        self.assertIsNotNone(edge)
        self.assertIsNone(edge["valid_until"], "the only edge must still be live")

    def test_second_edge_atomically_closes_the_first_with_identical_timestamps(self):
        self._enable_ontology()
        handle_add_entity({"id": "weave", "type": "Project"})
        handle_add_entity({"id": "our-stuff", "type": "Partition"})
        handle_add_entity({"id": "seam-holding", "type": "Partition"})

        handle_add_relationship({"source": "weave", "target": "our-stuff", "type": "UNDER"})
        response = handle_add_relationship(
            {"source": "weave", "target": "seam-holding", "type": "UNDER"}
        )

        self.assertNotIn("error", response)
        superseded = response.get("superseded")
        self.assertIsNotNone(superseded, "the live UNDER edge must have been closed")
        self.assertEqual(superseded["count"], 1)
        self.assertTrue(superseded.get("superseded_by"))

        old_edge = self._live_edge("UNDER", "weave", "our-stuff")
        new_edge = self._live_edge("UNDER", "weave", "seam-holding")

        # THE atomic-close proof: old edge closed, new edge created, and the
        # closing instant equals the new edge's opening instant exactly.
        self.assertIsNotNone(old_edge["valid_until"], "old edge must be closed")
        self.assertIsNone(new_edge["valid_until"], "new edge must be live")
        self.assertEqual(old_edge["valid_until"], new_edge["valid_from"])
        self.assertEqual(old_edge["valid_until"], superseded["valid_until"])
        self.assertEqual(
            old_edge["metadata"]["superseded_by"], superseded["superseded_by"]
        )
        self.assertIn("weave", superseded["superseded_by"])
        self.assertIn("seam-holding", superseded["superseded_by"])

    def test_third_edge_closes_only_the_currently_live_one(self):
        """A previously-closed edge must never be re-touched by a later
        supersession — only the edge(s) with valid_until IS NULL close."""
        self._enable_ontology()
        for nid in ("weave", "our-stuff", "seam-holding", "our-knowable"):
            handle_add_entity({"id": nid, "type": "Partition" if nid != "weave" else "Project"})

        handle_add_relationship({"source": "weave", "target": "our-stuff", "type": "UNDER"})
        handle_add_relationship({"source": "weave", "target": "seam-holding", "type": "UNDER"})
        response = handle_add_relationship(
            {"source": "weave", "target": "our-knowable", "type": "UNDER"}
        )

        self.assertEqual(response["superseded"]["count"], 1)

        first = self._live_edge("UNDER", "weave", "our-stuff")
        second = self._live_edge("UNDER", "weave", "seam-holding")
        third = self._live_edge("UNDER", "weave", "our-knowable")

        self.assertIsNotNone(first["valid_until"], "first edge stays closed")
        self.assertIsNotNone(second["valid_until"], "second edge is now closed too")
        self.assertIsNone(third["valid_until"], "only the third edge is live")
        # The first edge's closing stamp must be untouched by the THIRD
        # supersession — it was already closed by the second edge landing,
        # so the third's find-live-edges query must not match it again: its
        # superseded_by pointer still names its ORIGINAL successor
        # (seam-holding), never the third edge (our-knowable).
        self.assertIn("seam-holding", first["metadata"]["superseded_by"])
        self.assertNotIn("our-knowable", first["metadata"]["superseded_by"])
        self.assertIn("our-knowable", second["metadata"]["superseded_by"])

    # -- Rule 2: contradiction candidates, never auto-closed -----------------

    def test_conflicting_target_on_multi_valued_type_stages_candidate_without_closing(self):
        self._enable_ontology()
        handle_add_entity({"id": "weave", "type": "Project"})
        handle_add_entity({"id": "crypto-bot", "type": "Project"})
        handle_add_entity({"id": "synablunt", "type": "Project"})

        r1 = handle_add_relationship({"source": "weave", "target": "crypto-bot", "type": "MENTIONS"})
        r2 = handle_add_relationship({"source": "weave", "target": "synablunt", "type": "MENTIONS"})

        self.assertNotIn("superseded", r1)
        self.assertNotIn("contradiction_candidate", r1)
        candidate = r2.get("contradiction_candidate")
        self.assertIsNotNone(candidate, "a same-(source,type) different-target edge must stage")
        self.assertEqual(candidate["conflicts_with_targets"], ["crypto-bot"])
        self.assertEqual(candidate["new_target"], "synablunt")
        self.assertEqual(candidate["status"], "open")

        # Never auto-closed: both edges must stay live.
        first = self._live_edge("MENTIONS", "weave", "crypto-bot")
        second = self._live_edge("MENTIONS", "weave", "synablunt")
        self.assertIsNone(first["valid_until"])
        self.assertIsNone(second["valid_until"])

    def test_repeating_the_same_target_does_not_stage_a_candidate(self):
        self._enable_ontology()
        handle_add_entity({"id": "weave", "type": "Project"})
        handle_add_entity({"id": "crypto-bot", "type": "Project"})
        handle_add_relationship({"source": "weave", "target": "crypto-bot", "type": "MENTIONS"})
        response = handle_add_relationship(
            {"source": "weave", "target": "crypto-bot", "type": "MENTIONS"}
        )
        self.assertNotIn("contradiction_candidate", response)
        self.assertEqual(get_contradiction_candidates(), [])

    def test_explicit_contradicts_type_stages_even_with_no_prior_edge(self):
        self._enable_ontology()
        handle_add_entity({"id": "claim-a", "type": "Project"})
        handle_add_entity({"id": "claim-b", "type": "Project"})
        response = handle_add_relationship(
            {"source": "claim-a", "target": "claim-b", "type": "CONTRADICTS"}
        )
        candidate = response.get("contradiction_candidate")
        self.assertIsNotNone(candidate)
        self.assertEqual(candidate["conflicts_with_targets"], [])
        self.assertIn("CONTRADICTS", candidate["reason"])

    def test_list_contradiction_candidates_tool_reflects_staged_records(self):
        self._enable_ontology()
        self.assertEqual(handle_list_contradiction_candidates({}), {"candidates": [], "count": 0})
        handle_add_entity({"id": "weave", "type": "Project"})
        handle_add_entity({"id": "crypto-bot", "type": "Project"})
        handle_add_entity({"id": "synablunt", "type": "Project"})
        handle_add_relationship({"source": "weave", "target": "crypto-bot", "type": "MENTIONS"})
        handle_add_relationship({"source": "weave", "target": "synablunt", "type": "MENTIONS"})

        result = handle_list_contradiction_candidates({})
        self.assertEqual(result["count"], 1)
        self.assertEqual(len(result["candidates"]), 1)
        self.assertEqual(result["candidates"][0]["new_target"], "synablunt")

    def test_declared_type_without_single_valued_flag_takes_rule_2_path(self):
        self._enable_ontology()
        handle_add_entity({"id": "x"})
        handle_add_entity({"id": "y"})
        handle_add_entity({"id": "z"})
        handle_add_relationship({"source": "x", "target": "y", "type": "NO_FLAG_TYPE"})
        response = handle_add_relationship({"source": "x", "target": "z", "type": "NO_FLAG_TYPE"})
        self.assertNotIn("superseded", response, "no single_valued flag => never rule 1")
        self.assertIsNotNone(response.get("contradiction_candidate"))

    # -- No ontology configured == unchanged permissive behaviour ------------

    def test_no_ontology_configured_supersession_is_fully_permissive(self):
        self.assertIsNone(get_ontology())
        handle_add_entity({"id": "a"})
        handle_add_entity({"id": "b"})
        handle_add_entity({"id": "c"})
        r1 = handle_add_relationship({"source": "a", "target": "b", "type": "UNDER"})
        r2 = handle_add_relationship({"source": "a", "target": "c", "type": "UNDER"})
        self.assertNotIn("superseded", r1)
        self.assertNotIn("superseded", r2)
        self.assertNotIn("contradiction_candidate", r2)
        self.assertEqual(get_contradiction_candidates(), [])
        # Both edges stay live — no ontology means no supersession at all.
        first = self._live_edge("UNDER", "a", "b")
        second = self._live_edge("UNDER", "a", "c")
        self.assertIsNone(first["valid_until"])
        self.assertIsNone(second["valid_until"])


if __name__ == "__main__":
    unittest.main()
