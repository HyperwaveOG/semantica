"""
Regression / behaviour test for ontology gating (ontology-before-ingest).

When SEMANTICA_ONTOLOGY names a semantica-format ontology JSON
(classes[] + properties[], each property carrying domain/range and a
metadata block with `enforced` / `required_properties`), the MCP session
loads it once (mcp/session.py:get_ontology) and mcp/tools/graph.py's
handle_add_relationship validates every call against it:

  (a) the relationship `type` must be a declared property name;
  (b) when that property's metadata.enforced is true, domain/range are
      checked against the endpoints' resolved node types, and every key
      in metadata.required_properties must be present on the
      relationship's own metadata.

With SEMANTICA_ONTOLOGY unset, behaviour is unchanged (permissive).
"""

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import unittest

from mcp.session import get_ontology, reset_graph
from mcp.tools.graph import handle_add_entity, handle_add_relationship

# Minimal ontology fixture mirroring the semantica-format shape (classes[] +
# properties[] with domain/range/metadata.enforced/metadata.required_properties),
# self-contained so this test doesn't depend on any path outside this repo.
_SAMPLE_ONTOLOGY = {
    "uri": "https://example.invalid/ontology/sample/",
    "name": "MCPGatingSampleOntology",
    "version": "1.0",
    "classes": [
        {"name": "Project", "uri": "https://example.invalid/ontology/sample/Project"},
        {"name": "Tool", "uri": "https://example.invalid/ontology/sample/Tool"},
        {"name": "Concept", "uri": "https://example.invalid/ontology/sample/Concept"},
    ],
    "properties": [
        {
            "name": "CAN_USE",
            "type": "object",
            "domain": ["Project"],
            "range": ["Tool"],
            "metadata": {
                "enforced": True,
                "required_properties": ["source", "ingested_at"],
            },
        },
        {
            "name": "MENTIONS",
            "type": "object",
            "domain": ["Project", "Tool", "Concept"],
            "range": ["Project", "Tool", "Concept"],
            "metadata": {"enforced": False},
        },
    ],
}


class TestMCPOntologyGating(unittest.TestCase):
    def setUp(self):
        reset_graph()
        os.environ.pop("SEMANTICA_ONTOLOGY", None)
        fd, self._ontology_path = tempfile.mkstemp(
            suffix=".json", prefix="mcp_ontology_"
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
        reset_graph()  # force get_ontology() to re-read the env var
        ontology = get_ontology()
        self.assertIsNotNone(
            ontology, "ontology should have loaded from the fixture file"
        )
        return ontology

    # -- (a) undeclared relationship type ---------------------------------

    def test_undeclared_relationship_type_is_rejected(self):
        self._enable_ontology()
        handle_add_entity({"id": "weave", "type": "Project"})
        handle_add_entity({"id": "claude-code", "type": "Tool"})
        response = handle_add_relationship(
            {"source": "weave", "target": "claude-code", "type": "NOT_DECLARED"}
        )
        self.assertIn("error", response)
        self.assertIn("not declared", response["error"])
        self.assertEqual(response.get("ontology"), "MCPGatingSampleOntology")

    # -- (b) enforced: required_properties ---------------------------------

    def test_enforced_property_missing_required_properties_is_rejected(self):
        self._enable_ontology()
        handle_add_entity({"id": "weave", "type": "Project"})
        handle_add_entity({"id": "claude-code", "type": "Tool"})
        response = handle_add_relationship(
            {"source": "weave", "target": "claude-code", "type": "CAN_USE"}
        )
        self.assertIn("error", response)
        self.assertIn("missing required", response["error"])

    def test_enforced_property_with_required_properties_is_accepted(self):
        self._enable_ontology()
        handle_add_entity({"id": "weave", "type": "Project"})
        handle_add_entity({"id": "claude-code", "type": "Tool"})
        response = handle_add_relationship(
            {
                "source": "weave",
                "target": "claude-code",
                "type": "CAN_USE",
                "metadata": {"source": "test", "ingested_at": "2026-08-15T00:00:00Z"},
            }
        )
        self.assertNotIn("error", response)
        self.assertEqual(response["status"], "added")

    # -- (b) enforced: domain/range -----------------------------------------

    def test_enforced_property_domain_violation_is_rejected(self):
        self._enable_ontology()
        handle_add_entity({"id": "some-concept", "type": "Concept"})
        handle_add_entity({"id": "claude-code", "type": "Tool"})
        response = handle_add_relationship(
            {
                "source": "some-concept",  # CAN_USE domain is Project only
                "target": "claude-code",
                "type": "CAN_USE",
                "metadata": {"source": "test", "ingested_at": "2026-08-15T00:00:00Z"},
            }
        )
        self.assertIn("error", response)
        self.assertIn("source type", response["error"])

    def test_enforced_property_range_violation_is_rejected(self):
        self._enable_ontology()
        handle_add_entity({"id": "weave", "type": "Project"})
        handle_add_entity({"id": "some-concept", "type": "Concept"})
        response = handle_add_relationship(
            {
                "source": "weave",
                "target": "some-concept",  # CAN_USE range is Tool only
                "type": "CAN_USE",
                "metadata": {"source": "test", "ingested_at": "2026-08-15T00:00:00Z"},
            }
        )
        self.assertIn("error", response)
        self.assertIn("target type", response["error"])

    def test_domain_range_skipped_when_endpoint_type_unresolvable(self):
        """Endpoints that don't exist as nodes yet carry no resolvable type —
        domain/range checks are skipped for them (spec: 'when the entities
        carry types'), but required_properties are still enforced."""
        self._enable_ontology()
        response = handle_add_relationship(
            {
                "source": "ghost-source",
                "target": "ghost-target",
                "type": "CAN_USE",
                "metadata": {"source": "test", "ingested_at": "2026-08-15T00:00:00Z"},
            }
        )
        # No domain/range rejection; add_edge itself will fail for the
        # in-memory backend only if it requires the nodes to pre-exist —
        # ContextGraph.add_edge does not, so this should succeed.
        self.assertNotIn("error", response)

    # -- declared but not enforced -------------------------------------------

    def test_declared_but_not_enforced_property_skips_domain_range_and_required_props(
        self,
    ):
        self._enable_ontology()
        handle_add_entity({"id": "weave", "type": "Project"})
        handle_add_entity({"id": "some-concept", "type": "Concept"})
        response = handle_add_relationship(
            {"source": "weave", "target": "some-concept", "type": "MENTIONS"}
        )
        self.assertNotIn("error", response)
        self.assertEqual(response["status"], "added")

    # -- unset SEMANTICA_ONTOLOGY == unchanged permissive behaviour --------

    def test_no_ontology_configured_is_fully_permissive(self):
        self.assertIsNone(get_ontology())
        handle_add_entity({"id": "a"})
        handle_add_entity({"id": "b"})
        response = handle_add_relationship(
            {"source": "a", "target": "b", "type": "ANYTHING_GOES"}
        )
        self.assertNotIn("error", response)
        self.assertEqual(response["status"], "added")


if __name__ == "__main__":
    unittest.main()
