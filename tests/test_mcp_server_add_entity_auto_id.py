"""Regression test for the add_entity id quirk in ``semantica.mcp_server``.

``semantica.mcp_server`` (a separate implementation from the standalone
``mcp/`` server) used to reject add_entity outright
({"error": "id is required"}) whenever the caller omitted ``id``.
``_tool_add_entity`` now auto-generates a stable id (slugified from
``label`` + a short random suffix, or a random id when no usable label is
given) when ``id`` is absent or blank, and reports ``id_generated: true``
in the response, while leaving explicit-id behaviour unchanged.  This
mirrors the equivalent fix in ``mcp/tools/graph.py:handle_add_entity``
(covered by tests/test_mcp_add_entity_auto_id.py).
"""

import os
import unittest

from semantica import mcp_server


class TestMCPServerAddEntityAutoId(unittest.TestCase):
    def setUp(self):
        self._saved_kg_path = os.environ.pop("SEMANTICA_KG_PATH", None)
        mcp_server._graph = None

    def tearDown(self):
        mcp_server._graph = None
        if self._saved_kg_path is not None:
            os.environ["SEMANTICA_KG_PATH"] = self._saved_kg_path

    def test_missing_id_autogenerates_and_slugifies_label(self):
        response = mcp_server._tool_add_entity(
            {"label": "Weave Project", "type": "Project"}
        )
        self.assertNotIn("error", response)
        self.assertTrue(response.get("id_generated"))
        self.assertTrue(response["id"])
        self.assertTrue(response["id"].startswith("weave-project-"), response["id"])
        # The node must actually have landed in the graph under that id.
        node = mcp_server._get_graph().find_node(response["id"])
        self.assertIsNotNone(node)
        self.assertEqual(node["type"], "Project")

    def test_missing_id_without_label_generates_random_id(self):
        response = mcp_server._tool_add_entity({"type": "Concept"})
        self.assertNotIn("error", response)
        self.assertTrue(response.get("id_generated"))
        self.assertTrue(response["id"].startswith("entity-"), response["id"])
        self.assertIsNotNone(mcp_server._get_graph().find_node(response["id"]))

    def test_blank_id_is_treated_as_missing(self):
        response = mcp_server._tool_add_entity({"id": "   ", "label": "Blank Id Case"})
        self.assertNotIn("error", response)
        self.assertTrue(response.get("id_generated"))
        self.assertNotEqual(response["id"].strip(), "")

    def test_two_calls_without_id_generate_distinct_ids(self):
        r1 = mcp_server._tool_add_entity({"label": "Duplicate Label"})
        r2 = mcp_server._tool_add_entity({"label": "Duplicate Label"})
        self.assertNotEqual(r1["id"], r2["id"])

    def test_explicit_id_behaviour_is_unchanged(self):
        response = mcp_server._tool_add_entity(
            {"id": "weave", "label": "Weave", "type": "Project"}
        )
        self.assertEqual(response, {"status": "added", "id": "weave"})
        self.assertNotIn("id_generated", response)

    def test_add_entity_input_schema_no_longer_requires_id(self):
        """The advertised tool schema must match the handler: id is optional."""
        tool = next(t for t in mcp_server.TOOLS if t["name"] == "add_entity")
        self.assertNotIn("id", tool["inputSchema"].get("required", []))


if __name__ == "__main__":
    unittest.main()
