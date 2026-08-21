"""
Regression test for the add_entity id quirk: mcp tools used to reject
add_entity outright ({"error": "id is required"}) whenever the caller
omitted `id`, even though the tool's own docs imply name/label-based
creation is supported. mcp/tools/graph.py:handle_add_entity now
auto-generates a stable id (slugified from `label` + a short random
suffix, or a random id when no usable label is given) when `id` is
absent or blank, while leaving explicit-id behaviour unchanged.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import unittest

from mcp.session import get_graph, reset_graph
from mcp.tools.graph import handle_add_entity


class TestMCPAddEntityAutoId(unittest.TestCase):
    def setUp(self):
        reset_graph()

    def tearDown(self):
        reset_graph()

    def test_missing_id_autogenerates_and_slugifies_label(self):
        response = handle_add_entity({"label": "Weave Project", "type": "Project"})
        self.assertNotIn("error", response)
        self.assertTrue(response.get("id_generated"))
        self.assertTrue(response["id"])
        self.assertTrue(response["id"].startswith("weave-project-"), response["id"])
        # The node must actually have landed in the graph under that id.
        node = get_graph().find_node(response["id"])
        self.assertIsNotNone(node)
        self.assertEqual(node["type"], "Project")

    def test_missing_id_without_label_generates_random_id(self):
        response = handle_add_entity({"type": "Concept"})
        self.assertNotIn("error", response)
        self.assertTrue(response.get("id_generated"))
        self.assertTrue(response["id"].startswith("entity-"), response["id"])
        self.assertIsNotNone(get_graph().find_node(response["id"]))

    def test_blank_id_is_treated_as_missing(self):
        response = handle_add_entity({"id": "   ", "label": "Blank Id Case"})
        self.assertNotIn("error", response)
        self.assertTrue(response.get("id_generated"))
        self.assertNotEqual(response["id"].strip(), "")

    def test_two_calls_without_id_generate_distinct_ids(self):
        r1 = handle_add_entity({"label": "Duplicate Label"})
        r2 = handle_add_entity({"label": "Duplicate Label"})
        self.assertNotEqual(r1["id"], r2["id"])

    def test_explicit_id_behaviour_is_unchanged(self):
        response = handle_add_entity(
            {"id": "weave", "label": "Weave", "type": "Project"}
        )
        self.assertEqual(
            response,
            {"status": "added", "id": "weave", "type": "Project"},
        )
        self.assertNotIn("id_generated", response)


if __name__ == "__main__":
    unittest.main()
