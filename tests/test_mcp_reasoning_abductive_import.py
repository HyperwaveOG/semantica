"""
Regression test — elevated bug #2 (fork-elevated-bugs-brief.md): abductive_reasoning's
run_reasoning-adjacent MCP tool fails at import time.

``mcp/tools/reasoning.py:handle_abductive_reasoning`` does
``from semantica.reasoning import AbductiveReasoner`` (line 47), but
``semantica/reasoning/__init__.py`` never imported or re-exported ``AbductiveReasoner`` from
``semantica.reasoning.abductive_reasoner`` — despite the class existing there and being a
documented member of the module's own docstring ("abductive and deductive reasoning"). Every
call to the ``abductive_reasoning`` MCP tool therefore hit an ``ImportError`` and fell into the
handler's except-branch, returning ``{"error": ..., "hypotheses": []}`` instead of ever running.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import unittest

from mcp.tools.reasoning import handle_abductive_reasoning


class TestMCPReasoningAbductiveImport(unittest.TestCase):
    def test_abductive_reasoner_is_importable_from_semantica_reasoning(self):
        """The exact import mcp/tools/reasoning.py performs must succeed."""
        from semantica.reasoning import AbductiveReasoner

        self.assertTrue(callable(AbductiveReasoner))

    def test_handle_abductive_reasoning_does_not_import_error(self):
        """End-to-end through the MCP handler: no more import-time failure."""
        response = handle_abductive_reasoning(
            {"observations": ["the light is off", "the switch is in the up position"]}
        )
        self.assertNotIn("error", response, response)
        self.assertIn("hypotheses", response)
        self.assertIn("count", response)

    def test_handle_abductive_reasoning_requires_observations(self):
        """Unchanged validation behaviour: still errors cleanly on empty input."""
        response = handle_abductive_reasoning({"observations": []})
        self.assertEqual(
            response, {"error": "observations list is required", "hypotheses": []}
        )


if __name__ == "__main__":
    unittest.main()
