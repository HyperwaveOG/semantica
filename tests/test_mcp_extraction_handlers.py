"""The extraction MCP handlers must call the extractors' real APIs.

Regression tests for the method-drift bug family: handle_extract_entities /
handle_extract_relations / handle_extract_all called NamedEntityRecognizer().extract()
and EventDetector().extract(), neither of which exists (the real methods are
extract_entities() and detect_events()). The handlers swallow the AttributeError into
{"error": ...}, so the contract asserted here is: no error key, and entity extraction
finds an obvious named entity in a trivial sentence.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcp.tools.extraction import (  # noqa: E402
    handle_extract_all,
    handle_extract_entities,
    handle_extract_relations,
)

TEXT = "FalkorDB is a graph database built on Redis by FalkorDB Ltd."


def test_extract_entities_no_attribute_error():
    out = handle_extract_entities({"text": TEXT})
    assert "error" not in out or not out["error"], out
    assert isinstance(out.get("entities"), list)


def test_extract_entities_finds_something():
    out = handle_extract_entities({"text": TEXT})
    assert out.get("entities"), "trivial NER sentence produced zero entities"


def test_extract_relations_no_attribute_error():
    out = handle_extract_relations({"text": TEXT})
    assert "error" not in out or not out["error"], out
    assert isinstance(out.get("relations"), list)
    assert isinstance(out.get("triplets"), list)


def test_extract_all_no_attribute_error():
    out = handle_extract_all({"text": TEXT})
    assert "error" not in out or not out["error"], out
    assert "entities" in out
    assert "events" in out or "triplets" in out
