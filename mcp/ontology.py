"""
Ontology gating — ontology-before-ingest.

When the ``SEMANTICA_ONTOLOGY`` environment variable names a semantica-format
ontology JSON file (``classes[]`` + ``properties[]``, each property carrying
``domain``/``range`` label lists and a ``metadata`` block with ``enforced``
and ``required_properties``), the MCP session loads it once and validates
every ``add_relationship`` call against it:

    (a) ``type`` must be a declared property name — otherwise the call is
        rejected with an error naming the vocabulary.
    (b) if that property's ``metadata.enforced`` is true, the domain/range
        labels are checked when the endpoint entities carry a resolvable
        type, and every key in ``metadata.required_properties`` must be
        present on the relationship's own metadata.

No ``SEMANTICA_ONTOLOGY`` set == current permissive behaviour, unchanged.

Three-verdict spirit: reject loudly, never silently drop.

Supersession bridge (specs/kg/supersession-spec.md, cited not restated): a
property's ``metadata`` block may also carry ``single_valued: true`` — rule 1's
"exactly one current parent" shape (first citizen: ``UNDER``). ``is_single_valued()``
below is the one lookup helper; ``mcp/tools/graph.py:handle_add_relationship``
is the enforcement point (bi-temporal auto-supersede for single-valued types,
contradiction-candidate staging for every other declared type — never here,
this module only ANSWERS "is this type single-valued", it does not write).
"""

from __future__ import annotations

import json
import logging
from typing import Dict, List, Optional

log = logging.getLogger("semantica.mcp.ontology")


class OntologyValidationError(ValueError):
    """Raised when a relationship violates the declared ontology."""


class OntologyValidator:
    """Loads a semantica-format ontology JSON and validates relationships against it."""

    def __init__(
        self, name: str, properties_by_name: Dict[str, dict], source_path: str
    ):
        self.name = name
        self.properties = properties_by_name
        self.source_path = source_path

    @classmethod
    def load(cls, path: str) -> "OntologyValidator":
        """Load and parse an ontology JSON file.

        Raises FileNotFoundError / json.JSONDecodeError / ValueError on a
        malformed file — callers should decide whether that's fatal.
        """
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, dict):
            raise ValueError(f"ontology file {path!r} must contain a JSON object")

        properties_by_name: Dict[str, dict] = {}
        for prop in data.get("properties", []) or []:
            prop_name = prop.get("name")
            if prop_name:
                properties_by_name[prop_name] = prop

        return cls(
            name=data.get("name", "declared-ontology"),
            properties_by_name=properties_by_name,
            source_path=path,
        )

    def validate_relationship(
        self,
        rel_type: str,
        metadata: Optional[dict],
        source_node: Optional[dict],
        target_node: Optional[dict],
    ) -> None:
        """Raise OntologyValidationError if *rel_type* (+ its metadata/endpoints)
        violates the declared ontology. Returns None when the relationship is
        allowed."""
        prop = self.properties.get(rel_type)
        if prop is None:
            known = ", ".join(sorted(self.properties)) or "(no properties declared)"
            raise OntologyValidationError(
                f"relationship type '{rel_type}' is not declared in ontology "
                f"'{self.name}'; known property names: {known}"
            )

        prop_metadata = prop.get("metadata") or {}
        if not prop_metadata.get("enforced"):
            return

        domain: List[str] = prop.get("domain") or []
        range_: List[str] = prop.get("range") or []

        if source_node is not None and domain:
            source_type = source_node.get("type")
            if source_type and source_type not in domain:
                raise OntologyValidationError(
                    f"relationship '{rel_type}' requires a source type in {domain}, "
                    f"but source node has type '{source_type}'"
                )

        if target_node is not None and range_:
            target_type = target_node.get("type")
            if target_type and target_type not in range_:
                raise OntologyValidationError(
                    f"relationship '{rel_type}' requires a target type in {range_}, "
                    f"but target node has type '{target_type}'"
                )

        required_properties: List[str] = prop_metadata.get("required_properties") or []
        present = metadata or {}
        missing = [key for key in required_properties if key not in present]
        if missing:
            plural = "y" if len(missing) == 1 else "ies"
            raise OntologyValidationError(
                f"relationship '{rel_type}' is missing required propert{plural}: "
                f"{', '.join(missing)}"
            )

    def is_single_valued(self, rel_type: str) -> bool:
        """Return True when *rel_type* is declared ``single_valued: true``.

        supersession-spec.md rule 1: a single-valued edge type (first citizen:
        ``UNDER`` — exactly one current parent) closes its previous same-
        ``(source, type)`` edge THE MOMENT a new one lands. An undeclared type,
        or a declared one that omits the flag, is NOT single-valued — this
        defaults to rule 2's "multi-valued types never auto-invalidate", never
        to silent auto-closing.
        """
        prop = self.properties.get(rel_type)
        if prop is None:
            return False
        prop_metadata = prop.get("metadata") or {}
        return bool(prop_metadata.get("single_valued", False))
