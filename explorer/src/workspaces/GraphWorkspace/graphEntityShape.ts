import type { GraphEntityShapeVariant } from "./graphTheme";

// Weave vocabulary mapping (2026-08-21) — replaces the upstream biopharma demo
// aliases (gene/disease/drug/pathway), which mislabeled Weave nodes whenever an
// ordinary word like "target" or "module" appeared. Keyed on the DECLARED node
// types (Tool, Task, Concept, Idea, Source, decision, ...), first match wins.
export const ENTITY_SHAPE_ALIASES: Array<[GraphEntityShapeVariant, RegExp]> = [
  ["biomolecule", /\b(tool|hardware|token|project)\b/i],
  ["condition", /\b(task|weakness|risk[_\s-]?rule|rule)\b/i],
  ["compound", /\b(concept|idea|pattern|strategy|architecture|metric|indicator|signal)\b/i],
  ["process", /\b(source|session|decision|provenance|profile|screening|seasonality)\b/i],
];

export function classifyEntityShape(
  nodeType?: string,
  semanticGroup?: string,
  content?: string,
  properties?: Record<string, unknown>,
): GraphEntityShapeVariant {
  const values = [
    nodeType,
    semanticGroup,
    content,
    String(properties?.type ?? ""),
    String(properties?.category ?? ""),
    String(properties?.label ?? ""),
  ]
    .filter((value) => typeof value === "string" && value.trim().length > 0)
    .join(" ");

  for (const [shape, pattern] of ENTITY_SHAPE_ALIASES) {
    if (pattern.test(values)) {
      return shape;
    }
  }

  return "entity";
}
