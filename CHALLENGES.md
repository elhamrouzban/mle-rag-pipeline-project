# Project Challenges

A running log of problems met while building the RAG pipeline, how they were
solved, and what was learned. Newest entries go at the top.

Useful later for the evaluation report's failure analysis and the submission
questions in [project-description.md](project-description.md).

## Entry template

Copy this block for each new challenge.

```markdown
### YYYY-MM-DD — Short title

- **Area:** setup | ingestion | embeddings | retrieval | threshold | generation | safety | evaluation | tests | other
- **Status:** open | solved | workaround
- **Problem:** What went wrong or what was hard.
- **Cause:** Why it happened, if known.
- **Solution:** What was done about it.
- **Lesson:** What to remember next time.
```

## Challenges

<!-- Add new entries below this line, newest first. -->

### 2026-12-09 — Reference answer relevance 0.962, not 1.000 (q09)

- **Area:** evaluation
- **Status:** open (to handle in our own rubric)
- **Problem:** Running the reference solution gives answer relevance 0.962,
  while the checked-in reference report shows 1.000. Only q09 scores 0.50.
- **Cause:** The relevance check matches whole terms only
  (`(?<!\w)term(?!\w)`). The answer says "authentication tokens", the required
  term is "authentication token", so the plural does not count. The checked-in
  report predates this stricter matching.
- **Solution:** None yet. Our rubric must decide how to treat plurals and word
  forms (e.g. normalise or stem before matching) and document that choice.
- **Lesson:** A literal-term metric can punish a correct answer for wording.
  Always check low scores against the actual answer text.
