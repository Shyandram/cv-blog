# Course search for research agents

The retrieval layer was a command line only. It is now also an MCP server, for agents that research and write (`docs/rag.md`).

- **Evaluation first.** 40 questions in English and Chinese, written before the ranking was changed. The old search had a right
  answer first for 37 of 80 and in the first five for 69 of 80.
- **Ranking.** Headings weigh more, stemming covers -ing/-ed/-er, Chinese question words are dropped, and a section's parts and
  translation are folded into one result. The same 40 questions guided these changes, so the numbers are not from unseen data.
- **Several phrasings.** The search matches words, not meaning. An agent can supply synonyms and both languages, so the server
  merges several phrasings instead of using an embedding model, which would add a model download. Reconsider if the evaluation
  shows misses that rephrasing cannot fix.
- **Fixed.** `import` lines were removed from Python listings in the corpus, long reference lists were one chunk of up to 26,000
  characters, code blocks could be cut in half, and the corpus went stale silently.
- One label was added after seeing the results: ML 01B's calibration section does answer "predicted probabilities are
  overconfident".
