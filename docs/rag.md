# Retrieval interface (RAG) for the course

## For agents: the MCP server

`scripts/rag/mcp.mjs` is a read-only, offline MCP server (stdio) with four tools:

| Tool | What it does |
| --- | --- |
| `search_course` | the best sections for 1–6 phrasings of a question, merged; filters `lang`, `track`, `zone` |
| `read_section` | one whole section with its equations, code and the references it cites, and its neighbours and translation |
| `find_references` | the bibliography: find a paper, dataset or standard, and the sections that cite it |
| `list_chapters` | the course outline, or one chapter's sections |

- **Claude Code** reads `.mcp.json` in the repository root; approve the server `course` when asked.
- **Codex**, in `~/.codex/config.toml`:

  ```toml
  [mcp_servers.course]
  command = "node"
  args = ["/absolute/path/to/cv-blog/scripts/rag/mcp.mjs"]
  ```

- Any other client: run `node /absolute/path/to/cv-blog/scripts/rag/mcp.mjs`. It works from any folder and needs no `npm install`.

If Node comes from nvm, the client may not find `node`: start the client from a shell where `node --version` works, or use the
absolute path of `node` as the command.

Matching is by words, not meaning. An agent should pass several phrasings with the technical terms it expects.

## How it works

A local, dependency-free retrieval layer over the repository's content, for research agents and RAG pipelines. It works from the
**source files**, not the website, so results point straight at the file and lines to read or edit.

## Commands

```bash
npm run rag:build                      # write .rag/chunks.jsonl and .rag/manifest.json (about a second)
npm run rag -- "query"                 # BM25 search
npm run rag -- "one phrasing | another"  # merge the results of several phrasings
npm run rag:eval -- --misses           # measure retrieval on scripts/rag/eval.json
npm run rag -- "query" --k 5 --lang en --track deep-learning --zone notes
npm run rag -- "超解析度 像素重排" --lang zh-tw
npm run rag -- "query" --json --full   # machine-readable results with the full chunk text
```

Options: `--k N` (default 8), `--lang en|zh-tw`, `--track <track>`, `--zone main|notes|papers|references`,
`--kind tutorial|summary|post`, `--json`, `--full`, `--rebuild`, `--dir <corpus dir>` (default `.rag`).
`node scripts/rag/build.mjs --out <dir> --max-words <n>` changes the output folder and the chunk size (default about 700 words or
the CJK equivalent).

English is tokenized into lower-case words (light stemming, stop words removed); Chinese into overlapping character bigrams
(question words removed), so queries in either language work. Headings weigh more than text. A section appears once: its other
parts and its translation are folded into the best one. `.rag/` is generated and git-ignored, and rebuilt by itself when the
content changed. Anchors come from `docs/content-index.json`, so run `npm run index` after changing headings.

## Quality

`scripts/rag/eval.json` holds 40 everyday questions in both languages, worded unlike the course on purpose, with the chapters
that answer them. CI fails when fewer than 85% have an answer in the first five results. After changing the ranking, compare
`npm run rag:eval` before and after. Add a question when you meet a search that failed.

## Corpus format: `.rag/chunks.jsonl`

One JSON object per line:

| Field | Meaning |
| --- | --- |
| `id` | stable-ish id: `<lang>/<track>/<slug>#<n>` (or `#summary`, or `<lang>/blog/<slug>#<n>`) |
| `kind` | `tutorial` (a section chunk), `summary` (one per tutorial and language: title, description, prerequisites, section list) or `post` |
| `lang` | `en` or `zh-tw` (the zh-tw twin of a tutorial has the same slug, sections and reference numbers) |
| `track`, `slug` | course location, e.g. `deep-learning`, `deep-learning/dl-03b-image-segmentation` (null for posts) |
| `title` | the tutorial or post title, e.g. `DLCV 03B · Image Segmentation: …` |
| `parent` | the slug of the chapter this tutorial sits under in the course tree (`src/content/curriculum.ts`), e.g. `deep-learning/dl-03-object-detection` for DLCV 03B; null for a main chapter and for posts |
| `section` | heading path inside the page, e.g. `["Panoptic segmentation", "The task and its metric"]` |
| `zone` | `main`, `notes` (Supplementary notes, one page per note at `…/notes/<note-id>/`), `papers` (Paper guides, `…/papers/<guide-id>/`) or `references` |
| `url` | site path with the exact anchor, e.g. `/en/learn/…/#section-id`, or the page of a note, e.g. `/en/learn/…/notes/ransac-fitting-a-model-despite-outliers/` |
| `key`, `twin` | `key` is the same for all parts of a section and its translation; `twin` is the URL of the translation, or null |
| `file`, `lines` | source file and 1-based line range of the section in that file |
| `part` | `"k/n"` when a long section was split at paragraph boundaries (never inside a code block; reference lists between entries), else null |
| `text` | the section text: MDX imports and JSX tags removed (figure captions and alt text kept as `[Figure: …]`), Markdown, KaTeX `$…$` and code blocks kept as written |

`.rag/manifest.json` records the chunk counts per language and zone and the chunk size used.

## Using it from code or a vector store

- Embed `title + " › " + section.join(" › ") + "\n\n" + text` for each line of `chunks.jsonl`; keep `url`, `file` and `lines` as
  metadata so answers can cite the page and an agent can open the exact source lines.
- Filter by `lang` to answer in one language, by `zone` to keep optional material (`notes`, `papers`) out of a beginner's answer,
  and by `kind: "summary"` to route a question to the right tutorial first.
- Reference lists are chunked too (`zone: "references"`), and `docs/content-index.json` has every reference entry parsed into
  number, text and URL.

## Related

- [`docs/content-map/`](content-map/README.md): the browsable map of every tutorial, section and anchor (generated by
  `npm run index`).
- [`AGENTS.md`](../AGENTS.md): the rules for editing content.
