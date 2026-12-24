// MCP server (stdio) that lets a research agent search and read the course: see docs/rag.md.
//
//   node scripts/rag/mcp.mjs        started by the client; .mcp.json registers it for Claude Code
//
// Read-only and offline: it only reads this repository. The protocol is newline-delimited JSON-RPC 2.0 on stdin and stdout, small
// enough here to need no SDK. Nothing else may be written to stdout.
import { readFileSync } from 'node:fs';
import { createInterface } from 'node:readline';
import { Engine, loadCorpus } from './engine.mjs';
import { fingerprint } from './sources.mjs';

const TRACKS = ['foundations', 'image-processing', 'nlp', 'pattern-recognition', 'ml', 'deep-learning', 'optimization', 'information-theory'];
const LIMIT = 24000; // characters of one read_section answer
const SITE = 'https://blog.shyandram.dev';

// Everything is loaded on the first call and again whenever the content changes, so edits show up without a restart.
let state;
function load() {
  const print = fingerprint();
  if (state?.print === print) return state;
  const docs = loadCorpus();
  const index = JSON.parse(readFileSync(new URL('../../docs/content-index.json', import.meta.url), 'utf8'));
  // One entry per cited work; the same work is numbered differently in each chapter.
  const works = new Map();
  for (const t of index.tutorials) for (const r of t.references) {
    const id = r.url || r.text;
    if (!works.has(id)) works.set(id, { text: r.text.replace(/[\s·]+$/, ''), url: r.url, cited: [] });
    works.get(id).cited.push({ slug: t.slug, title: t.title, n: r.n });
  }
  const list = [...works.values()];
  return (state = {
    print, docs, index, engine: new Engine(docs),
    works: list, workEngine: new Engine(list.map((w, i) => ({ lang: 'en', key: String(i), title: '', section: [], text: w.text, i }))),
  });
}

const where = (d) => [d.title, ...d.section].join(' › ');
const link = (url) => (url.startsWith('/') ? SITE + url : url);
const ZONE = { main: '', notes: ' (supplementary note)', papers: ' (paper guide)', references: ' (reference list)' };

/** The part of a text around the query's words. */
function excerpt(text, queries, size = 420) {
  const flat = text.replace(/\s+/g, ' ');
  if (flat.length <= size) return flat;
  const words = [...new Set(queries.flatMap((q) => q.toLowerCase().match(/[a-z0-9-]{4,}|[㐀-鿿]{2}/g) ?? []))], low = flat.toLowerCase();
  let best = 0, most = -1;
  for (let at = 0; at < flat.length - size / 2; at += 120) {
    const part = low.slice(at, at + size), n = words.filter((w) => part.includes(w)).length;
    if (n > most) { most = n; best = at; }
  }
  return `${best ? '…' : ''}${flat.slice(best, best + size)}…`;
}
/** Sections that cite reference n of a chapter, e.g. [12] or [3, 12]. */
function citing(docs, slug, n) {
  const cites = new RegExp(`\\[(?:\\d+\\s*[,–-]\\s*)*${n}(?:\\s*[,–-]\\s*\\d+)*\\]`);
  const seen = new Map();
  for (const d of docs) if (d.slug === slug && d.lang === 'en' && d.zone !== 'references' && d.kind === 'tutorial' && !seen.has(d.key) && cites.test(d.text)) seen.set(d.key, d);
  return [...seen.values()];
}

const tools = [
  {
    name: 'search_course',
    description: 'Search the Pixels → Perception course (image processing, pattern recognition, ML, deep learning for vision, NLP, optimization, information theory; English and Traditional Chinese) and get the best sections with source file, lines and URL. Matching is by words, not meaning: pass 2–4 phrasings in `queries`, using the technical terms and method names you expect in the text (for example "keep identity across frames", "multi-object tracking", "data association"). Results show an excerpt; use read_section before quoting or relying on one.',
    inputSchema: {
      type: 'object', required: ['queries'], additionalProperties: false,
      properties: {
        queries: { type: 'array', items: { type: 'string', minLength: 1 }, minItems: 1, maxItems: 6, description: 'Different phrasings of one question, in English or Chinese.' },
        lang: { type: 'string', enum: ['en', 'zh-tw'], description: 'Only this language. Default: both, one result per section.' },
        track: { type: 'string', enum: TRACKS },
        zone: { type: 'string', enum: ['main', 'notes', 'papers'], description: 'main text, supplementary notes, or guides to single papers. Default: all three.' },
        limit: { type: 'integer', minimum: 1, maximum: 20, description: 'Default 8.' },
      },
    },
    run({ queries, lang, track, zone, limit = 8 }) {
      const found = load().engine.searchAny(queries, { k: limit, filter: { lang, track, zone: zone ?? ['main', 'notes', 'papers'] } });
      if (!found.length) return 'No section matches. Try other terms, or list_chapters to browse.';
      return found.map((d, i) => `${i + 1}. ${where(d)}${ZONE[d.zone]}\n   id: ${d.id}\n   source: ${d.file}:${d.lines[0]}-${d.lines[1]}\n   url: ${link(d.url)}\n   ${excerpt(d.text, queries)}`).join('\n\n');
    },
  },
  {
    name: 'read_section',
    description: 'Read a whole section found by search_course or find_references, with its equations, code and the reference entries it cites. Also gives the ids of the previous and next sections and of the same section in the other language.',
    inputSchema: { type: 'object', required: ['id'], additionalProperties: false, properties: { id: { type: 'string', description: 'The id shown in a result, e.g. "en/ml/ml-02-neural-networks#12".' } } },
    run({ id }) {
      const { docs, index } = load();
      const d = docs.find((x) => x.id === id);
      if (!d) throw new Error(`No section has the id "${id}". Ids change when the content changes; search again.`);
      const same = (x) => x.file === d.file && x.kind === d.kind;
      const page = docs.filter(same), parts = page.filter((x) => x.key === d.key && x.lines[0] === d.lines[0]);
      const first = page.indexOf(parts[0]), before = page[first - 1], after = page[first + parts.length];
      let text = parts.map((p) => p.text).join('\n\n');
      if (text.length > LIMIT) text = `${text.slice(0, LIMIT)}\n\n[Cut at ${LIMIT} characters. The rest is in ${d.file}, lines ${d.lines[0]}-${d.lines[1]}.]`;
      const references = d.zone === 'references' ? [] : index.tutorials.find((t) => t.slug === d.slug)?.references ?? [];
      const cited = new Set([...text.matchAll(/\[(\d{1,3}(?:\s*[,–-]\s*\d{1,3})*)\](?!\()/g)].flatMap((m) => m[1].split(',').flatMap((s) => { const [a, b = a] = s.split(/[–-]/).map(Number); return Array.from({ length: Math.min(Math.max(b - a + 1, 0), 50) }, (_, i) => a + i); })));
      const list = references.filter((r) => cited.has(r.n)).map((r) => `[${r.n}] ${r.text}${r.url ? ` ${r.url}` : ''}`);
      const twin = d.twin && docs.find((x) => x.url === d.twin && x.lang !== d.lang);
      return [
        `${where(d)}${ZONE[d.zone]}\nsource: ${d.file}:${d.lines[0]}-${d.lines[1]}\nurl: ${link(d.url)}`, text,
        list.length && `References cited here (numbers are local to this chapter):\n${list.join('\n')}`,
        [before && `previous: ${before.id}`, after && `next: ${after.id}`, twin && `${twin.lang}: ${twin.id}`].filter(Boolean).join('\n'),
      ].filter(Boolean).join('\n\n');
    },
  },
  {
    name: 'find_references',
    description: 'Search the course\'s bibliography (papers, books, datasets, standards; about 3,000 entries) by title, author, venue or year, and see which chapters and sections cite each work. Use it to find a source or to see what the course says about a paper.',
    inputSchema: {
      type: 'object', required: ['query'], additionalProperties: false,
      properties: { query: { type: 'string', minLength: 1, description: 'For example "Kaiming He residual learning" or "MOTChallenge".' }, limit: { type: 'integer', minimum: 1, maximum: 30, description: 'Default 8.' } },
    },
    run({ query, limit = 8 }) {
      const { workEngine, works, docs } = load();
      const found = workEngine.search(query, { k: limit });
      if (!found.length) return 'No reference matches.';
      return found.map((f, i) => {
        const w = works[f.i];
        const uses = w.cited.slice(0, 5).map((c) => {
          const at = citing(docs, c.slug, c.n);
          return `   - ${c.title} [${c.n}]${at.length ? `: ${at.slice(0, 4).map((d) => `${d.section.at(-1) ?? 'introduction'} (${d.id})`).join('; ')}${at.length > 4 ? `; and ${at.length - 4} more` : ''}` : ''}`;
        });
        return `${i + 1}. ${w.text}${w.url ? `\n   ${w.url}` : ''}\n${uses.join('\n')}${w.cited.length > 5 ? `\n   - and ${w.cited.length - 5} more chapters` : ''}`;
      }).join('\n\n');
    },
  },
  {
    name: 'list_chapters',
    description: 'The course outline. Without `slug`: every chapter (of one track, if given) with its description. With `slug`: that chapter\'s sections, notes and paper guides.',
    inputSchema: { type: 'object', additionalProperties: false, properties: { track: { type: 'string', enum: TRACKS }, slug: { type: 'string', description: 'For example "deep-learning/dl-06-object-tracking".' } } },
    run({ track, slug }) {
      const { index, docs } = load();
      if (slug) {
        const t = index.tutorials.find((x) => x.slug === slug);
        if (!t) throw new Error(`No chapter has the slug "${slug}". Call list_chapters without it to see them all.`);
        const ids = new Map(docs.filter((d) => d.lang === 'en' && d.slug === slug).reverse().map((d) => [d.key, d.id]));
        return `${t.title}\n${t.description}\nsource: ${t.files.en}\nprerequisites: ${t.prereqs.join(', ') || 'none'}\n\n${t.sections.filter((s) => s.depth <= 3).map((s) => `${'  '.repeat(s.depth - 2)}- ${s.text}${s.depth === 2 ? '' : ZONE[s.zone]}${ids.has(s.url) ? ` (${ids.get(s.url)})` : ''}`).join('\n')}`;
      }
      return index.tutorials.filter((t) => !track || t.track === track).map((t) => `${'  '.repeat(t.depth - 1)}- ${t.title} (${t.slug}): ${t.description}`).join('\n');
    },
  },
];

/** The first way `value` breaks the small part of JSON Schema used above, or null. */
function problem(schema, value, name = 'arguments') {
  const type = { object: (v) => v && typeof v === 'object' && !Array.isArray(v), array: Array.isArray, string: (v) => typeof v === 'string', integer: Number.isInteger }[schema.type];
  if (!type(value)) return `${name} must be ${schema.type === 'integer' ? 'a whole number' : `of type ${schema.type}`}`;
  if (schema.enum && !schema.enum.includes(value)) return `${name} must be one of: ${schema.enum.join(', ')}`;
  if (schema.minLength && value.trim().length < schema.minLength) return `${name} must not be empty`;
  if (value < schema.minimum || value > schema.maximum) return `${name} must be between ${schema.minimum} and ${schema.maximum}`;
  if (schema.type === 'array') {
    if (value.length < schema.minItems || value.length > schema.maxItems) return `${name} must have ${schema.minItems} to ${schema.maxItems} items`;
    for (const v of value) { const p = problem(schema.items, v, `each item of ${name}`); if (p) return p; }
  }
  if (schema.type === 'object') {
    for (const key of schema.required ?? []) if (value[key] === undefined) return `${key} is required`;
    for (const [key, v] of Object.entries(value)) {
      if (!schema.properties[key]) return `unknown argument ${key} (allowed: ${Object.keys(schema.properties).join(', ')})`;
      const p = problem(schema.properties[key], v, key); if (p) return p;
    }
  }
  return null;
}

const VERSIONS = ['2025-11-25', '2025-06-18', '2025-03-26', '2024-11-05'];
const fail = (code, message) => Object.assign(new Error(message), { code });
const methods = {
  initialize: ({ protocolVersion }) => ({
    protocolVersion: VERSIONS.includes(protocolVersion) ? protocolVersion : VERSIONS[0],
    capabilities: { tools: {} }, serverInfo: { name: 'pixels-perception-course', version: '1.0.0' },
    instructions: 'Search with several phrasings, read the section, then answer. Cite the section URL, and the original paper when the text cites one. The course is a secondary source: check a paper itself before relying on a number from it. If nothing relevant is found, say so.',
  }),
  ping: () => ({}),
  'tools/list': () => ({ tools: tools.map(({ run, ...t }) => ({ ...t, annotations: { readOnlyHint: true, openWorldHint: false } })) }),
  'tools/call': ({ name, arguments: args = {} }) => {
    const tool = tools.find((t) => t.name === name);
    if (!tool) throw fail(-32602, `Unknown tool: ${name}`);
    // A mistake the agent can correct is a tool result, not a protocol error.
    try {
      const wrong = problem(tool.inputSchema, args);
      if (wrong) throw new Error(wrong);
      return { content: [{ type: 'text', text: tool.run(args) }] };
    } catch (error) { return { content: [{ type: 'text', text: error.message }], isError: true }; }
  },
};

const send = (message) => process.stdout.write(`${JSON.stringify({ jsonrpc: '2.0', ...message })}\n`);
createInterface({ input: process.stdin }).on('line', (line) => {
  if (!line.trim()) return;
  let request;
  try { request = JSON.parse(line); } catch { send({ id: null, error: { code: -32700, message: 'Parse error' } }); return; }
  if (request?.id === undefined || !request.method) return; // notifications and responses need no answer
  try {
    const method = Object.hasOwn(methods, request.method) && methods[request.method];
    if (!method) throw fail(-32601, `Method not found: ${request.method}`);
    send({ id: request.id, result: method(request.params ?? {}) });
  } catch (error) { send({ id: request.id, error: { code: error.code ?? -32603, message: error.message } }); }
});
