// The retrieval engine behind the command line (search.mjs), the MCP server (mcp.mjs) and the evaluation (eval.mjs):
// loads the corpus, rebuilding it when the content changed, and ranks chunks with BM25. No network, no dependencies.
import { readFileSync, existsSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { join } from 'node:path';
import { fingerprint } from './sources.mjs';

const root = new URL('../..', import.meta.url).pathname;

/** The chunks of the corpus in `dir`, rebuilt first when it is missing or older than the content. */
export function loadCorpus({ dir = '.rag', rebuild = false } = {}) {
  const chunks = join(root, dir, 'chunks.jsonl'), manifest = join(root, dir, 'manifest.json');
  const fresh = !rebuild && existsSync(chunks) && existsSync(manifest) && JSON.parse(readFileSync(manifest, 'utf8')).sources === fingerprint();
  // The builder's own message must not reach stdout: --json output and the MCP protocol use it.
  if (!fresh) execFileSync(process.execPath, [join(root, 'scripts/rag/build.mjs'), '--out', dir], { stdio: ['ignore', 'ignore', 'inherit'] });
  return readFileSync(chunks, 'utf8').trim().split('\n').map((l) => JSON.parse(l));
}

const STOP = new Set('a an and are as at be but by can do does for from has have how in into is it its me my not of on or so than that the their them then this to was what when where which who why will with you your'.split(' '));
// Words that only make a sentence a question or hold it together; they would otherwise match as character pairs.
const STOP_ZH = /為什麼|怎麼樣|怎麼|如何|什麼|是不是|可不可以|能不能|有沒有|多少|哪些|哪個|請問|應該|時候|就是|還是|或是|以及|一個|這個|那個|我們|可以|的|了|嗎|呢|和|與|在|把|讓|又|會|是|就|都|很/g;

export function tokens(s) {
  const out = [];
  for (const w of s.toLowerCase().match(/[a-z0-9]+(?:[-'][a-z0-9]+)*/g) ?? []) {
    if (STOP.has(w)) continue;
    out.push(stem(w));
    if (w.includes('-')) for (const p of w.split('-')) if (p.length > 1 && !STOP.has(p)) out.push(stem(p));
  }
  for (const run of s.replace(STOP_ZH, ' ').match(/[㐀-鿿]+/g) ?? []) {
    if (run.length === 1) out.push(run);
    for (let i = 0; i + 1 < run.length; i++) out.push(run.slice(i, i + 2));
  }
  return out;
}
const stem = (w) => (w.length <= 4 ? w : w.replace(/(?:ies|ied)$/, 'y').replace(/(?:sses)$/, 'ss').replace(/([^s])s$/, '$1').replace(/(?:ing|ed|er|ers|ly)$/, (x, i) => (i >= 4 ? '' : x)).replace(/([b-df-hj-np-tv-z])\1$/, '$1').replace(/e$/, ''));

const HEADING = 3, TITLE = 2, K1 = 1.4, B = 0.6;

export class Engine {
  constructor(docs) {
    this.docs = docs;
    this.postings = new Map(); // term → [document, frequency, …]
    this.lengths = docs.map((d, i) => {
      const tf = new Map();
      const add = (text, weight) => { for (const t of tokens(text)) tf.set(t, (tf.get(t) ?? 0) + weight); };
      add(d.text, 1); add(d.section.join(' '), HEADING); add(d.title, TITLE);
      let n = 0;
      for (const [t, f] of tf) { n += f; let p = this.postings.get(t); if (!p) this.postings.set(t, p = []); p.push(i, f); }
      return n;
    });
    this.average = this.lengths.reduce((a, b) => a + b, 0) / Math.max(docs.length, 1);
  }

  /**
   * Several phrasings of one question, merged by reciprocal rank fusion: a section that ranks well for more than one phrasing
   * comes first. Word matching cannot see that two words mean the same, but an agent can ask both ways.
   */
  searchAny(queries, { k = 8, filter = {} } = {}) {
    if (queries.length === 1) return this.search(queries[0], { k, filter });
    const merged = new Map();
    for (const q of queries) this.search(q, { k: 30, filter }).forEach((d, rank) => {
      const m = merged.get(d.key) ?? { ...d, score: 0 };
      m.score += 1 / (10 + rank);
      merged.set(d.key, m);
    });
    return [...merged.values()].sort((a, b) => b.score - a.score).slice(0, k);
  }

  /**
   * The best chunks. `filter` keeps chunks by lang, track, zone (one or several), kind or slug. Unless `all` is set, only the
   * best chunk of a section is returned, whether the others are its further parts or its translation.
   */
  search(query, { k = 8, filter = {}, all = false } = {}) {
    const wanted = Object.entries(filter).filter(([, v]) => v !== undefined && v !== null);
    const pass = (d) => wanted.every(([key, v]) => (Array.isArray(v) ? v.includes(d[key]) : d[key] === v));
    // A question in one language should mostly find that language: words such as "GAN" exist in both.
    const zh = /[㐀-鿿]/.test(query);
    const scores = new Map();
    for (const t of new Set(tokens(query))) {
      const p = this.postings.get(t);
      if (!p) continue;
      const n = p.length / 2, idf = Math.log(1 + (this.docs.length - n + 0.5) / (n + 0.5));
      for (let j = 0; j < p.length; j += 2) {
        const f = p[j + 1];
        scores.set(p[j], (scores.get(p[j]) ?? 0) + idf * (f * (K1 + 1)) / (f + K1 * (1 - B + B * this.lengths[p[j]] / this.average)));
      }
    }
    const ranked = [...scores].filter(([i]) => pass(this.docs[i]))
      .map(([i, score]) => ({ score: (this.docs[i].lang === 'zh-tw') === zh ? score : score * 0.9, ...this.docs[i] })).sort((a, b) => b.score - a.score);
    const out = [], seen = new Set();
    for (const d of ranked) {
      if (!all) { if (seen.has(d.key)) continue; seen.add(d.key); }
      out.push(d);
      if (out.length >= k) break;
    }
    return out;
  }
}
