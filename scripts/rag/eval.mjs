// Measures retrieval on scripts/rag/eval.json: 40 everyday questions, each in English and Chinese, with the sections that answer
// them ("<slug>" for a whole chapter, "<slug>#<part of the English anchor>" for a section).
//
// Usage: node scripts/rag/eval.mjs [--misses] [--min-hit5 0.9]     (exit code 1 below the given share)
import { readFileSync } from 'node:fs';
import { Engine, loadCorpus } from './engine.mjs';

const questions = JSON.parse(readFileSync(new URL('eval.json', import.meta.url), 'utf8'));
const engine = new Engine(loadCorpus());
const answers = (d, ok) => ok.some((target) => { const [slug, anchor] = target.split('#'); return d.slug === slug && (!anchor || d.key.split('/learn/')[1]?.includes(anchor)); });
const total = { n: 0, hit1: 0, hit5: 0, rr: 0 };
for (const lang of ['en', 'zh', 'both']) { // both: the two phrasings merged, as an agent asks
  const s = { n: 0, hit1: 0, hit5: 0, rr: 0 };
  for (const q of questions) {
    const found = engine.searchAny(lang === 'both' ? [q.en, q.zh] : [q[lang]], { k: 10, filter: { zone: ['main', 'notes', 'papers'] } });
    const rank = found.findIndex((d) => answers(d, q.ok)) + 1;
    s.n++; if (rank === 1) s.hit1++; if (rank && rank <= 5) s.hit5++; if (rank) s.rr += 1 / rank;
    if (process.argv.includes('--misses') && lang !== 'both' && (!rank || rank > 5)) console.log(`miss: ${q[lang]} → ${found.slice(0, 3).map((d) => [d.slug, ...d.section.slice(-1)].join(' › ')).join(' | ')}`);
  }
  console.log(`${lang}: first result right ${s.hit1}/${s.n}, in the first five ${s.hit5}/${s.n}, MRR@10 ${(s.rr / s.n).toFixed(2)}`);
  if (lang !== 'both') for (const key of Object.keys(total)) total[key] += s[key];
}
console.log(`en and zh asked separately: first result right ${total.hit1}/${total.n}, in the first five ${total.hit5}/${total.n}, MRR@10 ${(total.rr / total.n).toFixed(2)}`);
const at = process.argv.indexOf('--min-hit5');
if (at > 0 && total.hit5 / total.n < Number(process.argv[at + 1])) { console.error('Retrieval got worse: see scripts/rag/eval.mjs --misses'); process.exit(1); }
