// Command-line search over the retrieval corpus (scripts/rag/engine.mjs). No network, no dependencies.
//
// Usage: node scripts/rag/search.mjs "query" [--k 8] [--lang en|zh-tw] [--track deep-learning] [--zone main|notes|papers|references]
//                                            [--kind tutorial|summary|post] [--json] [--full]
// Chinese and English queries both work. "one phrasing | another phrasing" merges the results of the two. The corpus is rebuilt
// when it is missing or the content changed (or pass --rebuild).
import { Engine, loadCorpus } from './engine.mjs';

const argv = process.argv.slice(2);
const opt = (name) => { const i = argv.indexOf(name); return i >= 0 ? argv[i + 1] : undefined; };
const flag = (name) => argv.includes(name);
const query = argv.filter((a, i) => !a.startsWith('--') && !(i > 0 && argv[i - 1].startsWith('--') && !['--json', '--full', '--rebuild'].includes(argv[i - 1]))).join(' ');
if (!query) { console.error('usage: node scripts/rag/search.mjs "query" [--k 8] [--lang en|zh-tw] [--track …] [--zone …] [--kind …] [--json] [--full]'); process.exit(2); }

const filter = { lang: opt('--lang'), track: opt('--track'), zone: opt('--zone'), kind: opt('--kind') };
const engine = new Engine(loadCorpus({ dir: opt('--dir'), rebuild: flag('--rebuild') }));
// "a | b" asks the same thing in two ways and merges the results.
const scored = engine.searchAny(query.split(' | '), { k: Number(opt('--k') ?? 8), filter }).map(({ score, ...d }) => ({ d, s: score }));

if (flag('--json')) { console.log(JSON.stringify(scored.map(({ d, s }) => ({ score: +s.toFixed(3), ...d, text: flag('--full') ? d.text : d.text.slice(0, 600) })), null, 1)); process.exit(0); }
if (!scored.length) { console.log('No matches.'); process.exit(0); }
for (const { d, s } of scored) {
  const where = [d.title.split(/ · |・/)[0], ...d.section].filter(Boolean).join(' › ');
  console.log(`\n[${s.toFixed(s < 1 ? 3 : 2)}] ${where}${d.zone !== 'main' ? `  (${d.zone})` : ''}${d.part ? `  part ${d.part}` : ''}`);
  console.log(`    ${d.file}:${d.lines[0]}-${d.lines[1]}   ${d.url}`);
  const text = d.text.replace(/\s+/g, ' ');
  console.log(`    ${flag('--full') ? text : text.slice(0, 260) + (text.length > 260 ? '…' : '')}`);
}
