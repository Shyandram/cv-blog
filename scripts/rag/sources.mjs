// A fingerprint of everything the corpus is built from (path, size and modification time), to notice a stale corpus cheaply.
import { createHash } from 'node:crypto';
import { readdirSync, statSync } from 'node:fs';
import { join } from 'node:path';

const root = new URL('../..', import.meta.url).pathname;
export function fingerprint() {
  const files = ['docs/content-index.json', 'scripts/rag/build.mjs', 'scripts/rag/sources.mjs', 'src/lib/chapter-paths.mjs'];
  for (const dir of ['src/content/tutorials', 'src/content/posts']) for (const f of readdirSync(join(root, dir), { recursive: true })) if (/\.mdx?$/.test(f)) files.push(join(dir, f));
  const hash = createHash('sha256');
  for (const f of files.sort()) { const s = statSync(join(root, f)); hash.update(`${f} ${s.size} ${s.mtimeMs}\n`); }
  return hash.digest('hex').slice(0, 16);
}
