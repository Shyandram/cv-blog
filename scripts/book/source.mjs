// Reading the published tutorials and posts for the offline editions. Shared by the PDF exporter (scripts/book/export.mjs) and
// the EPUB builder (scripts/ebook/build.mjs), so both have the same chapters, order, titles and optional sections.
// MDX is parsed, never executed.
import fs from 'node:fs';
import path from 'node:path';
import { createProcessor } from '@mdx-js/mdx';
import remarkMath from 'remark-math';
import remarkGfm from 'remark-gfm';
import remarkCjkFriendly from 'remark-cjk-friendly';
import { parse as yaml } from 'yaml';
import GithubSlugger from 'github-slugger';
import { chapterPath } from '../../src/lib/chapter-paths.mjs';
import { curriculum } from '../../src/content/curriculum.ts';
import { placesOf, displayTitle } from '../../src/lib/curriculum.ts';

const root = path.resolve(import.meta.dirname, '../..');
export const SITE = 'https://blog.shyandram.dev';
export const tracks = ['foundations', 'image-processing', 'nlp', 'pattern-recognition', 'ml', 'deep-learning', 'optimization', 'information-theory'];
export const names = {
 en: ['Foundations', 'Image Processing', 'Natural Language Processing', 'Pattern Recognition', 'Machine Learning', 'Deep Learning for Computer Vision', 'Optimization', 'Information Theory'],
 'zh-tw': ['基礎', '影像處理', '自然語言處理', '圖形識別', '機器學習', '電腦視覺深度學習', '最佳化', '資訊理論'],
};
// The course tree (src/content/curriculum.ts) orders the tutorials, nests sub-chapters under their main chapter and gives
// the displayed numbers. The optional sections (Supplementary notes, Paper guides) are online only: they are left out of
// the offline editions, and main-text links to them point at their pages on the site.
const places = placesOf(curriculum);
const OPTIONAL = /^(supplementary notes|補充資料|paper guides|論文導讀)$/i;
export const plain = node => node.type === 'text' || node.type === 'inlineCode' ? node.value : (node.children ?? []).map(plain).join('');

/** Every published tutorial (in course order), then every post (oldest first), in one language. */
export function loadEntries(lang) {
 const all = [];
 for (const kind of ['tutorials', 'posts']) {
  const dir = path.join(root, 'src/content', kind, lang);
  for (const rel of fs.readdirSync(dir, { recursive: true }).filter(f => /\.(md|mdx)$/.test(f) && !path.basename(f).startsWith('_'))) {
   const file = path.join(dir, rel), source = fs.readFileSync(file, 'utf8');
   const fm = source.match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n/);
   if (!fm) throw new Error(`Missing frontmatter: ${file}`);
   const data = yaml(fm[1]);
   if (data.draft) continue;
   const slug = rel.replace(/\.(md|mdx)$/, '');
   const place = kind === 'tutorials' ? places.get(slug) : undefined;
   if (kind === 'tutorials' && !place) throw new Error(`${slug} is not in src/content/curriculum.ts (run node scripts/curriculum.mjs)`);
   if (place) data.title = displayTitle(data.title, place.number, lang);
   const online = chapterPath(`${SITE}/${lang}/${kind === 'tutorials' ? 'learn' : 'blog'}/${slug}/`);
   all.push({ file, rel, kind, slug, data, place, online, body: source.slice(fm[0].length) });
  }
 }
 return all.sort((a, b) => (a.kind === b.kind ? 0 : a.kind === 'tutorials' ? -1 : 1) ||
  (a.kind === 'tutorials' ? a.place.index - b.place.index : new Date(a.data.published) - new Date(b.data.published)) || a.slug.localeCompare(b.slug));
}

/**
 * The entry's syntax tree without its optional sections; the files its import statements name; and, for every id of the
 * optional sections, the page on the site that holds it.
 */
export function parseEntry(entry) {
 const { file, online } = entry;
 const parser = createProcessor({ format: file.endsWith('.mdx') ? 'mdx' : 'md', remarkPlugins: [remarkMath, remarkGfm, remarkCjkFriendly] });
 const ast = parser.parse(entry.body), imports = new Map();
 // An item is a ### and everything under it; the ids follow the site's heading slugs.
 const onlineOnly = new Map();
 const slugger = new GithubSlugger();
 let zone = null, item = null;
 const kept = [];
 for (const node of ast.children) {
  if (node.type === 'heading') {
   const text = plain(node).trim(), id = slugger.slug(text);
   if (node.depth === 2) { const m = text.match(OPTIONAL); zone = m ? (/^(paper guides|論文導讀)$/i.test(text) ? 'papers' : 'notes') : null; item = null; if (zone) { onlineOnly.set(id, { title: text, url: `${online}${zone}/` }); continue; } }
   else if (zone && node.depth === 3) item = { title: text, url: `${online}${zone}/${id}/` };
   if (zone && item) onlineOnly.set(id, node.depth === 3 ? item : { title: text, url: `${item.url}#${id}` });
  }
  if (!zone) kept.push(node);
 }
 ast.children = kept;
 for (const node of ast.children.filter(n => n.type === 'mdxjsEsm')) {
  for (const match of node.value.matchAll(/import\s+(\w+)\s+from\s+['"]([^'"]+)['"]/g)) imports.set(match[1], path.resolve(path.dirname(file), match[2]));
 }
 return { ast, imports, onlineOnly };
}
