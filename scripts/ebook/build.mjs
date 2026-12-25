// Build the EPUB e-books, one per course and language, from the same sources as the site and the PDF:
//
//   npm run ebook                                   # all books → public/ebooks/*.epub and src/data/ebooks.json
//   npm run ebook -- en                             # one language
//   EBOOK_OUTPUT=/tmp/x npm run ebook               # somewhere else (writes <dir>/ebooks.json too)
//
// `astro build` runs this first (astro.config.mjs), so the published e-books always match the published site; neither output
// is committed. It needs only this repository's npm packages. See scripts/ebook/README.md.
import fs from 'node:fs';
import path from 'node:path';
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { toHast } from 'mdast-util-to-hast';
import GithubSlugger from 'github-slugger';
import sharp from 'sharp';
import { SITE, plain, loadEntries, parseEntry } from '../book/source.mjs';
import { chapterPath } from '../../src/lib/chapter-paths.mjs';
import rehypeCitations from '../../src/lib/rehypeCitations.mjs';
import { books, fileName } from './books.mjs';
import { mathml, widthOf } from './math.mjs';
import { toXhtml, esc, attr } from './xhtml.mjs';
import { zip } from './zip.mjs';

const root = path.resolve(import.meta.dirname, '../..');
const custom = process.env.EBOOK_OUTPUT && path.resolve(process.env.EBOOK_OUTPUT);
const out = custom ?? path.join(root, 'public/ebooks');
const dataFile = custom ? path.join(custom, 'ebooks.json') : path.join(root, 'src/data/ebooks.json');
const cache = path.join(root, 'node_modules/.cache/ebook-figures');
const langs = process.argv.slice(2).length ? process.argv.slice(2) : ['en', 'zh-tw'];
const LIMIT = 25 * 1024 * 1024;   // Cloudflare: largest single file
const SPLIT = 200 * 1024;         // start a new content document at the next ## past this size; long documents page slowly on e-ink readers
const MAX_WIDTH = 1000, PHOTO_COLOURS = 1500;
const NAME = 'Pixels → Perception';

const now = new Date(process.env.BOOK_DATE || Date.now());
const date = now.toISOString().slice(0, 10), modified = `${now.toISOString().slice(0, 19)}Z`;
let revision = '';
try { revision = execFileSync('git', ['rev-parse', '--short', 'HEAD'], { cwd: root, encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }).trim(); } catch { /* a source archive without git */ }

const el = (tagName, properties, ...children) => ({ type: 'element', tagName, properties: properties ?? {}, children: children.flat().map(c => (typeof c === 'string' ? { type: 'text', value: c } : c)) });
// Mathematics counts as its TeX source, for the contents entries of headings with symbols.
const textOf = n => (n.type === 'text' ? n.value : n.type === 'raw' ? n.tex : (n.children ?? []).map(textOf).join(''));

// ---- Figures: at most MAX_WIDTH wide; photographs become JPEG, plots stay PNG with a palette (the rule of the PDF's
// optimize_figures.py). Kept in node_modules/.cache by content, because the two languages share figures.
const figureCache = new Map();
function figure(source) {
  if (!figureCache.has(source)) figureCache.set(source, (async () => {
    const input = fs.readFileSync(source);
    const key = createHash('sha256').update(`v1 ${MAX_WIDTH} ${PHOTO_COLOURS} `).update(input).digest('hex').slice(0, 24);
    for (const ext of ['jpg', 'png']) {
      const hit = path.join(cache, `${key}.${ext}`);
      if (fs.existsSync(hit)) return { ext, data: fs.readFileSync(hit) };
    }
    const { data, info } = await sharp(input).resize({ width: MAX_WIDTH, withoutEnlargement: true }).flatten({ background: '#fff' }).removeAlpha().toColourspace('srgb').raw().toBuffer({ resolveWithObject: true });
    const colours = new Set();
    for (let i = 0; i < data.length && colours.size <= PHOTO_COLOURS; i += info.channels) colours.add(data[i] << 16 | data[i + 1] << 8 | data[i + 2]);
    const photo = colours.size > PHOTO_COLOURS, ext = photo ? 'jpg' : 'png';
    const image = sharp(data, { raw: info });
    const result = await (photo ? image.jpeg({ quality: 78, progressive: false }) : image.png({ palette: true, colours: 256, dither: 0, effort: 4 })).toBuffer();
    fs.mkdirSync(cache, { recursive: true });
    const temporary = path.join(cache, `${key}.${process.pid}.tmp`);
    fs.writeFileSync(temporary, result);
    fs.renameSync(temporary, path.join(cache, `${key}.${ext}`));
    return { ext, data: result };
  })());
  return figureCache.get(source);
}

const math = (source, display) => ({ type: 'raw', tex: source, value: mathml(source, display) });

const strings = {
  en: {
    contents: 'Contents', cover: 'Cover', start: 'Start reading', about: 'About this e-book', online: 'Read this page online', notebook: 'Notebook', hint: 'Hint', answer: 'Answer', hints: 'Exercise hints', back: 'back to the exercise', note: 'Note',
    demo: 'Interactive demonstration', open: 'Open it on the website', course: n => `Course ${n} of 8`, essays: 'Essays', edition: 'English e-book',
    text: d => [`A snapshot of the website, built on ${d}. The website keeps being updated and is the authoritative version.`, 'Supplementary notes, paper guides and interactive experiments stay online; the text links to each of them.', 'Hints are collected at the end of each chapter, so an exercise never shows its own hint. Follow the link under an exercise to read it, and the link after the hint to return.', 'Equations are MathML, so they follow your type size. In an app that does not support MathML they may be hard to read; use the PDF or the website there.', 'Figures are reduced for e-readers. The website has them at full size.'],
  },
  'zh-tw': {
    contents: '目錄', cover: '封面', start: '開始閱讀', about: '關於這本電子書', online: '閱讀網站版本', notebook: '筆記本', hint: '提示', answer: '答案', hints: '練習提示', back: '回到練習', note: '提示',
    demo: '互動示範', open: '在網站上開啟', course: n => `課程 ${n}／8`, essays: '文章', edition: '繁體中文電子書',
    text: d => [`這是網站內容在 ${d} 的快照。網站會持續更新，內容以網站為準。`, '補充資料、論文導讀與互動實驗保留在線上，正文附有各自的連結。', '提示集中放在每章最後，練習旁不會直接看到答案方向。點練習下方的連結閱讀提示，再點提示後的連結回到練習。', '公式採用 MathML，會隨字級縮放。若閱讀軟體不支援 MathML，公式可能不易閱讀，請改用 PDF 或網站。', '圖片已針對電子書閱讀器縮小，網站上有原始大小。'],
  },
};

const page = (lang, title, body, type) => `<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" lang="${lang === 'en' ? 'en' : 'zh-Hant-TW'}" xml:lang="${lang === 'en' ? 'en' : 'zh-Hant-TW'}">
<head><title>${esc(title)}</title><link rel="stylesheet" type="text/css" href="book.css"/></head>
<body${type ? ` epub:type="${type}"` : ''}>${body}</body>
</html>
`;

/** One entry as hast sections, with its images collected. Links are resolved later, when every id in the book is known. */
async function chapter(entry, lang, images) {
  const s = strings[lang], { file, online } = entry;
  const { ast, imports, onlineOnly } = parseEntry(entry);
  const slugger = new GithubSlugger(), hints = [], stats = { figures: 0, codeBlocks: 0, displayEquations: 0 };
  let labs = 0;

  async function img(value, alt) {
    const source = typeof value === 'string' ? path.resolve(path.dirname(file), value) : imports.get(value?.value);
    if (!source?.startsWith(path.join(root, 'src/assets/'))) throw new Error(`Unresolved image in ${file}: ${JSON.stringify(value)}`);
    const { ext, data } = await figure(source);
    const name = `images/${path.relative(path.join(root, 'src/assets'), source).replace(/[\\/]/g, '-').replace(/\.\w+$/, '')}.${ext}`;
    images.set(name, data);
    return el('img', { src: name, alt: alt ?? '' });
  }
  const demo = () => el('p', { className: ['online'] }, el('strong', null, s.demo), lang === 'en' ? ': ' : '：', el('a', { href: online }, s.open));

  // Components become hast here; toHast then converts everything else and passes these through.
  const component = (node, children, attrs) => {
    const wrap = (tagName, className) => ({ type: 'ebook', children, data: { hName: tagName, hProperties: className ? { className: [className] } : {} } });
    if (node.name === 'strong') return { type: 'strong', children };
    if (node.name === 'Callout') return { type: 'ebook', data: { hName: 'aside', hProperties: { className: ['callout'] } }, children: [{ type: 'paragraph', children: [{ type: 'strong', children: [{ type: 'text', value: attrs.title || s.note }] }] }, ...children] };
    if (node.name === 'MarginNote') return { type: 'ebook', data: { hName: 'span' }, children: [{ type: 'text', value: ' (' }, ...children, { type: 'text', value: ')' }] };
    if (node.name === 'summary') return wrap('summary');
    if (node.name === 'details') return wrap('details');
    throw new Error(`Unsupported component ${node.name} in ${file}`);
  };
  const ready = hast => ({ type: 'ebook-hast', hast });
  async function convert(node) {
    if (node.type === 'mdxjsEsm') return [];
    if (node.type === 'html') { if (/^\s*<!--[\s\S]*-->\s*$/.test(node.value)) return []; throw new Error(`Raw HTML in ${file}: ${node.value.slice(0, 80)}`); }
    if (node.type === 'math') { stats.displayEquations++; const m = math(node.value, true), w = widthOf(m.value); return [ready(el('div', { className: ['math', ...(w > 29 ? ['wider'] : w > 22 ? ['wide'] : [])] }, m))]; }
    if (node.type === 'inlineMath') return [ready(math(node.value, false))];
    if (node.type === 'code') { stats.codeBlocks++; return [ready(el('pre', null, el('code', null, node.value)))]; }
    if (node.type === 'image') return [ready(await img(node.url, node.alt))];
    if (node.type === 'mdxJsxFlowElement' || node.type === 'mdxJsxTextElement') {
      const attrs = Object.fromEntries(node.attributes.map(a => [a.name, a.value]));
      if (node.name === 'Figure') {
        stats.figures++;
        return [ready(el('figure', null, await img(attrs.src, attrs.alt), attrs.caption ? el('figcaption', null, attrs.caption) : []))];
      }
      if (node.name === 'ImageCompare' && attrs.before && attrs.after) {
        stats.figures++;
        const sep = lang === 'en' ? ' / ' : '／';
        return [ready(el('figure', { className: ['compare'] }, await img(attrs.before, attrs.beforeLabel || attrs.alt), await img(attrs.after, attrs.afterLabel || attrs.alt), el('figcaption', null, [attrs.beforeLabel, attrs.afterLabel].filter(Boolean).join(sep), attrs.alt ? ` — ${attrs.alt}` : '')))];
      }
      if (node.name === 'KernelPlayground' || node.name === 'ImageCompare' || node.name === 'Lab') { labs++; return [ready(demo())]; }
      const children = (await Promise.all(node.children.map(convert))).flat();
      if (node.name === 'LabFigure') return [...children, ...(attrs.caption ? [{ type: 'paragraph', children: [{ type: 'text', value: attrs.caption }] }] : [])];
      return [component(node, children, attrs)];
    }
    if (node.type.startsWith('mdx')) throw new Error(`Unsupported MDX node ${node.type} in ${file}`);
    const next = { ...node, ...(node.children ? { children: (await Promise.all(node.children.map(convert))).flat() } : {}) };
    if (node.type === 'heading') next.data = { hProperties: { id: slugger.slug(plain(node).trim()) } }; // the site's ids, in order below
    return [next];
  }
  // One after another at the top level, so heading ids are numbered in reading order.
  const nodes = [];
  for (const node of ast.children) nodes.push(...await convert(node));
  const tree = toHast({ type: 'root', children: nodes }, { handlers: { 'ebook-hast': (_, node) => node.hast } });
  tree.children = tree.children.filter(n => !(n.type === 'text' && !n.value.trim()));
  rehypeCitations()(tree, { path: file });

  // Hints move to the end of the chapter: many e-readers cannot open <details>, and tapping one there turns the page.
  const tidy = node => {
    if (!node.children) return node;
    node.children = node.children.map(child => {
      if (child.type !== 'element') return child;
      if (child.tagName === 'details') {
        // MDX puts <summary> inside a paragraph when it is on its own line; take it out, with the paragraph if nothing is left.
        let summary = null;
        const without = nodes => nodes.flatMap(c => {
          if (!summary && c.tagName === 'summary') { summary = c; return []; }
          if (summary || c.tagName !== 'p' || c.children[0]?.tagName !== 'summary') return [c];
          const rest = without(c.children);
          return rest.some(r => r.type !== 'text' || r.value.trim()) ? [{ ...c, children: rest }] : [];
        });
        const content = without(child.children), n = hints.length + 1;
        const label = summary && textOf(summary).trim() || s.hint;
        hints.push(null); // keep the order when hints nest
        const body = tidy({ ...child, children: content }).children;
        hints[n - 1] = el('section', { id: `hint-${n}`, className: ['hint'] }, el('p', null, el('strong', null, `${label} ${n}`)), body, el('p', null, el('a', { href: `#hint-link-${n}` }, `↩ ${s.back}`)));
        return el('p', { className: ['hint'], id: `hint-link-${n}` }, el('a', { href: `#hint-${n}` }, `${label} ${n} →`));
      }
      tidy(child);
      return child.tagName === 'table' ? el('div', { className: ['table'] }, child) : child;
    });
    return node;
  };
  tidy(tree);
  if (hints.length) tree.children.push(el('h2', { id: 'exercise-hints' }, s.hints), ...hints);

  const head = [
    el('h1', { id: 'top' }, entry.data.title),
    entry.data.description ? el('p', { className: ['lede'] }, entry.data.description) : [],
    el('p', { className: ['source'] }, el('a', { href: online }, s.online), entry.data.notebook ? [lang === 'en' ? ' · ' : '・', el('a', { href: `https://github.com/Shyandram/cv-blog/blob/main/${entry.data.notebook}` }, s.notebook)] : []),
  ].flat();
  return { entry, onlineOnly, stats: { ...stats, labs }, nodes: [...head, ...tree.children] };
}

const visit = (node, f) => { f(node); node.children?.forEach(c => visit(c, f)); };

async function build(lang, book, entries) {
  const s = strings[lang], images = new Map();
  const chapters = await Promise.all(entries.map(e => chapter(e, lang, images))); // the figures are converted in parallel

  // Content documents: one per chapter, continued in a new one at a ## when it grows past SPLIT.
  const documents = [];
  chapters.forEach((c, i) => {
    const base = `ch${String(i + 1).padStart(2, '0')}`;
    c.ids = new Map(); // id → document
    let doc = null, size = 0, part = 0;
    for (const node of c.nodes) {
      if (!doc || (node.tagName === 'h2' && size > SPLIT)) { part++; size = 0; doc = { name: part === 1 ? `${base}.xhtml` : `${base}-${part}.xhtml`, chapter: c, nodes: [] }; documents.push(doc); }
      doc.nodes.push(node);
      size += toXhtml(node).length;
      visit(node, n => { if (n.properties?.id) { if (c.ids.has(n.properties.id)) throw new Error(`Duplicate id ${n.properties.id} in ${c.entry.file}`); c.ids.set(n.properties.id, doc.name); } });
    }
    c.first = `${base}.xhtml`;
  });
  // Links: to this chapter or another chapter of the book when the target is in it, otherwise to the website.
  const routes = new Map(chapters.flatMap(c => {
    const route = `/${lang}/${c.entry.kind === 'tutorials' ? 'learn' : 'blog'}/${c.entry.slug}/`;
    return [[route, c], [chapterPath(route), c]];
  }));
  const resolve = (href, c, doc) => {
    if (href.startsWith(`${SITE}/`)) return href; // the "read online" links
    const [base, hash] = href.split('#'), id = hash && decodeURIComponent(hash);
    const target = base ? routes.get(base) : c;
    if (!target) return base.startsWith('/') ? `${SITE}${href}` : href;
    if (!id) return target.first;
    if (target.ids.has(id)) { const name = target.ids.get(id); return `${name === doc.name ? '' : name}#${encodeURIComponent(id)}`; }
    return target.onlineOnly.get(id)?.url ?? `${target.entry.online}#${hash}`;
  };
  for (const doc of documents) for (const node of doc.nodes) visit(node, n => { if (n.tagName === 'a' && n.properties.href) n.properties.href = resolve(n.properties.href, doc.chapter, doc); });

  // Contents: chapters nested as in the course tree, with their ## sections.
  const toc = [], stack = [];
  for (const c of chapters) {
    const item = { title: c.entry.data.title, href: c.first, children: c.nodes.filter(n => n.tagName === 'h2').map(h => ({ title: textOf(h), href: `${c.ids.get(h.properties.id)}#${encodeURIComponent(h.properties.id)}`, children: [] })) };
    const depth = c.entry.place?.depth ?? 1;
    stack.length = depth - 1;
    (depth === 1 ? toc : stack[depth - 2].children).push(item);
    stack[depth - 1] = item;
  }
  const list = items => `<ol>${items.map(i => `<li><a href="${attr(i.href)}">${esc(i.title)}</a>${i.children.length ? list(i.children) : ''}</li>`).join('')}</ol>`;
  let order = 0;
  const points = items => items.map(i => `<navPoint id="n${++order}" playOrder="${order}"><navLabel><text>${esc(i.title)}</text></navLabel><content src="${attr(i.href)}"/>${points(i.children)}</navPoint>`).join('');
  const levels = items => items.length ? 1 + Math.max(...items.map(i => levels(i.children))) : 0;

  const fullTitle = `${NAME}: ${book.title}`, language = lang === 'en' ? 'en' : 'zh-Hant-TW';
  const hex = createHash('sha256').update(`${SITE}/ebooks/${lang}/${book.id}`).digest('hex');
  const id = `urn:uuid:${hex.slice(0, 8)}-${hex.slice(8, 12)}-8${hex.slice(13, 16)}-8${hex.slice(17, 20)}-${hex.slice(20, 32)}`; // stable, so a newer build replaces the older one in a library
  const cover = fs.readFileSync(path.join(import.meta.dirname, 'covers', `${lang}-${book.id}.jpg`));
  const kicker = book.id === 'essays' ? s.essays : s.course(book.number);
  const description = lang === 'en' ? `${book.title}, from the Pixels → Perception course: ${chapters.length} ${book.id === 'essays' ? 'essays' : 'chapters'} with their equations, figures and code.` : `Pixels → Perception 課程的「${book.title}」：共 ${chapters.length} ${book.id === 'essays' ? '篇文章' : '章'}，含公式、圖表與程式碼。`;

  const files = [
    { name: 'cover.xhtml', data: page(lang, s.cover, `<div class="cover"><img src="cover.jpg" alt="${attr(fullTitle)}"/></div>`, 'cover') },
    { name: 'title.xhtml', data: page(lang, fullTitle, `<section class="titlepage" epub:type="titlepage"><p>${esc(NAME)}</p><h1>${esc(book.title)}</h1><p>${esc(kicker)} · ${esc(s.edition)}</p><p>${esc(date)}</p><p><a href="${SITE}/${lang}/">blog.shyandram.dev</a></p></section>`, 'frontmatter') },
    { name: 'about.xhtml', data: page(lang, s.about, `<section><h1>${esc(s.about)}</h1><ul>${s.text(date).map(t => `<li>${esc(t)}</li>`).join('')}</ul></section>`, 'frontmatter') },
    { name: 'nav.xhtml', data: page(lang, s.contents, `<nav epub:type="toc" id="toc" role="doc-toc"><h1>${esc(s.contents)}</h1>${list(toc)}</nav><nav epub:type="landmarks" hidden="hidden"><ol><li><a epub:type="cover" href="cover.xhtml">${s.cover}</a></li><li><a epub:type="toc" href="nav.xhtml">${s.contents}</a></li><li><a epub:type="bodymatter" href="${chapters[0].first}">${s.start}</a></li></ol></nav>`) },
    ...documents.map(d => ({ name: d.name, data: page(lang, d.chapter.entry.data.title, `<section${d.name === d.chapter.first ? ' epub:type="chapter"' : ''}>\n${d.nodes.map(toXhtml).join('\n')}\n</section>`, 'bodymatter') })),
  ];
  const spine = files.map(f => f.name);
  const key = name => `f-${name.replace(/[^\w.-]/g, '-')}`;
  const manifest = [
    ...files.map(f => `<item id="${key(f.name)}" href="${f.name}" media-type="application/xhtml+xml"${f.name === 'nav.xhtml' ? ' properties="nav"' : String(f.data).includes('<math ') ? ' properties="mathml"' : ''}/>`),
    '<item id="css" href="book.css" media-type="text/css"/>', '<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>',
    '<item id="cover-image" href="cover.jpg" media-type="image/jpeg" properties="cover-image"/>',
    ...[...images.keys()].sort().map(n => `<item id="${key(n)}" href="${n}" media-type="image/${n.endsWith('.jpg') ? 'jpeg' : 'png'}"/>`),
  ];
  const opf = `<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="id" xml:lang="${language}">
<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
<dc:identifier id="id">${id}</dc:identifier><dc:title>${esc(fullTitle)}</dc:title><dc:language>${language}</dc:language>
<dc:creator>${esc(NAME)}</dc:creator><dc:publisher>${esc(NAME)}</dc:publisher><dc:date>${date}</dc:date><dc:source>${SITE}/${lang}/</dc:source><dc:description>${esc(description)}</dc:description>
<meta property="dcterms:modified">${modified}</meta>
<meta property="belongs-to-collection" id="series">${esc(NAME)}</meta><meta refines="#series" property="collection-type">series</meta><meta refines="#series" property="group-position">${book.number}</meta>
<meta property="schema:accessMode">textual</meta><meta property="schema:accessMode">visual</meta><meta property="schema:accessModeSufficient">textual,visual</meta>
<meta property="schema:accessibilityFeature">alternativeText</meta><meta property="schema:accessibilityFeature">MathML</meta><meta property="schema:accessibilityFeature">tableOfContents</meta><meta property="schema:accessibilityFeature">structuralNavigation</meta>
<meta property="schema:accessibilityHazard">none</meta>
<meta name="cover" content="cover-image"/>
</metadata>
<manifest>
${manifest.join('\n')}
</manifest>
<spine toc="ncx">
${spine.map(n => `<itemref idref="${key(n)}"${n === 'cover.xhtml' ? ' linear="no"' : ''}/>`).join('\n')}
</spine>
</package>
`;
  const ncx = `<?xml version="1.0" encoding="UTF-8"?>
<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1" xml:lang="${language}"><head><meta name="dtb:uid" content="${id}"/><meta name="dtb:depth" content="${levels(toc)}"/><meta name="dtb:totalPageCount" content="0"/><meta name="dtb:maxPageNumber" content="0"/></head><docTitle><text>${esc(fullTitle)}</text></docTitle><navMap>${points(toc)}</navMap></ncx>
`;
  const data = zip([
    { name: 'mimetype', data: 'application/epub+zip', store: true },
    { name: 'META-INF/container.xml', data: '<?xml version="1.0" encoding="UTF-8"?>\n<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="OEBPS/package.opf" media-type="application/oebps-package+xml"/></rootfiles></container>\n' },
    { name: 'OEBPS/package.opf', data: opf }, { name: 'OEBPS/toc.ncx', data: ncx },
    { name: 'OEBPS/book.css', data: fs.readFileSync(path.join(import.meta.dirname, 'book.css')) },
    { name: 'OEBPS/cover.jpg', data: cover, store: true },
    ...files.map(f => ({ name: `OEBPS/${f.name}`, data: f.data })),
    ...[...images].sort(([a], [b]) => (a < b ? -1 : 1)).map(([name, image]) => ({ name: `OEBPS/${name}`, data: image, store: true })),
  ]);
  const file = fileName(lang, book.id);
  if (data.length > LIMIT) throw new Error(`${file} is ${(data.length / 2 ** 20).toFixed(1)} MiB; Cloudflare accepts at most 25 MiB per file. Reduce MAX_WIDTH or split the course.`);
  fs.writeFileSync(path.join(out, file), data);
  const sum = k => chapters.reduce((n, c) => n + c.stats[k], 0);
  console.log(`${file}: ${chapters.length} chapters, ${sum('figures')} figures, ${(data.length / 2 ** 20).toFixed(1)} MiB`);
  return { id: book.id, number: book.number, title: book.title, file, bytes: data.length, chapters: chapters.length, figures: sum('figures'), codeBlocks: sum('codeBlocks'), displayEquations: sum('displayEquations') };
}

fs.mkdirSync(out, { recursive: true });
const editions = {};
for (const lang of langs) {
  if (!strings[lang]) throw new Error(`Unsupported language: ${lang}`);
  const all = loadEntries(lang);
  // One book at a time keeps memory low.
  editions[lang] = [];
  for (const book of books(lang)) {
    const entries = all.filter(e => (book.id === 'essays' ? e.kind === 'posts' : e.kind === 'tutorials' && e.data.track === book.id));
    if (entries.length) editions[lang].push(await build(lang, book, entries));
  }
}
fs.mkdirSync(path.dirname(dataFile), { recursive: true });
fs.writeFileSync(dataFile, `${JSON.stringify({ date, sourceCommit: revision, editions }, null, 2)}\n`);
