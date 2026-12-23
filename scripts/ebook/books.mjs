// The e-books: one per course, plus the blog essays, in each language. Read by build.mjs and covers.mjs.
import { names, tracks } from '../book/source.mjs';

export const books = lang => [
  ...tracks.map((id, i) => ({ id, number: i + 1, title: names[lang][i] })),
  { id: 'essays', number: tracks.length + 1, title: lang === 'zh-tw' ? '部落格文章' : 'Blog Essays' },
];
export const fileName = (lang, id) => `pixels-perception-${lang}-${id}.epub`;
