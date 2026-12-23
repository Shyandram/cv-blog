// TeX → MathML for the e-books. KaTeX parses the source exactly as on the site; MathML is the EPUB 3 format for equations.
import katex from 'katex';
import { attr } from './xhtml.mjs';

const APPLY = '<mo>\u2061</mo>'; // invisible "function application"
/** A <math> element as XHTML text. The TeX source goes into alttext, for readers without MathML support. */
export function mathml(source, display) {
  const html = katex.renderToString(source, { displayMode: display, output: 'mathml', throwOnError: true, strict: false });
  const presentation = html.match(/<semantics>([\s\S]*)<annotation encoding="application\/x-tex">/)?.[1];
  if (presentation === undefined) throw new Error(`KaTeX gave no MathML for: ${source}`);
  const valid = presentation
    .replaceAll('&nbsp;', '&#160;')
    // KaTeX writes two things that are not valid MathML, and which strict readers draw wrongly or reject: a function name used
    // as a script (q_\max) gives <msub> a third child, and \bmod puts elements inside <mo>.
    .replaceAll(APPLY, '')
    .replace(/<mo([^>]*)><mrow>((?:<mi[^>]*>[^<]*<\/mi>)+)<\/mrow><\/mo>/g, (_, a, letters) => `<mo${a}>${letters.replace(/<[^>]+>/g, '')}</mo>`);
  return `<math xmlns="http://www.w3.org/1998/Math/MathML"${display ? ' display="block"' : ''} alttext="${attr(source)}">${valid}</math>`;
}

/** A rough width of a MathML string in em, to decide which display equations need smaller type on a narrow screen. */
export function widthOf(xml) {
  const top = { tag: 'mrow', kids: [] }, stack = [top];
  for (const [, close, tag, attrs, text] of xml.matchAll(/<(\/?)([a-z]+)([^>]*)>([^<]*)/g)) {
    if (close) { stack.pop(); continue; }
    const node = { tag, kids: [], own: 0.55 * [...text.replace(/&[^;]+;/g, 'x')].length + (tag === 'mo' ? 0.4 : 0) };
    if (tag === 'mspace') node.own = Math.max(0, parseFloat(attrs.match(/ width="([-\d.]+)em"/)?.[1] ?? 0));
    stack.at(-1).kids.push(node);
    if (!attrs.endsWith('/')) stack.push(node);
  }
  const width = n => {
    const kids = n.kids.map(width), most = Math.max(0, ...kids), sum = kids.reduce((a, b) => a + b, 0);
    if (['mfrac', 'mtable', 'munder', 'mover', 'munderover'].includes(n.tag)) return most;
    if (['msub', 'msup', 'msubsup'].includes(n.tag)) return kids[0] + 0.7 * Math.max(0, ...kids.slice(1));
    return (n.own ?? 0) + sum;
  };
  return width(top);
}
