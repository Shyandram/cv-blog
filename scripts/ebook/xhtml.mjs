// hast → XHTML for EPUB content documents (EPUB needs well-formed XML, which an HTML serializer does not give).
const VOID = new Set(['area', 'br', 'col', 'hr', 'img', 'input', 'wbr']);
const NAMES = { className: 'class', epubType: 'epub:type', colSpan: 'colspan', rowSpan: 'rowspan', xmlLang: 'xml:lang' };
// Control characters are not allowed in XML 1.0, even escaped.
const clean = s => String(s).replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f]/g, '');
export const esc = s => clean(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
export const attr = s => esc(s).replace(/"/g, '&quot;');

export function toXhtml(node) {
  if (Array.isArray(node)) return node.map(toXhtml).join('');
  if (node.type === 'text') return esc(node.value);
  if (node.type === 'raw') return node.value; // XHTML this builder made itself (KaTeX MathML)
  if (node.type === 'root') return toXhtml(node.children);
  if (node.type !== 'element') throw new Error(`Cannot write ${node.type} as XHTML`);
  const attrs = Object.entries(node.properties ?? {}).filter(([, v]) => v !== undefined && v !== null && v !== false).map(([k, v]) => {
    if (k === 'align') return ` style="text-align: ${attr(v)}"`;
    const name = NAMES[k] ?? k.replace(/^(aria|data)([A-Z])/, (_, a, b) => `${a}-${b.toLowerCase()}`);
    return ` ${name}="${attr(v === true ? name : Array.isArray(v) ? v.join(' ') : v)}"`;
  }).join('');
  return VOID.has(node.tagName) ? `<${node.tagName}${attrs}/>` : `<${node.tagName}${attrs}>${toXhtml(node.children ?? [])}</${node.tagName}>`;
}
