import assert from 'node:assert/strict';
import { test } from 'node:test';
import { inflateRawSync } from 'node:zlib';
import { mathml } from '../ebook/math.mjs';
import { toXhtml } from '../ebook/xhtml.mjs';
import { zip } from '../ebook/zip.mjs';

// Number of element children of the first <tag> in a MathML string.
function children(xml: string, tag: string): number {
  const inner = xml.slice(xml.indexOf(`<${tag}>`) + tag.length + 2);
  let depth = 0, count = 0;
  for (const m of inner.matchAll(/<(\/?)[a-z]+[^>]*?(\/?)>/g)) {
    if (m[1]) { if (depth-- === 0) return count; } else { if (depth === 0) count++; if (!m[2]) depth++; }
  }
  throw new Error('unclosed');
}

test('function names used as scripts give valid MathML', () => {
  assert.equal(children(mathml('q_{\\max}', false), 'msub'), 2);
  assert.equal(children(mathml('\\sigma_{\\min}^2', false), 'msubsup'), 3);
});
test('\\bmod is a plain operator', () => assert.match(mathml('260 \\bmod 256', false), /<mo[^>]*>mod<\/mo>/));
test('the TeX source is kept, escaped, as alttext', () => assert.match(mathml('a < b', true), /display="block" alttext="a &lt; b"/));
test('broken TeX fails the build', () => assert.throws(() => mathml('\\frac{1', false)));

test('XHTML is well formed: escaped text, closed void elements, attribute names', () => {
  const node = { type: 'element', tagName: 'p', properties: { className: ['a', 'b'], ariaLabel: 'x"y' }, children: [{ type: 'text', value: '1 < 2 & \u0007ok' }, { type: 'element', tagName: 'br', properties: {}, children: [] }] };
  assert.equal(toXhtml(node), '<p class="a b" aria-label="x&quot;y">1 &lt; 2 &amp; ok<br/></p>');
});

test('the archive starts with the uncompressed mimetype, as EPUB requires, and its entries read back', () => {
  const text = '像素 → perception '.repeat(50);
  const bytes = zip([{ name: 'mimetype', data: 'application/epub+zip', store: true }, { name: 'a.txt', data: text }]);
  assert.equal(bytes.toString('latin1', 30, 58), 'mimetypeapplication/epub+zip');
  const at = bytes.indexOf('PK\x03\x04', 58, 'latin1'), size = bytes.readUInt32LE(at + 18), start = at + 30 + bytes.readUInt16LE(at + 26);
  assert.equal(inflateRawSync(bytes.subarray(start, start + size)).toString(), text);
  assert.equal(bytes.readUInt16LE(bytes.length - 12), 2);
});
