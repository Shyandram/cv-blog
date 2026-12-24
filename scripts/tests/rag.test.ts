import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { test } from 'node:test';
import { Engine, loadCorpus, tokens } from '../rag/engine.mjs';

type Chunk = { id: string; key: string; lang: string; zone: string; twin: string | null; url: string; text: string };
const docs = loadCorpus() as Chunk[];
const server = new URL('../rag/mcp.mjs', import.meta.url).pathname;

/** Sends the lines to a fresh MCP server and returns its answers. */
function talk(...lines: (object | string)[]): any[] {
  const run = spawnSync(process.execPath, [server], { input: lines.map((l) => (typeof l === 'string' ? l : JSON.stringify({ jsonrpc: '2.0', ...l }))).join('\n') + '\n', encoding: 'utf8', cwd: '/', maxBuffer: 1e8 });
  assert.equal(run.status, 0, run.stderr);
  return run.stdout.trim().split('\n').map((l) => JSON.parse(l)); // throws if anything but JSON-RPC reached stdout
}
const call = (id: number, name: string, args: object) => ({ id, method: 'tools/call', params: { name, arguments: args } });

test('chunks: unique ids, matching twins, code kept whole with its imports', () => {
  assert.equal(new Set(docs.map((d) => d.id)).size, docs.length);
  const urls = new Set(docs.map((d) => d.url));
  for (const d of docs) if (d.twin) assert.ok(urls.has(d.twin), `${d.id} → ${d.twin}`);
  for (const d of docs) assert.equal((d.text.match(/^\s*```/gm) ?? []).length % 2, 0, `${d.id} has half a code block`);
  assert.ok(docs.some((d) => /```python\nimport numpy as np/.test(d.text)));
});
test('tokens: stems, hyphens and Chinese question words', () => {
  assert.deepEqual(tokens('How do the filters work'), tokens('filter work'));
  assert.ok(tokens('one-step').includes('step'));
  assert.deepEqual(tokens('怎麼去噪'), ['去噪']);
});
test('a section appears once, whatever its parts and translations', () => {
  const found = new Engine(docs).searchAny(['RANSAC outliers', '離群值 RANSAC'], { k: 10 }) as Chunk[];
  assert.equal(new Set(found.map((d) => d.key)).size, found.length);
});

test('MCP: handshake, tools, and answers an agent can follow', () => {
  const answers = talk(
    { id: 1, method: 'initialize', params: { protocolVersion: '2025-06-18', capabilities: {}, clientInfo: { name: 'test', version: '1' } } },
    { method: 'notifications/initialized' }, { id: 2, method: 'tools/list' },
    call(3, 'search_course', { queries: ['fit a line despite outliers', 'RANSAC'], limit: 3 }),
    call(4, 'find_references', { query: 'Attention is all you need', limit: 1 }),
    call(5, 'list_chapters', { slug: 'deep-learning/dl-06-object-tracking' }),
  );
  assert.deepEqual(answers.map((a) => a.id), [1, 2, 3, 4, 5]); // no answer to the notification
  assert.equal(answers[0].result.protocolVersion, '2025-06-18');
  assert.equal(answers[1].result.tools.length, 4);
  const text = (i: number) => answers[i].result.content[0].text as string;
  assert.match(text(2), /RANSAC/);
  assert.match(text(3), /Vaswani[\s\S]*https:\/\//);
  assert.match(text(4), /Multi-object tracking/);
  const id = text(2).match(/id: (\S+)/)![1];
  const [section] = talk(call(1, 'read_section', { id }));
  assert.match(section.result.content[0].text, /source: src\/content\/tutorials\/\S+:\d+-\d+/);
});
test('MCP: mistakes are explained and do not stop the server', () => {
  const answers = talk('not json', { id: 1, method: 'nope' }, call(2, 'search_course', { queries: [] }), call(3, 'search_course', { queries: ['x'], track: 'cv' }), call(4, 'read_section', { id: 'nope' }), { id: 5, method: 'ping' });
  assert.equal(answers[0].error.code, -32700);
  assert.equal(answers[1].error.code, -32601);
  for (const i of [2, 3, 4]) assert.equal(answers[i].result.isError, true);
  assert.deepEqual(answers[5].result, {});
});
