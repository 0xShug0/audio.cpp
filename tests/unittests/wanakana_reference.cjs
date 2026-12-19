// Reference revision WaniKani/WanaKana 63a00b513979ccc96b530da2f3efb677361d573c
// node wanakana_reference.cjs <japanese_text_test> <WanaKana checkout>
// Replay the upstream expectations against a single batch of native conversions.
const fs = require('node:fs');
const assert = require('node:assert/strict');
const { spawnSync } = require('node:child_process');
const [binary, root] = process.argv.slice(2);
const read = file => fs.readFileSync(root + '/test/' + file + '.js', 'utf8');
const methods = ['toKana', 'toHiragana', 'toKatakana', 'toRomaji'];
const tests = ['conversions', ...methods.map(name => 'core/' + name)]
  .map(file => read(file + '.test').replace(/^import .*$/gm, '')).join('\n');
const run = new Function('describe', 'it', 'expect', ...methods,
  read('helpers/conversionTables').replaceAll('export const', 'const') + '\n' + tests);
const requests = [];
let results, index = 0, assertions = 0;
function replay() {
  const describe = (name, fn) => {
    if (name !== 'splitIntoConvertedKana()') fn(); // private JS cursor offsets
  };
  const expect = actual => {
    const check = expected => {
      if (results) {
        assert.deepStrictEqual(actual, expected, JSON.stringify(requests[index - 1]) + ': ' + actual + ' vs ' + expected);
        ++assertions;
      }
    };
    return { toBe: check, toEqual: check, not: { toBe(expected) {
      if (results) { assert.notDeepStrictEqual(actual, expected); ++assertions; }
    } } };
  };
  run(describe, (_, fn) => fn(), expect, ...methods.map(op => (text = '', options = {}) => {
    if (results) return results[index++];
    requests.push({ op, text, ...options });
  }));
}
replay();
const child = spawnSync(binary, ['--log', '--reference', 'kana', '.'], {
  input: requests.map(r => JSON.stringify(r)).join('\n') + '\n', encoding: 'utf8',
});
process.stderr.write(child.stderr);
assert.equal(child.status, 0);
results = child.stdout.trim().split('\n').filter(line => !line.startsWith('[TIMING ')).map(line => JSON.parse(line));
assert.equal(results.length, requests.length);
replay();
assert.equal(index, results.length);
console.log(assertions, 'assertions passed');
