const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require('typescript');

function loadClient(appUrl, env = {}) {
  // Supply Vite's build-time environment, then execute the real API module in a browser-like context.
  const source = fs.readFileSync(path.join(__dirname, '../src/services/api.ts'), 'utf8')
    .replaceAll('import.meta.env', JSON.stringify(env));
  const compiled = ts.transpileModule(source, {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 },
  }).outputText;
  const exports = {};
  const context = { exports, module: { exports }, URL, console };
  if (appUrl) context.window = { location: new URL(appUrl) };
  vm.runInNewContext(compiled, context);
  return exports;
}

test('Colab HTTPS WebSocket uses the public origin, without private port 8001', () => {
  const client = loadClient('https://submagic-example.trycloudflare.com/');
  assert.equal(client.API_BASE_URL, '');
  assert.equal(client.WS_BASE_URL, 'wss://submagic-example.trycloudflare.com');
});

test('built local frontend keeps its actual server port', () => {
  assert.equal(loadClient('http://localhost:8000/').WS_BASE_URL, 'ws://localhost:8000');
});

test('local Vite development keeps the direct backend connection', () => {
  const client = loadClient('http://localhost:3000/');
  assert.equal(client.API_BASE_URL, 'http://127.0.0.1:8001');
  assert.equal(client.WS_BASE_URL, 'ws://127.0.0.1:8001');
});

test('WebSocket follows an explicit REST backend URL and path prefix', () => {
  const client = loadClient('https://frontend.example/', { VITE_API_BASE_URL: 'https://api.example:8443/submagic' });
  assert.equal(client.WS_BASE_URL, 'wss://api.example:8443/submagic');
});

test('relative REST prefix stays on the same public origin', () => {
  const client = loadClient('https://colab.example/', { VITE_API_BASE_URL: '/submagic' });
  assert.equal(client.WS_BASE_URL, 'wss://colab.example/submagic');
});

test('explicit WebSocket override remains authoritative', () => {
  const client = loadClient('https://colab.example/', { VITE_WS_BASE_URL: 'wss://events.example' });
  assert.equal(client.WS_BASE_URL, 'wss://events.example');
});
