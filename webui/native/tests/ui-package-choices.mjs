// Exercise managed downloads and format switching with deterministic HTTP fixtures.
import { createRequire } from 'node:module';
import path from 'node:path';
import assert from 'node:assert/strict';

const require = createRequire(process.env.UI_BROWSER_TOOLS
  ? path.resolve(process.env.UI_BROWSER_TOOLS, 'package.json') : import.meta.url);
const { chromium } = require('playwright');
const browser = await chromium.launch({ channel: process.env.UI_BROWSER_CHANNEL || 'chrome', headless: true });
const variants = [
  ['pocket_tts_english_q8_0', 'GGUF Q8', 'models/PocketTTS-GGUF/english/pocket-tts-english-q8_0.gguf'],
  ['pocket_tts_english_bf16', 'GGUF BF16', 'models/PocketTTS-GGUF/english/pocket-tts-english-bf16.gguf'],
  ['pocket_tts_english_safetensors', 'Safetensors', 'models/pocket-tts']
];

try {
  const page = await browser.newPage();
  const jobs = new Map();
  const loads = [];
  const unloads = [];
  const errors = [];
  let resident;
  page.on('pageerror', (error) => errors.push(error.message));
  page.on('dialog', (dialog) => dialog.accept());
  await page.route('**/health', (route) => route.fulfill({ json: {
    status: 'ok', backend: 'fixture', models: resident ? 1 : 0, ui: true, ui_management: true
  } }));
  await page.route('**/v1/**', async (route) => {
    const req = route.request();
    const body = req.method() === 'POST' ? req.postDataJSON() : undefined;
    let json = { data: [], voices: [] };
    switch (new URL(req.url()).pathname) {
      case '/v1/ui/models-root':
        json = { models_root: 'models', default_models_root: 'models', is_default: true };
        break;
      case '/v1/ui/models/package-sizes':
        json = { state: 'complete', data: variants.map(([id, , model_path]) => ({
          id, installed: jobs.has(id), size_bytes: 100, state: 'ok',
          load_target: { family: 'pocket_tts', model_path, load_options: {}, session_options: {} }
        })) };
        break;
      case '/v1/ui/models/install':
        json = { id: body.id, state: 'complete', message: '', exit_code: 0, downloaded_bytes: 100,
          total_bytes: 100, progress_percent: 100, finished_at_ms: Date.now() };
        jobs.set(body.id, json);
        break;
      case '/v1/ui/models/install-status':
        json = { data: [...jobs.values()] };
        break;
      case '/v1/ui/path-status': {
        const exists = variants.some(([id, , modelPath]) => jobs.has(id) && modelPath === body.path);
        const isDirectory = body.path === 'models/pocket-tts';
        json = { exists, file: exists && !isDirectory, directory: exists && isDirectory };
        break;
      }
      case '/v1/models':
        json = { data: resident ? [resident] : [] };
        break;
      case '/v1/models/load':
        loads.push(body);
        resident = { ...body, loaded: true, configured: false };
        json = { loaded: true };
        break;
      case '/v1/models/unload':
        unloads.push(body.id);
        resident = undefined;
        json = { unloaded: true };
        break;
    }
    await route.fulfill({ json });
  });

  await page.goto(process.env.UI_BASE_URL || 'http://127.0.0.1:8080');
  await page.getByRole('button', { name: 'Models', exact: true }).click();
  const select = page.locator('#package-pocket-tts');
  await select.waitFor();
  assert.deepEqual(await select.locator('option').evaluateAll((options) => options.map((option) => option.value)),
    variants.map(([id]) => id));
  assert.equal(await select.inputValue(), variants[0][0]);
  const row = page.locator('.model-row').filter({ has: select });
  const [gguf, , safetensors] = variants;
  for (const [id] of [gguf, safetensors]) {
    await select.selectOption(id);
    await row.getByRole('button', { name: 'Download', exact: true }).click();
    await row.getByRole('button', { name: 'Open in Studio' }).waitFor();
  }
  assert.deepEqual([...jobs.keys()], [gguf[0], safetensors[0]]);

  await row.getByRole('button', { name: 'Open in Studio' }).click();
  const buttons = page.locator('.studio-package-buttons button');
  await buttons.first().waitFor();
  assert.deepEqual((await buttons.allTextContents()).map((label) => label.trim()), variants.map(([, label]) => label));
  const safetensorsButton = buttons.getByText(safetensors[1], { exact: true });
  assert.match(await safetensorsButton.getAttribute('class'), /selected-package/);
  for (const [, label] of [safetensors, gguf, safetensors]) {
    await buttons.getByText(label, { exact: true }).click();
    await page.locator('.studio-package-buttons button.resident', { hasText: label }).waitFor();
  }

  assert.deepEqual(loads.map(({ id, path }) => [id, path]), [safetensors, gguf, safetensors]
    .map(([, , modelPath]) => ['pocket-tts', modelPath]));
  assert.deepEqual(unloads, ['pocket-tts', 'pocket-tts']);
  assert.deepEqual(errors, []);
  console.log('PASS Models downloads the declared package IDs and Studio switches between their load targets');
} finally {
  await browser.close();
}
