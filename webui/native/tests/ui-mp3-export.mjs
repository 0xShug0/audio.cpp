// Exercise the shipped bundle with a fresh browser context per model.
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const require = createRequire(process.env.UI_BROWSER_TOOLS
  ? path.resolve(process.env.UI_BROWSER_TOOLS, 'package.json') : import.meta.url);
const { chromium } = require('playwright');
const { models } = createRequire(import.meta.url)('../../configs/models_catalog.json');
const bundle = fileURLToPath(new URL('../dist/index.html', import.meta.url));
const browser = await chromium.launch({ channel: process.env.UI_BROWSER_CHANNEL || 'chrome' });

async function check(id, enabled = true) {
  const model = models.find(entry => entry.id === id);
  assert.ok(model, id);
  const page = await browser.newPage();
  page.setDefaultTimeout(5000);
  try {
    let probed = false;
    await page.route('**/*', route => {
      const endpoint = new URL(route.request().url()).pathname;
      if (endpoint === '/') return route.fulfill({ path: bundle, contentType: 'text/html' });
      if (endpoint === '/health') return route.fulfill({ json: { status: 'ok', ui_management: false } });
      if (endpoint === '/v1/models') return route.fulfill({ json: {
        data: [{ ...model, mode: 'offline', loaded: true, configured: true }]
      } });
      if (endpoint === '/v1/audio/formats') {
        probed = true;
        return enabled ? route.fulfill({ json: { formats: ['wav', 'mp3'] } }) : route.fulfill({ status: 404 });
      }
      return route.fulfill({ json: { data: [], voices: [] } });
    });
    await page.goto('http://localhost/');
    await page.locator('button.run').waitFor();
    const format = page.locator('fieldset').filter({ hasText: 'Audio export' }).locator('select').first();
    if (enabled && model.task !== 'asr') {
      await format.waitFor();
      assert.equal(await format.inputValue(), 'wav', id);
      await format.selectOption('mp3');
      assert.equal(await page.getByRole('combobox', { name: 'Bitrate' }).inputValue(), '320', id);
    } else {
      assert.equal(await format.count(), 0, id);
    }
    assert.ok(probed, id);
  } finally {
    await page.close();
  }
}

try {
  for (const id of ['chatterbox', 'haru-4b', 'seed-vc-svc', 'qwen3-tts-1.7b-vdesign',
    'apollo', 'lfm2-audio-s2s', 'lfm3-audio-s2s', 'ace-step', 'kokoro-tts', 'htdemucs',
    'seed-vc', 'whisper-large-v3-turbo']) await check(id);
  await check('chatterbox', false);
  console.log('Studio first-run export checks passed');
} finally {
  await browser.close();
}
