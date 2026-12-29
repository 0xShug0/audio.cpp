// Studio must request and display word times for offline GigaAM when enabled.
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const require = createRequire(process.env.UI_BROWSER_TOOLS
  ? path.resolve(process.env.UI_BROWSER_TOOLS, 'package.json') : import.meta.url);
const { chromium } = require('playwright');
const { models } = createRequire(import.meta.url)('../../configs/models_catalog.json');
const bundle = fileURLToPath(new URL('../dist/index.html', import.meta.url));
const wav = fileURLToPath(new URL('../../../assets/asr_validation/librispeech/librispeech_test_clean_6930-75918-0000.wav', import.meta.url));
const words = [
  { word: 'first', start_sample: 1600, end_sample: 4800 },
  { word: 'second', start_sample: 6400, end_sample: 9600 }
];
const browser = await chromium.launch({ channel: process.env.UI_BROWSER_CHANNEL || 'chrome' });
try {
  const page = await browser.newPage({ locale: 'en-US' });
  page.setDefaultTimeout(10000);
  const model = models.find(entry => entry.id === 'gigaam-v3-ctc');
  const requests = [];
  await page.route('**/*', route => {
    const endpoint = new URL(route.request().url()).pathname;
    if (endpoint === '/') return route.fulfill({ path: bundle, contentType: 'text/html' });
    if (endpoint === '/health') return route.fulfill({ json: { status: 'ok', ui_management: false } });
    if (endpoint === '/v1/models') return route.fulfill({ json: {
      data: [{ ...model, loaded: true, configured: true }]
    } });
    if (endpoint === '/v1/ui/upload') return route.fulfill({ json: { path: '/fixture/upload.wav' } });
    if (endpoint.startsWith('/v1/audio/transcriptions')) {
      const body = route.request().postDataJSON();
      requests.push({ endpoint, body });
      return route.fulfill({ json: { text: 'first second', timing: {},
        ...(endpoint.endsWith('/details') && body.options.return_timestamps ? { words, sample_rate: 16000 } : {}) } });
    }
    return route.fulfill({ json: { data: [], voices: [] } });
  });
  await page.goto('http://localhost/');
  await page.getByRole('button', { name: /^ASR \/ Transcription/ }).click();
  await page.locator('#model').selectOption(model.id);
  await page.locator('#source').setInputFiles(wav);
  await page.locator('.studio-options').filter({ has: page.locator('#param-return_timestamps') }).locator('summary').click();
  const checkbox = page.getByLabel('Word timestamps', { exact: true });
  for (const timed of [false, true]) {
    if (await checkbox.isChecked() !== timed) await checkbox.press('Space');
    await page.locator('button.run').click();
    await page.waitForFunction(() => document.querySelector('.runbar .status')?.textContent.includes('Complete in'));
    const request = requests.at(-1);
    await page.locator('.studio-response-details summary').click();
    const response = JSON.parse(await page.locator('.studio-response-details pre').innerText());
    await page.locator('.studio-response-details summary').click();
    const settings = await page.locator('.settings-download').evaluate(async link => (await fetch(link.href)).json());
    assert.equal(request.endpoint, '/v1/audio/transcriptions' + (timed ? '/details' : ''));
    assert.equal(request.body.options.return_timestamps, timed);
    assert.deepEqual(settings.requests, [request]);
    assert.deepEqual(response.words, timed ? words : undefined);
    assert.equal(response.sample_rate, timed ? 16000 : undefined);
  }
  console.log('PASS Studio routes GigaAM word timestamps and records the request and response');
} finally {
  await browser.close();
}
