// Audio to subtitles asks for word times by default and builds cues from them.
// Exercises the shipped bundle; the speech model is an HTTP fixture that, like
// the server, returns words only when return_timestamps is true.
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const require = createRequire(process.env.UI_BROWSER_TOOLS
  ? path.resolve(process.env.UI_BROWSER_TOOLS, 'package.json') : import.meta.url);
const { chromium } = require('playwright');
const { models } = createRequire(import.meta.url)('../../configs/models_catalog.json');
const bundle = fileURLToPath(new URL('../dist/index.html', import.meta.url));
const wav = Buffer.alloc(44 + 1600 * 2);
wav.write('RIFF'); wav.writeUInt32LE(wav.length - 8, 4); wav.write('WAVEfmt ', 8);
wav.writeUInt32LE(16, 16); wav.writeUInt16LE(1, 20); wav.writeUInt16LE(1, 22);
wav.writeUInt32LE(16000, 24); wav.writeUInt32LE(32000, 28);
wav.writeUInt16LE(2, 32); wav.writeUInt16LE(16, 34);
wav.write('data', 36); wav.writeUInt32LE(wav.length - 44, 40);
const words = [['Good', 8], ['evening.', 8.5], ['Welcome', 15], ['back.', 15.5]]
  .map(([word, start]) => ({ word, start_sample: start * 16000, end_sample: (start + 0.4) * 16000 }));
const browser = await chromium.launch({ channel: process.env.UI_BROWSER_CHANNEL || 'chrome' });

async function generate(id, configure = async () => {}) {
  const model = models.find(entry => entry.id === id);
  assert.ok(model, id);
  const page = await browser.newPage();
  page.setDefaultTimeout(10000);
  let options;
  try {
    await page.route('**/*', route => {
      const endpoint = new URL(route.request().url()).pathname;
      if (endpoint === '/') return route.fulfill({ path: bundle, contentType: 'text/html' });
      if (endpoint === '/health') return route.fulfill({ json: { status: 'ok', ui_management: false } });
      if (endpoint === '/v1/models') return route.fulfill({ json: {
        data: [{ ...model, mode: 'offline', loaded: true, configured: true }]
      } });
      if (endpoint === '/v1/ui/upload') return route.fulfill({ json: { path: '/fixture/upload.wav' } });
      if (endpoint === '/v1/audio/transcriptions/details') {
        options = route.request().postDataJSON().options;
        const timed = options.return_timestamps === true;
        if (timed && (options.template_name ?? 'default') !== 'default') {
          return route.fulfill({ status: 400, json: { error: { message: 'word times need a transcript' } } });
        }
        return route.fulfill({ json: { text: words.map(w => w.word).join(' '), sample_rate: 16000,
          ...(timed ? { words } : {}), timing: { audio_duration_ms: 20000 } } });
      }
      return route.fulfill({ json: { data: [], voices: [] } });
    });
    await page.goto('http://localhost/');
    await page.getByRole('button', { name: 'Apps', exact: true }).click();
    await page.getByText('Audio to subtitles').first().click();
    await page.locator('input[type=file][accept="audio/*,video/*"]')
      .setInputFiles({ name: 'speech.wav', mimeType: 'audio/wav', buffer: wav });
    await page.getByLabel('ASR model').first().selectOption({ index: 1 });
    await configure(page);
    await page.getByRole('button', { name: 'Generate subtitles' }).click();
    await page.locator('.cue-row').first().waitFor();
    const starts = await page.locator('.cue-row').evaluateAll(rows =>
      rows.map(row => row.querySelector('.time-input').value));
    return { options, starts, source: await page.locator('.metrics dd').first().innerText() };
  } finally {
    await page.close();
  }
}
const settings = page => page.getByRole('button', { name: 'More generation options' }).click();

try {
  for (const id of ['whisper-large-v3-turbo', 'nemotron-transcribe', 'cohere-asr2', 'gigaam-v3-ctc', 'owsm-base']) {
    const timed = await generate(id);
    assert.equal(timed.options.return_timestamps, true, id);
    assert.equal(timed.source, 'Word timestamps', id);
    assert.deepEqual(timed.starts, ['00:00:08.000', '00:00:15.000'], id);
  }
  console.log('PASS word times are requested by default and set the cue times');

  const off = await generate('whisper-large-v3-turbo', async page => {
    await settings(page);
    const box = page.getByLabel('Word timestamps');
    assert.equal(await box.isChecked(), true, 'The setting must show what is requested');
    await box.uncheck();
  });
  assert.equal(off.options.return_timestamps, false);
  assert.equal(off.source, 'Estimated from text');
  console.log('PASS switching word timestamps off is respected');

  const translated = await generate('nemotron-transcribe', async page => {
    await settings(page);
    await page.getByLabel('Task template').selectOption('translation');
  });
  assert.equal(translated.options.return_timestamps, false);
  console.log('PASS a translation, which has no word times, is still generated');

  assert.equal('return_timestamps' in (await generate('moonshine-asr-tiny')).options, false);
  console.log('PASS models without the option are not sent it');
} finally {
  await browser.close();
}
