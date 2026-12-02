// Real browser interaction against deterministic, incrementally delivered HTTP
// responses. No model weights or prerecorded output fixtures are required.
import { createRequire } from 'node:module';
import { readFile, readdir } from 'node:fs/promises';
import { createServer } from 'node:http';
import path from 'node:path';
import assert from 'node:assert/strict';

const require = createRequire(process.env.UI_BROWSER_TOOLS
  ? path.resolve(process.env.UI_BROWSER_TOOLS, 'package.json') : import.meta.url);
const { chromium } = require('playwright');
const root = path.resolve(import.meta.dirname, '../../..');
const html = await readFile(path.join(root, 'webui/native/dist/index.html'));
const baselineHtml = process.env.UI_BASELINE_HTML ? await readFile(process.env.UI_BASELINE_HTML) : null;
const specs = await Promise.all((await readdir(path.join(root, 'model_specs')))
  .filter(name => name.endsWith('.json')).map(async name => JSON.parse(await readFile(path.join(root, 'model_specs', name)))));
const libraPackageId = 'libra_tts_bf16_safetensors';
const packages = specs.flatMap(spec => (spec.packages || []).map(pkg => ({
  id: pkg.id, installed: pkg.id !== libraPackageId, state: 'ok', size_bytes: 100,
  load_target: { family: spec.family,
    model_path: pkg.format === 'gguf' ? `/fixture/${pkg.target_directory}/${pkg.files?.find(file => file.endsWith('.gguf')) || 'weights.gguf'}`
      : `/fixture/${pkg.target_directory}`,
    load_options: {}, session_options: {} }
})));
// Stereo signal detects accidentally dropping the second channel during playback.
const wav = Buffer.alloc(44 + 6400 * 4);
wav.write('RIFF'); wav.writeUInt32LE(wav.length - 8, 4); wav.write('WAVEfmt ', 8);
wav.writeUInt32LE(16, 16); wav.writeUInt16LE(1, 20); wav.writeUInt16LE(2, 22);
wav.writeUInt32LE(16000, 24); wav.writeUInt32LE(64000, 28);
wav.writeUInt16LE(4, 32); wav.writeUInt16LE(16, 34);
wav.write('data', 36); wav.writeUInt32LE(wav.length - 44, 40);
for (let i = 0; i < 6400; ++i) {
  wav.writeInt16LE(Math.round(1000 * Math.sin(i * .08)), 44 + i * 4);
  wav.writeInt16LE(Math.round(1000 * Math.cos(i * .09)), 46 + i * 4);
}
const audio = wav.toString('base64');
const registered = new Map();
const requests = [];
const loads = [];
const installs = [];
let libraInstall;
let libraLocalFilesRemoved = false;
let finishStream;
let emitStream;
let releaseSpeech;
let holdSpeech = false;
let streamClosed = 0;
let streamBehavior = 'audio';
let uiManagement = true;
const server = createServer(async (req, res) => {
  try {
    const url = new URL(req.url, 'http://fixture');
    let json = { data: [], voices: [] };
    const chunks = [];
    for await (const chunk of req) chunks.push(chunk);
    const raw = Buffer.concat(chunks);
    const data = req.headers['content-type']?.includes('application/json') ? JSON.parse(raw || '{}') : {};
    if (url.pathname === '/health') json = { status: 'ok', backend: 'fixture', models: registered.size, ui: true, ui_management: uiManagement };
    else if (url.pathname === '/v1/audio/voices' && ['libra-tts', 'libra_tts'].includes(url.searchParams.get('model'))) {
      json = { voices: ['unrelated-recording'] };
    }
    else if (url.pathname === '/v1/models') json = { data: [...registered.values()] };
    else if (url.pathname === '/v1/models/load') { loads.push(data); registered.set(data.id, { ...data, loaded: true, configured: false }); }
    else if (url.pathname === '/v1/models/unload') registered.delete(data.id);
    else if (url.pathname === '/v1/ui/models-root') json = { models_root: '/fixture', default_models_root: '/fixture', is_default: true };
    else if (url.pathname === '/v1/ui/models/package-sizes') json = { state: 'complete', message: '', data: packages };
    else if (url.pathname === '/v1/ui/models/install' && data.id === libraPackageId) {
      installs.push(data);
      libraInstall = { id: data.id, state: 'complete', message: 'Installed', downloaded_bytes: 100,
        total_bytes: 100, progress_percent: 100, exit_code: 0, started_at_ms: 1, finished_at_ms: 2 };
      packages.find(pkg => pkg.id === data.id).installed = true;
      json = libraInstall;
    }
    else if (url.pathname === '/v1/ui/models/install-status') json = { data: libraInstall ? [libraInstall] : [] };
    else if (url.pathname === '/v1/ui/path-status') {
      const isLibraDirectory = data.path === '/fixture/Libra-TTS';
      const isLibraGguf = data.path?.includes('/Libra-TTS-GGUF/');
      const exists = isLibraDirectory ? !!libraInstall : !isLibraGguf ||
        (!libraLocalFilesRemoved && !data.path.endsWith('/libra-tts-q8_0.gguf'));
      json = { exists, file: exists && !isLibraDirectory, directory: exists && isLibraDirectory };
    }
    else if (url.pathname === '/v1/ui/upload') json = { path: '/fixture/input.wav' };
    else if (url.pathname === '/v1/audio/speech') {
      requests.push({ path: url.pathname, body: data });
      res.writeHead(200, { 'Content-Type': 'audio/wav' });
      if (holdSpeech) await new Promise(resolve => { releaseSpeech = resolve; });
      res.end(wav); return;
    } else if (url.pathname === '/v1/tasks/stream') {
      requests.push({ path: url.pathname, body: data });
      res.writeHead(200, { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache' });
      res.on('close', () => { ++streamClosed; });
      const send = value => res.write(`data: ${JSON.stringify(value)}\n\n`);
      emitStream = () => send({ type: 'task.stream.event', event: streamBehavior === 'text'
        ? { partial_text_snapshot: { text: 'Hello again' } }
        : { named_audio_outputs: [{ id: 'chunk_1', audio }] } });
      send({ type: 'task.stream.event', event: streamBehavior === 'text'
        ? { partial_text: { text: 'Hello' } }
        : { partial_text: { text: 'Speaking now' }, named_audio_outputs: [{ id: 'chunk_0', audio }] } });
      finishStream = () => {
        send({ type: 'task.stream.done', result: streamBehavior === 'text'
          ? { text: 'Hello again', timing: { ttft_ms: 10 } }
          : streamBehavior === 'named'
            ? { named_audio_outputs: [{ id: 'output', audio }], timing: { ttft_ms: 10 } }
            : { audio, timing: { ttft_ms: 10 } } });
        res.end('data: [DONE]\n\n');
      };
      return;
    } else if (!url.pathname.startsWith('/v1/')) {
      res.writeHead(200, { 'Content-Type': 'text/html',
        'Content-Security-Policy': "default-src 'self' 'unsafe-inline' blob: data:; connect-src 'self'; media-src 'self' blob: data:" }); res.end(url.searchParams.has('baseline') && baselineHtml ? baselineHtml : html); return;
    }
    res.writeHead(200, { 'Content-Type': 'application/json' }); res.end(JSON.stringify(json));
  } catch (error) { res.writeHead(500); res.end(String(error)); }
});
await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
const browser = await chromium.launch({
  ...(process.env.UI_BROWSER_EXECUTABLE
    ? { executablePath: process.env.UI_BROWSER_EXECUTABLE }
    : { channel: process.env.UI_BROWSER_CHANNEL || 'chrome' }),
  headless: true
});
try {
  const context = await browser.newContext({ viewport: { width: 1440, height: 1100 } });
  await context.addInitScript(() => {
    window.playbackProbe = { contexts: 0, starts: [], stops: 0 };
    const NativeAudioContext = window.AudioContext;
    window.AudioContext = class extends NativeAudioContext {
      constructor(options) { super(options); ++window.playbackProbe.contexts; }
      createBufferSource() {
        const source = super.createBufferSource();
        const start = source.start.bind(source), stop = source.stop.bind(source);
        source.start = (...args) => { window.playbackProbe.starts.push({ channels: source.buffer.numberOfChannels, time: args[0] }); return start(...args); };
        source.stop = (...args) => { ++window.playbackProbe.stops; return stop(...args); };
        return source;
      }
    };
  });
  let baselineRequest;
  if (baselineHtml) {
    const baseline = await context.newPage();
    await baseline.goto(`http://127.0.0.1:${server.address().port}?baseline`);
    await baseline.getByRole('button', { name: /^Text to speech/ }).click();
    await baseline.locator('#model').selectOption('pocket-tts');
    await baseline.waitForFunction(() => !document.querySelector('button.run').disabled);
    await baseline.locator('#text').fill('Hello from Pocket TTS.');
    await baseline.locator('button.run').click();
    await baseline.waitForFunction(() => document.querySelector('.runbar .status')?.textContent.includes('Complete in'));
    baselineRequest = requests.at(-1);
    assert.equal(await baseline.evaluate(() => window.playbackProbe.starts.length), 0);
    await baseline.close();
    registered.clear(); requests.length = 0; loads.length = 0;
  }
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(`http://127.0.0.1:${server.address().port}`);
  await page.getByRole('button', { name: /^Text to speech/ }).click();
  const choose = async id => {
    await page.locator('#model').selectOption(id);
    await page.waitForFunction(() => !document.querySelector('button.run').disabled);
  };
  const complete = () => page.waitForFunction(() => document.querySelector('.runbar .status')?.textContent.includes('Complete in'));
  const starts = () => page.evaluate(() => window.playbackProbe.starts.length);
  await choose('pocket-tts');
  await page.locator('#text').fill('Hello from Pocket TTS.');
  assert.equal(await page.getByRole('checkbox', { name: 'Streaming mode', exact: true }).isChecked(), false);
  assert.equal(await page.getByRole('checkbox', { name: 'Auto play', exact: true }).isChecked(), false);
  await page.locator('button.run').click(); await complete();
  const original = requests.at(-1).body;
  assert.equal(requests.at(-1).path, '/v1/audio/speech');
  if (baselineRequest) assert.deepEqual(requests.at(-1), baselineRequest, 'default request must match main');
  assert.equal(loads.at(-1).mode, 'offline');
  assert.equal(await starts(), 0);
  console.log('PASS default path: original speech endpoint, offline mode, no autoplay');

  holdSpeech = true;
  await page.getByText('Auto play', { exact: true }).click();
  await page.locator('button.run').click();
  await page.waitForFunction(() => window.playbackProbe.contexts > 0);
  // Complete while another tab is foregrounded: no second gesture may be needed.
  const other = await context.newPage(); await other.goto('about:blank'); await other.bringToFront();
  while (!releaseSpeech) await new Promise(resolve => setTimeout(resolve, 10));
  releaseSpeech(); holdSpeech = false;
  await complete(); assert.equal(await starts(), 1);
  assert.equal(await page.evaluate(() => window.playbackProbe.starts[0].channels), 2);
  assert.deepEqual(requests.at(-1).body, original);
  await other.close(); await page.bringToFront();
  console.log('PASS autoplay: same request, stereo playback after completion in another tab');

  await page.getByText('Auto play', { exact: true }).click();
  streamBehavior = 'named';
  await page.getByText('Streaming mode', { exact: true }).click();
  await page.locator('button.run').click();
  await page.getByLabel('Streaming text', { exact: true }).waitFor();
  assert.equal(await starts(), 1, 'streaming alone must not autoplay');
  await page.getByRole('button', { name: 'Play live', exact: true }).click();
  await page.waitForFunction(() => window.playbackProbe.starts.length === 2);
  assert.equal(loads.at(-1).mode, 'streaming');
  assert.equal(requests.at(-1).path, '/v1/tasks/stream');
  assert.equal(requests.at(-1).body.request.text, original.input);
  assert.equal(requests.at(-1).body.request.voice_id, original.voice);
  assert.deepEqual(requests.at(-1).body.request.options, original.options);
  assert.equal(requests.at(-1).body.speech_request, undefined);
  assert.equal(await page.locator('button.run').isDisabled(), true);
  finishStream(); await complete(); assert.equal(await starts(), 2);
  console.log('PASS streaming: text and stereo audio before completion, correct voice/options, named final audio, no replay');
  if (process.env.UI_SCREENSHOT) await page.screenshot({ path: process.env.UI_SCREENSHOT, fullPage: true });

  await page.locator('button.run').click();
  await page.getByRole('button', { name: 'Play live', exact: true }).click();
  await page.waitForFunction(() => window.playbackProbe.starts.length === 3);
  await page.getByRole('button', { name: 'Stop playback', exact: true }).click();
  emitStream(); finishStream(); await complete();
  assert.equal(await starts(), 3);
  console.log('PASS stop playback: remaining stream chunks stay muted');

  await page.locator('button.run').click();
  await page.getByRole('button', { name: 'Play live', exact: true }).click();
  await page.waitForFunction(() => window.playbackProbe.starts.length === 4);
  const closed = streamClosed;
  await page.getByRole('button', { name: 'Cancel', exact: true }).click();
  await page.waitForFunction(() => document.querySelector('.runbar .status')?.textContent.includes('Cancelled'));
  const closeDeadline = Date.now() + 5000;
  while (streamClosed === closed && Date.now() < closeDeadline) await new Promise(resolve => setTimeout(resolve, 10));
  assert(streamClosed > closed, 'cancel must close the HTTP stream');
  assert((await page.evaluate(() => window.playbackProbe.stops)) > 0);
  await page.locator('button.run').click();
  await page.getByRole('button', { name: 'Play live', exact: true }).click();
  await page.waitForFunction(() => window.playbackProbe.starts.length === 5);
  finishStream(); await complete();
  console.log('PASS cancellation closes the stream and clears audio; the next request plays normally');

  await page.getByText('Streaming mode', { exact: true }).click();
  await page.locator('button.run').click(); await complete();
  assert.equal(loads.at(-1).mode, 'offline');
  assert.equal(requests.at(-1).path, '/v1/audio/speech');
  assert.deepEqual(requests.at(-1).body, original);
  assert.equal(await starts(), 5);
  console.log('PASS disabling streaming restores original request, mode, and manual playback');

  await choose('voxmel-tts');
  assert.equal(await page.getByRole('checkbox', { name: 'Streaming mode', exact: true }).count(), 0);
  assert.equal(await page.getByRole('checkbox', { name: 'Auto play', exact: true }).count(), 1);
  console.log('PASS non-streaming model offers autoplay without streaming');

  await page.getByRole('button', { name: /^ASR \/ Transcription/ }).click();
  await choose('moonshine-asr-tiny');
  await page.locator('input[type=file][accept*="audio"]').first().setInputFiles({ name: 'input.wav', mimeType: 'audio/wav', buffer: wav });
  await page.getByText('Streaming mode', { exact: true }).click();
  streamBehavior = 'text';
  await page.locator('button.run').click();
  await page.getByLabel('Streaming text', { exact: true }).waitFor();
  assert.equal(await page.getByLabel('Streaming text', { exact: true }).textContent(), 'Hello');
  emitStream();
  await page.waitForFunction(() => document.querySelector('[aria-label="Streaming text"]')?.textContent === 'Hello again');
  finishStream(); await complete();
  assert.equal(await starts(), 5);
  console.log('PASS text-only streaming handles deltas and snapshots without audio playback');
  await page.getByRole('button', { name: /^Text to speech/ }).click();
  await page.locator('#model').selectOption('libra-tts-gguf');
  assert.deepEqual(await page.locator('#model option').evaluateAll(options =>
    options.filter(option => /Libra-TTS/.test(option.textContent)).map(option => option.value)), ['libra-tts-gguf']);
  const libraFormats = page.locator('.studio-package-buttons');
  assert.deepEqual((await libraFormats.getByRole('button').allTextContents()).map(text => text.trim()),
    ['GGUF Q8', 'GGUF FP16', 'GGUF BF16', 'BF16 Safetensors']);
  await page.waitForFunction(() => document.querySelector('.studio-package-buttons .selected-package')?.textContent.trim() === 'GGUF FP16');
  assert.equal(await libraFormats.getByRole('button', { name: 'GGUF Q8', exact: true }).isDisabled(), true);
  const libraBf16 = libraFormats.getByRole('button', { name: 'GGUF BF16', exact: true });
  await libraBf16.click();
  await libraFormats.locator('button.resident').filter({ hasText: 'GGUF BF16' }).waitFor();
  assert.equal(loads.at(-1).path, '/fixture/Libra-TTS-GGUF/libra-tts-bf16.gguf');
  const libraFp16 = libraFormats.getByRole('button', { name: 'GGUF FP16', exact: true });
  await libraFp16.click();
  await libraFormats.locator('button.resident').filter({ hasText: 'GGUF FP16' }).waitFor();
  assert.equal(loads.at(-1).path, '/fixture/Libra-TTS-GGUF/libra-tts-f16.gguf');
  await libraFp16.click();
  await libraFormats.locator('button.resident').waitFor({ state: 'detached' });
  assert.equal(await libraFormats.getByRole('button', { name: 'BF16 Safetensors', exact: true }).isDisabled(), true);
  console.log('PASS Libra-TTS: one entry with available local checkpoint buttons');

  await page.getByRole('button', { name: 'Models', exact: true }).click();
  await page.getByRole('searchbox', { name: 'Search models' }).fill('Libra-TTS');
  const libraRow = page.locator('.model-row').filter({ hasText: 'Libra-TTS' });
  assert.equal(await libraRow.count(), 1);
  assert.deepEqual(await libraRow.getByRole('option').allTextContents(), ['BF16 Safetensors · Not installed']);
  assert.equal(await libraRow.getByText('GGUF variants require manual setup').isVisible(), true);
  page.once('dialog', dialog => dialog.accept());
  await libraRow.getByRole('button', { name: 'Download', exact: true }).click();
  await libraRow.getByRole('button', { name: 'Open in Studio' }).click();
  assert.deepEqual(installs, [{ id: libraPackageId, overwrite: false }]);
  const libraSafetensors = libraFormats.getByRole('button', { name: 'BF16 Safetensors', exact: true });
  await libraSafetensors.click();
  await libraFormats.locator('button.resident').filter({ hasText: 'BF16 Safetensors' }).waitFor();
  assert.equal(loads.at(-1).path, '/fixture/Libra-TTS');
  await libraBf16.click();
  await libraFormats.locator('button.resident').filter({ hasText: 'GGUF BF16' }).waitFor();
  assert.equal(loads.at(-1).path, '/fixture/Libra-TTS-GGUF/libra-tts-bf16.gguf');
  await libraBf16.click();
  await libraFormats.locator('button.resident').waitFor({ state: 'detached' });
  await page.reload();
  await page.waitForFunction(() => document.querySelector('.studio-package-buttons .selected-package')?.textContent.trim() === 'GGUF BF16');
  libraLocalFilesRemoved = true;
  const beforeMissingCheckpoint = loads.length;
  await libraBf16.click();
  await page.getByText('Libra-TTS (experimental) GGUF BF16 is not available at the expected path.', { exact: true }).first().waitFor();
  assert.equal(loads.length, beforeMissingCheckpoint);
  await page.reload();
  await page.waitForFunction(() => document.querySelector('.studio-package-buttons .selected-package')?.textContent.trim() === 'BF16 Safetensors');
  console.log('PASS Libra-TTS: Models downloads BF16 Safetensors and Studio can switch back to local GGUF');

  registered.set('libra-tts', {
    id: 'libra-tts', family: 'libra_tts', task: 'tts', mode: 'streaming',
    path: '/fixture/Libra-TTS', loaded: false, configured: true
  });
  await page.reload();
  await page.getByRole('button', { name: /^Text to speech/ }).click();
  await choose('libra-tts');
  const libraVoice = page.locator('#quick-start-voice');
  assert.deepEqual(await libraVoice.locator('option').allTextContents(),
    ['nina', 'sofia', 'aliya', 'omar', 'jon', 'bob', 'maya', 'sam']);
  assert.equal(await libraVoice.inputValue(), 'preset:nina');
  assert.equal(await page.locator('input#voice').count(), 0);
  await libraVoice.selectOption('preset:maya');
  await page.locator('#text').fill('Hello from Libra.');
  const libraAdvanced = page.locator('details.studio-options').filter({ has: page.locator('textarea.code') });
  await libraAdvanced.locator('summary').click();
  await libraAdvanced.locator('textarea').fill('{"guidance_scale":3,"temperature":0.6}');
  const libraStreaming = page.getByRole('checkbox', { name: 'Streaming mode', exact: true });
  assert.equal(await libraStreaming.isChecked(), false);
  const beforeLibra = loads.length;
  streamBehavior = 'audio';
  await page.getByText('Streaming mode', { exact: true }).click();
  assert.equal(await libraStreaming.isChecked(), true);
  await page.locator('button.run').click();
  await page.getByRole('button', { name: 'Play live', exact: true }).waitFor();
  assert.equal(requests.at(-1).path, '/v1/tasks/stream');
  assert.equal(requests.at(-1).body.request.voice_id, 'maya');
  assert.equal('guidance_scale' in requests.at(-1).body.request.options, false);
  assert.equal(requests.at(-1).body.request.options.temperature, 0.6);
  finishStream(); await complete();
  await page.getByText('Streaming mode', { exact: true }).click();
  assert.equal(await libraStreaming.isChecked(), false);
  await page.locator('button.run').click(); await complete();
  assert.equal(requests.at(-1).path, '/v1/audio/speech');
  assert.equal(requests.at(-1).body.voice, 'maya');
  assert.equal('guidance_scale' in requests.at(-1).body.options, false);
  assert.equal(requests.at(-1).body.options.temperature, 0.6);
  assert.equal(loads.length, beforeLibra, 'preserve the server-configured Safetensors path and mode');
  console.log('PASS Libra-TTS: built-in presets only and streaming on/off for a lazy Safetensors model');
  uiManagement = false;
  registered.clear();
  registered.set('libra_tts', {
    id: 'libra_tts', family: 'libra_tts', task: 'tts', mode: 'streaming',
    path: '/app/models/Ekam/Libra-TTS', loaded: false, configured: true
  });
  await page.reload();
  await choose('libra_tts');
  assert.equal(await libraVoice.inputValue(), 'preset:nina');
  assert.equal(await libraStreaming.isVisible(), true);
  await page.locator('#text').fill('Hello from the configured model.');
  await page.locator('button.run').click(); await complete();
  assert.equal(requests.at(-1).body.model, 'libra_tts');
  assert.equal(requests.at(-1).body.voice, 'nina');
  assert.equal('guidance_scale' in requests.at(-1).body.options, false);
  console.log('PASS Libra-TTS: custom server ID keeps the voice defaults and omits unsupported guidance');
  assert.deepEqual(errors, []);
  console.log('PASS no browser runtime errors');
} finally {
  await browser.close();
  server.closeAllConnections();
  await new Promise(resolve => server.close(resolve));
}
