import assert from 'node:assert/strict';

// Run with Node 18+ against a server built with mp3_encode. No model required.
const server = process.argv[2] || 'http://127.0.0.1:8080';
const formats = await (await fetch(server + '/v1/audio/formats')).json();
assert.ok(formats.formats.includes('mp3'));

function tone(rate, channels) {
  const size = rate * channels * 2;
  const wav = Buffer.alloc(44 + size);
  wav.write('RIFF');
  wav.writeUInt32LE(size + 36, 4);
  wav.write('WAVEfmt ', 8);
  wav.writeUInt32LE(16, 16);
  wav.writeUInt16LE(1, 20);
  wav.writeUInt16LE(channels, 22);
  wav.writeUInt32LE(rate, 24);
  wav.writeUInt32LE(size, 28);
  wav.writeUInt16LE(channels * 2, 32);
  wav.writeUInt16LE(16, 34);
  wav.write('data', 36);
  wav.writeUInt32LE(size, 40);
  for (let i = 0; i < rate * channels; i++) {
    wav.writeInt16LE(Math.round(12000 * Math.sin(880 * Math.PI * Math.floor(i / channels) / rate)), 44 + i * 2);
  }
  return wav;
}

function encode(body, options) {
  return fetch(server + '/v1/audio/encode', {
    method: 'POST', body,
    headers: { 'Content-Type': 'audio/wav', 'X-MP3-Options': JSON.stringify(options) }
  });
}

for (const wav of [tone(16000, 1), tone(48000, 2)]) {
  for (const options of [{ mp3_bitrate: 320 }, { mp3_mode: 'vbr', mp3_quality: 2 }]) {
    const response = await encode(wav, options);
    assert.equal(response.status, 200);
    assert.match(response.headers.get('content-type'), /^audio\/mpeg/);
    const bytes = Buffer.from(await response.arrayBuffer());
    assert.ok(bytes.length > 1000);
    assert.ok(bytes[0] === 255 && (bytes[1] & 224) === 224);
    if (options.mp3_bitrate) assert.equal(bytes[2] >> 4, 14); // MPEG-1 Layer III, 320 kbps
  }
  for (const invalid of [{ mp3_bitrate: 123 }, { mp3_quality: 10 }, { mp3_mode: 'vbr', mp3_bitrate: 128 }]) {
    assert.equal((await encode(wav, invalid)).status, 400);
  }
}
assert.equal((await encode('invalid WAV', {})).status, 400);
console.log('MP3 export smoke checks passed');
