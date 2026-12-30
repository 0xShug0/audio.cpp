import { pcm16WavInfo } from './media/pcm_wav';

function writeAscii(view: DataView, offset: number, text: string) {
  for (let index = 0; index < text.length; index += 1) {
    view.setUint8(offset + index, text.charCodeAt(index));
  }
}

function writePcm16WavHeader(view: DataView, sampleRate: number, channels: number, dataBytes: number) {
  writeAscii(view, 0, 'RIFF');
  view.setUint32(4, 36 + dataBytes, true);
  writeAscii(view, 8, 'WAVE');
  writeAscii(view, 12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, channels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * channels * 2, true);
  view.setUint16(32, channels * 2, true);
  view.setUint16(34, 16, true);
  writeAscii(view, 36, 'data');
  view.setUint32(40, dataBytes, true);
}

export function encodePcm16Wav(buffer: AudioBuffer): Blob {
  const channels = buffer.numberOfChannels;
  const frames = buffer.length;
  const dataBytes = frames * channels * 2;
  const bytes = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(bytes);
  writePcm16WavHeader(view, buffer.sampleRate, channels, dataBytes);

  const samples = Array.from({ length: channels }, (_, channel) => buffer.getChannelData(channel));
  let offset = 44;
  for (let frame = 0; frame < frames; frame += 1) {
    for (let channel = 0; channel < channels; channel += 1) {
      const sample = Math.max(-1, Math.min(1, samples[channel][frame]));
      view.setInt16(offset, sample < 0 ? sample * 32768 : sample * 32767, true);
      offset += 2;
    }
  }
  return new Blob([bytes], { type: 'audio/wav' });
}

export async function concatenateAudioBlobs(blobs: Blob[]): Promise<Blob> {
  if (!blobs.length) throw new Error('No audio chunks were generated.');
  if (blobs.length === 1) return blobs[0];

  const buffers = await Promise.all(blobs.map((blob) => blob.arrayBuffer()));
  const pcm = buffers.map((buffer) => {
    try {
      return pcm16WavInfo(new Uint8Array(buffer));
    } catch {
      return null;
    }
  });
  if (pcm.some((chunk) => chunk?.frames === 0)) {
    throw new Error('Generated chunks contain no audio samples and cannot be joined.');
  }
  const formatError = 'Generated chunks use different audio formats and cannot be joined.';
  // Web Audio decoding resamples to the context rate. Join PCM16 directly.
  if (pcm.every((chunk) => chunk !== null)) {
    const { sampleRate, channels } = pcm[0];
    if (pcm.some((chunk) => chunk.sampleRate !== sampleRate || chunk.channels !== channels)) {
      throw new Error(formatError);
    }
    const payloads = pcm.map((chunk, index) =>
      new Uint8Array(buffers[index], chunk.body, chunk.frames * channels * 2));
    const dataBytes = payloads.reduce((sum, payload) => sum + payload.byteLength, 0);
    const header = new ArrayBuffer(44);
    writePcm16WavHeader(new DataView(header), sampleRate, channels, dataBytes);
    return new Blob([header, ...payloads], { type: 'audio/wav' });
  }

  const context = new AudioContext();
  try {
    const decoded = await Promise.all(buffers.map((buffer) => context.decodeAudioData(buffer)));
    const sampleRate = decoded[0].sampleRate;
    const channels = decoded[0].numberOfChannels;
    for (const chunk of decoded) {
      if (chunk.sampleRate !== sampleRate || chunk.numberOfChannels !== channels) {
        throw new Error(formatError);
      }
    }
    const totalFrames = decoded.reduce((sum, chunk) => sum + chunk.length, 0);
    const merged = context.createBuffer(channels, totalFrames, sampleRate);
    let offset = 0;
    for (const chunk of decoded) {
      for (let channel = 0; channel < channels; channel += 1) {
        merged.copyToChannel(chunk.getChannelData(channel), channel, offset);
      }
      offset += chunk.length;
    }
    return encodePcm16Wav(merged);
  } finally {
    await context.close();
  }
}

export async function browserDecodeToWav(file: File, targetSampleRate?: number): Promise<Blob> {
  if (!targetSampleRate && (file.type === 'audio/wav' || file.name.toLowerCase().endsWith('.wav'))) {
    return file;
  }
  // decodeAudioData resamples to the context rate; avoid a second resampling graph.
  const context = new AudioContext(targetSampleRate ? { sampleRate: targetSampleRate } : undefined);
  try {
    const decoded = await context.decodeAudioData(await file.arrayBuffer());
    return encodePcm16Wav(decoded);
  } finally {
    await context.close();
  }
}
