import {
  AudioBufferSource,
  BufferTarget,
  CanvasSource,
  Mp4OutputFormat,
  Output,
  Quality,
  canEncodeAudio,
  canEncodeVideo
} from 'mediabunny';
import type { TaskStreamMessage } from '$lib/api';

export interface Rgb24VideoMeta {
  width?: string;
  height?: string;
  frames?: string;
  fps?: string;
  format?: string;
}

export interface VideoOutputArtifact {
  id: string;
  url: string;
  extension: string;
  mime: string;
  blob?: Blob;
}

interface VideoTaskArtifact {
  id?: unknown;
  payload?: unknown;
  meta?: Record<string, string>;
}

export interface PreparedVideoOutput {
  artifacts: VideoOutputArtifact[];
  warning: string;
}

function positiveInteger(value: string | undefined, name: string, label: string): number {
  const parsed = Number(value);
  if (!Number.isSafeInteger(parsed) || parsed <= 0) {
    throw new Error(`${label} video has invalid ${name} metadata`);
  }
  return parsed;
}

export function decodeBase64Frame(payload: string, offset: number, length: number): Uint8Array {
  const binary = atob(payload.slice(offset, offset + length));
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) bytes[index] = binary.charCodeAt(index);
  return bytes;
}

export function rgb24ToRgba(rgb: Uint8Array): Uint8ClampedArray<ArrayBuffer> {
  const rgba = new Uint8ClampedArray(rgb.length / 3 * 4);
  for (let source = 0, target = 0; source < rgb.length; source += 3, target += 4) {
    rgba[target] = rgb[source];
    rgba[target + 1] = rgb[source + 1];
    rgba[target + 2] = rgb[source + 2];
    rgba[target + 3] = 255;
  }
  return rgba;
}

function trimAudio(audioContext: AudioContext, source: AudioBuffer, duration: number): AudioBuffer {
  const frameCount = Math.min(source.length, Math.ceil(duration * source.sampleRate));
  if (frameCount === source.length) return source;
  const trimmed = audioContext.createBuffer(source.numberOfChannels, frameCount, source.sampleRate);
  for (let channel = 0; channel < source.numberOfChannels; channel += 1) {
    trimmed.copyToChannel(source.getChannelData(channel).subarray(0, frameCount), channel);
  }
  return trimmed;
}

export async function encodeRgb24Mp4(
  payload: string | readonly string[],
  meta: Rgb24VideoMeta,
  drivingAudio: File,
  label: string,
  audioCodec: 'aac' | 'opus' = 'aac'
): Promise<{ blob: Blob; audioIncluded: boolean }> {
  if (meta.format !== 'rgb24') throw new Error(`${label} video artifact is not RGB24`);
  if (typeof VideoEncoder === 'undefined') {
    throw new Error('This browser does not support H.264 encoding through WebCodecs');
  }

  const width = positiveInteger(meta.width, 'width', label);
  const height = positiveInteger(meta.height, 'height', label);
  const frames = positiveInteger(meta.frames, 'frame count', label);
  const fps = Number(meta.fps);
  if (!Number.isFinite(fps) || fps <= 0) throw new Error(`${label} video has invalid frame rate metadata`);
  const bytesPerFrame = width * height * 3;
  const base64CharsPerFrame = bytesPerFrame / 3 * 4;
  const expectedPayloadLength = Math.ceil(bytesPerFrame * frames / 3) * 4;
  // The array form contains one base64 payload per frame, avoiding a second
  // full-video string for APIs that return individual frame artifacts.
  const validPayload = typeof payload === 'string'
    ? payload.length === expectedPayloadLength
    : payload.length === frames && payload.every(frame => frame.length === base64CharsPerFrame);
  if (!validPayload) {
    throw new Error(`${label} RGB24 payload size does not match its video metadata`);
  }

  async function* chunks(): AsyncGenerator<Rgb24VideoChunk> {
    if (typeof payload === 'string') yield { payload, meta };
    else for (const frame of payload) yield { payload: frame, meta: { ...meta, frames: '1' } };
  }
  return encodeRgb24StreamMp4(chunks(), drivingAudio, label, audioCodec);
}

export interface Rgb24VideoChunk {
  payload: string;
  meta: Rgb24VideoMeta;
}

// Consume and encode each RGB chunk before requesting the next. Only encoded
// MP4 packets accumulate; raw frames are not retained for the whole video.
export async function encodeRgb24StreamMp4(
  chunks: AsyncIterable<Rgb24VideoChunk>,
  drivingAudio: File,
  label: string,
  audioCodec: 'aac' | 'opus' = 'aac'
): Promise<{ blob: Blob; audioIncluded: boolean }> {
  const iterator = chunks[Symbol.asyncIterator]();
  const audioContext = new AudioContext();
  let output: Output | null = null;
  try {
    let next = await iterator.next();
    if (next.done) throw new Error(`${label} returned no RGB24 video artifact.`);
    const meta = next.value.meta;
    const width = positiveInteger(meta.width, 'width', label);
    const height = positiveInteger(meta.height, 'height', label);
    const fps = Number(meta.fps);
    if (meta.format !== 'rgb24' || !Number.isFinite(fps) || fps <= 0) {
      throw new Error(`${label} video has invalid format or frame rate metadata`);
    }
    if (typeof VideoEncoder === 'undefined') {
      throw new Error('This browser does not support H.264 encoding through WebCodecs');
    }
    const bytesPerFrame = width * height * 3;
    const base64CharsPerFrame = bytesPerFrame / 3 * 4;
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext('2d', { alpha: false });
    if (!context) throw new Error(`Unable to create the ${label} video canvas`);

    const decodedAudio = await audioContext.decodeAudioData(await drivingAudio.arrayBuffer());
    const videoQuality = new Quality('high');
    const audioQuality = new Quality('high');
    if (!await canEncodeVideo('avc', { width, height, quality: videoQuality })) {
      throw new Error(`This browser cannot encode H.264 video for ${label} MP4 output`);
    }
    const audioConfig = {
      numberOfChannels: decodedAudio.numberOfChannels,
      sampleRate: decodedAudio.sampleRate,
      quality: audioQuality
    };
    const audioIncluded = typeof AudioEncoder !== 'undefined' && await canEncodeAudio(audioCodec, audioConfig);
    const target = new BufferTarget();
    output = new Output({
      format: new Mp4OutputFormat({ fastStart: 'in-memory' }),
      target
    });
    const videoSource = new CanvasSource(canvas, {
      codec: 'avc',
      quality: videoQuality,
      keyFrameInterval: 2,
      onEncodedPacket: (_packet, metadata) => {
        const decoderConfig = metadata?.decoderConfig;
        const description = decoderConfig?.description;
        if (metadata && decoderConfig && description !== undefined) {
          const normalizedConfig: VideoDecoderConfig = { ...decoderConfig };
          if (description && typeof description === 'object' && 'byteLength' in description) {
            const source = ArrayBuffer.isView(description)
              ? new Uint8Array(description.buffer, description.byteOffset, description.byteLength)
              : new Uint8Array(description as ArrayBuffer);
            normalizedConfig.description = source.slice().buffer;
          } else {
            delete normalizedConfig.description;
          }
          metadata.decoderConfig = normalizedConfig;
        }
      }
    });
    const audioSource = audioIncluded
      ? new AudioBufferSource({ codec: audioCodec, quality: audioQuality })
      : null;
    output.addVideoTrack(videoSource);
    if (audioSource) output.addAudioTrack(audioSource);
    await output.start();

    const frameDuration = 1 / fps;
    let frame = 0;
    do {
      const chunk = next.value;
      if (chunk.meta.format !== 'rgb24' || Number(chunk.meta.width) !== width ||
          Number(chunk.meta.height) !== height || Number(chunk.meta.fps) !== fps) {
        throw new Error(`${label} returned inconsistent video chunk metadata.`);
      }
      const count = positiveInteger(chunk.meta.frames, 'frame count', label);
      if (chunk.payload.length !== base64CharsPerFrame * count) {
        throw new Error(`${label} RGB24 payload size does not match its video metadata`);
      }
      for (let index = 0; index < count; index += 1) {
        const rgb = decodeBase64Frame(chunk.payload, index * base64CharsPerFrame, base64CharsPerFrame);
        if (rgb.length !== bytesPerFrame) throw new Error(`${label} RGB24 frame ${frame} has an invalid size`);
        context.putImageData(new ImageData(rgb24ToRgba(rgb), width, height), 0, 0);
        await videoSource.add(frame * frameDuration, frameDuration);
        frame += 1;
      }
      next = await iterator.next();
    } while (!next.done);
    if (audioSource) await audioSource.add(trimAudio(audioContext, decodedAudio, frame / fps));

    await output.finalize();
    if (!target.buffer) throw new Error(`${label} MP4 encoder returned no output`);
    return {
      blob: new Blob([target.buffer], { type: 'video/mp4' }),
      audioIncluded
    };
  } catch (error) {
    if (output) await output.cancel();
    throw error;
  } finally {
    await iterator.return?.();
    await audioContext.close();
  }
}

export async function prepareRgb24Output(
  result: Record<string, unknown>,
  drivingAudio: File | null,
  label: string,
  idPrefix: string,
  audioCodec: 'aac' | 'opus' = 'aac'
): Promise<PreparedVideoOutput> {
  const resultBlob = new Blob([JSON.stringify(result)], { type: 'application/json' });
  const artifacts: VideoOutputArtifact[] = [{
    id: `${idPrefix}_result`,
    extension: 'json',
    mime: 'application/json',
    url: URL.createObjectURL(resultBlob),
    blob: resultBlob
  }];
  const videoArtifact = Array.isArray(result.artifacts)
    ? (result.artifacts as VideoTaskArtifact[]).find((entry) =>
        typeof entry?.payload === 'string' && entry.meta?.format === 'rgb24')
    : undefined;
  if (!videoArtifact || typeof videoArtifact.payload !== 'string') {
    return { artifacts, warning: `${label} returned no RGB24 video artifact.` };
  }
  if (!drivingAudio) {
    return { artifacts, warning: `${label} MP4 encoding requires the driving audio.` };
  }

  try {
    const video = await encodeRgb24Mp4(
      videoArtifact.payload,
      videoArtifact.meta || {},
      drivingAudio,
      label,
      audioCodec
    );
    artifacts.push({
      id: `${idPrefix}_video`,
      extension: 'mp4',
      mime: 'video/mp4',
      url: URL.createObjectURL(video.blob),
      blob: video.blob
    });
    return {
      artifacts,
      warning: video.audioIncluded ? '' : `Browser ${audioCodec.toUpperCase()} encoding is unavailable; the MP4 has no audio track.`
    };
  } catch (error) {
    return {
      artifacts,
      warning: `${label} MP4 encoding failed: ${error instanceof Error ? error.message : String(error)}`
    };
  }
}

// The streaming models publish RGB artifacts in events, not in the final result.
// Save metadata for inspection without copying their raw payloads into JSON.
export async function prepareRgb24StreamOutput(
  messages: AsyncIterable<TaskStreamMessage>,
  drivingAudio: File,
  label: string,
  idPrefix: string
): Promise<PreparedVideoOutput & { json: string }> {
  const artifacts: Record<string, unknown>[] = [];
  let result: Record<string, unknown> = {};
  async function* chunks(): AsyncGenerator<Rgb24VideoChunk> {
    for await (const message of messages) {
      if (message.type === 'task.stream.done') {
        result = message.result;
        continue;
      }
      if (!Array.isArray(message.event.artifacts)) continue;
      for (const artifact of message.event.artifacts as VideoTaskArtifact[]) {
        if (typeof artifact.payload !== 'string' || artifact.meta?.format !== 'rgb24') continue;
        artifacts.push({ ...artifact, payload: `<base64 data: ${artifact.payload.length} chars>` });
        yield { payload: artifact.payload, meta: artifact.meta };
      }
    }
  }
  const video = await encodeRgb24StreamMp4(chunks(), drivingAudio, label, 'opus');
  if (!video.audioIncluded) throw new Error('This browser cannot encode Opus audio for the portrait video.');
  const json = JSON.stringify({ ...result, artifacts }, null, 2);
  const metadata = new Blob([json], { type: 'application/json' });
  return {
    warning: '',
    json,
    artifacts: [
      { id: `${idPrefix}_result`, extension: 'json', mime: 'application/json',
        url: URL.createObjectURL(metadata), blob: metadata },
      { id: `${idPrefix}_video`, extension: 'mp4', mime: 'video/mp4',
        url: URL.createObjectURL(video.blob), blob: video.blob }
    ]
  };
}
