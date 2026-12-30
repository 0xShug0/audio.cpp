export interface SubtitleCue {
  id: string;
  start: number;
  end: number;
  text: string;
}

export interface SubtitleBuildOptions {
  maxChars: number;
  maxGapSec: number;
}

export interface TranscriptWord {
  word: string;
  start_sample: number;
  end_sample: number;
  confidence?: number;
}

export interface TranscriptSegment {
  text?: string;
  start_sample: number;
  end_sample: number;
  confidence?: number;
}

export interface TranscriptDetailResponse {
  text?: string;
  language?: string;
  sample_rate?: number;
  words?: TranscriptWord[];
  segments?: TranscriptSegment[];
  timing?: {
    wall_ms?: number;
    audio_duration_ms?: number;
    rtf?: number;
  };
}

export type SubtitleTimingSource = 'words' | 'segments' | 'text' | 'none';

export interface SubtitleBuildResult {
  cues: SubtitleCue[];
  source: SubtitleTimingSource;
}

export interface CueEditResult {
  cues: SubtitleCue[];
  focusIndex: number;
  focusCursor: number;
  changed: boolean;
}

const VIDEO_EXTENSIONS = new Set(['.mp4', '.webm', '.mkv', '.mov', '.m4v', '.ogv', '.avi']);
// Scripts written without spaces between words. Korean is not one of them.
const CJK_RE = /[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]/;
const NO_SPACE_BEFORE_RE = /^[,.;:!?%)}\]"'、。，．！？；：」』）］｝》】]/;
const NO_SPACE_AFTER_RE = /[(\[{"'「『（［｛《【]$/;
const SENTENCE_END_RE = /[.!?。！？…]$/;

let nextCueSeq = 1;

export function createCueId(): string {
  nextCueSeq += 1;
  return `cue-${Date.now().toString(36)}-${nextCueSeq}`;
}

export function roundMs(seconds: number): number {
  if (!Number.isFinite(seconds) || seconds < 0) return 0;
  return Math.round(seconds * 1000) / 1000;
}

export function clampBuildOptions(options: SubtitleBuildOptions): SubtitleBuildOptions {
  const maxChars = Number.isFinite(options.maxChars)
    ? Math.max(5, Math.min(300, Math.round(options.maxChars)))
    : 42;
  const maxGapSec = Number.isFinite(options.maxGapSec)
    ? Math.max(0.05, Math.min(30, Math.round(options.maxGapSec * 1000) / 1000))
    : 0.7;
  return { maxChars, maxGapSec };
}

export function isVideoFile(file: { type?: string; name?: string } | null | undefined): boolean {
  if (!file) return false;
  if (file.type && file.type.toLowerCase().startsWith('video/')) return true;
  if (!file.name) return false;
  const dot = file.name.lastIndexOf('.');
  if (dot < 0) return false;
  return VIDEO_EXTENSIONS.has(file.name.slice(dot).toLowerCase());
}

export function joinSubtitleText(left: string, right: string): string {
  const a = left.trimEnd();
  const b = right.trimStart();
  if (!a) return b;
  if (!b) return a;
  if (NO_SPACE_BEFORE_RE.test(b) || NO_SPACE_AFTER_RE.test(a)) {
    return a + b;
  }
  const lastChar = a[a.length - 1];
  const firstChar = b[0];
  if (CJK_RE.test(lastChar) && CJK_RE.test(firstChar)) {
    return a + b;
  }
  return `${a} ${b}`;
}

// Whether a cut at this position would divide a number such as 1,250,000, 3.14 or 12:30.
function cutsNumber(text: string, position: number): boolean {
  return /\d[.,:]?$/.test(text.slice(0, position)) && /^[.,:]?\d/.test(text.slice(position));
}

// Whether a cut at this position would take the sign or the currency off a number. A minus
// after another number or a letter with upper and lower case, as in 2020-2024 and COVID-19,
// is not a sign. After a Chinese letter it is.
function cutsSign(text: string, position: number): boolean {
  const before = text.slice(Math.max(0, position - 3), position);
  const after = text.slice(position, position + 2);
  return (/\p{Sc}$/u.test(before) && /^\d/.test(after)) ||
    (/(^|[^\p{Lu}\p{Ll}\p{N}\p{Sc}%°+-])[-+−±]$/u.test(before) && /^\p{Sc}?\d/u.test(after));
}

const graphemes = typeof Intl.Segmenter === 'function'
  ? new Intl.Segmenter(undefined, { granularity: 'grapheme' })
  : undefined;

// Moves a cut out of the middle of a character, such as an emoji or a letter with its accents.
// One that starts the text is only kept from being cut inside a surrogate pair.
function characterBoundary(text: string, position: number): number {
  const boundary = graphemes?.segment(text).containing(position)?.index || position;
  return (text.codePointAt(boundary - 1) ?? 0) > 0xffff ? boundary - 1 : boundary;
}

function splitTextIntoChunks(text: string, maxChars: number): string[] {
  const normalized = text.replace(/\s+/g, ' ').trim();
  if (!normalized) return [];
  if (normalized.length <= maxChars) return [normalized];

  const chunks: string[] = [];
  let remaining = normalized;
  while (remaining.length > maxChars) {
    let splitAt = -1;
    // Prefer sentence or clause boundary in the back half of the window.
    const minPrefer = Math.max(1, Math.floor(maxChars * 0.45));
    for (let i = maxChars; i >= minPrefer; i -= 1) {
      if (/[.!?。！？；;，,]/.test(remaining[i - 1]) && !cutsNumber(remaining, i)) {
        splitAt = i;
        break;
      }
    }
    // Otherwise prefer whitespace boundary.
    if (splitAt < 0) {
      for (let i = maxChars; i >= 1; i -= 1) {
        if (remaining[i] === ' ') {
          splitAt = i;
          break;
        }
      }
    }
    // Hard split for long CJK or unbroken tokens, before a number rather than inside it.
    if (splitAt <= 0) {
      const longest = characterBoundary(remaining, maxChars);
      splitAt = longest;
      while (splitAt > 0 && cutsNumber(remaining, splitAt)) splitAt -= 1;
      if (splitAt === 0) splitAt = longest;
      // The sign goes with the number unless the line starts with it.
      const start = normalized.length - remaining.length;
      let signAt = splitAt;
      while (signAt > 0 && cutsSign(normalized, start + signAt)) signAt -= 1;
      if (signAt > 0) splitAt = signAt;
    }
    const piece = remaining.slice(0, splitAt).trim();
    if (piece) chunks.push(piece);
    // An emoji longer than the line is cut into its parts. Drop the joiner between them.
    remaining = remaining.slice(splitAt).replace(/^\u200d/, '').trim();
  }
  if (remaining) chunks.push(remaining);
  return chunks;
}

function distributeSpanAcrossChunks(chunks: string[], start: number, end: number): SubtitleCue[] {
  const safeStart = roundMs(start);
  const safeEnd = roundMs(Math.max(safeStart, end));
  if (!chunks.length) return [];
  if (chunks.length === 1) {
    return [{ id: createCueId(), start: safeStart, end: safeEnd, text: chunks[0] }];
  }
  const totalWeight = chunks.reduce((sum, chunk) => sum + Math.max(1, chunk.length), 0);
  const duration = safeEnd - safeStart;
  const cues: SubtitleCue[] = [];
  let elapsed = 0;
  for (let i = 0; i < chunks.length; i += 1) {
    const weight = Math.max(1, chunks[i].length);
    const cueStart = roundMs(safeStart + (duration * elapsed) / totalWeight);
    elapsed += weight;
    const cueEnd = i === chunks.length - 1
      ? safeEnd
      : roundMs(Math.max(cueStart, safeStart + (duration * elapsed) / totalWeight));
    cues.push({ id: createCueId(), start: cueStart, end: cueEnd, text: chunks[i] });
  }
  return cues;
}

// Word lists come without the spacing of the transcript, and some without its punctuation.
// Takes both from the transcript for words that follow each other in it. Words without a
// space set here are joined by joinSubtitleText.
function followTranscript(words: Array<{ word: string; space?: string }>, transcript: string): void {
  const onlyMarks = (text: string) => !/[\p{L}\p{N}]/u.test(text);
  let position = 0;
  let previous: { word: string } | undefined;
  for (const w of words) {
    const found = transcript.indexOf(w.word, position);
    if (found < 0) {
      previous = undefined;
      continue;
    }
    const between = transcript.slice(position, found);
    position = found + w.word.length;
    if (w === words[0] && onlyMarks(between)) {
      w.word = between.trimStart() + w.word;
    } else if (previous && onlyMarks(between)) {
      // Marks before the space belong to the previous word. An opening mark or a dash starts this one.
      const [, before, after] = between.match(
        /^(.*?)(\s+[\p{Pd}\p{Ps}\p{Pi}].*|\s+\S*|[\p{Ps}\p{Pi}]*)$/su)!;
      previous.word += before;
      w.word = after.trimStart() + w.word;
      w.space = /^\s/.test(after) ? ' ' : '';
      // Long Whisper transcripts have a space after every Chinese character. joinSubtitleText drops it.
      if (w.space && /[^\x00-\x7f]$/.test(previous.word) && /^[^\x00-\x7f]/.test(w.word)) w.space = undefined;
    }
    previous = w;
  }
  const rest = transcript.slice(position);
  if (previous && onlyMarks(rest)) previous.word += rest.trimEnd();
}

export function buildCuesFromTranscript(
  response: TranscriptDetailResponse,
  rawOptions: SubtitleBuildOptions,
  fallbackDurationSec = 0
): SubtitleBuildResult {
  const { maxChars, maxGapSec } = clampBuildOptions(rawOptions);
  const sampleRate = typeof response.sample_rate === 'number' && response.sample_rate > 0
    ? response.sample_rate
    : 0;

  // 1. Word-level timestamps (highest precision).
  if (sampleRate > 0 && Array.isArray(response.words) && response.words.length > 0) {
    const validWords = response.words
      .filter((w) => typeof w.word === 'string' && w.word.trim().length > 0)
      .map((w) => ({
        word: w.word.trim(),
        start: roundMs(Math.max(0, w.start_sample) / sampleRate),
        end: roundMs(Math.max(w.start_sample, w.end_sample) / sampleRate),
        endsSentence: SENTENCE_END_RE.test(w.word.trim()),
        space: undefined as string | undefined
      }));
    followTranscript(validWords, (response.text || '').replace(/\s*\n\s*/g, ' '));

    if (validWords.length > 0) {
      const cues: SubtitleCue[] = [];
      let currentText = validWords[0].word;
      let currentStart = validWords[0].start;
      let currentEnd = validWords[0].end;

      for (let i = 1; i < validWords.length; i += 1) {
        const w = validWords[i];
        const gap = w.start - currentEnd;
        const candidate = w.space === undefined
          ? joinSubtitleText(currentText, w.word)
          : currentText + w.space + w.word;
        // A quote or bracket put back after the period does not hide the end of the sentence.
        const endsSentence = (validWords[i - 1].endsSentence || SENTENCE_END_RE.test(currentText)) &&
          currentText.length >= Math.floor(maxChars * 0.6);

        if (gap > maxGapSec || candidate.length > maxChars || endsSentence) {
          cues.push({
            id: createCueId(),
            start: currentStart,
            end: Math.max(currentStart, currentEnd),
            text: currentText
          });
          currentText = w.word;
          currentStart = w.start;
          currentEnd = w.end;
        } else {
          currentText = candidate;
          currentEnd = Math.max(currentEnd, w.end);
        }
      }
      cues.push({
        id: createCueId(),
        start: currentStart,
        end: Math.max(currentStart, currentEnd),
        text: currentText
      });
      return { cues, source: 'words' };
    }
  }

  // 2. Segment-level timestamps.
  if (sampleRate > 0 && Array.isArray(response.segments) && response.segments.length > 0) {
    const validSegments = response.segments
      .filter((s) => typeof s.text === 'string' && s.text.trim().length > 0)
      .map((s) => ({
        text: s.text!.trim(),
        start: roundMs(Math.max(0, s.start_sample) / sampleRate),
        end: roundMs(Math.max(s.start_sample, s.end_sample) / sampleRate)
      }));

    if (validSegments.length > 0) {
      const mergedSegments: Array<{ text: string; start: number; end: number }> = [];
      for (const seg of validSegments) {
        const prev = mergedSegments[mergedSegments.length - 1];
        if (prev) {
          const gap = seg.start - prev.end;
          const combined = joinSubtitleText(prev.text, seg.text);
          if (gap <= maxGapSec && combined.length <= maxChars && !SENTENCE_END_RE.test(prev.text)) {
            prev.text = combined;
            prev.end = Math.max(prev.end, seg.end);
            continue;
          }
        }
        mergedSegments.push({ ...seg });
      }

      const cues: SubtitleCue[] = [];
      for (const seg of mergedSegments) {
        const chunks = splitTextIntoChunks(seg.text, maxChars);
        cues.push(...distributeSpanAcrossChunks(chunks, seg.start, seg.end));
      }
      return { cues, source: 'segments' };
    }
  }

  // 3. Plain text fallback distributed across audio duration.
  const plainText = typeof response.text === 'string' ? response.text.trim() : '';
  if (plainText) {
    const timingSec = typeof response.timing?.audio_duration_ms === 'number' && response.timing.audio_duration_ms > 0
      ? response.timing.audio_duration_ms / 1000
      : 0;
    const totalDuration = timingSec > 0
      ? timingSec
      : fallbackDurationSec > 0
        ? fallbackDurationSec
        : Math.max(2, plainText.length * 0.08);
    const chunks = splitTextIntoChunks(plainText, maxChars);
    return {
      cues: distributeSpanAcrossChunks(chunks, 0, totalDuration),
      source: 'text'
    };
  }

  return { cues: [], source: 'none' };
}

export function splitCueAtCursor(
  cues: readonly SubtitleCue[],
  index: number,
  cursorPos: number
): CueEditResult {
  if (index < 0 || index >= cues.length) {
    return { cues: [...cues], focusIndex: index, focusCursor: cursorPos, changed: false };
  }
  const cue = cues[index];
  const clampedCursor = characterBoundary(cue.text, Math.max(0, Math.min(cue.text.length, cursorPos)));
  const leftText = cue.text.slice(0, clampedCursor).trimEnd();
  const rightText = cue.text.slice(clampedCursor).trimStart();
  if (!leftText || !rightText) {
    return { cues: [...cues], focusIndex: index, focusCursor: clampedCursor, changed: false };
  }
  const ratio = leftText.length / (leftText.length + rightText.length);
  const splitTime = roundMs(cue.start + Math.max(0, cue.end - cue.start) * ratio);
  const first: SubtitleCue = {
    id: cue.id,
    start: cue.start,
    end: Math.max(cue.start, splitTime),
    text: leftText
  };
  const second: SubtitleCue = {
    id: createCueId(),
    start: Math.max(cue.start, splitTime),
    end: Math.max(splitTime, cue.end),
    text: rightText
  };
  const next = [...cues.slice(0, index), first, second, ...cues.slice(index + 1)];
  return { cues: next, focusIndex: index + 1, focusCursor: 0, changed: true };
}

export function mergeCueWithPrevious(cues: readonly SubtitleCue[], index: number): CueEditResult {
  if (index <= 0 || index >= cues.length) {
    return { cues: [...cues], focusIndex: index, focusCursor: 0, changed: false };
  }
  const prev = cues[index - 1];
  const curr = cues[index];
  const mergedText = joinSubtitleText(prev.text, curr.text);
  const prevTrimmedLen = prev.text.trimEnd().length;
  const cursor = mergedText.length > prevTrimmedLen && mergedText[prevTrimmedLen] === ' '
    ? prevTrimmedLen + 1
    : prevTrimmedLen;
  const merged: SubtitleCue = {
    id: prev.id,
    start: Math.min(prev.start, curr.start),
    end: Math.max(prev.end, curr.end),
    text: mergedText
  };
  const next = [...cues.slice(0, index - 1), merged, ...cues.slice(index + 1)];
  return { cues: next, focusIndex: index - 1, focusCursor: cursor, changed: true };
}

export function mergeCueWithNext(cues: readonly SubtitleCue[], index: number): CueEditResult {
  if (index < 0 || index >= cues.length - 1) {
    const len = index >= 0 && index < cues.length ? cues[index].text.length : 0;
    return { cues: [...cues], focusIndex: index, focusCursor: len, changed: false };
  }
  const curr = cues[index];
  const nextCue = cues[index + 1];
  const mergedText = joinSubtitleText(curr.text, nextCue.text);
  const currTrimmedLen = curr.text.trimEnd().length;
  const merged: SubtitleCue = {
    id: curr.id,
    start: Math.min(curr.start, nextCue.start),
    end: Math.max(curr.end, nextCue.end),
    text: mergedText
  };
  const next = [...cues.slice(0, index), merged, ...cues.slice(index + 2)];
  return { cues: next, focusIndex: index, focusCursor: currTrimmedLen, changed: true };
}

export function findActiveCueIndex(cues: readonly SubtitleCue[], currentTimeSec: number): number {
  if (!Number.isFinite(currentTimeSec) || currentTimeSec < 0) return -1;
  for (let i = 0; i < cues.length; i += 1) {
    const cue = cues[i];
    if (currentTimeSec >= cue.start && (currentTimeSec < cue.end || (cue.end === cue.start && currentTimeSec === cue.start))) {
      return i;
    }
  }
  return -1;
}

function pad2(n: number): string {
  return String(Math.floor(n)).padStart(2, '0');
}

function pad3(n: number): string {
  return String(Math.floor(n)).padStart(3, '0');
}

function formatTimestampParts(seconds: number, msSeparator: ',' | '.'): string {
  const totalMs = Math.max(0, Math.round((Number.isFinite(seconds) ? seconds : 0) * 1000));
  const ms = totalMs % 1000;
  const totalSec = Math.floor(totalMs / 1000);
  const sec = totalSec % 60;
  const totalMin = Math.floor(totalSec / 60);
  const min = totalMin % 60;
  const hr = Math.floor(totalMin / 60);
  return `${pad2(hr)}:${pad2(min)}:${pad2(sec)}${msSeparator}${pad3(ms)}`;
}

export function formatSrtTimestamp(seconds: number): string {
  return formatTimestampParts(seconds, ',');
}

export function formatVttTimestamp(seconds: number): string {
  return formatTimestampParts(seconds, '.');
}

export function parseTimestamp(input: string): number | null {
  const trimmed = input.trim().replace(',', '.');
  if (!trimmed) return null;
  const parts = trimmed.split(':');
  if (parts.length > 3) return null;

  let hours = 0;
  let minutes = 0;
  let seconds = 0;
  if (parts.length === 1) {
    seconds = Number(parts[0]);
  } else if (parts.length === 2) {
    minutes = Number(parts[0]);
    seconds = Number(parts[1]);
  } else {
    hours = Number(parts[0]);
    minutes = Number(parts[1]);
    seconds = Number(parts[2]);
  }
  if (
    !Number.isFinite(hours) ||
    !Number.isFinite(minutes) ||
    !Number.isFinite(seconds) ||
    hours < 0 ||
    minutes < 0 ||
    seconds < 0
  ) {
    return null;
  }
  return roundMs(hours * 3600 + minutes * 60 + seconds);
}

function sanitizeCueText(text: string): string {
  // Blank lines separate cues in SRT and WebVTT, even when pasted into one textarea.
  return text.replace(/-->/g, '—>').trim()
    .split(/\r\n?|\n/)
    .filter(line => line.trim().length > 0)
    .join('\n');
}

export function serializeSrt(cues: readonly SubtitleCue[]): string {
  const blocks: string[] = [];
  let seq = 1;
  for (const cue of cues) {
    const text = sanitizeCueText(cue.text);
    if (!text) continue;
    const start = roundMs(cue.start);
    const end = roundMs(Math.max(start, cue.end));
    blocks.push(`${seq}\n${formatSrtTimestamp(start)} --> ${formatSrtTimestamp(end)}\n${text}`);
    seq += 1;
  }
  return blocks.length ? `${blocks.join('\n\n')}\n` : '';
}

export function serializeVtt(cues: readonly SubtitleCue[]): string {
  const blocks: string[] = ['WEBVTT'];
  for (const cue of cues) {
    const text = sanitizeCueText(cue.text);
    if (!text) continue;
    const start = roundMs(cue.start);
    const end = roundMs(Math.max(start, cue.end));
    blocks.push(`${formatVttTimestamp(start)} --> ${formatVttTimestamp(end)}\n${text}`);
  }
  return `${blocks.join('\n\n')}\n`;
}
