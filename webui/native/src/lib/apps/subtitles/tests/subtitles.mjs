import assert from 'node:assert/strict';
import {
  buildCuesFromTranscript,
  findActiveCueIndex,
  formatSrtTimestamp,
  formatVttTimestamp,
  isVideoFile,
  joinSubtitleText,
  mergeCueWithNext,
  mergeCueWithPrevious,
  parseTimestamp,
  serializeSrt,
  serializeVtt,
  splitCueAtCursor
} from '../subtitles.ts';

// 1. Word-level grouping respects maxChars and maxGapSec.
{
  const sr = 16000;
  const response = {
    sample_rate: sr,
    words: [
      { word: 'Hello', start_sample: 0, end_sample: 0.4 * sr },
      { word: 'world,', start_sample: 0.5 * sr, end_sample: 0.9 * sr },
      // 1.1s pause exceeds maxGapSec=0.7 -> new cue
      { word: 'how', start_sample: 2.0 * sr, end_sample: 2.2 * sr },
      { word: 'are', start_sample: 2.25 * sr, end_sample: 2.4 * sr },
      { word: 'you', start_sample: 2.45 * sr, end_sample: 2.6 * sr },
      // Exceeds maxChars=14 -> new cue
      { word: 'doing', start_sample: 2.65 * sr, end_sample: 2.9 * sr },
      { word: 'today?', start_sample: 2.95 * sr, end_sample: 3.3 * sr }
    ]
  };
  const { cues, source } = buildCuesFromTranscript(response, { maxChars: 14, maxGapSec: 0.7 });
  assert.equal(source, 'words');
  assert.equal(cues.length, 3);
  assert.equal(cues[0].text, 'Hello world,');
  assert.equal(cues[0].start, 0);
  assert.equal(cues[0].end, 0.9);
  assert.equal(cues[1].text, 'how are you');
  assert.equal(cues[1].start, 2.0);
  assert.equal(cues[1].end, 2.6);
  assert.equal(cues[2].text, 'doing today?');
  assert.equal(cues[2].start, 2.65);
  assert.equal(cues[2].end, 3.3);
  console.log('PASS word-level grouping by maxChars and maxGapSec');
}

// 2. CJK spacing and punctuation joining.
{
  assert.equal(joinSubtitleText('你好', '世界'), '你好世界');
  assert.equal(joinSubtitleText('Hello', ','), 'Hello,');
  assert.equal(joinSubtitleText('Hello', 'world'), 'Hello world');
  assert.equal(joinSubtitleText('안녕하세요', '여러분'), '안녕하세요 여러분');
  console.log('PASS CJK and punctuation text joining');
}

// 2b. Cues built from words keep the spacing and punctuation of the transcript.
{
  const cueText = (text, words, maxChars = 42) => buildCuesFromTranscript({
    text,
    sample_rate: 10,
    words: words.map((word, i) => ({ word, start_sample: i, end_sample: i + 1 }))
  }, { maxChars, maxGapSec: 0.7 }).cues.map((c) => c.text).join('|');
  for (const [transcript, words] of [
    ['오늘은 서울의 역사와', ['오늘은', '서울의', '역사와']],
    ['สวัสดี ครับ', ['สวัส', 'ดี', 'ครับ']],
    ['2024年，用GPU。', ['20', '24', '年', '用', 'G', 'PU']],
    ['他说「你好」，走了。', ['他', '说', '你好', '走', '了']],
    ['Well, well-known.', ['Well,', 'well', 'known']],
    // Quotation marks and brackets missing from the words, on the words, and split off.
    ['"Hello" world.', ['Hello', 'world.']],
    ['He said "Hello world" twice.', ['He', 'said', 'Hello', 'world', 'twice.']],
    ['He said "Hello world" twice.', ['He', 'said', '"Hello', 'world"', 'twice.']],
    ['(note) next', ['note', 'next']],
    ['«Привет» мир', ['Привет', 'мир']],
    ['“Hello” world', ['Hello', 'world']],
    ["rock 'n' roll", ['rock', 'n', 'roll']],
    ["rock 'n' roll", ['rock', "'n'", 'roll']],
    ["don't", ['don', 't']],
    ['5" pipe', ['5', 'pipe']],
    ['"A" "B"', ['A', 'B']],
    ['"A" "B"', ['"A"', '"B"']],
    ['¿Qué tal? ¡Bien!', ['Qué', 'tal', 'Bien']],
    ['- Yes. - No!', ['Yes', 'No']],
    ['Bonjour ! Oui.', ['Bonjour', 'Oui']]
  ]) {
    assert.equal(cueText(transcript, words), transcript);
  }
  // A mark put back after the period does not hide the end of the sentence.
  assert.equal(cueText('"Hello world." Then', ['Hello', 'world.', 'Then'], 20), '"Hello world."|Then');
  // Marks stay with their word when the cue ends between two words.
  assert.equal(cueText('He said (loudly) no', ['He', 'said', 'loudly', 'no'], 8), 'He said|(loudly)|no');
  assert.equal(cueText('他说「你好」', ['他', '说', '你好'], 5), '他说|「你好」');
  // A line break in the transcript is a space.
  assert.equal(cueText('Hello.\n-\nHi', ['Hello', 'Hi']), 'Hello. - Hi');
  // Words that are not in the transcript are joined as if there were none.
  assert.equal(cueText('Three cats', ['3', 'cats', 'sat']), '3 cats sat');
  // Long Whisper transcripts have a space after every Chinese character.
  assert.equal(cueText('你 好 世 界', ['你', '好', '世', '界']), '你好世界');
  console.log('PASS word cues keep transcript spacing and punctuation');
}

// 3. Segment-level fallback splits overlong segments proportionally.
{
  const sr = 16000;
  const response = {
    sample_rate: sr,
    segments: [
      {
        text: 'This is a long subtitle segment that should split cleanly.',
        start_sample: 0,
        end_sample: 4 * sr
      }
    ]
  };
  const { cues, source } = buildCuesFromTranscript(response, { maxChars: 24, maxGapSec: 0.5 });
  assert.equal(source, 'segments');
  assert(cues.length >= 2);
  assert(cues.every((c) => c.text.length <= 24));
  assert.equal(cues[0].start, 0);
  assert.equal(cues[cues.length - 1].end, 4);
  for (let i = 1; i < cues.length; i += 1) {
    assert(cues[i].start >= cues[i - 1].end);
  }
  console.log('PASS segment-level splitting with monotonic proportional timestamps');
}

// 4. Plain-text fallback distributes timing across audio_duration_ms.
{
  const response = {
    text: 'First sentence. Second sentence here.',
    timing: { audio_duration_ms: 6000 }
  };
  const { cues, source } = buildCuesFromTranscript(response, { maxChars: 22, maxGapSec: 0.7 });
  assert.equal(source, 'text');
  assert.equal(cues.length, 2);
  assert.equal(cues[0].text, 'First sentence.');
  assert.equal(cues[1].text, 'Second sentence here.');
  assert.equal(cues[0].start, 0);
  assert.equal(cues[1].end, 6);
  console.log('PASS plain-text fallback timing distribution');
}

// 4b. Long lines are not split inside a number.
{
  const lines = (text, maxChars) => buildCuesFromTranscript({ text, timing: { audio_duration_ms: 8000 } },
    { maxChars, maxGapSec: 0.7 }).cues.map((c) => c.text);
  assert.deepEqual(lines('The new factory cost the company 1,250,000 dollars.', 42),
    ['The new factory cost the company 1,250,000', 'dollars.']);
  assert.deepEqual(lines('We now recommend version 3.14 to everyone.', 28), ['We now recommend version', '3.14 to everyone.']);
  assert.deepEqual(lines('Die neue Halle kostet insgesamt 10.000,50 Euro netto.', 42),
    ['Die neue Halle kostet insgesamt 10.000,50', 'Euro netto.']);
  // Text without spaces is cut before the number.
  assert.deepEqual(lines('新工厂的建设总共花费了大约1,250,000元比计划多了很多', 18), ['新工厂的建设总共花费了大约', '1,250,000元比计划多了很多']);
  assert.deepEqual(lines('今天下午的会议12:30开始请大家准时', 10), ['今天下午的会议', '12:30开始请大家', '准时']);
  // A number longer than the line is still cut, and a comma after a number is still a boundary.
  assert.deepEqual(lines('1234567890123', 5), ['12345', '67890', '123']);
  assert.deepEqual(lines('In the year 2024, prices went up again.', 28), ['In the year 2024,', 'prices went up again.']);
  console.log('PASS long lines are not split inside a number');
}

// 4c. Text without spaces is not cut between a sign and its number, nor inside a character.
{
  const lines = (text, maxChars) => buildCuesFromTranscript({ text, timing: { audio_duration_ms: 8000 } },
    { maxChars, maxGapSec: 0.7 }).cues.map((c) => c.text);
  assert.deepEqual(lines('Low:-12°C', 6), ['Low:', '-12°C']);
  assert.deepEqual(lines('今天最低气温−12°C左右', 7), ['今天最低气温', '−12°C左右']);
  assert.deepEqual(lines('这件衣服价格$19.99元', 7), ['这件衣服价格', '$19.99元']);
  assert.deepEqual(lines('亏损大约是-$500万元', 7), ['亏损大约是', '-$500万元']);
  // A sign and number that do not fit in one line are cut between them, as the number still fits.
  assert.deepEqual(lines('$19.99', 5), ['$', '19.99']);
  // A hyphen or a range is not a sign.
  assert.deepEqual(lines('感染了COVID-19病毒的人', 9), ['感染了COVID-', '19病毒的人']);
  assert.deepEqual(lines('从2020-2024年一共五年', 7), ['从2020-', '2024年一共', '五年']);

  assert.deepEqual(lines('Hello🌞World', 6), ['Hello', '🌞Worl', 'd']);
  assert.deepEqual(lines('大家点赞👍🏽一下吧', 5), ['大家点赞', '👍🏽一', '下吧']);
  assert.deepEqual(lines('我们来自🇻🇳🇺🇦两国', 6), ['我们来自', '🇻🇳', '🇺🇦两国']);
  assert.deepEqual(lines('นี่คือน้ำดื่ม', 5), ['นี่คื', 'อน้ำ', 'ดื่ม']);
  // An emoji longer than the line is cut into whole parts.
  assert.deepEqual(lines('👨‍👩‍👧‍👦', 11), ['👨‍👩‍👧‍👦']);
  assert.deepEqual(lines('👨‍👩‍👧‍👦', 5), ['👨‍👩', '👧‍👦']);
  console.log('PASS signs stay with their number and characters stay whole');
}

// 5. Split at cursor (Enter) and no-op at boundaries.
{
  const cues = [{ id: 'c1', start: 1, end: 5, text: 'Hello world' }];
  const noopStart = splitCueAtCursor(cues, 0, 0);
  assert.equal(noopStart.changed, false);
  const noopEnd = splitCueAtCursor(cues, 0, cues[0].text.length);
  assert.equal(noopEnd.changed, false);

  const split = splitCueAtCursor(cues, 0, 5);
  assert.equal(split.changed, true);
  assert.equal(split.cues.length, 2);
  assert.equal(split.cues[0].text, 'Hello');
  assert.equal(split.cues[1].text, 'world');
  assert.equal(split.cues[0].start, 1);
  assert.equal(split.cues[0].end, 3);
  assert.equal(split.cues[1].start, 3);
  assert.equal(split.cues[1].end, 5);
  assert.equal(split.focusIndex, 1);
  assert.equal(split.focusCursor, 0);

  // The split button cuts in the middle, which can be inside an emoji.
  const emoji = splitCueAtCursor([{ id: 'c1', start: 0, end: 4, text: 'Hello🌞World' }], 0, 6);
  assert.deepEqual(emoji.cues.map((c) => c.text), ['Hello', '🌞World']);
  console.log('PASS splitCueAtCursor');
}

// 6. Merge backward (Backspace at start) and merge forward (Delete at end).
{
  const cues = [
    { id: 'c1', start: 0, end: 2, text: 'Hello' },
    { id: 'c2', start: 2, end: 4, text: 'world' },
    { id: 'c3', start: 4, end: 6, text: 'again' }
  ];
  assert.equal(mergeCueWithPrevious(cues, 0).changed, false);
  const mergedPrev = mergeCueWithPrevious(cues, 1);
  assert.equal(mergedPrev.changed, true);
  assert.equal(mergedPrev.cues.length, 2);
  assert.equal(mergedPrev.cues[0].text, 'Hello world');
  assert.equal(mergedPrev.cues[0].start, 0);
  assert.equal(mergedPrev.cues[0].end, 4);
  assert.equal(mergedPrev.focusIndex, 0);
  assert.equal(mergedPrev.focusCursor, 6);

  assert.equal(mergeCueWithNext(mergedPrev.cues, 1).changed, false);
  const mergedNext = mergeCueWithNext(mergedPrev.cues, 0);
  assert.equal(mergedNext.changed, true);
  assert.equal(mergedNext.cues.length, 1);
  assert.equal(mergedNext.cues[0].text, 'Hello world again');
  assert.equal(mergedNext.cues[0].end, 6);
  assert.equal(mergedNext.focusIndex, 0);
  assert.equal(mergedNext.focusCursor, 11);
  console.log('PASS mergeCueWithPrevious and mergeCueWithNext');
}

// 7. Active cue lookup, timestamp formatting/parsing, video detection, and SRT/VTT serialization.
{
  const cues = [
    { id: 'c1', start: 0.5, end: 2.25, text: 'Line one' },
    { id: 'c2', start: 3.0, end: 4.5, text: 'Arrow --> safe' },
    { id: 'c3', start: 5.0, end: 6.0, text: '   ' }
  ];
  assert.equal(findActiveCueIndex(cues, 0.2), -1);
  assert.equal(findActiveCueIndex(cues, 0.5), 0);
  assert.equal(findActiveCueIndex(cues, 2.25), -1);
  assert.equal(findActiveCueIndex(cues, 3.5), 1);

  assert.equal(formatSrtTimestamp(3661.25), '01:01:01,250');
  assert.equal(formatVttTimestamp(3661.25), '01:01:01.250');
  assert.equal(parseTimestamp('01:01:01,250'), 3661.25);
  assert.equal(parseTimestamp('01:01.500'), 61.5);
  assert.equal(parseTimestamp('12.345'), 12.345);
  assert.equal(parseTimestamp('not-a-time'), null);
  assert.equal(parseTimestamp('-1'), null);

  assert.equal(isVideoFile({ type: 'video/mp4', name: 'clip.mp4' }), true);
  assert.equal(isVideoFile({ type: '', name: 'clip.webm' }), true);
  assert.equal(isVideoFile({ type: 'audio/wav', name: 'clip.wav' }), false);

  const srt = serializeSrt(cues);
  assert.equal(
    srt,
    '1\n00:00:00,500 --> 00:00:02,250\nLine one\n\n2\n00:00:03,000 --> 00:00:04,500\nArrow —> safe\n'
  );
  const vtt = serializeVtt(cues);
  assert.equal(
    vtt,
    'WEBVTT\n\n00:00:00.500 --> 00:00:02.250\nLine one\n\n00:00:03.000 --> 00:00:04.500\nArrow —> safe\n'
  );
  console.log('PASS active cue lookup, timestamp formatting/parsing, video detection, and SRT/VTT export');
}

// A blank line inside the editor must not end the exported cue.
{
  for (const text of ['First\n\nSecond', 'First\r\n \t\r\nSecond', 'First\r\rSecond']) {
    const cues = [
      { id: 'a', start: 1, end: 2, text },
      { id: 'b', start: 3, end: 4, text: 'Next' }
    ];
    assert.equal(
      serializeVtt(cues),
      'WEBVTT\n\n00:00:01.000 --> 00:00:02.000\nFirst\nSecond\n\n00:00:03.000 --> 00:00:04.000\nNext\n'
    );
    assert.equal(
      serializeSrt(cues),
      '1\n00:00:01,000 --> 00:00:02,000\nFirst\nSecond\n\n2\n00:00:03,000 --> 00:00:04,000\nNext\n'
    );
  }
  console.log('PASS multiline cue export preserves text after blank lines');
}
