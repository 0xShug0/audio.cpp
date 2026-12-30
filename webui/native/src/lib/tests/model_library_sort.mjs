import assert from 'node:assert/strict';
import {
  buildModelHistoryMap,
  formatModelAddedBadge,
  parseGitAddedLog,
  parseModelLibrarySort,
  sortModeLabel,
  sortModelGroups
} from '../model_library_sort.ts';

// 1. parseGitAddedLog keeps the earliest commit timestamp for each model_specs/<stem>.json
{
  const log = [
    'COMMIT 1766000000 2026-12-18',
    'model_specs/chotu_tts.json',
    'model_specs/nested/ignore.json',
    '',
    'COMMIT 1765500000 2026-12-12',
    'model_specs/ace_music.json',
    '',
    'COMMIT 1757548800 2026-09-11',
    'model_specs/kokoro_tts.json',
    'model_specs/ace_music.json'
  ].join('\n');

  const parsed = parseGitAddedLog(log);
  assert.deepEqual(parsed.chotu_tts, { added_timestamp: 1766000000, added_date: '2026-12-18' });
  assert.deepEqual(parsed.kokoro_tts, { added_timestamp: 1757548800, added_date: '2026-09-11' });
  // Earlier addition wins if a spec was re-added later.
  assert.deepEqual(parsed.ace_music, { added_timestamp: 1757548800, added_date: '2026-09-11' });
  assert.equal('nested/ignore' in parsed, false);
  console.log('PASS parseGitAddedLog');
}

// 2. buildModelHistoryMap maps each spec to its first chronological release tag (or null if unreleased)
{
  const added = {
    kokoro_tts: { added_timestamp: 100, added_date: '2026-09-11' },
    ace_music: { added_timestamp: 200, added_date: '2026-12-11' },
    chotu_tts: { added_timestamp: 300, added_date: '2026-12-18' }
  };
  const tags = [
    { tag: 'v0.7.4', files: ['model_specs/kokoro_tts.json'] },
    { tag: 'v0.9.8', files: ['model_specs/kokoro_tts.json'] },
    { tag: 'v0.9.8-mr3-acemusic', files: ['model_specs/kokoro_tts.json', 'model_specs/ace_music.json'] }
  ];
  const history = buildModelHistoryMap(added, tags);
  assert.deepEqual(history.kokoro_tts, {
    added_timestamp: 100,
    added_date: '2026-09-11',
    first_tag: 'v0.7.4',
    tag_order: 0
  });
  assert.deepEqual(history.ace_music, {
    added_timestamp: 200,
    added_date: '2026-12-11',
    first_tag: 'v0.9.8-mr3-acemusic',
    tag_order: 2
  });
  assert.deepEqual(history.chotu_tts, {
    added_timestamp: 300,
    added_date: '2026-12-18',
    first_tag: null,
    tag_order: null
  });
  assert.equal(formatModelAddedBadge(history.chotu_tts, '0.9.10-preview'), 'Added 2026-12-18 · v0.9.10-preview');
  console.log('PASS buildModelHistoryMap');
}

// 3. sortModelGroups across alpha, newest, oldest, and tag modes
{
  const groups = [
    {
      family: 'kokoro_tts',
      label: 'Kokoro',
      entries: [{ added_timestamp: 100, added_date: '2026-09-11', first_tag: 'v0.7.4', tag_order: 0 }]
    },
    {
      family: 'ace_music',
      label: 'ACE Music',
      entries: [{ added_timestamp: 200, added_date: '2026-12-11', first_tag: 'v0.9.8-mr3-acemusic', tag_order: 2 }]
    },
    {
      family: 'chotu_tts',
      label: 'Chotu TTS',
      entries: [{ added_timestamp: 300, added_date: '2026-12-18', first_tag: null, tag_order: null }]
    },
    {
      family: 'beat_this',
      label: 'Beat This',
      entries: [{ added_timestamp: 300, added_date: '2026-12-18', first_tag: null, tag_order: null }]
    },
    {
      family: 'custom_local',
      label: 'Alpha Custom',
      entries: [{}]
    }
  ];

  assert.deepEqual(
    sortModelGroups(groups, 'alpha').map((g) => g.family),
    ['ace_music', 'custom_local', 'beat_this', 'chotu_tts', 'kokoro_tts']
  );

  // Newest: timestamp desc, tie-break A-Z, missing metadata last.
  assert.deepEqual(
    sortModelGroups(groups, 'newest').map((g) => g.family),
    ['beat_this', 'chotu_tts', 'ace_music', 'kokoro_tts', 'custom_local']
  );

  // Oldest: timestamp asc, tie-break A-Z, missing metadata last.
  assert.deepEqual(
    sortModelGroups(groups, 'oldest').map((g) => g.family),
    ['kokoro_tts', 'ace_music', 'beat_this', 'chotu_tts', 'custom_local']
  );

  // Release tag: Unreleased first (then newest within unreleased, tie-break A-Z),
  // then highest tag_order down, missing metadata last.
  assert.deepEqual(
    sortModelGroups(groups, 'tag').map((g) => g.family),
    ['beat_this', 'chotu_tts', 'ace_music', 'kokoro_tts', 'custom_local']
  );
  console.log('PASS sortModelGroups (alpha, newest, oldest, tag)');
}

// 4. parseModelLibrarySort, sortModeLabel, and formatModelAddedBadge
{
  assert.equal(parseModelLibrarySort('newest'), 'newest');
  assert.equal(parseModelLibrarySort('oldest'), 'oldest');
  assert.equal(parseModelLibrarySort('tag'), 'tag');
  assert.equal(parseModelLibrarySort('unknown'), 'alpha');
  assert.equal(parseModelLibrarySort(null), 'alpha');
  assert.equal(sortModeLabel('tag'), 'Release tag (newest)');
  const untagged = { added_date: '2026-12-18', first_tag: null };
  assert.equal(formatModelAddedBadge(untagged), 'Added 2026-12-18 · Unreleased');
  assert.equal(formatModelAddedBadge(untagged, 'dev'), 'Added 2026-12-18 · Unreleased');
  assert.equal(formatModelAddedBadge(untagged, 'v0.9.10'), 'Added 2026-12-18 · v0.9.10');
  assert.equal(
    formatModelAddedBadge({ added_date: '2026-12-11', first_tag: 'v0.9.8-mr3-acemusic' }, '0.9.10-preview'),
    'Added 2026-12-11 · v0.9.8-mr3-acemusic'
  );
  assert.equal(formatModelAddedBadge({}, '0.9.10-preview'), '');
  console.log('PASS parseModelLibrarySort, sortModeLabel, formatModelAddedBadge');
}
