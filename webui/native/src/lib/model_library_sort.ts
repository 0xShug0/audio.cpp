export interface ModelSpecHistory {
  added_timestamp: number;
  added_date: string;
  first_tag: string | null;
  tag_order: number | null;
}

export type ModelLibrarySort = 'alpha' | 'newest' | 'oldest' | 'tag';

export const MODEL_LIBRARY_SORT_OPTIONS: ReadonlyArray<{ id: ModelLibrarySort; label: string }> = [
  { id: 'alpha', label: 'A–Z' },
  { id: 'newest', label: 'Newest first' },
  { id: 'oldest', label: 'Oldest first' },
  { id: 'tag', label: 'Release tag (newest)' }
];

export function parseModelLibrarySort(raw: string | null | undefined): ModelLibrarySort {
  if (raw === 'newest' || raw === 'oldest' || raw === 'tag') return raw;
  return 'alpha';
}

export function sortModeLabel(mode: ModelLibrarySort): string {
  return MODEL_LIBRARY_SORT_OPTIONS.find((opt) => opt.id === mode)?.label ?? 'A–Z';
}

export function parseGitAddedLog(
  output: string
): Record<string, { added_timestamp: number; added_date: string }> {
  const added: Record<string, { added_timestamp: number; added_date: string }> = {};
  let current: { added_timestamp: number; added_date: string } | null = null;
  for (const rawLine of output.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line) continue;
    if (line.startsWith('COMMIT ')) {
      const parts = line.split(/\s+/);
      const ts = Number(parts[1]);
      const date = parts[2] || '';
      current = Number.isFinite(ts) && date ? { added_timestamp: ts, added_date: date } : null;
      continue;
    }
    if (current && line.startsWith('model_specs/') && line.endsWith('.json')) {
      const stem = line.slice('model_specs/'.length, -'.json'.length);
      if (!stem || stem.includes('/')) continue;
      const existing = added[stem];
      if (!existing || current.added_timestamp < existing.added_timestamp) {
        added[stem] = current;
      }
    }
  }
  return added;
}

export function buildModelHistoryMap(
  addedBySpec: Record<string, { added_timestamp: number; added_date: string }>,
  tagsChronological: ReadonlyArray<{ tag: string; files: readonly string[] }>
): Record<string, ModelSpecHistory> {
  const firstTagBySpec: Record<string, { tag: string; order: number }> = {};
  tagsChronological.forEach(({ tag, files }, order) => {
    for (const file of files) {
      if (!file.startsWith('model_specs/') || !file.endsWith('.json')) continue;
      const stem = file.slice('model_specs/'.length, -'.json'.length);
      if (!stem || stem.includes('/')) continue;
      if (!(stem in firstTagBySpec)) {
        firstTagBySpec[stem] = { tag, order };
      }
    }
  });

  const result: Record<string, ModelSpecHistory> = {};
  for (const stem of Object.keys(addedBySpec).sort()) {
    const info = addedBySpec[stem];
    const tagInfo = firstTagBySpec[stem];
    result[stem] = {
      added_timestamp: info.added_timestamp,
      added_date: info.added_date,
      first_tag: tagInfo ? tagInfo.tag : null,
      tag_order: tagInfo ? tagInfo.order : null
    };
  }
  return result;
}

export interface SortableModelEntry {
  added_timestamp?: number;
  added_date?: string;
  first_tag?: string | null;
  tag_order?: number | null;
}

export interface SortableModelGroup<E extends SortableModelEntry = SortableModelEntry> {
  family: string;
  label: string;
  entries: E[];
}

function groupTimestamp(group: SortableModelGroup, pick: 'max' | 'min'): number | null {
  let chosen: number | null = null;
  for (const entry of group.entries) {
    if (typeof entry.added_timestamp !== 'number' || !Number.isFinite(entry.added_timestamp)) continue;
    if (chosen === null) {
      chosen = entry.added_timestamp;
    } else if (pick === 'max') {
      chosen = Math.max(chosen, entry.added_timestamp);
    } else {
      chosen = Math.min(chosen, entry.added_timestamp);
    }
  }
  return chosen;
}

// Higher rank = newer release. Unreleased models (with a known added_timestamp
// and no release tag yet) sort above all tagged releases; models with no
// history metadata sort last (-1).
function groupTagRank(group: SortableModelGroup): number {
  let rank = -1;
  for (const entry of group.entries) {
    if (typeof entry.added_timestamp !== 'number' || !Number.isFinite(entry.added_timestamp)) continue;
    if (entry.first_tag === null || entry.first_tag === undefined) {
      return Number.POSITIVE_INFINITY;
    }
    if (typeof entry.tag_order === 'number' && Number.isFinite(entry.tag_order)) {
      rank = Math.max(rank, entry.tag_order);
    }
  }
  return rank;
}

export function sortModelGroups<T extends SortableModelGroup>(
  groups: readonly T[],
  mode: ModelLibrarySort
): T[] {
  const copy = [...groups];
  if (mode === 'alpha') {
    return copy.sort((a, b) => a.label.localeCompare(b.label));
  }
  if (mode === 'newest') {
    return copy.sort((a, b) => {
      const ta = groupTimestamp(a, 'max');
      const tb = groupTimestamp(b, 'max');
      if (ta !== null && tb !== null && ta !== tb) return tb - ta;
      if (ta !== null && tb === null) return -1;
      if (ta === null && tb !== null) return 1;
      return a.label.localeCompare(b.label);
    });
  }
  if (mode === 'oldest') {
    return copy.sort((a, b) => {
      const ta = groupTimestamp(a, 'min');
      const tb = groupTimestamp(b, 'min');
      if (ta !== null && tb !== null && ta !== tb) return ta - tb;
      if (ta !== null && tb === null) return -1;
      if (ta === null && tb !== null) return 1;
      return a.label.localeCompare(b.label);
    });
  }
  // mode === 'tag'
  return copy.sort((a, b) => {
    const ra = groupTagRank(a);
    const rb = groupTagRank(b);
    if (ra !== rb) return rb - ra;
    const ta = groupTimestamp(a, 'max');
    const tb = groupTimestamp(b, 'max');
    if (ta !== null && tb !== null && ta !== tb) return tb - ta;
    if (ta !== null && tb === null) return -1;
    if (ta === null && tb !== null) return 1;
    return a.label.localeCompare(b.label);
  });
}

export function modelReleaseTag(entry: SortableModelEntry, serverVersion?: string): string {
  if (entry.first_tag) return entry.first_tag;
  // The embedded UI is built before the release tag exists.
  if (!serverVersion || !/^v?\d+\.\d+\.\d+(?:[-+][\w.+-]+)?$/.test(serverVersion)) return 'Unreleased';
  return serverVersion.startsWith('v') ? serverVersion : `v${serverVersion}`;
}

export function formatModelAddedBadge(entry: SortableModelEntry, serverVersion?: string): string {
  if (!entry.added_date) return '';
  return `Added ${entry.added_date} · ${modelReleaseTag(entry, serverVersion)}`;
}
