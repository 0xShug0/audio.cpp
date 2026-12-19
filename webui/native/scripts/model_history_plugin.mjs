import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildModelHistoryMap, parseGitAddedLog } from '../src/lib/model_library_sort.ts';

const VIRTUAL_MODEL_HISTORY_ID = 'virtual:model-history';
const RESOLVED_MODEL_HISTORY_ID = `\0${VIRTUAL_MODEL_HISTORY_ID}`;

export function collectModelHistory() {
  const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');
  try {
    const currentStems = new Set(
      fs
        .readdirSync(path.join(repoRoot, 'model_specs'))
        .filter((file) => file.endsWith('.json'))
        .map((file) => file.slice(0, -'.json'.length))
    );
    const logOut = execFileSync(
      'git',
      ['log', '--no-renames', '--diff-filter=A', '--format=COMMIT %ct %cs', '--name-only', '--', 'model_specs'],
      { cwd: repoRoot, encoding: 'utf8', maxBuffer: 16 * 1024 * 1024 }
    );
    const allAdded = parseGitAddedLog(logOut);
    const addedBySpec = Object.fromEntries(
      Object.entries(allAdded).filter(([stem]) => currentStems.has(stem))
    );
    const tagOut = execFileSync(
      'git',
      ['tag', '--merged', 'HEAD', '--sort=creatordate', '--list', 'v[0-9]*', 'release-[0-9]*'],
      { cwd: repoRoot, encoding: 'utf8' }
    );
    const tagsChronological = tagOut
      .split(/\r?\n/)
      .map((line) => line.trim())
      .filter(Boolean)
      .map((tag) => {
        const filesOut = execFileSync(
          'git',
          ['ls-tree', '-r', '--name-only', tag, '--', 'model_specs'],
          { cwd: repoRoot, encoding: 'utf8', maxBuffer: 4 * 1024 * 1024 }
        );
        return {
          tag,
          files: filesOut.split(/\r?\n/).map((line) => line.trim()).filter(Boolean)
        };
      });
    return buildModelHistoryMap(addedBySpec, tagsChronological);
  } catch {
    return {};
  }
}

export function modelHistoryPlugin() {
  let cached = null;
  return {
    name: 'audiocpp-model-history',
    resolveId(id) {
      if (id === VIRTUAL_MODEL_HISTORY_ID) return RESOLVED_MODEL_HISTORY_ID;
      return null;
    },
    load(id) {
      if (id !== RESOLVED_MODEL_HISTORY_ID) return null;
      if (cached === null) {
        cached = `export const modelHistory = ${JSON.stringify(collectModelHistory())};`;
      }
      return cached;
    }
  };
}
