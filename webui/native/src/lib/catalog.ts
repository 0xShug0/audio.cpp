import rawCatalog from '../../../configs/models_catalog.json';
import rawParams from '../../../configs/model_params.json';
import { modelHistory } from 'virtual:model-history';
import type { CatalogEntry, InstallPackageChoice, ParamSpec } from './types';
import type { ModelPackageSize } from './api';

// First matching rule selects the catalog variants for configured paths.
// Put path-specific variants before a family's default entry list.
export const configuredModelVariants: Array<{ family: string; path?: RegExp; entryIds: string[] }> = [
  { family: 'yue2', path: /yue2-rs-ftw-4\.6b-/i, entryIds: ['yue2-rs-ftw'] },
  { family: 'yue2', entryIds: ['yue2'] }
];

// Static paths are display/install placeholders. Managed loads use the server's
// model-local resolution, including both option scopes.
export function withPackageLoadTarget(choice: InstallPackageChoice, row?: ModelPackageSize): InstallPackageChoice {
  const target = row?.load_target ?? undefined;
  return { ...choice, path: target?.model_path ?? choice.path,
    load_target: target, load_target_error: row?.load_target_error ?? undefined,
    load_options: target?.load_options, session_options: target?.session_options };
}

export function requirePackageLoadTarget(choice: InstallPackageChoice) {
  if (!choice.load_target) {
    throw new Error(choice.load_target_error || `Package load target is not ready: ${choice.label}`);
  }
  return choice.load_target;
}

interface PackageEntry {
  family: string;
  id: string;
  display_name?: string;
  target_directory: string;
  format: string;
  precision: string;
  files?: string[];
  strip_prefix?: string;
  default?: boolean;
}

interface PackageSpec {
  family: string;
  capabilities?: Record<string, string[]>;
  modes?: string[];
  packages?: Array<Omit<PackageEntry, 'family'>>;
  options?: {
    request?: Array<{ name: string; required?: boolean }>;
    session?: Array<{ name: string; description?: string; default?: unknown; min?: number; max?: number }>;
  };
  ui?: {
    builtin_voices?: string[];
    default_voice?: string;
  };
}

const specModules = import.meta.glob('../../../../model_specs/*.json', {
  eager: true,
  import: 'default'
}) as Record<string, PackageSpec>;

// Package ids and install locations are sourced from model_specs at frontend
// build time. This keeps the embedded catalog aligned when package ids gain a
// precision/format suffix, without needing model_specs files at UI runtime.
const packages: PackageEntry[] = Object.values(specModules).flatMap((spec) =>
  (spec.packages || []).map((entry) => ({ ...entry, family: spec.family }))
);

export const streamingFamilies = new Set(Object.values(specModules)
  .filter(spec => spec.modes?.includes("streaming")).map(spec => spec.family));

const specsByFamily = new Map(Object.values(specModules).map((spec) => [spec.family, spec]));
const historyByFamily = new Map(
  Object.entries(specModules).flatMap(([filePath, spec]) => {
    const fileName = filePath.split('/').pop() || '';
    const stem = fileName.endsWith('.json') ? fileName.slice(0, -'.json'.length) : fileName;
    const history = modelHistory[stem] || modelHistory[spec.family];
    return history ? [[spec.family, history] as const] : [];
  })
);
export const modelCapabilities = Object.fromEntries(Object.values(specModules).map(spec =>
  [spec.family, [...new Set(Object.values(spec.capabilities || {}).flat())]])) as Record<string, string[]>;
const exposeAllGgufPackageFamilies = new Set([
  'tinyasr', 'voxtream3', 'longcat_audiodit2', 'magenta_realtime_3',
  'ace_music', 'gigaedge_tts', 'bs_roformer', 'qwen_audio_jev',
  'zonos2', 'zonos3', 'zonos3_small',
  'fluid_speech', 'haas_asr', 'lfm_d1_omni', 'nemotron_transcribe', 'phonon2_asr',
  'pocket_tts_small', 'realtime_reuse', 'underdog_bark3', 'lfm3_audio',
  'ming3_tts',
  'ming3_audio',
  'latentsync',
  'xtts_v2',
  'canary_asr',
  'cohere_asr', 'cohere_asr2',
  'moss_transcribe_diarize',
  'confucius4_r2t2',
  'fish_realtime',
  'audiosr',
  'controlfoley',
  'breeze_tts',
  'cosyvoice3',
  'firered_audio',
  'fireredtts3',
  'irodori_tts',
  'irodori_tts_v5', 'overtone', 'deformer',
  'kitten_tts2',
  'kokoro_tts',
  'libra_tts',
  'meanvc2',
  'midashenglm_gen',
  'sanotts',
  'plapre',
  'voxtral_tts'
]);

const hanCharacters = /[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]/u;

function englishUiText(preferred?: string, fallback?: string): string {
  for (const value of [preferred, fallback]) {
    if (value && !hanCharacters.test(value)) return value;
  }
  return '';
}

function parameterLabel(name: string, preferred?: string, fallback?: string): string {
  return englishUiText(preferred, fallback) || name.replace(/_/g, ' ');
}

const cleanPath = (value: string) => value
  .replace(/\\/g, '/')
  .replace(/^\.\//, '')
  .replace(/^models\//i, '')
  .replace(/\/$/, '')
  .toLowerCase();

const cleanId = (value: string) => value.toLowerCase().replace(/[^a-z0-9]/g, '');

function preferredPackage(entries: PackageEntry[]): PackageEntry | undefined {
  return entries.find((entry) => entry.default) ||
    entries.find((entry) => entry.precision === 'q8_0') ||
    entries[0];
}

function relatedPackages(entry: CatalogEntry): PackageEntry[] {
  const family = packages.filter((candidate) => candidate.family === entry.family);
  if (!family.length) return [];
  if (entry.family === 'ace_step' || entry.family === 'minimax_music3') return family;
  if (!entry.download_id) return family;
  const exact = family.find((candidate) => candidate.id === entry.download_id);
  if (exact) {
    const stem = exact.id.replace(/_(?:q8_0|q8|f16|fp16|bf16|safetensors|orig)$/i, '');
    const matches = family.filter((candidate) =>
      candidate.id.replace(/_(?:q8_0|q8|f16|fp16|bf16|safetensors|orig)$/i, '') === stem);
    return matches.length ? matches : [exact];
  }

  // Resolve a legacy family/variant id before considering its old target
  // directory. A directory such as models/pocket-tts may identify the gated
  // upstream safetensors package, while the family default is the public GGUF
  // package intended by the catalog's generic `pocket_tts` download id.
  const legacyId = cleanId(entry.download_id);
  const legacyMatches = family.filter((candidate) => {
    const currentId = cleanId(candidate.id);
    return currentId.startsWith(legacyId) || legacyId.startsWith(currentId);
  });
  if (legacyMatches.length) return legacyMatches;

  const target = cleanPath(entry.path);
  const targetMatches = family.filter((candidate) => cleanPath(candidate.target_directory) === target);
  if (targetMatches.length) {
    const stems = new Set(targetMatches.map((candidate) =>
      candidate.id.replace(/_(?:q8_0|q8|f16|fp16|bf16|safetensors|orig)$/i, '')));
    const matches = family.filter((candidate) => stems.has(
      candidate.id.replace(/_(?:q8_0|q8|f16|fp16|bf16|safetensors|orig)$/i, '')));
    return matches.length ? matches : targetMatches;
  }
  return family;
}

function relatedExposeAllGgufPackages(entry: CatalogEntry): PackageEntry[] {
  const family = packages.filter((candidate) =>
    candidate.family === entry.family && candidate.format === 'gguf');
  if (!family.length) return [];
  if (entry.family === 'sanotts' || entry.family === 'xtts_v2' || entry.family === 'pocket_tts_small') return family;
  if (!entry.download_id) return family;
  const exact = family.find((candidate) => candidate.id === entry.download_id);
  if (!exact) return relatedPackages(entry);
  const matches = family.filter((candidate) => candidate.target_directory === exact.target_directory);
  return matches.length ? matches : [exact];
}

function exposedPackageRank(entry: PackageEntry, selectedId?: string): number {
  if (selectedId && entry.id === selectedId) return 0;
  if (entry.default) return 1;
  if (['q4_k', 'q4_0', 'q8_0', 'q8'].includes(entry.precision)) return 2;
  if (['f16', 'fp16', 'bf16'].includes(entry.precision)) return 3;
  if (entry.precision === 'f32') return 4;
  if (entry.precision === 'orig') return 5;
  return 6;
}

// TinyASR filenames encode the pack before the precision, e.g. tinyasr-en-ru-uk-q4_0.gguf.
export function tinyAsrPack(path: string): string {
  return path.match(/(?:^|[/\\])tinyasr-([a-z-]+)-[a-z0-9_]+\.gguf$/i)?.[1].toLowerCase() ?? '';
}

function packageLabel(entry: PackageEntry): string {
  if (entry.family === 'tinyasr') return entry.display_name!.replace('TinyASR ', '');
  if (['fish_realtime', 'irodori_tts_v5', 'overtone', 'deformer'].includes(entry.family)) return entry.display_name || entry.id;
  if (entry.family === 'zonos3' || entry.family === 'zonos3_small' || entry.family === 'cohere_asr2') return entry.display_name || entry.id;
  if (entry.family === 'pocket_tts_small') {
    return (entry.display_name || entry.id).replace('PocketTTS Small English ', '').replace(' GGUF', '');
  }
  if (entry.family === 'sanotts') {
    if (entry.id.includes('_heart_nano_')) return 'Heart Nano';
    if (entry.id.includes('_heart_')) return 'Heart';
    if (entry.id.includes('_amy_')) return 'Amy';
    if (entry.id.includes('_hfc_')) return 'HFC';
    if (entry.id.includes('_kristin_')) return 'Kristin';
    if (entry.id.includes('_vi_')) return 'Vietnamese';
    if (entry.id.includes('_id_')) return 'Indonesian';
    if (entry.id.includes('_cs_')) return 'Czech';
    if (entry.id.includes('_de_')) return 'German';
    if (entry.id.includes('_es_')) return 'Spanish';
    if (entry.id.includes('_fr_')) return 'French';
    if (entry.id.includes('_it_')) return 'Italian';
    if (entry.id.includes('_pt_')) return 'Portuguese (Brazil)';
    if (entry.id.includes('_ro_')) return 'Romanian';
    if (entry.id.includes('_ru_')) return 'Russian';
    if (entry.id.includes('_tr_')) return 'Turkish';
    if (entry.id.includes('_ne_')) return 'Nepali';
    if (entry.id.includes('_hi_')) return 'Hindi';
  }
  if (entry.family === 'ace_step') {
    const precision = entry.precision === 'bf16'
      ? 'BF16'
      : ['q8_0', 'q8'].includes(entry.precision)
        ? 'Q8'
        : entry.precision.toUpperCase();
    if (entry.id.includes('_xl_turbo_')) return `GGUF Turbo XL ${precision}`;
    if (entry.id.includes('_xl_sft_')) return `GGUF Turbo XL SFT ${precision}`;
    if (entry.id.includes('_turbo_')) return `GGUF Turbo ${precision}`;
    return `GGUF ${precision}`;
  }
  if (entry.family === 'irodori_tts' && entry.id.includes('_anime_')) return 'Anime Q8';
  if (entry.family === 'yue2') {
    if (entry.id === 'yue2_main_q8_0') return 'Main Q8_0';
    if (entry.id === 'yue2_main_q4_0') return 'Main Q4_0';
    if (entry.id === 'yue2_main_bf16') return 'Main BF16';
    if (entry.id === 'yue2_vae_f16') return 'VAE F16';
    if (entry.id === 'yue2_vae_f32') return 'VAE F32';
    return entry.display_name || 'Yue2 component';
  }
  if (entry.family === 'auk') {
    if (entry.id === 'auk_base_f32') return 'Base F32';
    if (entry.id === 'auk_base_f16') return 'Base F16';
    if (entry.id === 'auk_base_q8_0') return 'Base Q8_0';
    if (entry.id === 'auk_flash_f32') return 'AuK-Flash F32';
    if (entry.id === 'auk_flash_f16') return 'AuK-Flash F16';
    if (entry.id === 'auk_flash_q8_0') return 'AuK-Flash Q8_0';
    if (entry.id === 'auk_qwen_bf16') return 'Qwen BF16';
    if (entry.id === 'auk_qwen_q8_0') return 'Qwen Q8_0';
    if (entry.id === 'auk_vae_f32') return 'VAE F32';
    return entry.display_name || 'AuK component';
  }
  if (entry.format === 'safetensors') return 'Safetensors';
  if (entry.id.includes('int8_dit')) return 'GGUF Q4 ConvRot';
  if (entry.precision === 'q4_k' || entry.precision === 'q4_0') return 'GGUF Q4';
  if (entry.precision === 'q8_0' || entry.precision === 'q8') return 'GGUF Q8';
  if (entry.precision === 'bf16') return 'GGUF BF16';
  if (entry.precision === 'f16' || entry.precision === 'fp16') return 'GGUF FP16';
  return `GGUF ${entry.precision.toUpperCase()}`;
}

function packageModelPath(entry: PackageEntry): string {
  const modelFile = entry.format === 'gguf'
    ? entry.files?.find((file) => file.toLowerCase().endsWith('.gguf')) : undefined;
  if (!modelFile) {
    return `models/${entry.target_directory}`;
  }
  let relative = modelFile.replace(/\\/g, '/');
  const prefix = (entry.strip_prefix || '').replace(/\\/g, '/').replace(/\/$/, '');
  if (prefix && relative.startsWith(`${prefix}/`)) relative = relative.slice(prefix.length + 1);
  return `models/${entry.target_directory}/${relative}`.replace(/\/+/g, '/');
}

function installChoices(entry: CatalogEntry): InstallPackageChoice[] {
  if (['maya1', 'gigaam_asr', 'samsone', 'sam_audio', 'tone_color_vc', 'moss_ttsd', 'moss_voicegen',
    'mossformer2', 'mulacover', 'moss_soundeffect', 'm5_tts',
    'ditto', 'talkinghead', 'kale_tts',
    'kugelaudio', 'crisperwhisper', 'index_echo', 'audio_flamingo', 'owsm', 'owsm_ctc', 'reuse', 'sidon', 'dialogue_sidon2', 'smart_turn'].includes(entry.family)) {
    const stem = (entry.download_id || '').replace(/_(?:q8_0|q4_k|bf16|f16|f32|orig)(?:_codec_f16(?:_decode)?)?$/, '');
    return packages.filter((candidate) => candidate.family === entry.family && candidate.format === 'gguf' &&
      candidate.id.replace(/_(?:q8_0|q4_k|bf16|f16|f32|orig)(?:_codec_f16(?:_decode)?)?$/, '') === stem)
      .sort((left, right) => Number(right.id === entry.download_id) - Number(left.id === entry.download_id))
      .map((candidate) => ({ id: candidate.id, label: packageLabel(candidate), path: packageModelPath(candidate),
        format: candidate.format, precision: candidate.precision }));
  }
  const exposesAllGguf = exposeAllGgufPackageFamilies.has(entry.family);
  if (entry.family === 'auk') {
    const related = packages.filter((candidate) =>
      candidate.family === entry.family && candidate.format === 'gguf');
    const order = new Map([
      ['auk_base_f32', 0],
      ['auk_base_f16', 1],
      ['auk_base_q8_0', 2],
      ['auk_flash_f32', 3],
      ['auk_flash_f16', 4],
      ['auk_flash_q8_0', 5],
      ['auk_qwen_bf16', 6],
      ['auk_qwen_q8_0', 7],
      ['auk_vae_f32', 8]
    ]);
    return related
      .sort((left, right) => (order.get(left.id) ?? 99) - (order.get(right.id) ?? 99))
      .map((candidate) => ({
        id: candidate.id,
        label: packageLabel(candidate),
        path: packageModelPath(candidate),
        format: candidate.format,
        precision: candidate.precision
      }));
  }
  if (entry.family === 'yue2') {
    const standalone = entry.download_id?.startsWith('yue2_rs_ftw_') === true;
    const related = packages.filter((candidate) =>
      candidate.family === entry.family && candidate.format === 'gguf' &&
      candidate.id.startsWith('yue2_rs_ftw_') === standalone);
    const order = new Map([
      ['yue2_main_q8_0', 0],
      ['yue2_main_q4_0', 1],
      ['yue2_main_bf16', 2],
      ['yue2_vae_f16', 3],
      ['yue2_vae_f32', 4]
    ]);
    return related
      .filter((candidate) => candidate.format === 'gguf')
      .sort((left, right) => (order.get(left.id) ?? 99) - (order.get(right.id) ?? 99))
      .map((candidate) => ({
        id: candidate.id,
        label: packageLabel(candidate),
        path: packageModelPath(candidate),
        format: candidate.format,
        precision: candidate.precision
      }));
  }
  const related = exposesAllGguf ? relatedExposeAllGgufPackages(entry) : relatedPackages(entry);
  if (entry.family === 'ace_step' || entry.family === 'minimax_music3' ||
      exposesAllGguf) {
    return related
      .filter((candidate) => candidate.format === 'gguf')
      .sort((left, right) => exposesAllGguf
        ? exposedPackageRank(left, entry.download_id) - exposedPackageRank(right, entry.download_id)
        : Number(right.default === true) - Number(left.default === true))
      .map((candidate) => ({
        id: candidate.id,
        label: packageLabel(candidate),
        path: packageModelPath(candidate),
        format: candidate.format,
        precision: candidate.precision
      }));
  }
  const q8 = preferredPackage(related.filter((candidate) =>
    candidate.format === 'gguf' && ['q8_0', 'q8'].includes(candidate.precision)));
  const fp16 = preferredPackage(related.filter((candidate) =>
    candidate.format === 'gguf' && ['f16', 'fp16'].includes(candidate.precision))) ||
    preferredPackage(related.filter((candidate) =>
      candidate.format === 'gguf' && candidate.precision === 'bf16'));
  const otherGguf = !q8 && !fp16
    ? related.filter((candidate) => candidate.format === 'gguf')
    : [];
  // The native model manager intentionally exposes complete GGUF packages
  // only. Safetensors packages frequently depend on source-tree sidecars and
  // are not yet reliable as one-click UI installs.
  return [q8, fp16, ...otherGguf]
    .filter((candidate): candidate is PackageEntry => candidate !== undefined)
    .map((candidate) => ({
      id: candidate.id,
      label: packageLabel(candidate),
      path: packageModelPath(candidate),
      format: candidate.format,
      precision: candidate.precision
    }));
}

export const catalog = (rawCatalog.models as CatalogEntry[]).flatMap((entry) => {
  const choices = installChoices(entry);
  // A managed catalog entry with no remaining GGUF choice is Safetensors-only
  // (or otherwise not installable by the native manager). Do not expose it as
  // an apparently available Studio model after Safetensors UI support is
  // disabled. Entries without a download id are bundled or locally managed
  // and must remain visible.
  if (entry.download_id && choices.length === 0) return [];
  const installPackage = choices[0];
  const spec = specsByFamily.get(entry.family);
  const history = historyByFamily.get(entry.family) || modelHistory[entry.family];
  return [{
    ...entry,
    display_name: englishUiText(entry.display_name_en, entry.display_name) || entry.id,
    input_hint: englishUiText(entry.input_hint_en, entry.input_hint),
    download_id: installPackage?.id || entry.download_id,
    install_packages: choices,
    path: installPackage?.path || entry.path,
    request_options: spec?.options?.request?.map((option) => option.name),
    required_request_options: spec?.options?.request
      ?.filter((option) => option.required === true)
      .map((option) => option.name),
    // A catalog entry may narrow the family's voices, e.g. one checkpoint of
    // a family that speaks with a single voice.
    builtin_voices: entry.builtin_voices ?? spec?.ui?.builtin_voices,
    default_voice: entry.default_voice ?? spec?.ui?.default_voice,
    added_timestamp: history?.added_timestamp,
    added_date: history?.added_date,
    first_tag: history?.first_tag,
    tag_order: history?.tag_order
  }];
});

export const parameterCatalog = Object.fromEntries(
  Object.entries(rawParams as unknown as Record<string, ParamSpec[] | string>)
    .filter((entry): entry is [string, ParamSpec[]] => Array.isArray(entry[1]))
    .map(([family, specs]) => [
      family,
      specs.map((spec) => ({
        ...spec,
        label: parameterLabel(spec.name, spec.label_en, spec.label),
        placeholder: englishUiText(spec.placeholder_en, spec.placeholder),
        info: englishUiText(spec.info_en, spec.info)
      }))
    ])
) as Record<string, ParamSpec[]>;

for (const [family, spec] of specsByFamily) {
  const adapter = spec.options?.session?.find((option) => option.name === 'lora');
  const strength = spec.options?.session?.find((option) => option.name === 'lora_scale');
  const controls = parameterCatalog[family] || [];
  if (!adapter || !strength || controls.some((control) => control.session_option === `${family}.lora`)) continue;
  parameterCatalog[family] = [...controls,
    { name: 'lora', group: 'lora', scope: 'session', session_option: `${family}.lora`,
      type: 'text', label: 'Adapter path', default: '', info: adapter.description },
    { name: 'lora_scale', group: 'lora', scope: 'session', session_option: `${family}.lora_scale`,
      type: 'number', label: 'Strength', default: strength.default ?? '',
      minimum: strength.min, maximum: strength.max, step: 0.1, info: strength.description }
  ];
}

export const taskLabels: Record<string, string> = {
  tts: 'Text to speech',
  clon: 'Voice cloning',
  asr: 'Transcription',
  gen: 'Music & sound',
  midi: 'Audio to MIDI',
  vc: 'Voice conversion',
  svc: 'Singing conversion',
  s2s: 'Speech editing',
  sep: 'Source separation',
  vad: 'Voice activity',
  diar: 'Speaker diarization',
  align: 'Forced alignment',
  vdes: 'Voice design',
  spk: 'Speaker analysis',
  turn: 'Turn detection',
  wake: 'Wake-word detection',
  cls: 'Audio classification'
};
