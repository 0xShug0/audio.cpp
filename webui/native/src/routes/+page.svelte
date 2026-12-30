<script lang="ts">
  import { browser } from '$app/environment';
  import AudioExport from '$lib/AudioExport.svelte';
  import { supportsMp3, encodeMp3 } from '$lib/api';
  import { onDestroy, onMount } from 'svelte';
  import { AudioLines, Code, FileText, FolderOpen, MessageSquare, Mic, Play, RefreshCw, SlidersHorizontal, Square, Trash2, User, Users, Video } from '@lucide/svelte';
  import { browserDecodeToWav, concatenateAudioBlobs } from '$lib/audio';
  import {
    base64AudioBlob,
    availableVoices,
    browseDirectories,
    cleanPartialModelInstall,
    deleteModelPackage,
    getModelsRoot,
    health,
    installModelPackage,
    loadModel,
    modelInstallJobs,
    modelPackageSizes,
    models,
    pathStatus,
    runTask,
    taskStreamEvents,
    setModelsRoot,
    speech,
    stopModelInstall,
        transcription,
        unloadModel,
        releaseModels,
        uploadFile,
        uploadWav,
        voicePreviewUrl,
    type ModelInstallJob,
    type ModelPackageSize,
    type DirectoryBrowserResponse
  } from '$lib/api';
  import { catalog, configuredModelVariants, tinyAsrPack, parameterCatalog, requirePackageLoadTarget, taskLabels, streamingFamilies, withPackageLoadTarget } from '$lib/catalog';
  import { createTranslator, resolveUiLanguage, uiLanguages } from '$lib/i18n';
  import { StreamPlayback } from '$lib/media/stream_playback';
  import { base64Bytes } from '$lib/media/pcm_wav';
  import { sessionOptionsMatch } from '$lib/session_drift';
  import MediaPreview from '$lib/MediaPreview.svelte';
  import MusicArtifacts from '$lib/models/MusicArtifacts.svelte';
  import LoraControls from '$lib/LoraControls.svelte';
  import VoicePicker from '$lib/VoicePicker.svelte';
  import { defaultChunkBudget, splitTtsChunks } from '$lib/text';
  import { UI_THEME_STORAGE_KEY, resolvedTheme, resolveUiTheme, uiThemes, type UiTheme } from '$lib/theme';
  import { modelStudioPanelFor, type GenericControlReplacements } from '$lib/models/panels';
  import AceStepPanel from '$lib/models/ace_step/AceStepPanel.svelte';
  import { pickYue2WeightValue, resolveYue2ComponentChoices } from '$lib/models/yue2/weights';
  import type { PanelRunner } from '$lib/models/panel_runner';
  import { prepareRgb24Output } from '$lib/media/rgb24_video';
  import Arena from './Arena.svelte';
  import Apps from './Apps.svelte';
  import Configuration from './Configuration.svelte';
  import ModelLibrary from './ModelLibrary.svelte';
  import Library from './Library.svelte';
  import { loadUiConfiguration, uiConfiguration, uiConfigurationError, updateUiConfiguration } from '$lib/configuration';
  import {
    autoSaveDirectory,
    autoSaveFiles,
    dataUrlToBlob,
    ensureAutoSavePermissionOnUserGesture,
    formatAutoSaveTimestamp,
    loadAutoSaveDirectory,
    requestAutoSaveDirectoryPermission,
    sanitizeFilenameSegment,
    type AutoSaveFile
  } from '$lib/auto_save';
  import type {
    AudioOutput,
    CatalogEntry,
    InstallPackageChoice,
    LoadedModel,
    PackageLoadTarget,
    ParamSpec,
    ServerHealth
  } from '$lib/types';
  import {
    listVoices,
    type ModelConfiguration,
    type SavedVoice
  } from '$lib/library';
  import '../app.css';

  let tab: 'studio' | 'arena' | 'models' | 'logs' | 'configuration' | 'library' | 'apps' = 'studio';
  let library: Library | null = null;
  let appsPage: Apps | null = null;
  let modelSearch = '';
  let modelTask = '';
  let appsOpened = false;
  $: if (tab === 'apps') appsOpened = true;
  let arenaComponent: { runArena: () => Promise<void> } | null = null;
  let selectedId = catalog[0]?.id || '';
  let selected: CatalogEntry = catalog[0];
  let modelPath = selected?.path || '';
  let directModelPath = false;
  let loadedModels: LoadedModel[] = [];
  let server: ServerHealth | null = null;
  let installed: boolean | null = null;
  let loadingModel = false;
  let loraUploading = false;
  let running = false;
  let streamOutput = false;
  let autoplay = false;
  let liveText = '';
  let playbackWarning = '';
  let autoSaveNotice = '';
  let autoSaveWarning = '';
  let playbackActive = false;
  let streamedAudioPlayed = false;
  let pendingLiveAudio: ArrayBuffer[] = [];
  let liveAudioReady = false;
  let livePlaybackStart: Promise<void> | null = null;
  let playbackGeneration = 0;
  const streamLoadedModels = new Set<string>();
  const playback = new StreamPlayback();
  playback.onchange = () => { playbackActive = playback.playing; };
  $: canStreamOutput = !usesPanelRequest && streamingFamilies.has(selected?.family) &&
    (selected?.family !== 'cohere_asr2' || selected?.task === 'asr') &&
    (!isConfiguredEntry(selected) || loadedModels.some(model => model.id === selectedId && model.mode === 'streaming'));
  $: useStreamOutput = streamOutput && canStreamOutput;
  let rewritingCaption = false;
  let status = 'Ready';
  let warningStatus = '';
  let errorStatus = '';
  let text = '';
  let language = '';
  let mossLanguage = 'English';
  let context = '';
  let referenceText = '';
  let instructions = '';
  let lyrics = '';
  let duration = 30;
  let seed = 1234;
      let maxTokens = 1024;
  let asrMaxTokens = 0;
      let sourceFile: File | null = null;
      let videoFile: File | null = null;
      let voiceFile: File | null = null;
  let vibeVoiceSpeakerFiles: Array<File | null> = [null, null, null, null];
  let sourceInput: HTMLInputElement | null = null;
  let videoInput: HTMLInputElement | null = null;
  let voiceInput: HTMLInputElement | null = null;
  let vibeVoiceSpeakerInputs: Array<HTMLInputElement | null> = [null, null, null, null];
  let referenceTextFile: File | null = null;
  let referenceTextInput: HTMLInputElement | null = null;
  let advancedJson = '{}';
  let advancedValues: Record<string, unknown> = {};
  let paramSpecs: ParamSpec[] = [];
  let outputAudio: AudioOutput[] = [];
  let mp3Available = false;
  let exporting = false;
  let exportFormat: 'wav' | 'mp3' = 'wav';
  let mp3Mode: 'cbr' | 'vbr' = 'cbr';
  let mp3Bitrate = 320;
  let mp3Quality = 2;
  const exportKey = 'audiocpp.ui.audioExport';

  $: if (mp3Available) {
    localStorage.setItem(exportKey, JSON.stringify({ exportFormat, mp3Mode, mp3Bitrate, mp3Quality }));
  }

  function exportMp3(blob: Blob) {
    return encodeMp3(blob, mp3Mode === 'cbr'
      ? { mp3_mode: mp3Mode, mp3_bitrate: mp3Bitrate }
      : { mp3_mode: mp3Mode, mp3_quality: mp3Quality });
  }

  async function downloadMp3(output: AudioOutput,
    filename = `${outputModelId}-${selectedGenerationId || 'output'}-${output.id}.mp3`) {
    exporting = true;
    autoSaveWarning = '';
    try {
      const wav = output.blob ?? (output.url.startsWith('blob:')
        ? await (await fetch(output.url)).blob() : dataUrlToBlob(output.url, 'audio/wav'));
      if (!wav) throw new Error('Original audio unavailable.');
      const link = document.createElement('a');
      link.href = URL.createObjectURL(await exportMp3(wav));
      link.download = filename;
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 60000);
    } catch (error) {
      autoSaveWarning = `MP3 export failed: ${error instanceof Error ? error.message : error}`;
    } finally {
      exporting = false;
    }
  }
  let outputArtifacts: Array<{ id: string; url: string; extension: string; mime: string; blob?: Blob }> = [];
  let outputText = '';
  let outputJson = '';
  let outputSettings: { url: string; filename: string } | null = null;
  type GenerationHistoryEntry = {
    id: number;
    modelId: string;
    task: string;
    label: string;
    createdAt: string;
    seed: number;
    audio: AudioOutput[];
    artifacts: typeof outputArtifacts;
    text: string;
    json: string;
    settings: { url: string; filename: string };
    settingsJson: string;
  };
  let generationHistory: GenerationHistoryEntry[] = [];
  let historyError = '';
  let restoringHistory = false;
  let nextGenerationId = 1;
  let selectedGenerationId: number | null = null;
  let outputModelId = '';
  let generationElapsedSeconds = 0;
  let generationTimer: number | null = null;
  let settingsInput: HTMLInputElement | null = null;
  let importedSessionOptions: Record<string, string> = {};
  let importedLoadOptions: Record<string, string> = {};
  let editedPackageOptions = new Set<string>();
  let settingsReloadRequired = false;
  let logs: string[] = [];
  let aborter: AbortController | null = null;
  let panelRunner: PanelRunner | null = null;
  let longText = true;
  let chunkBudget = defaultChunkBudget(selected?.family || '');
  let savedVoices: SavedVoice[] = [];
  let savedVoiceId = '';
  let recorder: MediaRecorder | null = null;
  let recordingTarget: 'source' | 'voice' | null = null;
  let recordingStream: MediaStream | null = null;
  let liveStream: MediaStream | null = null;
  let liveRecorder: MediaRecorder | null = null;
  let liveRecording = false;
  let liveStopRequested = false;
  let liveQueue: Promise<void> = Promise.resolve();
  let liveChunkNumber = 0;
  let installJobs: Record<string, ModelInstallJob> = {};
  let modelsFolder = '';
  let modelsFolderInput = '';
  let modelsFolderHistory: string[] = [];
  let defaultModelsFolder = '';
  let modelsFolderIsDefault = true;
  let applyingModelsFolder = false;
  let folderBrowserOpen = false;
  let folderBrowserLoading = false;
  let folderBrowserError = '';
  let folderBrowser: DirectoryBrowserResponse | null = null;
  let folderBrowserTarget: ParamSpec | null = null;
  let installPoll: number | null = null;
  let selectedPackageIds: Record<string, string> = {};
  let packageSizes: Record<string, ModelPackageSize> = {};
  let packageSizeState: 'idle' | 'running' | 'complete' | 'failed' = 'idle';
  let packageSizePoll: number | null = null;
  let packageSizeRefreshPromise: Promise<void> | null = null;
  let refreshedInstallFinishes: Record<string, number> = {};
  let reportedInstallFailures: Record<string, number> = {};
  let dismissedInstallFailures: Record<string, number> = {};
  let quickStartVoices: string[] = [];
  let configuredVoices: string[] = [];
  let quickStartVoice = '';
  let uiLanguage = 'en';
  let uiTheme: UiTheme = 'mocha';
  let systemPrefersDark = true;
  let themePreferenceQuery: MediaQueryList | null = null;
  let themePreferenceListener: ((event: MediaQueryListEvent) => void) | null = null;
  let tr = createTranslator(uiLanguage);
  $: tr = createTranslator(uiLanguage);

  const demoVoiceSources: Record<string, string> = {
    demo_1_man: 'demo_1_man',
    demo_2_man: 'demo_2_man',
    demo_3_woman: 'demo_3_woman',
    demo_4_woman: 'demo_4_woman'
  };
  const exposeAllStudioPackageFamilies = new Set([
    'tinyasr', 'voxtream3', 'longcat_audiodit2', 'magenta_realtime_3', 'haru',
    'ace_music',
    'gigaedge_tts', 'bs_roformer', 'qwen_audio_jev', 'lfm_d1_omni', 'libra_tts',
    'talkinghead',
    'lfm3_audio', 'ming3_tts', 'ming3_audio', 'latentsync', 'xtts_v2',
    'kugelaudio', 'crisperwhisper', 'index_echo', 'audio_flamingo', 'owsm', 'owsm_ctc', 'reuse', 'sidon', 'smart_turn',
    'maya1',
    'gigaam_asr',
    'samsone',
    'sam_audio',
    'tone_color_vc',
    'moss_ttsd',
    'moss_voicegen',
    'canary_asr',
    'cohere_asr', 'cohere_asr2',
    'moss_transcribe_diarize',
    'audiosr',
    'controlfoley',
    'breeze_tts',
    'cosyvoice3',
    'firered_audio',
    'fireredtts3',
    'irodori_tts', 'irodori_tts_v5', 'deformer', 'overtone',
    'kitten_tts2',
    'kokoro_tts',
    'meanvc2',
    'midashenglm_gen',
    'plapre'
  ]);
  const noGenericControlReplacements: GenericControlReplacements = {};

  function chooseUiLanguage(code: string) {
    uiLanguage = resolveUiLanguage([code]);
    localStorage.setItem('audiocpp.ui.language', uiLanguage);
    document.documentElement.lang = uiLanguage;
  }

  function applyUiTheme(theme = uiTheme) {
    if (!browser) return;
    const nextTheme = resolvedTheme(theme, systemPrefersDark);
    document.documentElement.dataset.theme = nextTheme;
    document.querySelector('meta[name="theme-color"]')?.setAttribute(
      'content',
      getComputedStyle(document.documentElement).getPropertyValue('--bg').trim()
    );
  }

  function chooseUiTheme(theme: string) {
    uiTheme = resolveUiTheme(theme);
    localStorage.setItem(UI_THEME_STORAGE_KEY, uiTheme);
    applyUiTheme(uiTheme);
  }

  async function clearLegacyUiCaches() {
    // This server commonly reuses localhost:8080. Remove workers and Cache
    // Storage left by an older application on that origin before Native Studio
    // starts making requests. Do not clear localStorage or IndexedDB: they hold
    // saved voices, model-folder selection, and UI preferences.
    try {
      if ('serviceWorker' in navigator) {
        const registrations = await navigator.serviceWorker.getRegistrations();
        await Promise.all(registrations.map((registration) => registration.unregister()));
      }
      if ('caches' in window) {
        const cacheNames = await window.caches.keys();
        await Promise.all(cacheNames.map((name) => window.caches.delete(name)));
      }
    } catch (error) {
      // Cache cleanup must not prevent an offline/local UI from starting when a
      // browser restricts either API. The no-store response headers still apply.
      console.warn('Unable to clear legacy WebUI caches:', error);
    }
  }

  function workflowLabel(id: string, fallback: string, translate = tr) {
    const translationId = id === 'conversion' ? 'vc' : id === 'separation' ? 'sep' : id;
    return translate(`workflow.${translationId}`, {}, fallback);
  }

  function localizedTaskLabel(task: string | undefined, translate = tr, entry?: CatalogEntry) {
    if (!task) return translate('studio.title');
    if (entry && (entry.workflow || workflowForEntry(entry) === 'enhancement')) {
      return workflowLabel(workflowForEntry(entry), task, translate);
    }
    return translate(`task.${task}`, {}, taskLabels[task] || task);
  }

  function localizedParameterText(
    spec: ParamSpec,
    field: 'label' | 'info' | 'placeholder',
    translate = tr
  ) {
    const fallback = field === 'label'
      ? (spec.label_en || spec.label || spec.name.replace(/_/g, ' '))
      : field === 'info'
        ? (spec.info_en || spec.info || '')
        : (spec.placeholder_en || spec.placeholder || '');
    return translate(`param.${selected?.family}.${spec.name}.${field}`, {}, fallback);
  }

  function localizedModelHint(entry: typeof selected, translate = tr) {
    const fallback = entry?.input_hint_en || entry?.input_hint || '';
    return translate(`model.${entry?.family}.hint`, {}, fallback);
  }

  // MiniMax-H3 accepts frame counts with the 17n+3 temporal alignment used by
  // its joint audio/video DiT. Keep the user-facing duration and expert frame
  // control synchronized so the duration setting actually changes output length.
  function miniMaxFramesForDuration(seconds: number) {
    const target = Math.max(1, Number.isFinite(seconds) ? seconds : 1) * 24;
    return Math.max(5, Math.round((target - 3) / 17) * 17 + 3);
  }

  function setDuration(value: number) {
    const minimum = selected?.family === 'magenta_realtime_3' ? 0.04 : selected?.family === 'moss_soundeffect' ? 0.1 : selected?.family === 'ace_music' ? 0.08 : selected?.family === 'ace_step' ? -1 : 1;
    duration = Math.max(minimum, Number.isFinite(value) ? value : minimum);
    if (selected?.family === 'ace_music') duration = Math.min(600, duration);
    if (selected?.family === 'minimax_h3') {
      advancedValues = { ...advancedValues, num_frames: miniMaxFramesForDuration(duration) };
    }
  }

  function setParameterValue(spec: ParamSpec, value: unknown) {
    advancedValues = { ...advancedValues, [spec.name]: value };
    const key = spec.session_option || spec.name;
    if (!directModelPath && spec.scope === 'session' && selected?.install_packages?.some((choice) =>
      packageSizes[choice.id]?.load_target?.session_options[key] !== undefined)) {
      editedPackageOptions = new Set([...editedPackageOptions, key]);
    }
    if ((selected?.family === 'ace_step' || spec.group === 'lora') && spec.name === 'lora' && value === '') {
      importedSessionOptions = { ...importedSessionOptions };
      delete importedSessionOptions[spec.session_option || `${selected.family}.lora`];
      if (spec.group === 'lora') delete importedSessionOptions[`${selected.family}.lora_scale`];
    }
    if (selected?.family === 'minimax_h3' && spec.name === 'num_frames') {
      const frames = Number(value);
      if (Number.isFinite(frames) && frames > 0) duration = frames / 24;
    }
  }

  function ensureYue2DefaultLyrics(entry = selected) {
    if (entry?.family !== 'yue2' || lyrics.trim()) return;
    lyrics = entry.default_text || '';
  }

  function requestText() {
    return text.trim() ? text : (selected.default_text || '');
  }

  const workflowTabs = [
    { id: 'tts', label: 'Text to speech', filterLabel: 'TTS', tasks: ['tts', 'clon'] },
    { id: 'asr', label: 'ASR / Transcription', filterLabel: 'ASR', tasks: ['asr'] },
    { id: 'music', label: 'Music / video generation', filterLabel: 'Music / video generation', tasks: ['gen'] },
    { id: 'conversion', label: 'Voice Conversion / S2S', filterLabel: 'Voice Conversion / S2S', tasks: ['vc', 'svc', 's2s'] },
    { id: 'enhancement', label: 'Enhancement / denoising', filterLabel: 'Enhancement / denoising', tasks: ['s2s'] },
    { id: 'separation', label: 'Source separation', filterLabel: 'Separation', tasks: ['sep', 's2s'] },
    { id: 'analysis', label: 'Audio analysis', filterLabel: 'Analysis', tasks: ['vad', 'diar', 'align', 'spk', 'midi', 'asr', 'turn', 'wake', 'cls'] },
    { id: 'design', label: 'Voice design', filterLabel: 'Voice design', tasks: ['vdes'] }
  ] as const;

  type WorkflowId = typeof workflowTabs[number]['id'];

  // Include cloning, singing conversion and speech-to-speech before the first auto-save.
  const audioExportTasks = new Set<string>(workflowTabs
    .filter(tab => tab.id !== 'asr' && tab.id !== 'analysis')
    .flatMap(tab => [...tab.tasks]));
  audioExportTasks.add('enh');

  interface ModelGroup {
    family: string;
    label: string;
    entries: CatalogEntry[];
  }

  const familyLabels: Record<string, string> = {
    fish_drama3: 'Fish Audio Drama 3',
    kugelaudio: 'KugelAudio', crisperwhisper: 'CrisperWhisper', index_echo: 'Index-Echo S2TT',
    audio_flamingo: 'Audio Flamingo', owsm: 'OWSM', owsm_ctc: 'OWSM-CTC',
    reuse: 'RE-USE', realtime_reuse: 'Real-time RE-USE', voice_isolator: 'Inworld Voice Isolator',
    haas_asr: 'Haas Japanese ASR', fluid_speech: 'Fluid Speech Pro', lfm_d1_omni: 'd1-Omni audio decisions',
    nemotron_transcribe: 'Nemotron 3.5 Transcribe', phonon2_asr: 'Phonon-2 ASR',
    voxmel_tts: 'VoxMel', tiny_voca: 'tiny-voca', soulx_singer: 'SoulX-Singer', rosvot: 'ROSVOT',
    beat_this: 'Beat This!',
    ditto: 'DITTO', talkinghead: 'TalkingHead', kale_tts: 'Kale-TTS',
    kitten_tts: 'KittenTTS', gradium_phonon: 'Gradium Phonon', pocket_tts: 'PocketTTS',
    m5_tts: 'M5-TTS', pocket_tts_small: 'PocketTTS Small', underdog_bark3: 'Underdog Bark 3',
    magenta_realtime_2: 'Magenta RealTime 2', soulx_flashhead: 'SoulX-FlashHead', sidon: 'Sidon', smart_turn: 'Smart Turn',
    gigaam_asr: 'GigaAM ASR',
    ced: 'CED',
    firered_vad: 'FireRed VAD',
    samsone: 'SAMSONE',
    sam_audio: 'SAM Audio',
    builtin_audio_utils: 'Audio utilities',
    qwen3_tts: 'Qwen3-TTS',
    irodori_tts: 'Irodori-TTS',
    chatterbox: 'Chatterbox',
    stable_audio: 'Stable Audio 3',
    qwen3_asr: 'Qwen3-ASR',
    vevo2: 'Vevo2',
    seed_vc: 'Seed-VC',
    breeze_tts: 'BreezeTTS 2',
    cosyvoice3: 'CosyVoice3',
    magpie_tts: 'MagpieTTS',
    meanvc2: 'MeanVC2',
    niagara_asr: 'Niagara ASR',
    canary_asr: 'Canary 180M Flash',
    cohere_asr: 'Cohere Transcribe',
    cohere_asr2: 'Cohere Transcribe 2.0',
    moss_transcribe_diarize: 'MOSS-Transcribe-Diarize',
    apollo: 'Apollo',
    universr: 'UniverSR',
    pulsevad: 'PulseVAD',
    nemotron_3_diar: 'Nemotron 3 Diarization',
    lfm2_audio: 'LFM2.5-Audio',
    lfm3_audio: 'LFM3-Audio',
    personaplex: 'PersonaPlex'
  };

  const asrTokenDefaults: Record<string, number> = {
    canary_asr: 0, cohere_asr: 256, cohere_asr2: 512, moss_transcribe_diarize: 5120
  };
  const asrLanguages: Record<string, string[]> = {
    tiny_voca: ['en'],
    m5_tts: ['zh', 'yue', 'zh-Sichuan', 'en', 'de', 'fr', 'ja', 'ko'],
    canary_asr: ['en', 'de', 'es', 'fr'],
    cohere_asr2: ['auto', 'en', 'fr', 'de', 'es', 'it', 'pt', 'nl', 'pl', 'el', 'ar', 'ja', 'zh', 'vi', 'ko'],
    cohere_asr: ['en', 'fr', 'de', 'es', 'it', 'pt', 'nl', 'pl', 'el', 'ar', 'ja', 'zh', 'vi', 'ko'],
    // Confucius4-R2T2 takes canonical language names (the engine normalizes
    // case); 'Auto' leaves language detection on.
    confucius4_r2t2: ['Auto', 'Chinese', 'English', 'Cantonese', 'Japanese', 'Korean', 'Arabic', 'German', 'French', 'Spanish', 'Portuguese', 'Indonesian', 'Italian', 'Russian', 'Thai', 'Vietnamese', 'Turkish', 'Hindi', 'Malay', 'Dutch', 'Swedish', 'Danish', 'Finnish', 'Polish', 'Czech', 'Filipino', 'Persian', 'Greek', 'Romanian', 'Hungarian', 'Macedonian']
  };

  function pathVariantLabel(path: string) {
    const normalized = path.replace(/\\/g, '/');
    const filename = normalized.split('/').filter(Boolean).pop() || '';
    const match = filename.match(/(?:^|[-_])(\d+(?:\.\d+)?[bm])(?:[-_]|$)/i);
    return match ? match[1].toUpperCase() : '';
  }

  function catalogPathMatches(expectedPath: string, actualPath: string) {
    const actual = comparablePath(actualPath);
    const expected = comparablePath(resolveCatalogPath(expectedPath));
    if (actual === expected) return true;
    const relative = comparablePath(expectedPath).replace(/^models\//, '');
    return actual === relative || actual.endsWith(`/${relative}`);
  }

  function catalogEntryMatchesLoadedModel(entry: CatalogEntry, model: LoadedModel) {
    if (entry.family !== model.family || entry.task !== model.task) return false;
    if (catalogPathMatches(entry.path, model.path)) return true;
    return Boolean((entry.install_packages || []).some((choice) =>
      catalogPathMatches(choice.path, model.path)));
  }

  function loadedCatalogEntry(model: LoadedModel) {
    const exact = catalog.find((entry) => entry.id === model.id);
    if (exact && catalogEntryMatchesLoadedModel(exact, model)) return exact;
    return catalog.find((entry) => catalogEntryMatchesLoadedModel(entry, model));
  }

  function inferredLoadedModelName(model: LoadedModel, base?: CatalogEntry) {
    const variant = pathVariantLabel(model.path);
    const familyName = familyLabels[model.family] || base?.display_name || model.family;
    return variant && !familyName.toLowerCase().includes(variant.toLowerCase())
      ? `${familyName} ${variant}`
      : familyName;
  }

  function loadedModelName(model: LoadedModel) {
    return loadedCatalogEntry(model)?.display_name || inferredLoadedModelName(model);
  }

  function compareModelNames(left: string, right: string) {
    return left.localeCompare(right, 'en', { sensitivity: 'base', numeric: true });
  }

  // With UI management only the server config's models under ids the catalog
  // lacks are added; a catalog id stays the catalog's entry, and a WebUI load of
  // it keeps what the server config sets for it.
  function configuredCatalogEntries(outsideCatalog = false) {
    const models = outsideCatalog
      ? loadedModels.filter((model) => model.configured && !catalog.some((entry) => entry.id === model.id))
      : loadedModels;
    return models.map((model) => {
      const exact = loadedCatalogEntry(model);
      const variant = configuredModelVariants.find((rule) =>
        rule.family === model.family && (!rule.path || rule.path.test(model.path)));
      const familyMatch = catalog.find((entry) =>
        entry.family === model.family && entry.task === model.task &&
        (!variant || variant.entryIds.includes(entry.id)));
      const base = exact || familyMatch;
      // Beside the catalog, the id tells the entry apart from the catalog's.
      const named = (name: string | undefined) => name && outsideCatalog ? `${name} (${model.id})` : name;
      return {
        ...(base || {
          id: model.id,
          display_name: model.id,
          family: model.family,
          path: model.path,
          task: model.task,
          mode: model.mode
        }),
        id: model.id,
        display_name: named(exact ? exact.display_name : inferredLoadedModelName(model, base)),
        display_name_en: named(exact ? exact.display_name_en : base?.display_name_en),
        family: model.family,
        path: model.path,
        task: model.task,
        mode: model.mode,
        install_packages: [],
        configured: true
      } as CatalogEntry;
    });
  }

  // A configured entry is used as the server config sets it: it loads on its
  // first request and is never reloaded from the catalog. Without UI management
  // every entry is one.
  function isConfiguredEntry(entry: CatalogEntry | undefined) {
    if (!server || !entry) return false;
    return !server.ui_management || entry.configured === true;
  }

  function groupCatalog(entries: CatalogEntry[]): ModelGroup[] {
    return Array.from(
      entries.reduce((groups, entry) => {
        const existing = groups.get(entry.family) || [];
        existing.push(entry);
        groups.set(entry.family, existing);
        return groups;
      }, new Map<string, CatalogEntry[]>())
    ).map(([family, entries]) => ({
      family,
      entries: [...entries].sort((left, right) => compareModelNames(left.display_name, right.display_name)),
      label: entries.length > 1 ? (familyLabels[family] || entries[0].display_name) : entries[0].display_name
    })).sort((left, right) => compareModelNames(left.label, right.label));
  }

  let activeWorkflow: WorkflowId = 'tts';
  let workflowSelections: Partial<Record<WorkflowId, string>> = {};
  let activeCatalog: CatalogEntry[] = catalog;
  let modelGroups: ModelGroup[] = groupCatalog(catalog);

  class StatusWarning extends Error {}

  $: activeCatalog = server && !server.ui_management
    ? configuredCatalogEntries()
    : [...catalog.map(entry => ({ ...entry,
        install_packages: entry.install_packages?.map(choice => withPackageLoadTarget(choice, packageSizes[choice.id]))
      })), ...configuredCatalogEntries(true)];
  $: modelGroups = groupCatalog(activeCatalog);
  $: selected = activeCatalog.find((entry) => entry.id === selectedId) || activeCatalog[0] || catalog[0];
  $: selectedLoadChoice = selected?.install_packages?.find(choice => choice.id === selectedPackageIds[selected.id]) ||
    selected?.install_packages?.[0];
  $: activePack = selected?.family === 'tinyasr' ? tinyAsrPack(modelPath) : '';
  $: languageChoices = activePack ? activePack.split('-') : selected?.languages ?? asrLanguages[selected?.family];
  $: if (activePack && !languageChoices.includes(language)) language = languageChoices[0];
  $: packageLoadReady = directModelPath || isConfiguredEntry(selected) || !selectedLoadChoice || Boolean(selectedLoadChoice.load_target);
  $: activeWorkflowSpec = workflowTabs.find((workflow) => workflow.id === activeWorkflow) || workflowTabs[0];
  $: workflowModels = activeCatalog
    .filter((entry) => workflowForEntry(entry) === activeWorkflow)
    .sort((left, right) => compareModelNames(left.display_name, right.display_name));
  $: selectedResident = selectedId
    ? loadedModels.find((model) => model.id === selectedId && model.loaded)
    : undefined;
  $: selectedSessionDrift = (() => {
    void advancedValues;
    void editedPackageOptions;
    void importedSessionOptions;
    void paramSpecs;
    void packageSizes;
    void selectedPackageIds;
    void modelPath;
    void directModelPath;
    if (!selectedResident || !selected) return false;
    if (settingsReloadRequired) return true;
    return !modelMatchesSelectedPackage(selectedResident, selected);
  })();
  $: isLoaded = Boolean(selectedResident &&
    (isConfiguredEntry(selected) || !selectedSessionDrift));
  $: modelStudioPanelConfig = modelStudioPanelFor(selected?.family, selected?.task, modelPath);
  $: modelStudioPanel = modelStudioPanelConfig?.component;
  $: loraParamSpecs = paramSpecs.filter((spec) => spec.group === 'lora');
  $: genericParamSpecs = paramSpecs.filter((spec) => spec.group !== 'lora' &&
    !(selected?.family === 'ace_step' && ['lora', 'lora_scale'].includes(spec.name)));
  $: replacesGenericControls = (modelStudioPanelConfig?.replacesGenericControls || noGenericControlReplacements) as GenericControlReplacements;
  $: usesYue2Request = modelStudioPanelConfig?.requestMode === 'yue2';
  $: usesPanelRequest = modelStudioPanelConfig?.requestMode === 'panel';
  $: modelPanelUploading = modelStudioPanelConfig?.blocksRunWhileUploading === true && loraUploading;
  $: isFireRedAudioEdit = selected?.id === 'firered-audio-semantic-edit' ||
    selected?.id === 'firered-audio-acoustic-edit';
  $: allowsAutoDuration = selected?.family === 'ace_step';
  $: supportsTextOnlyTts = (
    selected?.family === 'longcat_audiodit2' || selected?.family === 'm5_tts' || selected?.family === 'voxmel_tts' || selected?.family === 'breeze_tts' ||
    selected?.family === 'chatterbox_turbo' || selected?.family === 'maya1' || selected?.family === 'kugelaudio' || selected?.family === 'voxtral_tts' ||
    (selected?.family === 'lfm2_audio' && !selected?.builtin_voices?.length)
  ) && selected?.task === 'tts';
  $: needsSource = ['asr', 'vc', 'svc', 's2s', 'sep', 'vad', 'diar', 'align', 'spk', 'midi', 'turn', 'wake', 'cls'].includes(selected?.task) ||
    isFireRedAudioEdit || selected?.family === 'liveavatar' || selected?.family === 'latentsync' || selected?.family === 'soulx_flashhead' || selected?.family === 'ditto' || selected?.family === 'talkinghead' ||
    (['auk', 'mulacover'].includes(selected?.family) && selected?.task === 'gen');
  $: acceptsSource = needsSource || (selected?.task === 'gen' && !['moss_soundeffect', 'ace_music'].includes(selected.family) && !replacesGenericControls.genSource);
  $: acceptsVideo = selected?.request_options?.includes('video') === true;
  $: needsVoice = (['clon', 'vc', 'svc'].includes(selected?.task) && selected?.family !== 'rvc') ||
    (selected?.task === 's2s' && ['personaplex', 'haru'].includes(selected?.family)) ||
    (selected?.task === 'tts' && !['supertonic'].includes(selected?.family) && !supportsTextOnlyTts);
  $: usesVibeVoiceSpeakerFiles = selected?.family === 'vibevoice' || selected?.family === 'moss_ttsd';
  $: usesBuiltInVoiceSelector = Boolean(selected?.builtin_voices?.length);
  $: isQwenBase = selected?.task === 'tts' && selected?.family === 'qwen3_tts' &&
    !selected?.id.includes('custom');
  $: allowsQuickStartVoice = ['tts', 'clon'].includes(selected?.task) &&
    !(selected.family === 'neutts_mini' && selected.task === 'clon') && !['auk', 'maya1', 'moss_ttsd', 'voxtral_tts'].includes(selected?.family);
  $: referenceVoiceRequired = !(allowsQuickStartVoice && quickStartVoice) && (
    (['clon', 'vc', 'svc'].includes(selected?.task) && selected?.family !== 'rvc') || isQwenBase);
  $: lyricsRequired = requiresRequestOption(selected, 'lyrics');
  $: referenceTextRequired = (requiresRequestOption(selected, 'reference_text') &&
    !(allowsQuickStartVoice && quickStartVoice)) ||
    (Boolean(voiceFile) && isQwenBase) ||
    (selected?.family === 'neutts_mini' && (selected.task === 'clon' || Boolean(voiceFile))) ||
    (['m5_tts', 'voxmel_tts', 'reverb', 'longcat_audiodit2'].includes(selected?.family) && selected?.task === 'clon');
  // A model with built-in voices also lists the server's voices (presets), but
  // not the embedded demo wavs, which such a model cannot clone.
  $: quickStartVoices = usesBuiltInVoiceSelector
    ? Array.from(new Set([
        ...configuredVoices.filter((voice) => !(voice in demoVoiceSources)),
        ...(selected?.builtin_voices || [])
      ]))
    : configuredVoices;
  // The list holds server voices in both modes. Names without a library wav
  // (presets, embeddings) have no preview; MediaPreview hides it then.
  $: quickStartVoicePreview = quickStartVoice && server && !usesBuiltInVoiceSelector
    ? voicePreviewUrl(demoVoiceSources[quickStartVoice] || quickStartVoice)
    : '';
  // With UI management the list is the embedded demos only while the server
  // has no voice_dir of its own.
  $: quickStartVoicesAreDemos = usesBuiltInVoiceSelector ||
    quickStartVoices.every((voice) => voice in demoVoiceSources);
  // LFM2.5-Audio and LFM3-Audio S2S text would replace the chat system prompt
  // the checkpoints were trained with, so it gets no text box, and text kept
  // from another model is not sent.
  $: usesFixedChatPrompt = ['lfm2_audio', 'lfm3_audio', 'haru'].includes(selected?.family) && selected?.task === 's2s';
  $: showsText = ['tts', 'clon', 'gen', 's2s', 'align', 'vdes'].includes(selected?.task) &&
    !['apollo', 'overtone', 'universr', 'builtin_audio_utils', 'reuse', 'realtime_reuse', 'voice_isolator', 'sidon'].includes(selected?.family) &&
    !usesFixedChatPrompt && !replacesGenericControls.text;
  $: supportsLiveAsr = selected?.task === 'asr' &&
    ['voxtral_realtime', 'nemotron_asr', 'higgs_audio_stt', 'sense_asr', 'vibevoice_asr_streaming', 'confucius4_r2t2'].includes(selected?.family);
  $: modelInventoryLoading = server === null ||
    (Boolean(server.ui_management) && Object.keys(packageSizes).length === 0 && packageSizeState !== 'failed');
  $: selectableModelIds = new Set(activeCatalog.filter((entry) => {
    if (isConfiguredEntry(entry)) return true;
    if (loadedModels.some((model) => model.id === entry.id && model.loaded)) return true;
    if (entry.id === selectedId && installed === true) return true;
    const choices = entry.install_packages || [];
    if (!choices.length || choices.some((choice) => packageSizes[choice.id] === undefined)) return true;
    return choices.some((choice) => packageSizes[choice.id]?.installed);
  }).map((entry) => entry.id));

  function log(message: string) {
    const line = `${new Date().toLocaleTimeString()}  ${message}`;
    logs = [line, ...logs].slice(0, 200);
  }

  function formatBytes(bytes: number) {
    if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
    const units = ['B', 'KB', 'MB', 'GB', 'TB'];
    const index = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
    return `${(bytes / 1024 ** index).toFixed(index < 2 ? 0 : 1)} ${units[index]}`;
  }

  function resolveCatalogPath(path: string) {
    if (!modelsFolder) return path;
    const normalized = path.replace(/\\/g, '/');
    if (normalized === 'models') return modelsFolder;
    if (!normalized.startsWith('models/')) return path;
    const relative = normalized.slice('models/'.length);
    const separator = modelsFolder.includes('\\') ? '\\' : '/';
    return `${modelsFolder.replace(/[\\/]+$/, '')}${separator}${relative.replace(/\//g, separator)}`;
  }

  function selectedPackageChoice(entry: CatalogEntry) {
    const choices = entry.install_packages || [];
    const choice = choices.find((choice) => choice.id === selectedPackageIds[entry.id]) || choices[0];
    return choice ? withPackageLoadTarget(choice, packageSizes[choice.id]) : undefined;
  }

  function packageIsSelected(entry: CatalogEntry, choice: InstallPackageChoice) {
    return selectedPackageChoice(entry)?.id === choice.id;
  }

  function selectedModelPath(entry: CatalogEntry) {
    if (isConfiguredEntry(entry)) return entry.path;
    return resolveCatalogPath(selectedPackageChoice(entry)?.path || entry.path);
  }

  function comparablePath(path: string) {
    return path.replace(/\\/g, '/').replace(/\/$/, '').toLowerCase();
  }

  function packagePathMatches(choice: InstallPackageChoice, path: string) {
    return catalogPathMatches(choice.path, path);
  }

  async function packageTargetFor(entry: CatalogEntry): Promise<PackageLoadTarget | undefined> {
    if (isConfiguredEntry(entry) || (entry.id === selectedId && directModelPath) || !entry.install_packages?.length) return undefined;
    const choice = selectedPackageChoice(entry)!;
    if (!choice.load_target && !choice.load_target_error) await refreshPackageSizes();
    return requirePackageLoadTarget(selectedPackageChoice(entry)!);
  }

  function mergedLoadOptions(entry: CatalogEntry) {
    return { ...(entry.id === selectedId && directModelPath ? {} : selectedPackageChoice(entry)?.load_options), ...entry.load_options,
      ...(entry.id === selectedId ? importedLoadOptions : {}) };
  }

  function mergedSessionOptions(entry: CatalogEntry, packageChoice = selectedPackageChoice(entry)) {
    if (entry.id === selectedId && directModelPath) packageChoice = undefined;
    const sessionParams = entry.id === selectedId ? sessionParameterOptions(packageChoice?.session_options) : {};
    return { ...(entry.session_options || {}), ...(packageChoice?.session_options || {}),
      ...(entry.id === selectedId ? importedSessionOptions : {}), ...sessionParams };
  }

  function packageSessionOptionsMatch(
    entry: CatalogEntry,
    choice: InstallPackageChoice | undefined,
    model: LoadedModel
  ) {
    const resolvedChoice = choice ? withPackageLoadTarget(choice, packageSizes[choice.id]) : undefined;
    const expected = mergedSessionOptions(entry, resolvedChoice);
    const packageKeys = (entry.id === selectedId && directModelPath ? [] : entry.install_packages || [])
      .flatMap((candidate) => Object.keys(packageSizes[candidate.id]?.load_target?.session_options || {}));
    const specs = entry.id === selectedId ? paramSpecs : [];
    return sessionOptionsMatch(model.session_options, expected, specs, packageKeys);
  }

  function modelMatchesPackage(entry: CatalogEntry, model: LoadedModel, choice: InstallPackageChoice) {
    if (entry.id === selectedId && directModelPath) return false;
    choice = withPackageLoadTarget(choice, packageSizes[choice.id]);
    return packagePathMatches(choice, model.path) && packageSessionOptionsMatch(entry, choice, model);
  }

  function modelMatchesSelectedPackage(model: LoadedModel, entry: CatalogEntry | undefined) {
    if (!entry) return catalogPathMatches(modelPath, model.path);
    const choice = selectedPackageChoice(entry);
    return catalogPathMatches(modelPath, model.path) &&
      packageSessionOptionsMatch(entry, choice, model);
  }

  function residentModel(entry: CatalogEntry, models = loadedModels) {
    return models.find((model) => model.id === entry.id && model.loaded);
  }

  function packageIsResident(entry: CatalogEntry, choice: InstallPackageChoice, models = loadedModels) {
    const resident = residentModel(entry, models);
    return Boolean(resident && modelMatchesPackage(entry, resident, choice));
  }

  function packageIsAvailable(
    entry: CatalogEntry,
    choice: InstallPackageChoice,
    models = loadedModels,
    sizes = packageSizes
  ) {
    return packageIsResident(entry, choice, models) ||
      (sizes[choice.id]?.installed === true && Boolean(sizes[choice.id]?.load_target));
  }

  $: studioPackageSlots = resolveStudioPackageSlots.bind(null, loadedModels, packageSizes, selectedPackageIds);

  function resolveStudioPackageSlots(
    models: LoadedModel[],
    sizes: Record<string, ModelPackageSize>,
    selections: Record<string, string>,
    entry: CatalogEntry
  ) {
    const choices = entry.install_packages || [];
    if (entry.family === 'ace_step' || entry.family === 'minimax_music3' ||
        exposeAllStudioPackageFamilies.has(entry.family)) {
      return choices.map((choice) => ({ key: choice.id, label: choice.label, choice }));
    }
    const pickChoice = (precisions: string[]) => {
      const candidates = choices.filter((choice) => choice.format === 'gguf' && precisions.includes(choice.precision));
      const available = (choice: InstallPackageChoice) => packageIsAvailable(entry, choice, models, sizes);
      return candidates.find((choice) => packageIsResident(entry, choice, models)) ??
        candidates.find((choice) => choice.id === selections[entry.id] && available(choice)) ??
        candidates.find(available) ?? candidates[0];
    };
    const q8 = pickChoice(['q8', 'q8_0']);
    const fp16 = pickChoice(['f16', 'fp16', 'bf16']);
    if (!q8 && !fp16) {
      return choices.map((choice) => ({ key: choice.id, label: choice.label, choice }));
    }
    return [
      {
        key: 'q8',
        label: q8?.label || 'GGUF Q8',
        choice: q8
      },
      {
        key: 'fp16',
        label: fp16?.label || 'GGUF FP16',
        choice: fp16
      },
    ];
  }

  function resolveRequestSeed(value: number) {
    if (!Number.isInteger(value) || value < -1 || value > 0xffffffff) {
      throw new Error('Seed must be -1 or an unsigned 32-bit integer (0 to 4294967295).');
    }
    if (value >= 0) return value;
    const random = new Uint32Array(1);
    globalThis.crypto.getRandomValues(random);
    return random[0];
  }

  function chunkSeed(base: number, index: number) {
    return (base + index) % 0x100000000;
  }

  function fileStem(name: string) {
    return name.replace(/\.[^.]+$/, '').trim().toLowerCase();
  }

  function chooseVoiceReference(file: File | null) {
    const changed = Boolean(file && (quickStartVoice || savedVoiceId ||
      (voiceFile && voiceFile.name !== file.name)));
    if (file) {
      quickStartVoice = '';
      savedVoiceId = '';
    }
    voiceFile = file;
    if (changed) {
      referenceTextFile = null;
      referenceText = '';
      if (referenceTextInput) referenceTextInput.value = '';
      status = 'Reference voice changed. Choose or enter its matching transcript.';
      warningStatus = status;
    }
  }

  function clearVoiceReference() {
    quickStartVoice = '';
    savedVoiceId = '';
    voiceFile = null;
    referenceTextFile = null;
    referenceText = '';
    if (voiceInput) voiceInput.value = '';
    if (referenceTextInput) referenceTextInput.value = '';
  }

  function clearSourceFile() {
    sourceFile = null;
    if (sourceInput) sourceInput.value = '';
  }

  function clearVideoFile() {
    videoFile = null;
    if (videoInput) videoInput.value = '';
  }

  function chooseVibeVoiceSpeaker(index: number, file: File | null) {
    vibeVoiceSpeakerFiles = vibeVoiceSpeakerFiles.map((current, currentIndex) =>
      currentIndex === index ? file : current);
  }

  function clearVibeVoiceSpeaker(index: number) {
    chooseVibeVoiceSpeaker(index, null);
    if (vibeVoiceSpeakerInputs[index]) vibeVoiceSpeakerInputs[index].value = '';
  }

  function chooseQuickStartVoice(voice: string) {
    quickStartVoice = voice;
    if (!voice) return;
    savedVoiceId = '';
    voiceFile = null;
    referenceTextFile = null;
    referenceText = '';
    if (voiceInput) voiceInput.value = '';
    if (referenceTextInput) referenceTextInput.value = '';
  }

  async function chooseReferenceText(file: File | null) {
    referenceTextFile = file;
    if (!file) return;
    try {
      const transcript = (await file.text()).replace(/^\uFEFF/, '').trim();
      if (!transcript) throw new Error('The selected reference text file is empty.');
      referenceText = transcript;
      const matchesVoice = !voiceFile || fileStem(file.name) === fileStem(voiceFile.name);
      status = matchesVoice
        ? `Loaded reference transcript from ${file.name}.`
        : `Loaded ${file.name}. Its name does not match ${voiceFile?.name}; verify that it is the correct transcript.`;
      warningStatus = matchesVoice ? '' : status;
    } catch (error) {
      referenceTextFile = null;
      referenceText = '';
      if (referenceTextInput) referenceTextInput.value = '';
      status = error instanceof Error ? error.message : String(error);
      warningStatus = '';
    }
  }

  function installPercent(job: ModelInstallJob) {
    if (job.state === 'complete' || job.state === 'cleaned') return 100;
    if (job.progress_percent >= 0) return Math.min(100, Math.max(0, job.progress_percent));
    return 0;
  }

  function installProgressLabel(job: ModelInstallJob) {
    if (job.state === 'failed') {
      return job.downloaded_bytes > 0 && job.total_bytes > 0
        ? `Download failed · ${formatBytes(job.downloaded_bytes)} / ${formatBytes(job.total_bytes)}`
        : 'Download failed';
    }
    if (job.state === 'cancelled') {
      return job.downloaded_bytes > 0 && job.total_bytes > 0
        ? `Download stopped · ${formatBytes(job.downloaded_bytes)} / ${formatBytes(job.total_bytes)}`
        : 'Download stopped';
    }
    if (job.state === 'cleaned') return 'Partial files cleaned';
    if (job.state === 'complete') return '100% · complete';
    const percent = installPercent(job);
    if (job.total_bytes > 0) {
      return `${percent}% · ${formatBytes(job.downloaded_bytes)} / ${formatBytes(job.total_bytes)}`;
    }
    if (job.downloaded_bytes > 0) return `${formatBytes(job.downloaded_bytes)} downloaded`;
    return job.state === 'queued' ? '0% · queued' : 'Connecting and checking package files…';
  }

  function entryInstallJobs(entry: CatalogEntry, jobs: Record<string, ModelInstallJob>) {
    return (entry.install_packages || [])
      .map((choice) => jobs[choice.id])
      .filter((job): job is ModelInstallJob => job !== undefined);
  }



  function displayInstallJob(entry: CatalogEntry, installState: Record<string, ModelInstallJob>) {
    const jobs = entryInstallJobs(entry, installState);
    return jobs.find((job) => job.state === 'running' || job.state === 'queued' || job.state === 'cancelling') ||
      [...jobs].sort((left, right) => right.finished_at_ms - left.finished_at_ms)[0];
  }

  function entryInstallBusy(entry: CatalogEntry, installState: Record<string, ModelInstallJob>) {
    return entryInstallJobs(entry, installState).some((job) =>
      job.state === 'running' || job.state === 'queued' || job.state === 'cancelling');
  }


  function supportsMaxTokens(entry: CatalogEntry) {
    if (entry.family === 'ming3_audio' && ['tts', 'clon'].includes(entry.task)) return false;
    if (entry.family === 'cohere_asr2' && entry.task === 'align') return false;
    if (entry.request_options !== undefined) return entry.request_options.includes('max_tokens');
    return ['tts', 'clon', 'gen', 's2s', 'vdes'].includes(entry.task);
  }

  function supportsRequestOption(entry: CatalogEntry, option: string) {
    // Specs that publish request metadata are authoritative. Older specs
    // without that metadata keep the legacy UI behavior until migrated.
    return entry.request_options === undefined || entry.request_options.includes(option);
  }

  function requiresRequestOption(entry: CatalogEntry, option: string) {
    return entry.required_request_options?.includes(option) === true;
  }

  function packageVersionLabel(size: ModelPackageSize | undefined, translate = tr) {
    if (!size?.installed) return '';
    if (size.version_state === 'up_to_date') return translate('models.upToDate');
    if (size.version_state === 'update_available') return translate('models.updateAvailable');
    return translate('models.versionUnknown');
  }

  function entrySelectable(entry: CatalogEntry) {
    return selectableModelIds.has(entry.id);
  }

  function workflowForEntry(entry: CatalogEntry): WorkflowId {
    if (entry.workflow) return entry.workflow as WorkflowId;
    if (['apollo', 'universr', 'audiosr'].includes(entry.family)) return 'enhancement';
    return (workflowTabs.find((workflow) => workflow.tasks.some((candidate) => candidate === entry.task))?.id || 'tts') as WorkflowId;
  }

  function installButtonLabel(
    choice: InstallPackageChoice,
    job: ModelInstallJob | undefined,
    translate = tr
  ) {
    if (job?.state === 'running') return `${choice.label}…`;
    if (job?.state === 'queued') return `${choice.label} ${translate('models.queued')}`;
    if (job?.state === 'cancelling') return `${choice.label} ${translate('models.stopping')}`;
    return choice.label;
  }

  function packageSizeLabel(
    size: ModelPackageSize | undefined,
    sizeState: 'idle' | 'running' | 'complete' | 'failed',
    selected: boolean,
    translate = tr
  ) {
    const bytes = size?.size_bytes !== null && size?.size_bytes !== undefined
      ? formatBytes(size.size_bytes)
      : '';
    if (size?.installed) {
      const version = packageVersionLabel(size, translate);
      return `${selected ? translate('models.selected') : translate('models.downloaded')}${version ? ` · ${version}` : ''}${bytes ? ` · ${bytes}` : ''}`;
    }
    if (bytes) return bytes;
    if (size?.state === 'pending') return translate('models.checkingSize');
    if (size?.state === 'gated') return translate('models.hfAccess');
    if (size?.state === 'error' || size?.state === 'unknown') return translate('models.sizeUnavailable');
    return sizeState === 'running' ? translate('models.checkingSize') : '';
  }

  function localizedStatus(value: string, translate = tr) {
    return value === 'Ready' ? translate('status.ready') : value;
  }

  async function refreshPackageSizes(): Promise<void> {
    if (!server?.ui_management) return;
    if (packageSizeRefreshPromise) return packageSizeRefreshPromise;
    packageSizeRefreshPromise = (async () => {
      try {
        const response = await modelPackageSizes();
        packageSizeState = response.state;
        if (response.data.length) {
          packageSizes = Object.fromEntries(response.data.map((size) => [size.id, size]));
          if (response.state === 'running' || response.state === 'complete') {
            reconcileSelectedPackageChoices(packageSizes);
          }
          if (selectedId && !directModelPath && !isConfiguredEntry(selected) && selected.install_packages?.length) {
            modelPath = selectedModelPath(selected);
            syncPackageSessionControls();
          }
        }
        const inventoryPending = response.state === 'idle' || response.state === 'running' || response.data.length === 0;
        if (inventoryPending && packageSizePoll === null) {
          packageSizePoll = window.setInterval(refreshPackageSizes, 1000);
        } else if (!inventoryPending && packageSizePoll !== null) {
          window.clearInterval(packageSizePoll);
          packageSizePoll = null;
        }
      } catch (error) {
        packageSizeState = 'failed';
        log(`Package sizes unavailable: ${error instanceof Error ? error.message : error}`);
      } finally {
        packageSizeRefreshPromise = null;
      }
    })();
    return packageSizeRefreshPromise;
  }

  function openModelsPage() {
    modelSearch = '';
    modelTask = '';
    if (tab === 'library' && !library?.canClose()) return;
    if (tab === 'apps' && !appsPage?.canClose()) return;
    if (!server?.ui_management) {
      tab = 'studio';
      status = 'Model management is disabled for this configured server.';
      warningStatus = status;
      errorStatus = '';
      return;
    }
    tab = 'models';
    if (packageSizeState === 'idle') packageSizeState = 'running';
    refreshPackageSizes();
  }

  function rememberPackageChoice(entry: CatalogEntry, choice: InstallPackageChoice) {
    selectedPackageIds = { ...selectedPackageIds, [entry.id]: choice.id };
    localStorage.setItem('audiocpp.ui.packageIds', JSON.stringify(selectedPackageIds));
    if (entry.id === selectedId) {
      directModelPath = false;
      modelPath = selectedModelPath(entry);
      if (entry.family === 'yue2') {
        importedSessionOptions = { ...(selectedPackageChoice(entry)?.session_options || {}) };
        editedPackageOptions = new Set();
      }
      syncPackageSessionControls();
    }
  }

  function reconcileSelectedPackageChoices(sizes = packageSizes) {
    const nextIds = { ...selectedPackageIds };
    let changed = false;

    for (const entry of catalog) {
      const choices = entry.install_packages || [];
      if (!choices.length) continue;
      const current = choices.find((choice) => choice.id === nextIds[entry.id]);
      const currentJob = current ? installJobs[current.id] : undefined;
      const currentBusy = currentJob && ['queued', 'running', 'cancelling'].includes(currentJob.state);
      if (currentBusy || (current && sizes[current.id]?.installed)) continue;

      const replacement = choices.find((choice) => sizes[choice.id]?.installed);
      if (replacement) {
        if (nextIds[entry.id] !== replacement.id) {
          nextIds[entry.id] = replacement.id;
          changed = true;
        }
      } else if (nextIds[entry.id] !== undefined) {
        delete nextIds[entry.id];
        changed = true;
      }
    }

    if (!changed) return false;
    selectedPackageIds = nextIds;
    localStorage.setItem('audiocpp.ui.packageIds', JSON.stringify(selectedPackageIds));
    if (selectedId && !directModelPath) {
      modelPath = selectedModelPath(selected);
      syncPackageSessionControls();
    }
    return true;
  }

  function reconcileResidentPackageChoices(models = loadedModels) {
    const nextIds = { ...selectedPackageIds };
    let changed = false;

    for (const entry of catalog) {
      const resident = residentModel(entry, models);
      if (!resident) continue;
      const current = selectedPackageChoice(entry);
      const choice = current && modelMatchesPackage(entry, resident, current) ? current
        : (entry.install_packages || []).find((candidate) => modelMatchesPackage(entry, resident, candidate));
      if (choice && nextIds[entry.id] !== choice.id) {
        nextIds[entry.id] = choice.id;
        changed = true;
      }
    }

    if (!changed) return false;
    selectedPackageIds = nextIds;
    localStorage.setItem('audiocpp.ui.packageIds', JSON.stringify(selectedPackageIds));
    if (selectedId && !directModelPath) {
      modelPath = selectedModelPath(selected);
      syncPackageSessionControls();
    }
    return true;
  }

  async function unloadRemovedResidentPackages(sizes = packageSizes) {
    const staleEntries = catalog.filter((entry) => {
      const resident = residentModel(entry);
      if (!resident) return false;
      const residentChoice = (entry.install_packages || []).find((choice) =>
        modelMatchesPackage(entry, resident, choice));
      return Boolean(residentChoice && sizes[residentChoice.id]?.installed === false);
    });
    if (!staleEntries.length) return false;

    for (const entry of staleEntries) await unloadModel(entry.id);
    await refresh();
    return true;
  }

  async function openStudioPage() {
    if (tab === 'library' && !library?.canClose()) return;
    if (tab === 'apps' && !appsPage?.canClose()) return;
    tab = 'studio';
    await refreshVoices();
    await refresh();
    if (server?.ui_management) {
      await refreshPackageSizes();
      await unloadRemovedResidentPackages();
      const selectionChanged = reconcileSelectedPackageChoices();
      if (selectionChanged && selectedId) await inspectPath();
    }
  }

  function acceptModelsRoot(root: Awaited<ReturnType<typeof getModelsRoot>>) {
    modelsFolder = root.models_root;
    modelsFolderInput = root.models_root;
    defaultModelsFolder = root.default_models_root;
    modelsFolderIsDefault = root.is_default;
    if (!directModelPath) modelPath = selectedModelPath(selected);
    modelsFolderHistory = [root.models_root, ...modelsFolderHistory, root.default_models_root]
      .filter((path, index, paths) => path && paths.indexOf(path) === index).slice(0, 10);
    localStorage.setItem('audiocpp.ui.modelsFolderHistory', JSON.stringify(modelsFolderHistory));
  }

  function clearModelSelection() {
    selectedId = '';
    quickStartVoice = '';
        configuredVoices = [];
        videoFile = null;
        modelPath = '';
    installed = null;
    paramSpecs = [];
    advancedValues = {};
    advancedJson = '{}';
    localStorage.removeItem('audiocpp.ui.model');
    clearOutput();
  }

  function clearUnavailableModelSelection(ignoreResident = false) {
    if (isConfiguredEntry(selected)) return false;
    if (!selectedId || (!ignoreResident && isLoaded) || installed !== false) return false;
    clearModelSelection();
    return true;
  }

  async function applyModelsFolder(useDefault = false) {
    if (!server?.ui_management || applyingModelsFolder) return;
    applyingModelsFolder = true;
    warningStatus = '';
    errorStatus = '';
    status = useDefault ? 'Restoring the default models folderâ€¦' : 'Changing models folderâ€¦';
    try {
      const root = await setModelsRoot(useDefault ? '' : modelsFolderInput.trim());
      acceptModelsRoot(root);
      installJobs = {};
      packageSizes = {};
      packageSizeState = 'idle';
      refreshedInstallFinishes = {};
      reportedInstallFailures = {};
      dismissedInstallFailures = {};
      if (installPoll !== null) {
        window.clearInterval(installPoll);
        installPoll = null;
      }
      if (packageSizePoll !== null) {
        window.clearInterval(packageSizePoll);
        packageSizePoll = null;
      }
      await refreshPackageSizes();
      await inspectPath();
      const selectionCleared = clearUnavailableModelSelection();
      status = selectionCleared
        ? `Models folder: ${root.models_root}. No installed model is selected.`
        : `Models folder: ${root.models_root}`;
      log(status);
    } catch (error) {
      status = error instanceof Error ? error.message : String(error);
      errorStatus = status;
      log(`Models folder change failed: ${status}`);
    } finally {
      applyingModelsFolder = false;
    }
  }

  async function openFolderBrowser(path = '', target: ParamSpec | null = null) {
    folderBrowserTarget = target;
    folderBrowserOpen = true;
    folderBrowserLoading = true;
    folderBrowserError = '';
    try {
      folderBrowser = await browseDirectories(path || modelsFolderInput.trim() || modelsFolder);
    } catch (error) {
      folderBrowserError = error instanceof Error ? error.message : String(error);
    } finally {
      folderBrowserLoading = false;
    }
  }

  function selectBrowsedFolder() {
    if (!folderBrowser) return;
    if (folderBrowserTarget) setParameterValue(folderBrowserTarget, folderBrowser.current);
    else modelsFolderInput = folderBrowser.current;
    folderBrowserOpen = false;
  }

  function syncYue2DownloadedWeights() {
    if (selected?.family !== 'yue2') return;
    const uiManaged = Boolean(server?.ui_management && !isConfiguredEntry(selected) && !directModelPath);
    if (!uiManaged) return;
    const resident = loadedModels.find((model) => model.id === selectedId && model.loaded);
    const installPackages = selected.install_packages || [];
    const packageOptions = selectedPackageChoice(selected)?.session_options || {};
    let changed = false;
    let editedChanged = false;
    const next = { ...advancedValues };
    const nextEdited = new Set(editedPackageOptions);
    for (const spec of paramSpecs) {
      if (spec.name !== 'main_gguf' && spec.name !== 'vae_gguf') continue;
      const key = spec.session_option || spec.name;
      const state = resolveYue2ComponentChoices(spec, installPackages, packageSizes, {
        uiManaged,
        residentValue: resident?.session_options?.[key]
      });
      if (!state.filtered) continue;
      const current = String(next[spec.name] ?? '');
      const valid = pickYue2WeightValue(current, spec, state.choices);
      if (valid !== current) {
        next[spec.name] = valid;
        changed = true;
      }
      const packageValue = importedSessionOptions[key] ?? packageOptions[key];
      if (packageValue !== undefined && !state.choices.includes(packageValue) && !nextEdited.has(key)) {
        nextEdited.add(key);
        editedChanged = true;
      }
    }
    if (changed) advancedValues = next;
    if (editedChanged) editedPackageOptions = nextEdited;
  }

  function syncPackageSessionControls() {
    if (directModelPath) return;
    const options = selectedPackageChoice(selected)?.session_options || {};
    if (Object.keys(options).length) {
      const next = { ...advancedValues };
      for (const spec of paramSpecs.filter(spec => spec.scope === 'session')) {
        const key = spec.session_option || spec.name;
        if (options[key] === undefined || editedPackageOptions.has(key)) continue;
        const value = importedSessionOptions[key] ?? options[key];
        next[spec.name] = spec.type === 'bool' ? value === 'true'
          : ['number', 'slider'].includes(spec.type) ? Number(value) : value;
      }
      advancedValues = next;
    }
    syncYue2DownloadedWeights();
  }

  function resetParams(packageChoice?: InstallPackageChoice) {
    const sessionOptions = selected?.family === 'yue2'
      ? (packageChoice
          ? withPackageLoadTarget(packageChoice, packageSizes[packageChoice.id]).session_options
          : loadedModels.find(model => model.loaded && model.id === selectedId &&
              catalogPathMatches(model.path, modelPath))?.session_options) || {}
      : loadedModels.find(model => model.id === selectedId)?.session_options || {};
    importedSessionOptions = selected?.family === 'yue2' ? { ...sessionOptions } : {};
    importedLoadOptions = {};
    editedPackageOptions = new Set();
    settingsReloadRequired = false;
    const standaloneYue2 = selected?.family === 'yue2' &&
      (selected.download_id?.startsWith('yue2_rs_ftw_') || /yue2-rs-ftw-4\.6b-/i.test(modelPath));
    const byId = (parameterCatalog[selected?.id] || parameterCatalog[selected?.family] || []).filter((spec) =>
      !(standaloneYue2 && ['main_gguf', 'vae_gguf'].includes(spec.name)) &&
      !(!standaloneYue2 && selected?.family === 'yue2' && spec.name === 'lyrics_guidance_scale'));
    const replacements = modelStudioPanelFor(selected?.family, selected?.task, modelPath)?.replacesGenericControls as GenericControlReplacements | undefined;
    const hidesDurationSec = selected?.task === 'gen' && !replacements?.duration;
    paramSpecs = byId.filter((spec) =>
      !(['vibevoice', 'moss_ttsd'].includes(selected?.family) && spec.name === 'voice_samples') &&
      !(hidesDurationSec && spec.name === 'duration_sec'));
    advancedValues = Object.fromEntries(byId.map((spec) => [spec.name, spec.default ?? '']));
    syncPackageSessionControls();
    for (const spec of paramSpecs.filter((spec) => spec.scope === 'session')) {
      const value = sessionOptions[spec.session_option || spec.name];
      if (value === undefined) continue;
      if (spec.type === 'bool') {
        if (value === 'true' || value === 'false') advancedValues[spec.name] = value === 'true';
      } else if (['number', 'slider'].includes(spec.type)) {
        const parsed = Number(value);
        if (Number.isFinite(parsed)) advancedValues[spec.name] = parsed;
      } else {
        advancedValues[spec.name] = value;
      }
    }
    syncYue2DownloadedWeights();
    if (selected?.family === 'ace_step' && isConfiguredEntry(selected)) {
      const configured = loadedModels.find((model) => model.id === selectedId)?.session_options;
      advancedValues = { ...advancedValues,
        lora: configured?.['ace_step.lora'] ?? '',
        lora_scale: Number(configured?.['ace_step.lora_scale'] ?? 1) };
    }
    if (selected?.family in asrTokenDefaults) asrMaxTokens = asrTokenDefaults[selected.family];
    if (['haas_asr', 'fluid_speech', 'phonon2_asr', 'underdog_bark3', 'lfm_d1_omni', 'realtime_reuse'].includes(selected?.family)) language = '';
    else if (['nemotron_transcribe', 'cohere_asr2'].includes(selected?.family)) language = 'auto';
    else if (selected?.family === 'confucius4_r2t2') language = 'Auto';
    else if (['owsm', 'owsm_ctc', 'index_echo', 'audio_flamingo', 'kugelaudio', 'smart_turn', 'reuse', 'sidon', 'hviske_asr_v6', 'voxtral_tts'].includes(selected?.family)) language = '';
    else if (selected?.languages?.length) language = selected.languages[0];
    else if (selected?.family in asrLanguages) language = 'en';
    else language = '';
    if (selected?.family === 'minimax_h3') {
      duration = 15;
      advancedValues = { ...advancedValues, num_frames: miniMaxFramesForDuration(duration), dit_acceleration: 'none' };
    } else if (selected?.task === 'gen') {
      duration = ['magenta_realtime_2', 'magenta_realtime_3', 'moss_soundeffect'].includes(selected.family) ? 10 : 30;
    }
    if (selected?.family === 'yue2') {
      if (isConfiguredEntry(selected)) {
        const configured = loadedModels.find((model) => model.id === selectedId)?.session_options;
        advancedValues = {
          ...advancedValues,
          ar_lora: configured?.['yue2.ar_lora'] ?? '',
          ar_lora_scale: Number(configured?.['yue2.ar_lora_scale'] ?? 1),
          nar_lora: configured?.['yue2.nar_lora'] ?? '',
          nar_lora_scale: Number(configured?.['yue2.nar_lora_scale'] ?? 1)
        };
      }
      text = '';
      lyrics = '';
      ensureYue2DefaultLyrics();
    } else if (['liveavatar', 'moss_ttsd', 'sam_audio', 'moss_soundeffect', 'mulacover', 'mossformer2'].includes(selected?.family)) {
      text = selected.default_text || '';
    } else if (selected?.family === 'ming3_audio' && selected.task === 's2s') {
      text = '';
    } else if (!text.trim() && selected?.default_text) {
      text = selected.default_text;
    }
    if (selected?.builtin_voices?.length && selected.default_voice && !quickStartVoice && !savedVoiceId && !voiceFile) {
      quickStartVoice = selected.default_voice;
    }
    advancedJson = '{}';
  }

  let configuredSelectionInitialized = false;

  function syncConfiguredSelection() {
    if (!server || server.ui_management) return;
    const entries = configuredCatalogEntries();
    if (!entries.length) {
      clearModelSelection();
      return;
    }
    const current = selectedId ? entries.find((entry) => entry.id === selectedId) : undefined;
    const next = current || entries[0];
    const initialize = !configuredSelectionInitialized || selectedId !== next.id;
    if (initialize) {
      quickStartVoice = '';
      configuredVoices = [];
    }
    selectedId = next.id;
    selected = next;
    activeWorkflow = workflowForEntry(next);
    workflowSelections = { ...workflowSelections, [activeWorkflow]: next.id };
    modelPath = next.path;
    installed = true;
    localStorage.setItem('audiocpp.ui.model', next.id);
    if (initialize) {
      chunkBudget = defaultChunkBudget(next.family);
      resetParams();
    }
    configuredSelectionInitialized = true;
  }

  async function refresh() {
    try {
      [server, loadedModels] = await Promise.all([health(), models()]);
      if (server.ui_management) reconcileResidentPackageChoices();
      else syncConfiguredSelection();
    } catch (error) {
      status = error instanceof Error ? error.message : String(error);
    }
  }

  async function inspectPath() {
    if (!selectedId || !modelPath.trim()) {
      installed = null;
      return;
    }
    if (isConfiguredEntry(selected)) {
      installed = loadedModels.some((model) => model.id === selectedId);
      return;
    }
    installed = null;
    try {
      installed = (await pathStatus(modelPath)).exists;
    } catch {
      installed = null;
    }
  }

  function chooseModel(id: string, packageChoice?: InstallPackageChoice) {
    historyError = '';
    if (!id) {
      clearModelSelection();
      status = 'No model selected. Choose an installed model or download one from the Models tab.';
      return;
    }
    const next = activeCatalog.find((entry) => entry.id === id);
    if (!next || !entrySelectable(next)) return;
    selectedId = id;
    selected = next;
    directModelPath = false;
    quickStartVoice = '';
    configuredVoices = [];
    activeWorkflow = workflowForEntry(next);
    workflowSelections = { ...workflowSelections, [activeWorkflow]: id };
    modelPath = selectedModelPath(next);
    chunkBudget = defaultChunkBudget(next.family);
    localStorage.setItem('audiocpp.ui.model', id);
    resetParams(packageChoice);
    status = tr('status.ready');
    inspectPath();
    refreshConfiguredVoices();
  }

  function chooseWorkflow(id: WorkflowId) {
    const workflow = workflowTabs.find((entry) => entry.id === id);
    if (!workflow) return;
    activeWorkflow = id;
    if (selectedId && workflowForEntry(selected) === id) return;

    const rememberedId = workflowSelections[id];
    const remembered = rememberedId
      ? activeCatalog.find((entry) => entry.id === rememberedId &&
          workflowForEntry(entry) === id && entrySelectable(entry))
      : undefined;
    const next = remembered || activeCatalog.find((entry) =>
      workflowForEntry(entry) === id && entrySelectable(entry));
    if (next) {
      chooseModel(next.id);
      return;
    }

    clearModelSelection();
    status = `No installed models are available for ${workflow.label}. Install one from the Models tab.`;
  }


  async function doLoad(modeOverride?: string) {
    if (modelPanelUploading) return;
    if (!selectedId) {
      status = 'Choose an installed model before loading.';
      warningStatus = status;
      errorStatus = '';
      return;
    }
    if (isConfiguredEntry(selected)) {
      status = server?.ui_management
        ? 'This model is configured by the server and loads on its first request.'
        : 'This server was not started with UI management enabled.';
      warningStatus = status;
      errorStatus = '';
      return;
    }
    loadingModel = true;
    warningStatus = '';
    errorStatus = '';
    status = `Loading ${selected.display_name}…`;
    log(status);
    try {
      const target = await packageTargetFor(selected);
      if (target) modelPath = target.model_path;
      const replaced = loadedModels.filter((model) => model.loaded &&
        (model.id !== selected.id || !catalogPathMatches(modelPath, model.path) ||
          !modelMatchesSelectedPackage(model, selected)));
      for (const model of replaced) {
        log(`Unloading ${loadedModelName(model)} before loading ${selected.display_name}.`);
        await unloadModel(model.id);
      }
      if (replaced.length) await refresh();
      await loadModel({
        id: selected.id,
        path: modelPath,
        family: target?.family ?? selected.family,
        task: selected.task,
        mode: modeOverride || selected.mode || 'offline',
        load_options: mergedLoadOptions(selected),
        session_options: mergedSessionOptions(selected)
      });
      await refresh();
      await refreshConfiguredVoices();
      status = tr('status.modelReady', { model: selected.display_name });
      errorStatus = '';
      log(status);
    } catch (error) {
      status = error instanceof Error ? error.message : String(error);
      errorStatus = status;
      log(`Load failed: ${status}`);
      throw error;
    } finally {
      loadingModel = false;
    }
  }

  async function doUnload() {
    if (!selectedId) return;
    const modelName = selected.display_name;
    loadingModel = true;
    try {
      if (isConfiguredEntry(selected)) await releaseModels([selected.id]);
      else await unloadModel(selected.id);
      await refresh();
      await refreshConfiguredVoices();
      const selectionCleared = clearUnavailableModelSelection(true);
      status = selectionCleared
        ? `${modelName} unloaded. No installed model is selected.`
        : `${modelName} unloaded.`;
      log(status);
    } catch (error) {
      status = error instanceof Error ? error.message : String(error);
    } finally {
      loadingModel = false;
    }
  }

  async function reloadForSettings() {
    if (loadingModel || running || modelPanelUploading || !selectedId || isConfiguredEntry(selected)) return;
    loadingModel = true;
    try {
      if (selectedResident) {
        await unloadModel(selectedId);
        await refresh();
      }
      await doLoad();
      settingsReloadRequired = false;
    } catch {
      // doLoad already populates status, errorStatus, and logs.
    } finally {
      loadingModel = false;
    }
  }

  async function toggleStudioPackage(choice: InstallPackageChoice) {
    if (loadingModel || !packageIsAvailable(selected, choice)) return;
    if (packageIsResident(selected, choice)) {
      await doUnload();
      return;
    }

    rememberPackageChoice(selected, choice);
    await inspectPath();
    if (installed !== true) {
      status = `${selected.display_name} ${choice.label} is not available at the expected path.`;
      errorStatus = status;
      return;
    }
    await doLoad();
  }

  async function toggleSingleModel() {
    if (loadingModel || !selectedId || installed === false) return;
    if (isLoaded) await doUnload();
    else await doLoad();
  }

  async function stagedPath(file: File | null): Promise<string | undefined> {
    if (!file) return undefined;
    const targetSampleRate = selected.family === 'beat_this' ? 22050
      : selected.family === 'rosvot' ? 24000 : selected.task === 'sep' || selected.family === 'apollo'
      ? 44100
      : ['asr', 'vad', 'diar', 'align', 'spk', 'midi', 'wake', 'cls'].includes(selected.task) ? 16000 : undefined;
    const wav = await browserDecodeToWav(file, targetSampleRate);
    return uploadWav(wav, aborter?.signal);
  }

  async function vibeVoiceSamplePaths(): Promise<string | undefined> {
    if (selected.family === 'moss_ttsd') {
      const last = vibeVoiceSpeakerFiles.map(Boolean).lastIndexOf(true);
      if (last < 0) return undefined;
      const paths = await Promise.all(vibeVoiceSpeakerFiles.slice(0, Math.max(2, last + 1))
        .map(async (file) => file ? (await stagedPath(file) || '') : ''));
      return paths.join(',');
    }
    const firstEmpty = vibeVoiceSpeakerFiles.findIndex((file) => !file);
    const hasLaterFile = firstEmpty >= 0 && vibeVoiceSpeakerFiles.slice(firstEmpty + 1).some(Boolean);
    if (hasLaterFile) {
      throw new StatusWarning('VibeVoice speaker references must be filled from Speaker 1 without gaps.');
    }
    const files = vibeVoiceSpeakerFiles.filter((file): file is File => Boolean(file));
    if (!files.length) return undefined;
    const paths = await Promise.all(files.map((file) => stagedPath(file)));
    return paths.filter((path): path is string => Boolean(path)).join(',');
  }

  function requestOptions() {
    let raw: Record<string, unknown> = {};
    try {
      raw = JSON.parse(advancedJson || '{}');
      if (Array.isArray(raw) || raw === null) throw new Error('must be an object');
    } catch (error) {
      throw new Error(`Advanced JSON is invalid: ${error instanceof Error ? error.message : error}`);
    }
    const defaults = selected.default_options || {};
    const requestValues = Object.fromEntries(Object.entries(advancedValues)
      .filter(([name, value]) => {
        const spec = paramSpecs.find((candidate) => candidate.name === name);
        if (spec?.scope === 'session') return false;
        if ((selected.family === 'ace_music' || usesYue2Request) && name === 'stop_after' && useStreamOutput) return false;
        if (selected.family === 'ace_music' && name === 'abc' && !String(value).trim()) return false;
        if (value === '' && spec && spec.default === undefined) return false;
        if (selected?.family === 'canary_asr' && name === 'target_language' && value === '') return false;
        if (selected?.family === 'universr' && name === 'input_sample_rate' && value === '') return false;
        if (selected?.family === 'auk' && typeof value === 'string' && value.trim().length === 0) return false;
        if (usesYue2Request && typeof value === 'string' && value.trim().length === 0) return false;
        return true;
      }));
    return { ...defaults, ...requestValues, ...raw };
  }

  function sessionParameterOptions(packageOptions: Record<string, string> = {}) {
    const options = Object.fromEntries(paramSpecs
      .filter((spec) => spec.scope === 'session')
      .filter((spec) => spec.group !== 'lora' || String(advancedValues.lora ?? '').trim().length > 0)
      .map((spec) => {
        const key = spec.session_option || spec.name;
        const value = packageOptions[key] !== undefined && !editedPackageOptions.has(key)
          ? importedSessionOptions[key] ?? packageOptions[key] : advancedValues[spec.name];
        return [key, String(value ?? spec.default ?? '')];
      })
      .filter(([, value]) => value.length > 0));
    if (selected?.family === 'auk') {
      const generator = options['auk.model_gguf'] || 'auk-base-f32.gguf';
      options['auk.variant'] = generator.startsWith('auk-flash-') ? 'flash' : 'base';
    }
    return options;
  }

  function clearOutput() {
    if (selectedGenerationId === null) {
      for (const output of outputAudio) URL.revokeObjectURL(output.url);
      for (const artifact of outputArtifacts) URL.revokeObjectURL(artifact.url);
      if (outputSettings) URL.revokeObjectURL(outputSettings.url);
    }
    outputAudio = [];
    outputArtifacts = [];
    outputText = '';
    outputJson = '';
    outputSettings = null;
    selectedGenerationId = null;
    outputModelId = '';
    autoSaveNotice = '';
    autoSaveWarning = '';
  }

  function releaseGeneration(entry: GenerationHistoryEntry) {
    for (const audio of entry.audio) URL.revokeObjectURL(audio.url);
    for (const artifact of entry.artifacts) URL.revokeObjectURL(artifact.url);
    URL.revokeObjectURL(entry.settings.url);
  }

  async function selectGeneration(entry: GenerationHistoryEntry, restoreParameters = false): Promise<void> {
    if (entry.modelId !== selectedId || entry.task !== selected.task) {
      historyError = tr('history.wrongModel', { label: entry.label, model: selected.display_name });
      log(historyError);
      return;
    }
    if (restoreParameters) {
      if (running || loadingModel || restoringHistory) {
        historyError = tr('history.wait');
        return;
      }
      restoringHistory = true;
      try {
        await restoreSettingsJson(entry.settingsJson);
      } catch (error) {
        historyError = error instanceof Error ? error.message : String(error);
        log(`History settings restore failed: ${historyError}`);
        return;
      } finally {
        restoringHistory = false;
      }
      return selectGeneration(entry);
    }
    historyError = '';
    clearOutput();
    selectedGenerationId = entry.id;
    outputModelId = entry.modelId;
    outputAudio = entry.audio;
    outputArtifacts = entry.artifacts;
    outputText = entry.text;
    outputJson = entry.json;
    outputSettings = entry.settings;
  }

  function deleteGeneration(id: number) {
    const entry = generationHistory.find((candidate) => candidate.id === id);
    if (!entry) return;
    const wasSelected = selectedGenerationId === id;
    if (wasSelected) clearOutput();
    generationHistory = generationHistory.filter((candidate) => candidate.id !== id);
    releaseGeneration(entry);
    if (wasSelected) {
      const next = generationHistory.find((candidate) => candidate.modelId === selectedId && candidate.task === selected.task);
      if (next) selectGeneration(next);
    }
  }

  function clearGenerationHistory() {
    if (selectedGenerationId !== null) clearOutput();
    for (const entry of generationHistory) releaseGeneration(entry);
    generationHistory = [];
    historyError = '';
  }

  function trimGenerationHistory(limit: number) {
    const expired = generationHistory.slice(limit);
    if (!expired.length) return;
    const wasSelected = expired.some((entry) => entry.id === selectedGenerationId);
    if (wasSelected) clearOutput();
    generationHistory = generationHistory.slice(0, limit);
    for (const entry of expired) releaseGeneration(entry);
    if (wasSelected) {
      const next = generationHistory.find((entry) => entry.modelId === selectedId && entry.task === selected.task);
      if (next) selectGeneration(next);
    }
  }

  $: trimGenerationHistory($uiConfiguration.historyLimit);

  async function ensureLoaded() {
    if (isConfiguredEntry(selected)) {
      if (settingsReloadRequired) {
        throw new Error('The imported model settings require a reload through the server configuration.');
      }
      if (!loadedModels.some((model) => model.id === selectedId)) {
        throw new Error('Configured model is not registered by this server.');
      }
      return;
    }
    if (!isLoaded || settingsReloadRequired) {
      if (settingsReloadRequired && loadedModels.some((model) => model.id === selectedId && model.loaded)) {
        await unloadModel(selectedId);
        await refresh();
      }
      await doLoad();
      await refresh();
      if (!loadedModels.some((model) => model.id === selectedId && model.loaded &&
        modelMatchesSelectedPackage(model, selected))) {
        throw new Error('Model did not load.');
      }
      settingsReloadRequired = false;
    }
  }

  async function restoreModelConfiguration(model: ModelConfiguration,
    values?: Record<string, unknown>, fallbackOptions: Record<string, unknown> = {}) {
    const entry = activeCatalog.find((candidate) => candidate.id === model.id);
    if (!entry || entry.family !== model.family || entry.task !== model.task) {
      throw new Error(`The saved model is not available in this UI: ${model.id}`);
    }
    if (!entrySelectable(entry)) throw new Error(`Install ${entry.display_name} before applying its settings.`);
    const choice = model.package_id
      ? entry.install_packages?.find((candidate) => candidate.id === model.package_id)
      : undefined;
    if (model.package_id && !choice) {
      throw new Error(`The saved package is not available: ${model.package_id}`);
    }
    if (choice && !packageIsAvailable(entry, choice, loadedModels, packageSizes)) {
      throw new Error(`Install ${choice.label} before applying its settings.`);
    }
    const previousLoadOptions = mergedLoadOptions(entry);
    chooseModel(entry.id);
    if (choice) {
      selectedPackageIds = { ...selectedPackageIds, [entry.id]: choice.id };
      localStorage.setItem('audiocpp.ui.packageIds', JSON.stringify(selectedPackageIds));
    }
    modelPath = choice ? selectedModelPath(entry) : model.path;
    directModelPath = !choice;
    importedSessionOptions = { ...(model.session_options || {}) };
    importedLoadOptions = { ...(model.load_options || {}) };
    advancedValues = { ...advancedValues, ...(values || Object.fromEntries(
      Object.entries(fallbackOptions).filter(([name]) => paramSpecs.some((spec) => spec.name === name)))) };
    for (const spec of paramSpecs.filter((spec) => spec.scope === 'session')) {
      const value = importedSessionOptions[spec.session_option || spec.name];
      if (value === undefined) continue;
      if (spec.type === 'bool' && !['true', 'false'].includes(value)) {
        throw new Error(`Invalid boolean setting: ${spec.name}`);
      }
      if (['number', 'slider'].includes(spec.type) && !Number.isFinite(Number(value))) {
        throw new Error(`Invalid numeric setting: ${spec.name}`);
      }
      advancedValues[spec.name] = spec.type === 'bool' ? value === 'true'
        : ['number', 'slider'].includes(spec.type) ? Number(value) : value;
    }
    syncPackageSessionControls();
    const resident = loadedModels.find((model) => model.id === entry.id && model.loaded);
    settingsReloadRequired = Boolean(resident && (
      !catalogPathMatches(modelPath, resident.path) ||
      Object.entries(mergedSessionOptions(entry)).some(([key, value]) => resident.session_options?.[key] !== value) ||
      JSON.stringify(previousLoadOptions) !== JSON.stringify(importedLoadOptions)));
    await inspectPath();
    return entry;
  }

  async function restoreSettingsJson(json: string) {
    const settings = JSON.parse(json);
    if (settings.schema_version !== 1 || typeof settings.model?.id !== 'string' ||
        !Array.isArray(settings.requests) || !settings.requests.length ||
        !settings.requests.every((request: { body?: unknown }) =>
          request && request.body && typeof request.body === 'object' && !Array.isArray(request.body))) {
      throw new Error('Choose an audio.cpp settings JSON exported with Save settings JSON.');
    }
    const body = settings.requests[0].body;
    const request = body.request || body;
    const ui = settings.ui;
    const importedSeed = settings.resolved_seed;
    if (!Number.isInteger(importedSeed) || importedSeed < 0 || importedSeed > 0xffffffff) {
      throw new Error('The settings JSON has an invalid resolved seed.');
    }
    const entry = await restoreModelConfiguration(settings.model, ui?.advanced_values, request.options);
    text = ui?.text ?? (settings.requests[0].endpoint === '/v1/audio/speech'
      ? settings.requests.map((item: { body: { input: string } }) => item.body.input).join('\n\n')
      : request.text || '');
    lyrics = ui?.lyrics ?? request.lyrics ?? '';
    language = ui?.language ?? request.language ?? '';
    mossLanguage = ui?.moss_language ?? request.language ?? 'English';
    context = ui?.context ?? (entry.task === 'asr' ? request.text || '' : '');
    referenceText = ui?.reference_text ?? request.reference_text ?? '';
    instructions = ui?.instructions ?? request.instructions ?? '';
    duration = ui?.duration ?? request.duration_seconds ?? request.options?.duration_sec ?? duration;
    maxTokens = ui?.max_tokens ?? request.max_tokens ?? maxTokens;
    asrMaxTokens = ui?.asr_max_tokens ?? request.options?.max_tokens ?? asrMaxTokens;
    longText = ui?.long_text ?? settings.requests.length > 1;
    chunkBudget = ui?.text_chunk_size ?? chunkBudget;
    quickStartVoice = ui?.voice ?? request.voice ?? '';
    advancedJson = ui?.advanced_json ?? JSON.stringify(Object.fromEntries(
      Object.entries(request.options || {}).filter(([name]) => !paramSpecs.some((spec) => spec.name === name))), null, 2);
    seed = importedSeed;
    sourceFile = null;
    voiceFile = null;
    videoFile = null;
    vibeVoiceSpeakerFiles = [null, null, null, null];
    savedVoiceId = '';
    referenceTextFile = null;
    if (sourceInput) sourceInput.value = '';
    if (voiceInput) voiceInput.value = '';
    if (videoInput) videoInput.value = '';
    if (referenceTextInput) referenceTextInput.value = '';
    for (const input of vibeVoiceSpeakerInputs) if (input) input.value = '';
    const files = Object.values(settings.input_files || {}).flat().filter((name) => typeof name === 'string' && name);
    status = `Imported settings for ${entry.display_name}.`;
    if (files.length) status += ` Reselect the referenced files: ${files.join(', ')}.`;
    if (settings.backend && settings.backend !== server?.backend) {
      status += ` Exported backend: ${settings.backend}; current backend: ${server?.backend}.`;
    }
    warningStatus = files.length ? status : '';
    errorStatus = '';
    log(status);
    if (settingsReloadRequired && server?.ui_management && !isConfiguredEntry(selected) &&
        window.confirm('The imported model settings differ from the loaded model. Reload now?')) {
      await ensureLoaded();
    }
  }

  async function loadSettingsFile(file: File | null) {
    if (!file || running || loadingModel || restoringHistory) return;
    try {
      await restoreSettingsJson(await file.text());
    } catch (error) {
      status = error instanceof Error ? error.message : String(error);
      errorStatus = status;
      warningStatus = '';
      log(`Settings import failed: ${status}`);
    } finally {
      if (settingsInput) settingsInput.value = '';
    }
  }

  async function ensureLoadedMode(mode: string) {
    if (isConfiguredEntry(selected)) {
      if (!loadedModels.some((model) => model.id === selectedId && model.mode === mode)) {
        throw new Error(`Configured model is not registered in ${mode} mode.`);
      }
      return;
    }
    const loaded = loadedModels.find((model) => model.id === selectedId && model.loaded);
    if (!loaded || loaded.mode !== mode) {
      await doLoad(mode);
      await refresh();
    }
    if (!loadedModels.some((model) =>
      model.id === selectedId && model.loaded && model.mode === mode &&
        modelMatchesSelectedPackage(model, selected))) {
      throw new Error(`Model did not load in ${mode} mode.`);
    }
  }

  function recordingMimeType(): string | undefined {
    for (const type of ['audio/webm;codecs=opus', 'audio/webm', 'audio/ogg;codecs=opus']) {
      if (MediaRecorder.isTypeSupported(type)) return type;
    }
    return undefined;
  }

  async function startRecording(target: 'source' | 'voice') {
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
      status = 'Microphone recording is not supported by this browser.';
      return;
    }
    if (recorder || liveRecording) return;
    try {
      recordingStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const chunks: Blob[] = [];
      const mimeType = recordingMimeType();
      recorder = new MediaRecorder(recordingStream, mimeType ? { mimeType } : undefined);
      recordingTarget = target;
      recorder.ondataavailable = (event) => {
        if (event.data.size) chunks.push(event.data);
      };
      recorder.onstop = () => {
        const blob = new Blob(chunks, { type: recorder?.mimeType || mimeType || 'audio/webm' });
        const file = new File([blob], `recording-${Date.now()}.webm`, { type: blob.type });
        if (target === 'source') sourceFile = file;
        else {
          quickStartVoice = '';
          savedVoiceId = '';
          voiceFile = file;
          if (voiceInput) voiceInput.value = '';
        }
        recordingStream?.getTracks().forEach((track) => track.stop());
        recordingStream = null;
        recorder = null;
        recordingTarget = null;
        status = `${target === 'voice' ? 'Voice reference' : 'Source audio'} recording captured.`;
      };
      recorder.start();
      status = `Recording ${target === 'voice' ? 'voice reference' : 'source audio'}…`;
    } catch (error) {
      status = error instanceof Error ? error.message : String(error);
      recordingStream?.getTracks().forEach((track) => track.stop());
      recordingStream = null;
      recorder = null;
      recordingTarget = null;
    }
  }

  function stopRecording() {
    if (recorder?.state === 'recording') recorder.stop();
  }

  async function refreshVoices() {
    try {
      savedVoices = await listVoices();
    } catch (error) {
      log(`Voice library unavailable: ${error instanceof Error ? error.message : error}`);
    }
  }

  async function refreshConfiguredVoices() {
    if (!selectedId || !server) {
      configuredVoices = [];
      return;
    }
    try {
      configuredVoices = await availableVoices(selectedId);
      if (quickStartVoice) {
        const allowed = new Set([
          ...configuredVoices,
          ...(usesBuiltInVoiceSelector ? selected?.builtin_voices || [] : [])
        ]);
        if (!allowed.has(quickStartVoice)) quickStartVoice = '';
      }
    } catch (error) {
      configuredVoices = [];
      log(`Configured voices unavailable: ${error instanceof Error ? error.message : error}`);
    }
  }

  function chooseStudioVoice(value: string) {
    if (value.startsWith('saved:')) chooseSavedVoice(value.slice(6));
    else if (value.startsWith('preset:')) chooseQuickStartVoice(value.slice(7));
    else clearVoiceReference();
  }

  function chooseSavedVoice(id: string) {
    savedVoiceId = id;
    const voice = savedVoices.find((entry) => entry.id === id);
    if (!voice) return;
    quickStartVoice = '';
    voiceFile = new File([voice.audio], `${voice.name}.wav`, { type: 'audio/wav' });
    referenceTextFile = null;
    if (voiceInput) voiceInput.value = '';
    if (referenceTextInput) referenceTextInput.value = '';
    referenceText = voice.transcript;
    status = `Selected saved voice “${voice.name}”.`;
  }

  async function transcribeLiveSlice(blob: Blob) {
    if (!blob.size) return;
    const file = new File([blob], `live-${liveChunkNumber}.webm`, { type: blob.type });
    const wav = await browserDecodeToWav(file, 16000);
    const audio = await uploadWav(wav);
    const result = await transcription({
      model: selected.id,
      audio,
      language,
      text: context,
      options: requestOptions()
    });
    const chunkText = String(result.text || '').trim();
    if (chunkText) outputText = [outputText, chunkText].filter(Boolean).join(' ');
    liveChunkNumber += 1;
    status = `Listening… ${liveChunkNumber} chunk${liveChunkNumber === 1 ? '' : 's'} transcribed.`;
  }

  function captureLiveSlice() {
    if (!liveStream || liveStopRequested) return;
    const chunks: Blob[] = [];
    const mimeType = recordingMimeType();
    liveRecorder = new MediaRecorder(liveStream, mimeType ? { mimeType } : undefined);
    liveRecorder.ondataavailable = (event) => {
      if (event.data.size) chunks.push(event.data);
    };
    liveRecorder.onstop = () => {
      const blob = new Blob(chunks, { type: liveRecorder?.mimeType || mimeType || 'audio/webm' });
      liveQueue = liveQueue
        .then(() => transcribeLiveSlice(blob))
        .catch((error) => {
          status = error instanceof Error ? error.message : String(error);
          log(`Live transcription failed: ${status}`);
        });
      liveRecorder = null;
      if (!liveStopRequested) captureLiveSlice();
    };
    liveRecorder.start();
    window.setTimeout(() => {
      if (liveRecorder?.state === 'recording') liveRecorder.stop();
    }, 4000);
  }

  async function startLiveTranscription() {
    if (!supportsLiveAsr) return;
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
      status = 'Live microphone transcription is not supported by this browser.';
      return;
    }
    clearOutput();
    liveRecording = true;
    liveStopRequested = false;
    liveChunkNumber = 0;
    try {
      await ensureLoadedMode('streaming');
      liveStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      status = 'Listening… speech is transcribed in four-second native streaming requests.';
      captureLiveSlice();
    } catch (error) {
      status = error instanceof Error ? error.message : String(error);
      stopLiveTranscription();
    }
  }

  function stopLiveTranscription() {
    liveStopRequested = true;
    if (liveRecorder?.state === 'recording') liveRecorder.stop();
    liveStream?.getTracks().forEach((track) => track.stop());
    liveStream = null;
    liveRecording = false;
    status = liveChunkNumber ? `Live transcription stopped after ${liveChunkNumber} chunks.` : 'Live transcription stopped.';
  }

  function registerPanelRunner(runner: PanelRunner) {
    panelRunner = runner;
    return () => {
      if (panelRunner === runner) panelRunner = null;
    };
  }

  // ensureLoaded for a panel's request, in the mode given. After each wait
  // it stops once the request's entry is no longer selected, so that it
  // does not load the entry the user selected meanwhile.
  async function ensurePanelLoaded(modelId: string, mode: string) {
    if (isConfiguredEntry(selected)) return ensureLoaded();
    const stillSelected = () => {
      if (selectedId !== modelId) throw new Error('The model changed while it loaded; press Run again.');
    };
    if (!isLoaded || settingsReloadRequired) {
      if (settingsReloadRequired && loadedModels.some((model) => model.id === selectedId && model.loaded)) {
        await unloadModel(selectedId);
        await refresh();
        stillSelected();
      }
      await doLoad(mode);
      await refresh();
      stillSelected();
      settingsReloadRequired = false;
    }
    await ensureLoadedMode(mode).finally(stillSelected);
  }

  // A panel with requestMode 'panel' runs the request itself. It is called
  // before anything is awaited, so that it still runs inside the Run click
  // or key press, which a browser asks for before it plays audio.
  async function runPanelRequest(resolvedSeed: number, started: number, signal: AbortSignal) {
    const runner = panelRunner;
    const modelId = selected.id;
    if (!runner) {
      if (tab !== 'studio') throw new StatusWarning('Open the Studio tab to run this entry.');
      throw new Error(`${selected.display_name} is not ready.`);
    }
    const outcome = await runner({
      modelId,
      seed: resolvedSeed,
      maxTokens: supportsMaxTokens(selected) ? maxTokens : undefined,
      language: language.trim(),
      options: requestOptions(),
      signal,
      setStatus: (text) => { status = text; },
      warning: (text) => new StatusWarning(text),
      ensureLoaded: (mode) => ensurePanelLoaded(modelId, mode)
    });
    clearOutput();
    if (outcome.audio) outputAudio = [{ id: 'reply', url: URL.createObjectURL(outcome.audio), blob: outcome.audio }];
    outputText = outcome.text;
    outputJson = outcome.json;
    outputArtifacts = outcome.artifacts || [];
    outputModelId = modelId;
    await autoSaveGeneration({
      modelId,
      audio: outputAudio,
      artifacts: outputArtifacts
    });
    warningStatus = '';
    errorStatus = '';
    status = tr('status.completeIn', { seconds: ((performance.now() - started) / 1000).toFixed(2) });
    log(status);
  }

  function setAutoSaveEnabled(enabled: boolean) {
    try {
      updateUiConfiguration({ autoSave: enabled });
    } catch (error) {
      uiConfigurationError.set(error instanceof Error ? error.message : String(error));
    }
  }

  async function autoSaveGeneration(params: {
    modelId: string;
    audio: AudioOutput[];
    artifacts: Array<{ id: string; url: string; extension: string; mime: string; blob?: Blob }>;
    settingsJson?: string;
  }) {
    autoSaveNotice = '';
    autoSaveWarning = '';
    if (!$uiConfiguration.autoSave) return;
    if (!params.audio.length && !params.artifacts.length) return;
    try {
      const stem = `${sanitizeFilenameSegment(params.modelId, 'output')}-${formatAutoSaveTimestamp()}`;
      const files: AutoSaveFile[] = [];
      for (const item of params.audio) {
        const blob = item.blob ?? dataUrlToBlob(item.url, 'audio/wav');
        if (!blob) throw new Error(`Audio output "${item.id}" is unavailable for auto-save.`);
        files.push({
          filename: `${stem}-${sanitizeFilenameSegment(item.id, 'audio')}.${exportFormat}`,
          blob: exportFormat === 'mp3' ? await exportMp3(blob) : blob
        });
      }
      for (const artifact of params.artifacts) {
        const blob = artifact.blob ?? dataUrlToBlob(artifact.url, artifact.mime);
        if (!blob) throw new Error(`Artifact "${artifact.id}" is unavailable for auto-save.`);
        files.push({
          filename: `${stem}-${sanitizeFilenameSegment(artifact.id, 'artifact')}.${sanitizeFilenameSegment(artifact.extension, 'bin')}`,
          blob
        });
      }
      if ($uiConfiguration.autoSaveSettings && params.settingsJson) {
        files.push({
          filename: `${stem}.settings.json`,
          blob: new Blob([params.settingsJson], { type: 'application/json' })
        });
      }
      const saved = await autoSaveFiles(files);
      if (saved.warning) {
        autoSaveWarning = saved.warning;
        log(`Auto-save warning: ${saved.warning}`);
      }
      if (saved.savedFiles.length) {
        const formatCount = (n: number) => `${n} ${n === 1 ? 'file' : 'files'}`;
        if (saved.method === 'partial' && saved.folderName) {
          autoSaveNotice = `Auto-saved ${formatCount(saved.directoryFiles.length)} to ${saved.folderName} and ${formatCount(saved.downloadedFiles.length)} to Downloads`;
        } else if (saved.method === 'directory' && saved.folderName) {
          autoSaveNotice = `Auto-saved ${formatCount(saved.savedFiles.length)} to ${saved.folderName}`;
        } else {
          autoSaveNotice = `Auto-saved ${formatCount(saved.savedFiles.length)} to Downloads`;
        }
        log(`${autoSaveNotice}: ${saved.savedFiles.join(', ')}`);
      }
    } catch (error) {
      const reason = error instanceof Error ? error.message : String(error);
      autoSaveWarning = `Auto-save failed: ${reason}`;
      log(autoSaveWarning);
    }
  }

  function playLiveAudio() {
    const generation = playbackGeneration;
    const pending = pendingLiveAudio;
    pendingLiveAudio = [];
    livePlaybackStart = (async () => {
      try {
        await playback.begin();
        for (const audio of pending) {
          if (generation !== playbackGeneration) return;
          await playback.push(audio, true);
          if (generation !== playbackGeneration) return;
          streamedAudioPlayed = true;
        }
      } catch (error) {
        if (generation !== playbackGeneration) return;
        playback.stop();
        playbackWarning = error instanceof Error ? error.message : String(error);
      }
    })();
  }

  async function streamedResult(body: Record<string, unknown>, signal: AbortSignal,
    play: boolean): Promise<Record<string, unknown>> {
    let result: Record<string, unknown> = {};
    for await (const message of taskStreamEvents(body, signal)) {
      if (message.type === 'task.stream.done') {
        result = message.result;
        continue;
      }
      const event = message.event;
      const snapshot = event.partial_text_snapshot as { text?: string } | undefined;
      const delta = event.partial_text as { text?: string } | undefined;
      if (typeof snapshot?.text === 'string') liveText = snapshot.text;
      else if (typeof delta?.text === 'string') liveText += delta.text;
      const named = event.named_audio_outputs as Array<{ audio?: string }> | undefined;
      const audio = typeof event.audio === 'string' ? event.audio : named?.[0]?.audio;
      if (!playbackWarning && typeof audio === 'string') {
        if (!play && !livePlaybackStart) {
          pendingLiveAudio.push(base64Bytes(audio).buffer);
          liveAudioReady = true;
          continue;
        }
        try {
          await livePlaybackStart;
          await playback.push(base64Bytes(audio).buffer, true);
          streamedAudioPlayed = true;
        }
        catch (error) {
          playback.stop();
          playbackWarning = error instanceof Error ? error.message : String(error);
        }
      }
    }
    return result;
  }

  async function run() {
    if (running || loadingModel || rewritingCaption || modelPanelUploading || restoringHistory) return;
    if (!selectedId) {
      status = 'Choose an installed model before running a request.';
      warningStatus = status;
      errorStatus = '';
      return;
    }
    if (!isLoaded && installed === false) {
      status = `${selected.display_name} is not downloaded. Install a model package from the Models tab first.`;
      warningStatus = status;
      errorStatus = '';
      return;
    }
    const streaming = useStreamOutput;
    const autoPlayOutput = !usesPanelRequest && selected.task !== 'asr' && autoplay;
    ++playbackGeneration;
    pendingLiveAudio = [];
    liveAudioReady = false;
    livePlaybackStart = null;
    streamedAudioPlayed = false;
    liveText = '';
    playbackWarning = '';
    autoSaveNotice = '';
    autoSaveWarning = '';
    playback.stop();
    // Resume synchronously from the Generate gesture, before uploads/loading.
    if (autoPlayOutput) {
      try { void playback.begin().catch(error => { playbackWarning = String(error); }); }
      catch (error) { playbackWarning = String(error); }
    }
    if (!usesPanelRequest && $uiConfiguration.autoSave && $autoSaveDirectory.permission === 'prompt') {
      await ensureAutoSavePermissionOnUserGesture();
    }
    running = true;
    aborter = new AbortController();
    const started = performance.now();
    generationElapsedSeconds = 0;
    generationTimer = window.setInterval(() => {
      generationElapsedSeconds = (performance.now() - started) / 1000;
    }, 250);
    let nextAudio: AudioOutput[] = [];
    let nextPlaybackAudio: Blob | string | undefined;
    let nextArtifacts: typeof outputArtifacts = [];
    let nextText = '';
    let nextJson = '';
    let outputCommitted = false;
    const submittedRequests: Array<{ endpoint: string; body: Record<string, unknown> }> = [];
    warningStatus = '';
    errorStatus = '';
    status = tr('status.runningTask', { task: localizedTaskLabel(selected.task) });
    log(status);
    const liveAvatarDrivingAudio = selected.family === 'liveavatar' ? sourceFile : null;
    try {
      const resolvedSeed = resolveRequestSeed(seed);
      if (usesPanelRequest) {
        await runPanelRequest(resolvedSeed, started, aborter.signal);
        return;
      }
      if (referenceVoiceRequired && !voiceFile) {
        throw new StatusWarning(`${selected.display_name_en || selected.display_name} requires a reference voice.`);
      }
      if (referenceTextRequired && !referenceText.trim()) {
        const prefix = isQwenBase ? 'Qwen3-TTS Base voice cloning' : (selected.display_name_en || selected.display_name);
        throw new StatusWarning(`${prefix} requires a reference transcript. Choose a matching .txt file or enter the transcript.`);
      }
      if (lyricsRequired && !lyrics.trim()) {
        throw new StatusWarning(`${selected.display_name_en || selected.display_name} requires lyrics.`);
      }
      if (selected.family === 'liveavatar') {
        if (!sourceFile) throw new StatusWarning('LiveAvatar requires driving audio.');
        if (!String(advancedValues.reference_image_path || '').trim()) {
          throw new StatusWarning('LiveAvatar requires a reference image.');
        }
      }
      if (streaming) {
        await ensurePanelLoaded(selectedId, 'streaming');
        if (!isConfiguredEntry(selected)) streamLoadedModels.add(selectedId);
      } else if (streamLoadedModels.has(selectedId)) {
        await ensurePanelLoaded(selectedId, selected.mode);
        streamLoadedModels.delete(selectedId);
      } else await ensureLoaded();
      const resident = loadedModels.find((model) => model.id === selected.id);
      const submittedSettings = {
        schema_version: 1,
        created_at: new Date().toISOString(),
        backend: server?.backend,
        resolved_seed: resolvedSeed,
        model: {
          id: selected.id,
          display_name: selected.display_name,
          family: selected.family,
          task: selected.task,
          mode: resident?.mode || selected.mode || 'offline',
          path: resident?.path || modelPath,
          package_id: directModelPath ? undefined : selectedPackageChoice(selected)?.id,
          load_options: mergedLoadOptions(selected),
          session_options: resident?.session_options || mergedSessionOptions(selected)
        },
        ui: {
          text, lyrics, language, moss_language: mossLanguage, context,
          reference_text: referenceText, instructions, duration, max_tokens: maxTokens,
          asr_max_tokens: asrMaxTokens, long_text: longText, text_chunk_size: chunkBudget,
          voice: quickStartVoice, advanced_values: { ...advancedValues }, advanced_json: advancedJson
        },
        input_files: {
          source: sourceFile?.name,
          voice_reference: voiceFile?.name,
          video: videoFile?.name,
          speaker_references: vibeVoiceSpeakerFiles.map((file) => file?.name || null)
        },
        requests: submittedRequests
      };
        const options = requestOptions();
        if (usesVibeVoiceSpeakerFiles) {
          const samples = await vibeVoiceSamplePaths();
          if (samples) options.voice_samples = samples;
        }
        if (acceptsVideo && videoFile) {
          options.video = await uploadFile(videoFile, aborter?.signal);
        }
        const audio = acceptsSource ? await stagedPath(sourceFile) : undefined;
      const voiceRef = (needsVoice || selected.family === 'magenta_realtime_3') && !usesVibeVoiceSpeakerFiles && !(usesBuiltInVoiceSelector && quickStartVoice && !savedVoiceId)
        ? await stagedPath(voiceFile) : undefined;

      if (['tts', 'clon', 'vdes'].includes(selected.task)) {
        let streamingVoiceRef = voiceRef;
        const voiceName = quickStartVoice || selected.default_voice;
        // Generic task streaming accepts voice_id/reference audio, rather than
        // the speech route's named voice-library lookup. Resolve library audio
        // through the existing preview/upload APIs once for this request.
        if (streaming && !streamingVoiceRef && voiceName && !selected.builtin_voices?.includes(voiceName)) {
          const response = await fetch(voicePreviewUrl(demoVoiceSources[voiceName] || voiceName), { signal: aborter.signal });
          if (!response.ok) throw new Error('This voice cannot be streamed through the task API. Select a built-in voice or supply reference audio.');
          streamingVoiceRef = await uploadWav(await response.blob(), aborter.signal);
        }
        if (!text.trim()) throw new StatusWarning('Enter text to generate.');
        const effectiveChunkBudget = Math.max(40, chunkBudget);
        if (selected.family === 'voxcpm2') options.text_chunk_size = effectiveChunkBudget;
        // Keep model-owned voice conditioning across chunks inside one request.
        if (['ming3_tts', 'zonos2', 'zonos3', 'zonos3_small', 'm5_tts', 'voxmel_tts', 'tiny_voca', 'longcat_audiodit2'].includes(selected.family) && longText) options.text_chunk_size = effectiveChunkBudget;
        const chunks = longText && selected.task !== 'vdes' && !['moss_ttsd', 'ming3_tts', 'zonos2', 'zonos3', 'zonos3_small', 'm5_tts', 'voxmel_tts', 'tiny_voca', 'longcat_audiodit2'].includes(selected.family)
          ? splitTtsChunks(text, effectiveChunkBudget)
          : [text];
        const audioChunks: Blob[] = [];
        const timings: Array<Record<string, unknown>> = [];
        for (let index = 0; index < chunks.length; index += 1) {
          status = chunks.length > 1
            ? `Synthesizing chunk ${index + 1} of ${chunks.length}…`
            : tr('status.runningTask', { task: localizedTaskLabel(selected.task) });
          const body: Record<string, unknown> = {
            model: selected.id,
            input: chunks[index],
            language: selected.family === 'longcat_audiodit2' ? undefined : ['moss_ttsd', 'moss_voicegen'].includes(selected.family) ? mossLanguage : language,
            seed: selected.family === 'chotu_tts' ? undefined : chunkSeed(resolvedSeed, index),
            options
          };
          if (supportsMaxTokens(selected) && !['kugelaudio', 'voxtral_tts'].includes(selected.family)) body.max_tokens = maxTokens;
          if (voiceRef) body.voice_ref = voiceRef;
          else if (quickStartVoice) body.voice = demoVoiceSources[quickStartVoice] || quickStartVoice;
          else if (selected.default_voice) body.voice = selected.default_voice;
          if (needsVoice && referenceText.trim() && supportsRequestOption(selected, 'reference_text')) {
            body.reference_text = referenceText;
          }
          if (selected.task === 'vdes' && instructions.trim()) {
            if (selected.family === 'ming3_tts') body.instruct = instructions;
            else body.instructions = instructions;
          }
          if (streaming) {
            const { model, input, voice, instructions, reference_text, ...request } = body;
            request.text = input;
            request.options = { ...options,
              ...(typeof instructions === 'string' ? { instruction: instructions } : {}),
              ...(typeof reference_text === 'string' ? { reference_text } : {}) };
            if (streamingVoiceRef) request.voice_ref = streamingVoiceRef;
            else if (voice) request.voice_id = voice;
            const streamBody = { model, request };
            submittedRequests.push({ endpoint: '/v1/tasks/stream', body: JSON.parse(JSON.stringify(streamBody)) });
            const result = await streamedResult(streamBody, aborter.signal, autoPlayOutput);
            const named = result.named_audio_outputs as Array<{ audio?: string }> | undefined;
            const finalAudio = typeof result.audio === 'string' ? result.audio
              : named?.length === 1 ? named[0].audio : undefined;
            if (typeof finalAudio !== 'string') throw new Error('The streaming response contains no final audio.');
            audioChunks.push(new Blob([base64Bytes(finalAudio)], { type: 'audio/wav' }));
            timings.push({ chunk: index + 1, characters: chunks[index].length, timing: result.timing });
          } else {
            submittedRequests.push({ endpoint: '/v1/audio/speech', body: JSON.parse(JSON.stringify(body)) });
            const result = await speech(body, aborter.signal);
            audioChunks.push(result.blob);
            timings.push({
              chunk: index + 1,
              characters: chunks[index].length,
              wall_ms: result.wallMs,
              rtf: result.rtf
            });
          }
        }
        const merged = await concatenateAudioBlobs(audioChunks);
        nextPlaybackAudio = merged;
        nextAudio = [{ id: chunks.length > 1 ? 'merged' : 'output', url: URL.createObjectURL(merged), blob: merged }];
        nextJson = JSON.stringify({
          seed: resolvedSeed,
          chunks: chunks.length,
          characters: text.length,
          chunk_budget: chunkBudget,
          timings
        }, null, 2);
      } else if (selected.task === 'asr') {
        if (!audio) throw new StatusWarning('Choose an audio file.');
        if (selected.family in asrTokenDefaults) options.max_tokens = asrMaxTokens;
        else if (selected.family === 'ming3_audio') options.max_tokens = maxTokens;
        const body = {
          model: selected.id,
          audio,
          language,
          text: context,
          options
        };
        const detail = ['tinyasr', 'owsm', 'crisperwhisper', 'haas_asr', 'fluid_speech', 'phonon2_asr', 'underdog_bark3', 'nemotron_transcribe', 'cohere_asr2', 'gigaam_asr'].includes(selected.family) &&
          (options.return_timestamps === true || options.diarization === true);
        const streamBody = { model: selected.id, request: { text: context, audio, language, options } };
        submittedRequests.push({
          endpoint: streaming ? '/v1/tasks/stream' : detail ? '/v1/audio/transcriptions/details' : '/v1/audio/transcriptions',
          body: JSON.parse(JSON.stringify(streaming ? streamBody : body))
        });
        const result = streaming
          ? await streamedResult(streamBody, aborter.signal, autoPlayOutput)
          : await transcription(body, aborter.signal, detail);
        nextText = String(result.text || '');
        nextJson = JSON.stringify(result, null, 2);
      } else {
        if (needsSource && !audio) throw new StatusWarning('Choose a source audio file.');
        const request: Record<string, unknown> = { options };
        if (['gen', 's2s', 'align'].includes(selected.task) && text.trim() && !usesYue2Request && !usesFixedChatPrompt && !['apollo', 'overtone', 'universr', 'reuse', 'realtime_reuse', 'voice_isolator', 'sidon', 'mossformer2'].includes(selected.family)) request.text = text;
        if (['gen', 's2s', 'align'].includes(selected.task) && language.trim() && !usesYue2Request && !['apollo', 'overtone', 'universr', 'reuse', 'realtime_reuse', 'voice_isolator', 'sidon', 'haru', 'magenta_realtime_3'].includes(selected.family)) request.language = language;
        if (selected.task === 'gen') {
          if (usesYue2Request) {
            request.lyrics = lyrics.trim();
          } else {
            const resolvedText = requestText();
            if (resolvedText) request.text = resolvedText;
            if (lyrics.trim() && !['moss_soundeffect', 'magenta_realtime_3'].includes(selected.family)) request.lyrics = lyrics;
            if (!isFireRedAudioEdit && selected.family !== 'auk' && !(selected.family === 'magenta_realtime_3' && audio)) {
              options.duration_sec = duration;
            }
          }
          request.seed = resolvedSeed;
          if (supportsMaxTokens(selected)) request.max_tokens = maxTokens;
        } else if (selected.task === 's2s') {
          if (!['apollo', 'reuse', 'realtime_reuse', 'voice_isolator', 'sidon', 'mossformer2'].includes(selected.family)) request.seed = resolvedSeed;
          if (supportsMaxTokens(selected)) request.max_tokens = maxTokens;
        }
        if (audio) request.audio = audio;
        if (voiceRef) request.voice_ref = voiceRef;
        if (referenceText.trim() && supportsRequestOption(selected, 'reference_text')) {
          request.reference_text = referenceText;
        }
        const body = { model: selected.id, request };
        submittedRequests.push({ endpoint: streaming ? '/v1/tasks/stream' : '/v1/tasks/run', body: JSON.parse(JSON.stringify(body)) });
        const result = streaming ? await streamedResult(body, aborter.signal, autoPlayOutput) : await runTask(body, aborter.signal);
        nextText = typeof result.text === 'string' ? result.text : '';
        nextJson = JSON.stringify(result, (key, value) =>
          (key === 'audio' || key === 'payload') && typeof value === 'string'
            ? `<base64 data: ${value.length} chars>` : value, 2);
        if (typeof result.audio === 'string') {
          nextPlaybackAudio = result.audio;
          const blob = base64AudioBlob(result.audio);
          nextAudio = [{ id: 'output', url: URL.createObjectURL(blob), blob }];
        }
        if (Array.isArray(result.named_audio_outputs)) {
          for (const output of nextAudio) URL.revokeObjectURL(output.url);
          nextAudio = result.named_audio_outputs
            .filter((entry): entry is { id: string; audio: string } =>
              typeof entry?.id === 'string' && typeof entry?.audio === 'string')
            .map((entry) => {
              const blob = base64AudioBlob(entry.audio);
              return { id: entry.id, url: URL.createObjectURL(blob), blob };
            });
          const primary = result.named_audio_outputs.find((entry) =>
            typeof entry?.id === 'string' && typeof entry?.audio === 'string');
          nextPlaybackAudio = primary?.audio;
        }
        if (Array.isArray(result.artifacts)) {
          if (selected.family === 'liveavatar') {
            status = 'Encoding LiveAvatar MP4 in browser…';
            const prepared = await prepareRgb24Output(result, liveAvatarDrivingAudio, 'LiveAvatar', 'liveavatar', 'opus');
            nextArtifacts = prepared.artifacts;
            if (prepared.warning) log(prepared.warning);
          } else {
            nextArtifacts = result.artifacts
              .filter((entry): entry is { id: string; payload: string; meta?: Record<string, string> } =>
                typeof entry?.id === 'string' && typeof entry?.payload === 'string')
              .map((entry) => {
                const mime = entry.meta?.mime || 'application/octet-stream';
                return {
                  id: entry.id,
                  extension: entry.meta?.extension || (entry.meta?.format === 'midi' ? 'mid' : 'bin'),
                  mime,
                  url: `data:${mime};base64,${entry.payload}`,
                  blob: new Blob([base64Bytes(entry.payload)], { type: mime })
                };
              });
          }
        }
      }
      const settingsJson = JSON.stringify(submittedSettings, null, 2);
      const settingsUrl = URL.createObjectURL(new Blob([settingsJson], {
        type: 'application/json'
      }));
      clearOutput();
      outputAudio = nextAudio;
      outputArtifacts = nextArtifacts;
      outputText = nextText;
      outputJson = nextJson;
      outputSettings = { url: settingsUrl, filename: `${submittedSettings.model.id}-${Date.now()}.settings.json` };
      outputModelId = submittedSettings.model.id;
      {
        const entry: GenerationHistoryEntry = {
          id: nextGenerationId++,
          modelId: outputModelId,
          task: submittedSettings.model.task,
          label: submittedSettings.model.display_name,
          createdAt: new Date().toISOString(),
          seed: resolvedSeed,
          audio: nextAudio,
          artifacts: nextArtifacts,
          text: nextText,
          json: nextJson,
          settings: outputSettings,
          settingsJson
        };
        generationHistory = [entry, ...generationHistory];
        selectedGenerationId = entry.id;
        trimGenerationHistory($uiConfiguration.historyLimit);
      }
      historyError = '';
      outputCommitted = true;
      await autoSaveGeneration({
        modelId: outputModelId,
        audio: nextAudio,
        artifacts: nextArtifacts,
        settingsJson
      });
      if (autoPlayOutput && !streamedAudioPlayed && !playbackWarning && nextPlaybackAudio) {
        try {
          await playback.push(typeof nextPlaybackAudio === 'string'
            ? base64Bytes(nextPlaybackAudio).buffer : await nextPlaybackAudio.arrayBuffer());
        } catch (error) {
          if ((error as Error)?.name === 'AbortError') throw error;
          playbackWarning = error instanceof Error ? error.message : String(error);
        }
      }
      const elapsed = ((performance.now() - started) / 1000).toFixed(2);
      warningStatus = '';
      errorStatus = '';
      status = tr('status.completeIn', { seconds: elapsed });
      log(status);
    } catch (error) {
      playback.stop();
      if ((error as Error)?.name === 'AbortError') {
        status = 'Cancelled.';
        warningStatus = '';
        errorStatus = '';
      } else {
        status = error instanceof Error ? error.message : String(error);
        warningStatus = error instanceof StatusWarning ? status : '';
        errorStatus = error instanceof StatusWarning ? '' : status;
        log(`Request failed: ${status}`);
      }
    } finally {
      if (generationTimer !== null) window.clearInterval(generationTimer);
      generationTimer = null;
      if (!outputCommitted) {
        for (const output of nextAudio) URL.revokeObjectURL(output.url);
        for (const artifact of nextArtifacts) URL.revokeObjectURL(artifact.url);
      }
      pendingLiveAudio = [];
      liveAudioReady = false;
      running = false;
      aborter = null;
      // A configured entry loads with its first request; show it as resident.
      if (isConfiguredEntry(selected) && !isLoaded) refresh();
    }
  }

  function cancel() {
    ++playbackGeneration;
    playback.stop();
    aborter?.abort();
  }

  function handleShortcut(event: KeyboardEvent) {
    if (tab === 'library' || tab === 'apps') return;
    if (event.key === 'Escape' && folderBrowserOpen) {
      folderBrowserOpen = false;
      return;
    }
    if ((event.ctrlKey || event.metaKey) && event.key === 'Enter' && !running) {
      event.preventDefault();
      if (tab === 'arena') arenaComponent?.runArena();
      else run();
    }
  }

  function openPage(next: typeof tab) {
    if (next === tab) return;
    if (tab === 'library' && !library?.canClose()) return;
    if (tab === 'apps' && !appsPage?.canClose()) return;
    tab = next;
  }

  async function refreshInstallJobs() {
    if (!server?.ui_management) return;
    try {
      const jobs = await modelInstallJobs();
      const incoming: Record<string, ModelInstallJob> = {};
      for (const job of jobs) {
        const failureKey = job.finished_at_ms || -1;
        if (job.state === 'failed' && dismissedInstallFailures[job.id] === failureKey) {
          continue;
        }
        const local = installJobs[job.id];
        incoming[job.id] = {
          ...job,
          total_bytes: job.total_bytes || local?.total_bytes || 0
        };
      }
      // Preserve a just-created local job if a status request races the server's
      // worker registration. This keeps the progress row visible from the click
      // until the authoritative job appears in a later poll.
      installJobs = { ...installJobs, ...incoming };
      for (const job of Object.values(incoming)) {
        if (job.state !== 'failed') continue;
        const failureKey = job.finished_at_ms || -1;
        if (reportedInstallFailures[job.id] === failureKey) continue;
        reportedInstallFailures = { ...reportedInstallFailures, [job.id]: failureKey };
        const owner = catalog.find((entry) => entry.install_packages?.some((choice) => choice.id === job.id));
        const choice = owner?.install_packages?.find((candidate) => candidate.id === job.id);
        const targetLabel = owner
          ? `${owner.display_name}${choice ? ` ${choice.label}` : ''}`
          : job.id;
        const reason = job.message?.trim() || 'Model installation failed';
        status = `${targetLabel} download failed: ${reason}`;
        errorStatus = status;
        log(status);
      }
      let refreshInventory = false;
      for (const entry of catalog) {
        let newlyCompleted = false;
        const completedJobs = entryInstallJobs(entry, installJobs).filter((job) => job.state === 'complete');
        for (const job of completedJobs) {
          const known = packageSizes[job.id];
          if (known && !known.installed) {
            packageSizes = { ...packageSizes, [job.id]: { ...known, installed: true } };
          }
          if (job.finished_at_ms > (refreshedInstallFinishes[job.id] || 0)) {
            refreshedInstallFinishes = {
              ...refreshedInstallFinishes,
              [job.id]: job.finished_at_ms
            };
            refreshInventory = true;
            newlyCompleted = true;
          }
        }
        if (newlyCompleted && entry.id === selectedId) await inspectPath();
      }
      if (refreshInventory) {
        packageSizeState = 'idle';
        await refreshPackageSizes();
      }
      const active = Object.values(installJobs).some((job) =>
        job.state === 'queued' || job.state === 'running' || job.state === 'cancelling');
      if (active && installPoll === null) {
        installPoll = window.setInterval(refreshInstallJobs, 1500);
      } else if (!active && installPoll !== null) {
        window.clearInterval(installPoll);
        installPoll = null;
      }
    } catch (error) {
      log(`Installer status unavailable: ${error instanceof Error ? error.message : error}`);
    }
  }

  async function installPackage(entry: CatalogEntry, choice: InstallPackageChoice, overwrite = false) {
    if (packageSizes[choice.id]?.installed && !overwrite) return;
    const existing = installJobs[choice.id];
    if (existing && ['queued', 'running', 'cancelling'].includes(existing.state)) return;
    const expectedSize = packageSizes[choice.id]?.size_bytes;
    const verb = overwrite ? 'Update' : 'Download';
    const confirmed = window.confirm(
      `${verb} ${entry.display_name} ${choice.label}` +
      `${expectedSize ? ` (${formatBytes(expectedSize)})` : ''}?`
    );
    if (!confirmed) return;
    rememberPackageChoice(entry, choice);
    if (choice.id in dismissedInstallFailures) {
      const nextDismissed = { ...dismissedInstallFailures };
      delete nextDismissed[choice.id];
      dismissedInstallFailures = nextDismissed;
    }
    status = `Starting ${choice.label} installation for ${entry.display_name}...`;
    errorStatus = '';
    const expectedBytes = packageSizes[choice.id]?.size_bytes || 0;
    installJobs = {
      ...installJobs,
      [choice.id]: {
        id: choice.id,
        state: 'queued',
        message: 'Sending installation request…',
        exit_code: -1,
        downloaded_bytes: 0,
        total_bytes: expectedBytes,
        progress_percent: 0,
        started_at_ms: 0,
        finished_at_ms: 0
      }
    };
    try {
      if (installPoll === null) {
        installPoll = window.setInterval(refreshInstallJobs, 1000);
      }
      const job = await installModelPackage({ id: choice.id, overwrite });
      installJobs = {
        ...installJobs,
        [job.id]: { ...job, total_bytes: job.total_bytes || expectedBytes }
      };
      await refreshInstallJobs();
      if (installJobs[choice.id]?.state !== 'failed') {
        status = `${entry.display_name} ${choice.label} installation is running in the background.`;
        log(status);
      }
    } catch (error) {
      const reason = error instanceof Error ? error.message : String(error);
      const finishedAt = Date.now();
      status = `${entry.display_name} ${choice.label} download failed: ${reason}`;
      errorStatus = status;
      reportedInstallFailures = { ...reportedInstallFailures, [choice.id]: finishedAt };
      installJobs = {
        ...installJobs,
        [choice.id]: {
          id: choice.id,
          state: 'failed',
          message: reason,
          exit_code: -1,
          downloaded_bytes: 0,
          total_bytes: expectedBytes,
          progress_percent: -1,
          started_at_ms: 0,
          finished_at_ms: finishedAt
        }
      };
      log(status);
    }
  }

  function dismissInstallFailure(job: ModelInstallJob) {
    dismissedInstallFailures = {
      ...dismissedInstallFailures,
      [job.id]: job.finished_at_ms || -1
    };
    const nextJobs = { ...installJobs };
    delete nextJobs[job.id];
    installJobs = nextJobs;
  }


  async function stopPackageDownload(entry: CatalogEntry, job: ModelInstallJob) {
    if (!['queued', 'running', 'cancelling'].includes(job.state)) return;
    status = `Stopping ${entry.display_name} download...`;
    try {
      const stopped = await stopModelInstall(job.id);
      installJobs = { ...installJobs, [stopped.id]: stopped };
      if (installPoll === null) installPoll = window.setInterval(refreshInstallJobs, 500);
      status = `${entry.display_name} download is stopping. Staging files will be removed automatically.`;
      log(status);
    } catch (error) {
      status = error instanceof Error ? error.message : String(error);
      errorStatus = status;
      installJobs = {
        ...installJobs,
        [job.id]: {
          ...job,
          state: 'failed',
          message: status,
          finished_at_ms: Date.now()
        }
      };
    }
  }

  async function cleanPartialDownload(entry: CatalogEntry, job: ModelInstallJob) {
    if (['queued', 'running', 'cancelling'].includes(job.state)) return;
    status = `Cleaning partial ${entry.display_name} download...`;
    try {
      const result = await cleanPartialModelInstall(job.id);
      installJobs = {
        ...installJobs,
        [job.id]: {
          ...job,
          state: 'cleaned',
          message: result.message,
          downloaded_bytes: 0,
          total_bytes: 0,
          progress_percent: 100,
          finished_at_ms: Date.now()
        }
      };
      status = result.message;
      log(status);
    } catch (error) {
      status = error instanceof Error ? error.message : String(error);
      errorStatus = status;
      installJobs = {
        ...installJobs,
        [job.id]: {
          ...job,
          state: 'failed',
          message: status,
          finished_at_ms: Date.now()
        }
      };
    }
  }

  async function removePackage(entry: CatalogEntry, choice: InstallPackageChoice) {
    if (!packageSizes[choice.id]?.installed) return;
    const confirmed = window.confirm(
      `Delete ${entry.display_name} ${choice.label}?\n\nOnly this package precision will be removed.`
    );
    if (!confirmed) return;
    status = `Deleting ${entry.display_name} ${choice.label}...`;
    try {
      if (packageIsResident(entry, choice)) {
        status = `Unloading ${entry.display_name} ${choice.label} before deletion...`;
        await unloadModel(entry.id);
        await refresh();
      }
      const result = await deleteModelPackage(choice.id);
      packageSizes = {
        ...packageSizes,
        [choice.id]: { ...packageSizes[choice.id], installed: false }
      };
      const nextJobs = { ...installJobs };
      delete nextJobs[choice.id];
      installJobs = nextJobs;

      if (packageIsSelected(entry, choice)) {
        const replacement = (entry.install_packages || []).find((candidate) =>
          candidate.id !== choice.id && packageSizes[candidate.id]?.installed);
        const nextIds = { ...selectedPackageIds };
        if (replacement) nextIds[entry.id] = replacement.id;
        else delete nextIds[entry.id];
        selectedPackageIds = nextIds;
        localStorage.setItem('audiocpp.ui.packageIds', JSON.stringify(selectedPackageIds));
        if (entry.id === selectedId && !directModelPath) {
          modelPath = selectedModelPath(entry);
          syncPackageSessionControls();
        }
      }
      // Keep Studio synchronized even when its saved preference was stale or the
      // removed package shared a directory with another precision.
      reconcileSelectedPackageChoices(packageSizes);

      packageSizeState = 'idle';
      await refreshPackageSizes();
      if (entry.id === selectedId) {
        await inspectPath();
        clearUnavailableModelSelection();
      }
      status = result.message || `${entry.display_name} ${choice.label} deleted.`;
      log(status);
    } catch (error) {
      status = error instanceof Error ? error.message : String(error);
      log(`Package deletion failed: ${status}`);
    }
  }

  onMount(async () => {
    void supportsMp3().then((available) => {
      if (!available) return;
      try {
        const saved = JSON.parse(localStorage.getItem(exportKey) || '{}');
        if (saved.exportFormat === 'mp3') exportFormat = 'mp3';
        if (saved.mp3Mode === 'vbr') mp3Mode = 'vbr';
        if ([64,96,128,160,192,224,256,320].includes(saved.mp3Bitrate)) mp3Bitrate = saved.mp3Bitrate;
        if (Number.isInteger(saved.mp3Quality) && saved.mp3Quality >= 0 && saved.mp3Quality <= 9) mp3Quality = saved.mp3Quality;
      } catch { /* Ignore invalid preferences. */ }
      mp3Available = true;
    });
    try {
      loadUiConfiguration();
    } catch (error) {
      uiConfigurationError.set(error instanceof Error ? error.message : String(error));
      log(`Configuration could not be loaded: ${error instanceof Error ? error.message : error}`);
    }
    void loadAutoSaveDirectory();
    await clearLegacyUiCaches();
    themePreferenceQuery = window.matchMedia('(prefers-color-scheme: dark)');
    systemPrefersDark = themePreferenceQuery.matches;
    themePreferenceListener = (event) => {
      systemPrefersDark = event.matches;
      if (uiTheme === 'system') applyUiTheme();
    };
    themePreferenceQuery.addEventListener('change', themePreferenceListener);
    uiTheme = resolveUiTheme(localStorage.getItem(UI_THEME_STORAGE_KEY));
    applyUiTheme(uiTheme);
    const savedLanguage = localStorage.getItem('audiocpp.ui.language');
    uiLanguage = resolveUiLanguage(savedLanguage ? [savedLanguage] : navigator.languages);
    document.documentElement.lang = uiLanguage;
    try {
      const history = JSON.parse(localStorage.getItem('audiocpp.ui.modelsFolderHistory') || '[]');
      if (!Array.isArray(history) || history.some((path) => typeof path !== 'string' || !path.trim())) {
        throw new Error('Invalid models-folder history.');
      }
      modelsFolderHistory = [...new Set<string>(history)].slice(0, 10);
    } catch (error) {
      log(`Models folder history unavailable: ${error instanceof Error ? error.message : String(error)}`);
    }
    try {
      selectedPackageIds = JSON.parse(localStorage.getItem('audiocpp.ui.packageIds') || '{}');
    } catch {
      selectedPackageIds = {};
    }
    // Path-based preferences could select several packages sharing one directory.
    // Package IDs are unambiguous; discard the legacy preference after migration.
    localStorage.removeItem('audiocpp.ui.packagePaths');
    const stored = localStorage.getItem('audiocpp.ui.model');
    if (stored) selectedId = stored;
    selected = activeCatalog.find((entry) => entry.id === selectedId) || activeCatalog[0] || catalog[0];
    quickStartVoice = '';
    configuredVoices = [];
    activeWorkflow = workflowForEntry(selected);
    if (selectedId) workflowSelections = { ...workflowSelections, [activeWorkflow]: selectedId };
    resetParams();
    await refresh();
    if (paramSpecs.some((spec) => spec.group === 'lora')) resetParams();
    if (server?.ui_management) {
      try {
        const root = await getModelsRoot();
        acceptModelsRoot(root);
      } catch (error) {
        status = error instanceof Error ? error.message : String(error);
        errorStatus = status;
        log(`Models folder unavailable: ${status}`);
      }
    }
    modelPath = selectedModelPath(selected);
    if (server?.ui_management) {
      await refreshPackageSizes();
      await inspectPath();
      if (clearUnavailableModelSelection()) {
        status = 'No installed model is selected. Choose a downloaded model or install one from the Models tab.';
      }
    } else {
      installed = Boolean(selectedId);
    }
    await refreshVoices();
    await refreshConfiguredVoices();
    await refreshInstallJobs();
  });

  onDestroy(() => {
    playback.close();
    if (generationTimer !== null) window.clearInterval(generationTimer);
    clearOutput();
    for (const entry of generationHistory) releaseGeneration(entry);
    aborter?.abort();
    recorder?.state === 'recording' && recorder.stop();
    liveStopRequested = true;
    liveRecorder?.state === 'recording' && liveRecorder.stop();
    recordingStream?.getTracks().forEach((track) => track.stop());
    liveStream?.getTracks().forEach((track) => track.stop());
    if (installPoll !== null) window.clearInterval(installPoll);
    if (packageSizePoll !== null) window.clearInterval(packageSizePoll);
    if (themePreferenceQuery && themePreferenceListener) {
      themePreferenceQuery.removeEventListener('change', themePreferenceListener);
    }
  });
</script>

<svelte:head><title>{running ? `${generationElapsedSeconds.toFixed(1)} s · audio.cpp · Native Studio` : 'audio.cpp · Native Studio'}</title></svelte:head>
<svelte:window on:keydown={handleShortcut} />

<header class="topbar">
  <div class="brand">
    <div class="mark">A</div>
    <div>
      <strong>audio.cpp</strong>
      <span>{tr('app.nativeStudio')}</span>
    </div>
  </div>
  <nav aria-label={tr('nav.primary')}>
    <button class:active={tab === 'studio'} on:click={openStudioPage}>{tr('nav.studio')}</button>
    <button class:active={tab === 'apps'} disabled={running || loadingModel || restoringHistory || Boolean(recorder) || liveRecording}
      on:click={() => openPage('apps')}>{tr('nav.apps')}</button>
    <button class:active={tab === 'arena'} on:click={() => openPage('arena')}>{tr('nav.arena')}</button>
    <button class:active={tab === 'library'} disabled={running || restoringHistory || Boolean(recorder) || liveRecording}
      on:click={() => openPage('library')}>{tr('nav.library')}</button>
    {#if server?.ui_management !== false}
      <button class:active={tab === 'models'} on:click={openModelsPage}>{tr('nav.models')}</button>
    {/if}
    <button class:active={tab === 'logs'} on:click={() => openPage('logs')}>{tr('nav.runtime')}</button>
    <button class:active={tab === 'configuration'} disabled={restoringHistory}
      on:click={() => openPage('configuration')}>{tr('nav.configuration')}</button>
  </nav>
  <label class="language-picker">
    <span>{tr('language.label')}</span>
    <select value={uiLanguage} aria-label={tr('language.label')}
      on:change={(event) => chooseUiLanguage(event.currentTarget.value)}>
      {#each uiLanguages as language}
        <option value={language.code}>{language.name}</option>
      {/each}
    </select>
  </label>
  <label class="theme-picker">
    <span>{tr('theme.label')}</span>
    <select value={uiTheme} aria-label={tr('theme.label')}
      on:change={(event) => chooseUiTheme(event.currentTarget.value)}>
      {#each uiThemes as theme}
        <option value={theme.id}>{tr(`theme.${theme.id}`, {}, theme.label)}</option>
      {/each}
    </select>
  </label>
  <div class="server-pill" class:online={server?.status === 'ok'}>
    <i></i>{server?.backend || 'offline'}
  </div>
</header>

<main>
  {#if appsOpened}<div hidden={tab !== 'apps'}><Apps bind:this={appsPage} active={tab === 'apps'} on:models={event => { openModelsPage(); modelSearch = event.detail.search; modelTask = event.detail.task; }}/></div>{/if}
  {#if tab === 'studio'}
    <nav class="workflow-tabs" aria-label={tr('nav.workflows')}>
      {#each workflowTabs as workflow}
        <button class:active={activeWorkflow === workflow.id}
          disabled={restoringHistory}
          on:click={() => chooseWorkflow(workflow.id)}>
          {workflowLabel(workflow.id, workflow.label, tr)}
          <small>{activeCatalog.filter((entry) => workflowForEntry(entry) === workflow.id).length}</small>
        </button>
      {/each}
    </nav>

    <section class="hero studio-heading">
      <div>
        <p class="eyebrow">{tr('studio.eyebrow')}</p>
        <h1>{selectedId ? localizedTaskLabel(selected?.task, tr, selected) : tr('studio.title')}</h1>
        <p>{tr(`studio.subtitle.${activeWorkflow === 'conversion' ? 'vc' : activeWorkflow === 'separation' ? 'sep' : activeWorkflow}`)}</p>
      </div>
      <span class="studio-model-status" class:ready={isLoaded}>{selectedId ? (isLoaded ? tr('studio.resident') : installed === false ? tr('studio.notInstalled') : tr('studio.available')) : tr('studio.chooseInstalled')}</span>
    </section>

    <div class="studio-grid">
      <aside class="model-rail studio-model-toolbar" aria-label={tr('studio.model')}>
        <div class="studio-model-picker">
        <label for="model">{tr('studio.model')}</label>
        <select id="model" bind:value={selectedId} disabled={modelInventoryLoading || restoringHistory}
          on:change={(event) => chooseModel(event.currentTarget.value)}>
          <option value="">{tr('studio.noModel')}</option>
          {#each activeWorkflowSpec.tasks as task}
            {@const entries = workflowModels.filter((entry) => entry.task === task)}
            {#if entries.length}
              <optgroup label={localizedTaskLabel(task, tr)}>
                {#each entries as entry}
                  <option value={entry.id} disabled={!selectableModelIds.has(entry.id)}>
                    {entry.display_name}{selectableModelIds.has(entry.id) ? '' : ` — ${tr('studio.notDownloaded')}`}
                  </option>
                {/each}
              </optgroup>
            {/if}
          {/each}
        </select>

        <div class="path-state">
          <span class:good={installed === true} class:bad={installed === false}>
            {!selectedId ? tr('studio.noModel') : installed === true ? tr('studio.pathFound') : installed === false ? tr('studio.pathMissing') : tr('studio.pathUnknown')}
          </span>
          <span>{selectedId ? tr('studio.estimatedVram', { value: selected?.min_vram_gb || '?' }) : tr('studio.vram')}</span>
        </div>
        </div>

        <div class="studio-model-packages">
        {#if selected.family === 'builtin_audio_utils' && server?.ui_management && !isConfiguredEntry(selected)}
          <label for="utility-weights">{tr('studio.weightsPath')}</label>
          <input id="utility-weights" bind:value={modelPath} on:change={inspectPath} disabled={isLoaded || loadingModel || running} />
          <a class="utility-weights-link" href={selected.weights_url} target="_blank" rel="noreferrer">{tr('studio.downloadWeights')}</a>
        {/if}

        {#if selectedId && (selected.install_packages || []).length && !replacesGenericControls.packageButtons}
          {#if activePack}
            <select aria-label="Language pack" value={activePack} disabled={loadingModel || running}
              on:change={(event) => {
                const pack = event.currentTarget.value;
                const choice = selected.install_packages?.find(p => tinyAsrPack(p.path) === pack && packageIsAvailable(selected, p));
                if (choice) void toggleStudioPackage(choice);
              }}>
              {#each [...new Set(selected.install_packages?.map(p => tinyAsrPack(p.path)))] as pack}
                <option value={pack} disabled={!selected.install_packages?.some(p => tinyAsrPack(p.path) === pack && packageIsAvailable(selected, p, loadedModels, packageSizes))}>
                  {pack.toUpperCase()}
                </option>
              {/each}
            </select>
          {/if}
          <div class="studio-package-buttons" aria-label={tr('studio.format')}>
            {#each studioPackageSlots(selected).filter(slot => !activePack || (slot.choice && tinyAsrPack(slot.choice.path) === activePack)) as slot}
              {@const choice = slot.choice}
              {@const available = Boolean(choice && packageIsAvailable(selected, choice, loadedModels, packageSizes))}
              {@const resident = Boolean(choice && packageIsResident(selected, choice, loadedModels))}
              <button class:resident class:selected-package={Boolean(choice && available &&
                  packageIsSelected(selected, choice))}
                disabled={loadingModel || !available}
                title={choice?.load_target_error || (!resident && !choice?.load_target ? 'Package load target is not ready' : tr(resident ? 'studio.unloadPackage' : available ? 'studio.loadPackage' :
                  'studio.packageNotDownloaded', { package: choice?.label || slot.label }))}
                on:click={() => choice && toggleStudioPackage(choice)}>
                {activePack && choice ? choice.precision.toUpperCase() : choice?.label || slot.label}
              </button>
            {/each}
          </div>
        {:else}
          <button class="single-model-toggle" class:resident={isLoaded}
            disabled={!selectedId || loadingModel || modelPanelUploading || installed === false ||
              (!isLoaded && !packageLoadReady) ||
              (isConfiguredEntry(selected) && !isLoaded)}
            title={selectedLoadChoice?.load_target_error || (!packageLoadReady ? 'Package load target is not ready' :
              isConfiguredEntry(selected) && !isLoaded ? tr('studio.serverConfigured') :
              isLoaded ? tr('studio.unload') : tr('studio.load'))}
            on:click={toggleSingleModel}>
            {isConfiguredEntry(selected) ? (loadingModel ? tr('studio.working') : isLoaded ? tr('studio.bundledLoaded') : tr('studio.configured')) :
              loadingModel ? tr('studio.working') : isLoaded ? tr(selected.family === 'builtin_audio_utils' ? 'studio.unload' : 'studio.bundledLoaded') : tr('studio.load')}
          </button>
        {/if}

        </div>

        {#if selectedId && (selected?.input_hint_en || selected?.input_hint)}
          <div class="hint">{localizedModelHint(selected, tr)}</div>
        {/if}
      </aside>

      <section class="controls">
        {#if selectedId}
        <div class="section-title">
          <div><span>{tr('request.label')}</span><h2>{tr('request.title')}</h2></div>
          <div class="studio-request-actions">
            <span class="task-chip">{selected?.task}</span>
            {#if !replacesGenericControls.settingsImport}
              <button type="button" class="settings-import" disabled={running || loadingModel || restoringHistory}
                on:click={() => settingsInput?.click()}><FolderOpen size={14} />{tr('settings.load')}</button>
            {/if}
          </div>
        </div>
        <input type="file" accept=".json,application/json" bind:this={settingsInput} hidden
          on:change={(event) => loadSettingsFile(event.currentTarget.files?.[0] || null)} />

        {#if showsText}
          <section class="studio-input-section">
          <label class="studio-section-label" for="text"><MessageSquare size={17} />{selected.task === 'gen' ? tr('request.prompt') : selected.task === 'align' ? tr('request.alignmentText') : tr('request.text')}</label>
          <textarea id="text" rows={selected.task === 'gen' ? 3 : 4} bind:value={text}
            placeholder={selected.task === 'gen' ? tr('request.soundPlaceholder') : tr('request.textPlaceholder')}></textarea>
          </section>
        {/if}

        {#if ['tts', 'clon'].includes(selected.task) && selected.family !== 'moss_ttsd' && !replacesGenericControls.chunking}
          <div class="long-text-row">
            <label class="toggle">
              <input type="checkbox" bind:checked={longText} />
              <span></span>{tr('request.splitLongText')}
            </label>
            <div>
              <label for="chunk-budget">{tr('request.charactersPerChunk')}</label>
              <input id="chunk-budget" type="number" min="40" max="10000" bind:value={chunkBudget}
                disabled={!longText} />
            </div>
          </div>
        {/if}

        {#if selected.family === 'ace_step'}
          <AceStepPanel modelId={selected.id} bind:text bind:lyrics bind:language bind:duration
            {seed} busy={running || loadingModel} bind:rewritingCaption bind:advancedValues
            adapterEditable={server?.ui_management === true && !isConfiguredEntry(selected)}
            onBrowseAdapter={(spec) => openFolderBrowser(modelsFolder, spec)}
            {paramSpecs} bind:outputText bind:outputJson bind:status bind:warningStatus bind:errorStatus
            {ensureLoaded} {requestOptions} {resolveRequestSeed} {setParameterValue} {log} {tr} />
        {:else if modelStudioPanel}
          <svelte:component
              this={modelStudioPanel}
              saveReplyMp3={exportFormat === 'mp3'
                ? (url: string, name: string) => downloadMp3({ url, id: name }, name + '.mp3')
                : undefined}
              {exporting}
              task={selected.task}
              bind:lyrics
              bind:seed
              bind:loraUploading
              busy={running || loadingModel || !packageLoadReady}
              {paramSpecs}
              {advancedValues}
              catalogEntries={activeCatalog}
              installPackages={selected?.install_packages || []}
              {packageSizes}
              uiManaged={Boolean(server?.ui_management && !isConfiguredEntry(selected) && !directModelPath)}
              {loadedModels}
              {server}
              modelId={selected.id}
              setPanelRunner={registerPanelRunner}
              modelPathFor={selectedModelPath}
              sessionOptionsFor={mergedSessionOptions}
              loadOptionsFor={mergedLoadOptions}
              loadTargetFor={packageTargetFor}
              refreshModels={selected.family === 'yue2' && isConfiguredEntry(selected)
                ? async () => { loadedModels = await models(); }
                : refresh}
              {log}
              {tr}
              {localizedParameterText}
              {setParameterValue}
              {sourceFile}
              {savedVoices}
              clearSource={clearSourceFile}
              sourceRecording={recordingTarget === 'source'}
              sourceRecordingBlocked={Boolean(recorder) || liveRecording}
              setSourceFile={(file: File | null) => sourceFile = file}
              startSourceRecording={() => startRecording('source')}
              stopSourceRecording={stopRecording} />
        {:else if selected.task === 'gen' && !['moss_soundeffect', 'magenta_realtime_3'].includes(selected.family)}
          <label for="lyrics">{tr('request.lyrics')} <span>{lyricsRequired ? tr('voice.required') : tr('request.optional')}</span></label>
          <textarea id="lyrics" rows="3" bind:value={lyrics} required={lyricsRequired}
            aria-required={lyricsRequired} placeholder="[Verse]…"></textarea>
        {/if}

        {#if selected.task === 'asr' && !['samsone', 'audio_flamingo', 'index_echo'].includes(selected.family)}
          <label class="studio-section-label" for="context"><FileText size={17} />{tr('request.context')} <span>{tr('request.contextHint')}</span></label>
          <textarea id="context" rows="2" bind:value={context}></textarea>
        {/if}

        {#if selected.task === 'vdes'}
          <label class="studio-section-label" for="instructions"><MessageSquare size={17} />{tr('request.voiceDescription')}</label>
          <textarea id="instructions" rows="2" bind:value={instructions}
            placeholder={tr('request.voiceDescriptionPlaceholder')}></textarea>
        {/if}

        <div class="field-grid">
          {#if ['tts', 'clon', 'asr', 'gen', 's2s', 'align', 'vdes'].includes(selected.task) && !replacesGenericControls.language && !['apollo', 'overtone', 'universr', 'moss_transcribe_diarize', 'builtin_audio_utils', 'sam_audio', 'samsone', 'gigaam_asr', 'maya1', 'owsm', 'owsm_ctc', 'index_echo', 'audio_flamingo', 'kugelaudio', 'reuse', 'realtime_reuse', 'voice_isolator', 'haas_asr', 'fluid_speech', 'phonon2_asr', 'underdog_bark3', 'sidon', 'hviske_asr_v6', 'voxtral_tts', 'zonos2', 'zonos3', 'zonos3_small', 'longcat_audiodit2', 'haru', 'magenta_realtime_3'].includes(selected.family)}
            <div>
              <label for="language">{tr('request.language')} {#if !languageChoices}<span>{tr('request.autoLanguage')}</span>{/if}</label>
              {#if ['moss_ttsd', 'moss_voicegen'].includes(selected.family)}
                <input id="language" bind:value={mossLanguage} placeholder="English" />
              {:else if languageChoices}
                <select id="language" bind:value={language}>
                  {#each languageChoices as code}<option value={code}>{code}</option>{/each}
                </select>
              {:else}
                <input id="language" bind:value={language} placeholder="auto" />
              {/if}
            </div>
          {/if}
          {#if ['tts', 'clon', 'gen', 's2s', 'vdes'].includes(selected.task) && !replacesGenericControls.seed && !['chotu_tts', 'apollo', 'builtin_audio_utils', 'reuse', 'realtime_reuse', 'voice_isolator', 'sidon', 'mossformer2'].includes(selected.family)}
            <div>
              <label for="seed">{tr('request.seed')} <span>{tr('request.randomSeed')}</span></label>
              <input id="seed" type="number" min="-1" max="4294967295" step="1" bind:value={seed} />
            </div>
          {/if}
          {#if supportsMaxTokens(selected) && !['kugelaudio', 'crisperwhisper', 'audio_flamingo', 'owsm', 'hviske_asr_v6', 'voxtral_tts', 'haas_asr', 'fluid_speech', 'phonon2_asr', 'underdog_bark3', 'nemotron_transcribe'].includes(selected.family)}
            <div>
              <label for="tokens">{tr('request.maxTokens')}</label>
              {#if selected.family in asrTokenDefaults}
                <input id="tokens" type="number" min={selected.family === 'canary_asr' ? 0 : 1}
                  max={selected.family === 'canary_asr' ? 1015 : selected.family === 'cohere_asr' ? 1014 : selected.family === 'cohere_asr2' ? 4090 : undefined}
                  bind:value={asrMaxTokens} />
              {:else}
                <input id="tokens" type="number" min="1" bind:value={maxTokens} />
              {/if}
            </div>
          {/if}
          {#if selected.task === 'gen' && !replacesGenericControls.duration && !(selected.family === 'magenta_realtime_3' && sourceFile)}
            <div>
              <label for="duration">{tr('request.duration')}{#if allowsAutoDuration} <span>{tr('request.autoDuration')}</span>{/if}</label>
              <input id="duration" type="number" min={selected.family === 'magenta_realtime_3' ? 0.04 : selected.family === 'moss_soundeffect' ? 0.1 : selected.family === 'ace_music' ? 0.08 : allowsAutoDuration ? -1 : 1} max={selected.family === 'moss_soundeffect' ? 30 : selected.family === 'ace_music' ? 600 : undefined} step={selected.family === 'magenta_realtime_3' ? 0.04 : selected.family === 'ace_music' ? 0.08 : 0.1} value={duration}
                on:input={(event) => setDuration(event.currentTarget.valueAsNumber)} />
              {#if selected.family === 'minimax_h3'}
                <small>{tr('request.minimaxFrames', { frames: Number(advancedValues.num_frames || 0) })}</small>
              {/if}
            </div>
          {/if}
        </div>

            {#if acceptsSource && selected.family !== 'liveavatar'}
              <section class="studio-input-section">
              <label class="studio-section-label" for="source"><AudioLines size={17} />{selected.family === 'magenta_realtime_3' ? 'Track to accompany' : tr('request.sourceAudio')} <span>{needsSource ? '' : `(${tr('request.optional')})`}</span></label>
              <input id="source" class="file file-native" type="file" accept="audio/*"
                bind:this={sourceInput}
                on:change={(event) => sourceFile = event.currentTarget.files?.[0] || null} />
          <label class="file-picker" for="source"><FolderOpen size={16} /><strong>{tr('file.choose')}</strong><span>{sourceFile?.name || tr('file.none')}</span></label>
          <div class="media-actions">
            {#if recordingTarget === 'source'}
              <button class="danger" type="button" on:click={stopRecording}><Square size={14} />{tr('request.stopRecording')}</button>
              <span class="recording-dot">{tr('request.recordingMicrophone')}</span>
            {:else}
              <button type="button" disabled={Boolean(recorder) || liveRecording}
                on:click={() => startRecording('source')}><Mic size={14} />{tr('request.recordMicrophone')}</button>
              <button class="studio-icon-button" type="button" disabled={!sourceFile} title={tr('file.clear')} aria-label={tr('file.clear')} on:click={clearSourceFile}><Trash2 size={15} /></button>
              {#if sourceFile}<span>{sourceFile.name}</span>{/if}
            {/if}
          </div>
          <MediaPreview file={sourceFile} kind="audio" label={tr('file.preview')} />
          {#if supportsLiveAsr}
            <div class="live-card">
              <div>
                <strong>{tr('request.liveTitle')}</strong>
                <small>{tr('request.liveDescription')}</small>
              </div>
              {#if liveRecording}
                <button class="danger" type="button" on:click={stopLiveTranscription}>{tr('request.stopLive')}</button>
              {:else}
                <button type="button" disabled={running || Boolean(recorder)}
                  on:click={startLiveTranscription}>{tr('request.startLive')}</button>
              {/if}
                </div>
              {/if}
              </section>
            {/if}

            {#if acceptsVideo}
              <section class="studio-input-section">
              <label class="studio-section-label" for="video"><Video size={17} />Video <span>{tr('request.optional')}</span></label>
              <input id="video" class="file file-native" type="file" accept="video/*"
                bind:this={videoInput}
                on:change={(event) => videoFile = event.currentTarget.files?.[0] || null} />
              <label class="file-picker" for="video"><strong>{tr('file.choose')}</strong><span>{videoFile?.name || tr('file.none')}</span></label>
              <div class="media-actions">
                <button type="button" disabled={!videoFile} on:click={clearVideoFile}>{tr('file.clear')}</button>
                {#if videoFile}<span>{videoFile.name}</span>{/if}
              </div>
              <MediaPreview file={videoFile} kind="video" label={tr('file.preview')} />
              </section>
            {/if}

            {#if (needsVoice || selected.family === 'kugelaudio') && !usesVibeVoiceSpeakerFiles && !replacesGenericControls.voice}
          <section class="studio-input-section studio-voice-section" aria-label={tr('voice.reference')}>
          <h3 class="studio-section-label"><User size={17} />{tr('voice.reference')}</h3>
            <VoicePicker id="quick-start-voice" value={savedVoiceId ? `saved:${savedVoiceId}` : quickStartVoice ? `preset:${quickStartVoice}` : ''}
              presets={allowsQuickStartVoice ? quickStartVoices : []}
              savedVoices={selected.family === 'kugelaudio' ? [] : savedVoices}
              presetLabel={usesBuiltInVoiceSelector || selected.family === 'kugelaudio' ? tr('voice.preset') : server?.ui_management === false || !quickStartVoicesAreDemos ? tr('voice.configured') : tr('voice.quickStart')}
              emptyLabel={tr('voice.useReference')} allowEmpty={selected.family !== 'kugelaudio'}
              {tr} onselect={chooseStudioVoice} />
          {#if allowsQuickStartVoice && quickStartVoices.length}
            {#if quickStartVoice}
              {#if !usesBuiltInVoiceSelector && selected.family !== 'kugelaudio'}<div class="quick-voice-note">
                {tr('voice.bundledNote')}
              </div>{/if}
              {#if quickStartVoicePreview}
                <MediaPreview src={quickStartVoicePreview} name={quickStartVoice} kind="audio" label={tr('file.preview')} />
              {/if}
            {/if}
          {/if}
          {#if !usesBuiltInVoiceSelector || !quickStartVoice}
            <div class="reference-input-grid">
              <div>
                <label for="voice">{tr('voice.reference')} <span>{referenceVoiceRequired ? tr('voice.required') : tr('voice.optional')}</span></label>
                <input id="voice" class="file file-native" type="file" accept="audio/*"
                  bind:this={voiceInput}
                  on:change={(event) => chooseVoiceReference(event.currentTarget.files?.[0] || null)} />
                <label class="file-picker" for="voice"><FolderOpen size={16} /><strong>{tr('file.choose')}</strong><span>{voiceFile?.name || tr('file.none')}</span></label>
              </div>
              {#if !['auk', 'haru', 'voxtream3'].includes(selected.family)}
                <div>
                  <label for="reference-file">{tr('voice.referenceText')} <span>.txt</span></label>
                  <input id="reference-file" class="file file-native" type="file" accept=".txt,text/plain"
                    bind:this={referenceTextInput}
                    on:change={(event) => chooseReferenceText(event.currentTarget.files?.[0] || null)} />
                  <label class="file-picker" for="reference-file"><FileText size={16} /><strong>{tr('file.choose')}</strong><span>{referenceTextFile?.name || tr('file.none')}</span></label>
                </div>
              {/if}
            </div>
          {/if}
          {#if !usesBuiltInVoiceSelector || !quickStartVoice}
            <div class="media-actions">
              {#if recordingTarget === 'voice'}
                <button class="danger" type="button" on:click={stopRecording}>{tr('request.stopRecording')}</button>
                <span class="recording-dot">{tr('voice.recording')}</span>
              {:else}
                <button type="button" disabled={Boolean(recorder) || liveRecording}
                  on:click={() => startRecording('voice')}><Mic size={14} />{tr('request.recordMicrophone')}</button>
                <button type="button"
                  disabled={!quickStartVoice && !savedVoiceId && !voiceFile && !referenceTextFile && !referenceText.trim()}
                  on:click={clearVoiceReference}>{tr('voice.clearReference')}</button>
                {#if voiceFile}<span>{voiceFile.name}</span>{/if}
              {/if}
            </div>
          {/if}
          {#if !usesBuiltInVoiceSelector || !quickStartVoice}
            <MediaPreview file={voiceFile} kind="audio" label={tr('file.preview')} />
            {#if !['auk', 'haru', 'voxtream3'].includes(selected.family)}
              <label for="reference">{tr('voice.transcript')}
                <span>{referenceTextRequired ? tr('voice.requiredClone') : tr('voice.recommendedClone')}</span>
              </label>
              <textarea id="reference" rows="2" bind:value={referenceText}
                placeholder={tr('voice.transcriptPlaceholder')}></textarea>
            {/if}
          {/if}
          </section>
        {/if}

        {#if selected.family === 'magenta_realtime_3'}
          <section class="studio-input-section">
            <label class="studio-section-label" for="style-audio">Style reference audio <span>{tr('request.optional')}</span></label>
            <input id="style-audio" class="file file-native" type="file" accept="audio/*" bind:this={voiceInput}
              on:change={(event) => chooseVoiceReference(event.currentTarget.files?.[0] || null)} />
            <label class="file-picker" for="style-audio"><FolderOpen size={16} /><strong>{tr('file.choose')}</strong><span>{voiceFile?.name || tr('file.none')}</span></label>
            <small>Replaces the text style prompt; the source track remains the accompaniment input.</small>
            <div class="media-actions"><button type="button" disabled={!voiceFile} on:click={clearVoiceReference}>{tr('file.clear')}</button></div>
            <MediaPreview file={voiceFile} kind="audio" label={tr('file.preview')} />
          </section>
        {/if}

        {#if usesVibeVoiceSpeakerFiles}
          <div class="vibevoice-speakers">
            <div class="studio-section-label"><Users size={17} />{tr('voice.speakerReferences')} <span>{tr('voice.upToFour')}</span></div>
            <div class="reference-input-grid">
              {#each [0, 1, 2, 3] as speaker}
                <div>
                  <label for={'vibevoice-speaker-' + speaker}>{tr('voice.speaker', { number: speaker + 1 })}</label>
                  <input id={'vibevoice-speaker-' + speaker} class="file file-native" type="file" accept="audio/*"
                    bind:this={vibeVoiceSpeakerInputs[speaker]}
                    on:change={(event) => chooseVibeVoiceSpeaker(speaker, event.currentTarget.files?.[0] || null)} />
                  <label class="file-picker" for={'vibevoice-speaker-' + speaker}>
                    <strong>{tr('file.choose')}</strong>
                    <span>{vibeVoiceSpeakerFiles[speaker]?.name || tr('file.none')}</span>
                  </label>
                  <div class="media-actions">
                    <button type="button" disabled={!vibeVoiceSpeakerFiles[speaker]}
                      on:click={() => clearVibeVoiceSpeaker(speaker)}>{tr('file.clear')}</button>
                  </div>
                  <MediaPreview file={vibeVoiceSpeakerFiles[speaker]} kind="audio" label={tr('file.preview')} />
                </div>
              {/each}
            </div>
            {#if selected.family === 'moss_ttsd'}
              <label for="dialogue-reference">{tr('voice.transcript')}</label>
              <textarea id="dialogue-reference" rows="2" bind:value={referenceText}
                placeholder={tr('voice.dialoguePlaceholder')}></textarea>
            {/if}
          </div>
        {/if}

        {#if selected.family === 'ace_music' || usesYue2Request}
          {#key selected.id}
            <MusicArtifacts ace={selected.family === 'ace_music'} streaming={useStreamOutput}
              busy={running || loadingModel} bind:values={advancedValues} />
          {/key}
        {/if}

        {#if loraParamSpecs.length}
          <LoraControls specs={loraParamSpecs} values={advancedValues}
            editable={server?.ui_management === true && !isConfiguredEntry(selected)}
            busy={running || loadingModel} onChange={setParameterValue}
            onBrowse={(spec) => openFolderBrowser(modelsFolder, spec)} />
        {/if}

        {#if genericParamSpecs.length && !replacesGenericControls.params}
          <details class="studio-options">
            <summary><SlidersHorizontal size={16} />{tr('options.modelParameters')} <span>{genericParamSpecs.length}</span></summary>
            <div class="parameter-grid">
              {#each genericParamSpecs as spec}
                <div class:wide={spec.type === 'text'}>
                  <label for={'param-' + spec.name}>{localizedParameterText(spec, 'label', tr)}</label>
                  {#if spec.type === 'bool'}
                    <label class="toggle">
                      <input id={'param-' + spec.name} type="checkbox"
                        checked={Boolean(advancedValues[spec.name])}
                        on:change={(event) => setParameterValue(spec, event.currentTarget.checked)} />
                      <span></span>{advancedValues[spec.name] ? tr('common.enabled') : tr('common.disabled')}
                    </label>
                  {:else if spec.type === 'choice'}
                    <select id={'param-' + spec.name} value={String(advancedValues[spec.name] ?? '')}
                      on:change={(event) => setParameterValue(spec, event.currentTarget.value)}>
                      {#each spec.choices || [] as choice}<option value={choice}>{choice}</option>{/each}
                    </select>
                  {:else if spec.type === 'slider'}
                    <div class="range">
                      <input id={'param-' + spec.name} type="range" min={spec.minimum} max={spec.maximum} step={spec.step}
                        value={Number(advancedValues[spec.name] ?? spec.default)}
                        on:input={(event) => setParameterValue(spec, event.currentTarget.valueAsNumber)} />
                      <output>{String(advancedValues[spec.name])}</output>
                    </div>
                  {:else if spec.type === 'text' && (spec.lines || 1) > 1}
                    <textarea id={'param-' + spec.name} rows={spec.lines}
                      value={String(advancedValues[spec.name] ?? '')}
                      placeholder={localizedParameterText(spec, 'placeholder', tr)}
                      on:input={(event) => setParameterValue(spec, event.currentTarget.value)}></textarea>
                  {:else}
                    <input id={'param-' + spec.name} type={spec.type === 'number' ? 'number' : 'text'}
                      min={spec.minimum} max={spec.maximum} step={spec.step}
                      value={String(advancedValues[spec.name] ?? '')}
                      placeholder={localizedParameterText(spec, 'placeholder', tr)}
                      on:input={(event) => setParameterValue(spec, spec.type !== 'number' ? event.currentTarget.value
                        : event.currentTarget.value === '' ? '' : event.currentTarget.valueAsNumber)} />
                  {/if}
                  {#if localizedParameterText(spec, 'info', tr)}<small>{localizedParameterText(spec, 'info', tr)}</small>{/if}
                </div>
              {/each}
            </div>
          </details>
        {/if}

        {#if !replacesGenericControls.advancedJson}
          <details class="studio-options">
            <summary><Code size={16} />{tr('options.additional')} <span>JSON</span></summary>
            <textarea class="code" rows="3" bind:value={advancedJson}></textarea>
          </details>
        {/if}

        {#if mp3Available && (audioExportTasks.has(selected.task) || outputAudio.length)}
          <AudioExport bind:format={exportFormat} bind:mode={mp3Mode} bind:bitrate={mp3Bitrate}
            bind:quality={mp3Quality} disabled={running || exporting} />
        {/if}
        {#if !usesPanelRequest || selected.task !== 'asr'}
          <div class="studio-request-actions studio-playback-controls">
            {#if !usesPanelRequest && canStreamOutput}
              <label class="toggle"><input type="checkbox" bind:checked={streamOutput} disabled={running} /><span></span>{tr('run.streamingMode')}</label>
            {/if}
            {#if selected.task !== 'asr'}
              {#if !usesPanelRequest}
                <label class="toggle"><input type="checkbox" bind:checked={autoplay} disabled={running} /><span></span>{tr('run.autoPlay')}</label>
              {/if}
              <label class="toggle"><input type="checkbox" checked={$uiConfiguration.autoSave} on:change={(event) => setAutoSaveEnabled(event.currentTarget.checked)} disabled={running} /><span></span>{tr('run.autoSave')}</label>
              {#if $uiConfiguration.autoSave && $autoSaveDirectory.folderName && $autoSaveDirectory.permission !== 'granted'}
                <button type="button" disabled={running} on:click={() => void requestAutoSaveDirectoryPermission()}>{tr('configuration.grantAccess')}</button>
              {/if}
            {/if}
            {#if !usesPanelRequest && running && liveAudioReady && !livePlaybackStart}<button on:click={playLiveAudio}>{tr('run.playLive')}</button>{/if}
            {#if !usesPanelRequest && playbackActive}<button on:click={() => playback.stop()}>{tr('run.stopPlayback')}</button>{/if}
          </div>
          {#if !usesPanelRequest && running && liveText}<pre aria-live="polite" aria-label={tr('result.streamingText')}>{liveText}</pre>{/if}
          {#if !usesPanelRequest && playbackWarning}<p role="status">{playbackWarning}</p>{/if}
        {/if}
        {#if selectedId && selectedResident && selectedSessionDrift}
          <div class="reload-prompt" role="status">
            <div>
              <strong>{tr('studio.reloadNeededTitle')}</strong>
              <small>{tr(isConfiguredEntry(selected) ? 'studio.reloadConfiguredHint' : 'studio.reloadNeededHint')}</small>
            </div>
            {#if server?.ui_management && !isConfiguredEntry(selected)}
              <button type="button" class="primary"
                disabled={loadingModel || running || modelPanelUploading || installed === false || !packageLoadReady}
                on:click={reloadForSettings}>
                <RefreshCw size={14} />{loadingModel ? tr('studio.working') : tr('studio.reloadNow')}
              </button>
            {/if}
          </div>
        {/if}
        <div class="runbar">
          <button class="run" disabled={!selectedId || running || loadingModel || rewritingCaption || restoringHistory || modelPanelUploading ||
            (!isLoaded && (installed === false || !packageLoadReady))} on:click={run}
            title={!selectedId ? tr('run.chooseModel') : !isLoaded && installed === false ? tr('run.installModel') : ''}>
            <Play size={15} /><span>{running ? tr('run.working') : tr('run.run')}</span>
            <kbd>Ctrl ↵</kbd>
          </button>
          <button disabled={!running} on:click={cancel}><Square size={14} />{tr('run.cancel')}</button>
          <div class="status" class:busy={running}
            class:warning={!running && status === warningStatus}
            class:error={!running && status === errorStatus}>
            {#if running}<strong style="font-variant-numeric: tabular-nums" aria-label={tr('run.elapsed')}>{generationElapsedSeconds.toFixed(1)} s · </strong>{/if}
            {localizedStatus(status, tr)}
          </div>
        </div>
        {:else}
          <div class="section-title">
            <div><span>{tr('request.label')}</span><h2>{tr('studio.noModel')}</h2></div>
          </div>
          <div class="empty-output">
            <p>{tr('studio.chooseInstalled')}</p>
          </div>
        {/if}
      </section>

      <section class="output">
        <div class="section-title">
          <div><span>{tr('result.label')}</span><h2>{tr('result.title')}</h2></div>
          {#if outputSettings}<a class="settings-download" href={outputSettings.url} download={outputSettings.filename}>{tr('settings.save')}</a>{/if}
          {#if outputAudio.length}<span class="task-chip">{outputAudio.length} {outputAudio.length === 1 ? tr('result.track') : tr('result.tracks')}</span>{/if}
        </div>
        {#if autoSaveWarning}<p class="auto-save-warning" role="status">{autoSaveWarning}</p>{/if}
        {#if autoSaveNotice}<p class="auto-save-notice" role="status">{autoSaveNotice}</p>{/if}
        {#if outputAudio.length}
          <div class="audio-list">
            {#each outputAudio as output}
              <article>
                <div>
                  <strong>{output.id}</strong>
                  {#if exportFormat === 'mp3'}
                    <button type="button" disabled={exporting} on:click={() => downloadMp3(output)}>Save MP3</button>
                  {:else}
                    <a href={output.url} download={`${outputModelId}-${selectedGenerationId || 'output'}-${output.id}.wav`}>{tr('result.saveWav')}</a>
                  {/if}
                </div>
                <audio controls src={output.url}></audio>
              </article>
            {/each}
          </div>
        {/if}
        {#if outputArtifacts.length}
          <div class="audio-list">
            {#each outputArtifacts as artifact}
              <article>
                <div><strong>{artifact.id}</strong><a href={artifact.url} download={`${outputModelId}-${selectedGenerationId || 'output'}-${artifact.id}.${artifact.extension}`}>{tr('result.saveArtifact', { format: artifact.extension.toUpperCase() })}</a></div>
                {#if artifact.mime.startsWith('video/')}
                  <MediaPreview src={artifact.url} name={`${selected.id}-${artifact.id}.${artifact.extension}`}
                    kind="video" label={tr('result.videoPreview')} />
                {/if}
              </article>
            {/each}
          </div>
        {/if}
        {#if !outputAudio.length && !outputArtifacts.length && !outputText && !outputJson}
          <div class="empty-output"><div class="wave">∿</div><p>{tr('result.empty')}</p></div>
        {/if}
        {#if outputText}<textarea class="transcript" readonly rows="7" value={outputText}></textarea>{/if}
        {#if outputJson}<details class="studio-response-details"><summary>Response JSON</summary><pre>{outputJson}</pre></details>{/if}
        {#if generationHistory.length}
          <details class="generation-history">
            <summary>{tr('history.title')} <span>{generationHistory.length}/{$uiConfiguration.historyLimit}</span></summary>
            {#if historyError}<div class="history-error" role="alert">{historyError}</div>{/if}
            <div class="history-actions"><button type="button" disabled={restoringHistory} on:click={clearGenerationHistory}>{tr('history.clear')}</button></div>
            <ul>
              {#each generationHistory as entry (entry.id)}
                <li class:active={selectedGenerationId === entry.id}>
                  <button type="button" class="history-select" aria-pressed={selectedGenerationId === entry.id}
                    disabled={restoringHistory} on:click={() => selectGeneration(entry, true)}>
                    <strong>{entry.label}</strong>
                    <small>{new Date(entry.createdAt).toLocaleTimeString()} · {localizedTaskLabel(entry.task)}{#if ['gen', 'tts', 'clon', 'vdes'].includes(entry.task)} · {tr('request.seed')} {entry.seed}{/if}</small>
                  </button>
                  <button type="button" title={tr('history.deleteRun', { id: entry.id })}
                    disabled={restoringHistory}
                    aria-label={tr('history.deleteRun', { id: entry.id })} on:click={() => deleteGeneration(entry.id)}>{tr('common.delete')}</button>
                </li>
              {/each}
            </ul>
          </details>
        {/if}
      </section>
    </div>
  {:else if tab === 'arena'}
    <Arena
      bind:this={arenaComponent}
      {activeCatalog}
      {loadedModels}
      {savedVoices}
      {server}
      {modelsFolder}
      {maxTokens}
      {entrySelectable}
      {studioPackageSlots}
      {packageIsAvailable}
      {supportsMaxTokens}
      {supportsRequestOption}
      {requiresRequestOption}
      {refresh}
      {log}
      {tr}
    />
  {:else if tab === 'models'}
    <ModelLibrary search={modelSearch} task={modelTask} groups={modelGroups} serverVersion={server?.version} {packageSizes} {installJobs} {packageSizeState}
      bind:modelsFolderInput {modelsFolder} {modelsFolderHistory} {defaultModelsFolder} {applyingModelsFolder} {modelsFolderIsDefault}
      {openFolderBrowser} {applyModelsFolder} {installPackage} {removePackage} {stopPackageDownload}
      {cleanPartialDownload} {dismissInstallFailure} {formatBytes} {installProgressLabel} {workflowForEntry}
      taskLabel={(entry) => localizedTaskLabel(entry.task, tr, entry)}
      workflows={workflowTabs.map((w) => ({ id: w.id, label: workflowLabel(w.id, w.filterLabel, tr) }))}
      openModel={(entry, choice) => {
        if (choice) rememberPackageChoice(entry, choice);
        chooseModel(entry.id, choice);
        tab = 'studio';
      }}
    />
  {:else if tab === 'library'}
    <Library bind:this={library}
      onchange={async () => {
        await refreshVoices();
        if (savedVoiceId && !savedVoices.some(voice => voice.id === savedVoiceId)) savedVoiceId = '';
      }} ontext={async (voice) => {
        await refreshVoices();
        chooseWorkflow('tts');
        chooseSavedVoice(voice.id);
        tab = 'studio';
      }}/>
  {:else if tab === 'configuration'}
    <Configuration {tr} />
  {:else if tab !== 'apps'}
    <section class="page-head"><p class="eyebrow">{tr('runtime.eyebrow')}</p><h1>{tr('runtime.title')}</h1><p>{tr('runtime.subtitle')}</p></section>
    <section class="panel log-panel">
      <div class="runtime-cards">
        <div><span>{tr('runtime.status')}</span><strong>{server?.status || 'offline'}</strong></div>
        <div><span>{tr('runtime.backend')}</span><strong>{server?.backend || '—'}</strong></div>
        <div><span>{tr('runtime.registered')}</span><strong>{loadedModels.length}</strong></div>
        <div><span>{tr('runtime.resident')}</span><strong>{loadedModels.filter((model) => model.loaded).length}</strong></div>
      </div>
      <p class="hint">{tr('runtime.serverLogNotice')}</p>
      <pre class="logs">{logs.length ? logs.join('\n') : tr('runtime.noEvents')}</pre>
    </section>
  {/if}
</main>

{#if folderBrowserOpen}
  <div class="folder-browser-backdrop">
    <div class="panel folder-browser-dialog" role="dialog" aria-modal="true" aria-labelledby="folder-browser-title">
      <header>
        <div><span>{tr('folder.eyebrow')}</span><h2 id="folder-browser-title">{folderBrowserTarget ? 'Select LoRA adapter directory' : tr('folder.title')}</h2></div>
        <button aria-label={tr('folder.closeLabel')} title={tr('common.close')} on:click={() => folderBrowserOpen = false}>{tr('common.close')}</button>
      </header>
      <div class="folder-browser-location">{folderBrowser?.current || tr('folder.loading')}</div>
      {#if folderBrowser?.roots.length}
        <div class="folder-browser-roots">
          {#each folderBrowser.roots as root}
            <button on:click={() => openFolderBrowser(root, folderBrowserTarget)}>{root}</button>
          {/each}
        </div>
      {/if}
      <div class="folder-browser-toolbar">
        <button disabled={!folderBrowser?.parent || folderBrowserLoading}
          on:click={() => openFolderBrowser(folderBrowser?.parent || '', folderBrowserTarget)}>{tr('folder.up')}</button>
        <button disabled={folderBrowserLoading}
          on:click={() => openFolderBrowser(folderBrowser?.current || '', folderBrowserTarget)}>{tr('common.refresh')}</button>
      </div>
      {#if folderBrowserError}
        <div class="folder-browser-error">{folderBrowserError}</div>
      {:else if folderBrowserLoading}
        <div class="folder-browser-empty">{tr('folder.loadingFolders')}</div>
      {:else if folderBrowser?.directories.length}
        <div class="folder-browser-list">
          {#each folderBrowser.directories as directory}
            <button title={directory.path} on:click={() => openFolderBrowser(directory.path, folderBrowserTarget)}>
              <span class="folder-icon">&gt;</span><span>{directory.name}</span>
            </button>
          {/each}
        </div>
      {:else}
        <div class="folder-browser-empty">{tr('folder.empty')}</div>
      {/if}
      <footer>
        <button on:click={() => folderBrowserOpen = false}>{tr('common.cancel')}</button>
        <button class="primary" disabled={!folderBrowser || folderBrowserLoading}
          on:click={selectBrowsedFolder}>{folderBrowserTarget ? 'Use adapter folder' : tr('folder.select')}</button>
      </footer>
    </div>
  </div>
{/if}

<footer><span>audio.cpp native WebUI</span><span>{tr('footer.embedded')}</span></footer>
